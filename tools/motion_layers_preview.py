"""Render the MC-2.5 layers on synthetic camera moves, so a person can check the wall moves with the film.

Each case is a synthetic clip (tests/synth_motion.py) with a known camera move. It runs through the real
MotionAnalyzer (MC-2.3) into the motion grid and the particles. The output is written to a folder outside
the repo:

- `<case>_boost.mp4`: the layers at `--boost` times their intensity, so they show up on a monitor.
- `<case>_default.mp4`: the layers at their default, dim intensity.
- `<case>_sheet.png`: 4 boosted frames, stacked.
- `<case>_frames/`: every 5th boosted frame.
- `summary.txt`: per case, the camera move, the measured grid motion and the verdict.

The film frame is drawn inside the TV quad, so the film and the wall can be compared directly.

    uv run python -m tools.motion_layers_preview [--out DIR] [--frames 90] [--cpu]
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from maxcine.perception.motion import MotionAnalyzer
from maxcine.render.layers.motion_grid import MotionGridLayer
from maxcine.render.layers.particles import ParticlesLayer
from tests.synth_motion import clip

FPS = 30
DT_NS = 1_000_000_000 // FPS

# name -> (clip kind, kwargs, what the wall should do). Camera: vx > 0 pans right, vy > 0 tilts down.
CASES = {
    "pan_right": ("pan", {"vx": 4.0}, "camera pans right -> grid and dust slide LEFT"),
    "pan_left": ("pan", {"vx": -4.0}, "camera pans left -> grid and dust slide RIGHT"),
    "tilt_up": ("pan", {"vy": -3.0}, "camera tilts up -> grid and dust slide DOWN"),
    "zoom_in": ("zoom", {"rate": 0.008}, "camera zooms in -> grid and dust expand from the TV"),
}


def read_rgba(tex) -> np.ndarray:
    w, h = tex.size
    return np.frombuffer(tex.read(), dtype=np.float16).reshape(h, w, 4)[::-1].astype(np.float32)


def over(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    return top + bottom * (1.0 - top[..., 3:4])


def ecc_shift(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.0)
    b = cv2.GaussianBlur(b.astype(np.float32), (0, 0), 1.0)
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    try:
        _, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_TRANSLATION, crit, None, 1)
    except cv2.error:
        return np.full(2, np.nan)
    return warp[:, 2].astype(np.float64)


class Renderer:
    """Both layers on GL (headless) when available, else on the CPU twins."""

    def __init__(self, size: tuple[int, int], boost: float, force_cpu: bool) -> None:
        self.ctx = None
        if not force_cpu:
            try:
                import moderngl

                self.ctx = moderngl.create_standalone_context(require=330)
            except Exception as exc:  # no GL here: fall back to the CPU twins
                print(f"no GL ({exc}); using the CPU path")
        self.size = size
        self.grid, self.dust = MotionGridLayer(), ParticlesLayer(seed=7)
        for layer in (self.grid, self.dust):
            layer.setup(self.ctx, size)
        self.defaults = (self.grid.intensity, self.dust.intensity)
        self.boost = boost

    @property
    def backend(self) -> str:
        return f"GL ({self.ctx.info['GL_RENDERER']})" if self.ctx else "CPU (NumPy twins)"

    def step(self, inputs: dict) -> None:
        self.grid.advance(inputs, 1 / FPS)
        self.dust.advance(inputs, 1 / FPS)

    def draw(self, gain: float) -> tuple[np.ndarray, np.ndarray]:
        """(grid RGBA, grid + particles RGBA) at `gain` times the default intensities."""
        self.grid.intensity = min(1.0, self.defaults[0] * gain)
        self.dust.intensity = min(1.0, self.defaults[1] * gain)
        if self.ctx:
            g = read_rgba(self.grid.draw_gl(self.ctx))
            p = read_rgba(self.dust.draw_gl(self.ctx))
        else:
            g, p = self.grid.draw_cpu(), self.dust.draw_cpu()
        return g, over(p, g)


def compose(wall: np.ndarray, frame: np.ndarray, quad: np.ndarray, label: list[str]) -> np.ndarray:
    """8-bit BGR picture: the wall layers, the film inside the TV quad, a small label."""
    img = (np.clip(wall[..., :3], 0, 1) * 255).astype(np.uint8)
    x0, y0 = quad[0].astype(int)
    x1, y1 = quad[2].astype(int)
    img[y0:y1, x0:x1] = cv2.resize(frame, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (x0 - 1, y0 - 1), (x1, y1), (60, 60, 60), 1)
    for i, line in enumerate(label):
        cv2.putText(
            img, line, (8, 18 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA
        )
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def run_case(name: str, out: Path, size: tuple[int, int], frames: int, boost: float, cpu: bool):
    """Render one case. Returns (summary text, backend name, verdict)."""
    kind, kw, expect = CASES[name]
    w, h = size
    tw, th = int(0.4 * w), int(0.4 * w * 9 / 16)
    x0, y0 = (w - tw) // 2, (h - th) // 2
    quad = np.array([(x0, y0), (x0 + tw, y0), (x0 + tw, y0 + th), (x0, y0 + th)], np.float64)
    film = list(clip(kind, n=frames, size=(tw, th), **kw))
    analyzer = MotionAnalyzer()
    r = Renderer(size, boost, cpu)
    writers = {
        v: cv2.VideoWriter(str(out / f"{name}_{v}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
        for v in ("boost", "default")
    }
    (out / f"{name}_frames").mkdir(exist_ok=True)
    sheet, grids, states, travel, log2_zoom = [], [], [], np.zeros(2), 0.0
    for i, frame in enumerate(film):
        st = analyzer.update(frame, 1_000_000_000 + i * DT_NS)
        states.append(st)
        frac = r.grid.grid.frac
        r.step({"motion": st, "tv_quad_wall": quad.tolist(), "render_size": size})
        log2_zoom += (r.grid.grid.frac - frac + 0.5) % 1.0 - 0.5  # the lattice's own zoom, octaves unwrapped
        travel += r.grid.flow.translation_velocity / FPS
        text = [
            f"{name}: {expect}",
            f"frame {i:3d}  pan {st.pan_w_s:+.3f} w/s  tilt {st.tilt_w_s:+.3f} w/s  "
            f"zoom {st.zoom_rate:+.3f}/s  conf {st.confidence:.2f}",
        ]
        grid_b, wall_b = r.draw(boost)
        _, wall_d = r.draw(1.0)
        grids.append(grid_b[..., 3])
        pic_b = compose(wall_b, frame, quad, [*text, f"layers boosted x{boost:g} for visibility"])
        writers["boost"].write(pic_b)
        writers["default"].write(compose(wall_d, frame, quad, [*text, "layers at default (dim) intensity"]))
        if i % 5 == 0:
            cv2.imwrite(str(out / f"{name}_frames" / f"{i:03d}.png"), pic_b)
        if i in {int(frames * f) for f in (0.25, 0.5, 0.75)} or i == frames - 1:
            sheet.append(pic_b)
    for wr in writers.values():
        wr.release()
    cv2.imwrite(str(out / f"{name}_sheet.png"), np.vstack(sheet))
    backend = r.backend
    for layer in (r.grid, r.dust):
        layer.release()

    steady = range(frames // 3, frames - 1)
    shift = np.nanmean([ecc_shift(grids[i], grids[i + 1]) for i in steady], axis=0)

    def mean(attr: str) -> float:
        return float(np.mean([getattr(states[i], attr) for i in steady]))

    if kind == "pan":
        want = -np.array([kw.get("vx", 0.0), kw.get("vy", 0.0)])
        axis = int(np.argmax(np.abs(want)))
        ok = bool(np.sign(shift[axis]) == np.sign(want[axis]))
        measured = f"grid image shift {shift[0]:+.2f}, {shift[1]:+.2f} px/frame (ECC)"
    else:
        ok = log2_zoom > 0.1
        measured = f"grid scale x{2**log2_zoom:.2f} over the clip (zoom in grows it)"
    nl = "\n"
    text = (
        f"{name:10s} {'OK  ' if ok else 'FAIL'} {expect}{nl}"
        f"           analyzer (steady part): pan {mean('pan_w_s'):+.3f} tilt {mean('tilt_w_s'):+.3f} "
        f"zoom {mean('zoom_rate'):+.3f} conf {mean('confidence'):.2f}{nl}"
        f"           {measured}; total wall translation {travel[0]:+.1f}, {travel[1]:+.1f} px{nl}"
        f"           files: {name}_boost.mp4, {name}_default.mp4, {name}_sheet.png, {name}_frames/{nl}"
    )
    return text, backend, ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: a new temp folder)")
    ap.add_argument("--size", default="960x540", help="render-target size WxH")
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--boost", type=float, default=5.0, help="intensity multiplier of the boosted variant")
    ap.add_argument("--cpu", action="store_true", help="use the NumPy twins instead of GL")
    ap.add_argument("--cases", nargs="*", default=list(CASES))
    args = ap.parse_args()
    size = tuple(int(v) for v in args.size.lower().split("x"))
    out = args.out or Path(tempfile.gettempdir()) / f"maxcine-mc25-preview-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    texts, backend, all_ok = [], "", True
    for name in args.cases:
        text, backend, ok = run_case(name, out, size, args.frames, args.boost, args.cpu)
        texts.append(text)
        all_ok &= ok
        print(text, flush=True)
    header = [
        f"MC-2.5 motion layers preview, {size[0]}x{size[1]}, {args.frames} frames at {FPS} fps",
        f"backend: {backend}",
        "",
    ]
    (out / "summary.txt").write_text("\n".join(header + texts), encoding="utf-8")
    print(f"written to {out.resolve()}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
