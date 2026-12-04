"""Synthetic labelled clip for shot-cut detection (MC-2.4), plus the evaluation CLI.

    uv run python tools/synth_cuts.py [--seed 7] [--minutes 10] [--fps 30]

Frames are 144x256x3 uint8 (the `CaptureFrame.small` format) and are generated as a stream,
so a 10-minute clip never sits in memory. This is NOT a real clip: it checks the logic and the
numbers on a controlled set. Real-clip validation happens at the Rung 2 demo.

Matching rule (fixed before tuning):
  * hard cut: a detection on the first frame of the new shot, or one frame late (the spec's
    "within 1 frame"); never early.
  * cross-fade, dissolve, fade through black: a detection inside the transition span or up to
    `grad_late` frames (default 10 = 0.33 s) after its end. A blend has no single cut frame and a
    detector with no look-ahead can only be sure once the blend has progressed.
  * one detection matches at most one label; every other detection is a false positive.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np

H, W = 144, 256


@dataclass(frozen=True)
class Transition:
    kind: str  # "hard" | "crossfade" | "dissolve" | "fadeblack"
    start: int  # first frame that is changed (hard: first frame of the new shot)
    end: int  # last frame of the span, inclusive (hard: == start)


@dataclass
class Shot:
    seed: int
    length: int
    pan: float  # pixels per frame
    ramp: tuple[float, float] | None  # brightness gain at start and end of the shot, or None
    blob: bool
    hue: np.ndarray


def _upsample(grid: np.ndarray, h: int, w: int) -> np.ndarray:
    """Bilinear upsample of a (gh, gw) grid to (h, w)."""
    gh, gw = grid.shape
    ys = np.linspace(0, gh - 1, h)
    xs = np.linspace(0, gw - 1, w)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, gh - 1)
    x1 = np.minimum(x0 + 1, gw - 1)
    fy = (ys - y0)[:, None]
    fx = (xs - x0)[None, :]
    top = grid[y0][:, x0] * (1 - fx) + grid[y0][:, x1] * fx
    bot = grid[y1][:, x0] * (1 - fx) + grid[y1][:, x1] * fx
    return top * (1 - fy) + bot * fy


class ShotRenderer:
    """Renders frame i of a shot. The texture wraps horizontally so a pan never runs out."""

    CANVAS_W = 1024

    def __init__(self, shot: Shot):
        self.shot = shot
        rng = np.random.default_rng(shot.seed)
        ch = []
        for _c in range(3):
            acc = np.zeros((H, self.CANVAS_W))
            for gh, gw, amp in ((3, 16, 0.5), (9, 48, 0.3), (18, 96, 0.2), (36, 192, 0.12)):
                g = rng.random((gh, gw + 1))
                g[:, -1] = g[:, 0]  # wrap
                acc += amp * _upsample(g, H, self.CANVAS_W)
            ch.append(acc)
        canvas = np.stack(ch, axis=-1)
        canvas = (canvas - canvas.min()) / (canvas.max() - canvas.min())
        self.canvas = 255 * np.clip(0.55 * canvas + 0.45 * shot.hue[None, None, :] * canvas, 0, 1)
        self.noise = np.random.default_rng(shot.seed + 1)
        self.x0 = int(rng.integers(0, self.CANVAS_W))

    def frame(self, i: int) -> np.ndarray:
        s = self.shot
        idx = (self.x0 + int(round(s.pan * i)) + np.arange(W)) % self.CANVAS_W
        f = self.canvas[:, idx, :].copy()
        if s.blob:
            cy = H / 2 + 30 * np.sin(i / 25.0)
            cx = W / 2 + 70 * np.sin(i / 40.0)
            yy, xx = np.ogrid[:H, :W]
            f[((yy - cy) ** 2 + (xx - cx) ** 2) < 20**2] = 230 * s.hue + 20
        if s.ramp is not None:
            g = s.ramp[0] + (s.ramp[1] - s.ramp[0]) * i / max(1, s.length - 1)
            f = f * g
        f = f + self.noise.normal(0, 2.0, f.shape)
        return np.clip(f, 0, 255).astype(np.uint8)


def plan_clip(seed: int, minutes: float, fps: float):
    """Return (shots, transitions, flashes). Flashes are (frame, n_frames); they are NOT cuts."""
    rng = np.random.default_rng(seed)
    total = int(minutes * 60 * fps)
    shots: list[Shot] = []
    trans: list[Transition] = []
    flashes: list[tuple[int, int]] = []
    pos = 0
    while pos < total:
        length = int(rng.integers(int(1.5 * fps), int(8 * fps)))
        kind_pan = rng.random()
        pan = float(rng.uniform(0.0, 1.0)) if kind_pan < 0.55 else float(rng.uniform(1.0, 3.0))
        if kind_pan > 0.85:
            pan = float(rng.uniform(6.0, 10.0)) * rng.choice([-1, 1])  # fast motion
        ramp = None
        if rng.random() < 0.15:
            ramp = (0.45, 1.2) if rng.random() < 0.5 else (1.2, 0.45)
        shot = Shot(
            seed=int(rng.integers(1 << 30)),
            length=length,
            pan=pan,
            ramp=ramp,
            blob=bool(rng.random() < 0.5),
            hue=rng.uniform(0.3, 1.0, 3),
        )
        if shots:
            r = rng.random()
            gap = trans[-1].end if trans else 0
            if r < 0.60:
                trans.append(Transition("hard", pos, pos))
            elif r < 0.78:
                trans.append(Transition("crossfade", pos, pos + 8))
            elif r < 0.90:
                trans.append(Transition("dissolve", pos, pos + 18))
            else:
                trans.append(Transition("fadeblack", pos, pos + 15))
            del gap
        shots.append(shot)
        # in-shot hard negatives: a camera flash (2 frames, clipped)
        if rng.random() < 0.3 and length > 40:
            flashes.append((pos + int(rng.integers(20, length - 15)), int(rng.integers(1, 3))))
        pos += length
    return shots, trans, flashes, total


def iter_clip(seed: int = 7, minutes: float = 10.0, fps: float = 30.0):
    """Yield (frame_index, frame, timestamp_ns). Returns labels through the plan on the generator."""
    shots, trans, flashes, total = plan_clip(seed, minutes, fps)
    return _stream(shots, trans, flashes, total, fps), trans, flashes, total


def _stream(shots, trans, flashes, total, fps):
    starts = np.cumsum([0] + [s.length for s in shots])
    flash_at = {}
    for f0, n in flashes:
        for k in range(n):
            flash_at[f0 + k] = 1.0 if k == 0 else 0.6
    tmap = {t.start: t for t in trans}
    renders = [None] * len(shots)

    def get(k):
        if renders[k] is None:
            renders[k] = ShotRenderer(shots[k])
        return renders[k]

    step_ns = 1e9 / fps
    t0 = 1_000_000_000
    cur = 0
    for fr in range(total):
        while cur + 1 < len(shots) and fr >= starts[cur + 1]:
            renders[cur] = None  # free memory
            cur += 1
        i = fr - starts[cur]
        img = get(cur).frame(i).astype(np.float32)
        # transition in progress? it starts at the shot boundary of shot `cur`
        t = tmap.get(int(starts[cur]))
        if t is not None and t.kind != "hard" and fr <= t.end and cur > 0:
            span = t.end - t.start + 1
            j = fr - t.start
            prev = get(cur - 1).frame(shots[cur - 1].length + j).astype(np.float32)
            if t.kind == "fadeblack":
                half = span / 2
                if j < half:
                    img = prev * (1 - (j + 1) / half)
                else:
                    img = img * ((j - half + 1) / half)
            else:
                a = (j + 1) / (span + 1)
                img = prev * (1 - a) + img * a
        # fix: transitions that start at a shot boundary show the *new* shot after the start,
        # so the "start" frame of a gradual transition is the first mixed frame.
        if fr in flash_at:
            g = flash_at[fr]
            img = np.clip(img * (1.0 + 0.9 * g) + 110 * g, 0, 255)
        yield fr, np.clip(img, 0, 255).astype(np.uint8), int(t0 + fr * step_ns)


def match(detections: list[int], trans: list[Transition], tol: int = 1, grad_late: int = 10):
    """One-to-one matching. Returns (matched dict kind -> [hit, total], false_positives list)."""
    used: set[int] = set()
    per = {}
    for t in trans:
        per.setdefault(t.kind, [0, 0])[1] += 1
        for d in detections:
            if d in used:
                continue
            late = tol if t.kind == "hard" else grad_late
            if t.start <= d <= t.end + late:  # never early: no look-ahead means no early credit
                used.add(d)
                per[t.kind][0] += 1
                break
    fps_ = [d for d in detections if d not in used]
    return per, fps_


def evaluate(detector, seed: int, minutes: float, fps: float = 30.0, verbose: bool = True):
    stream, trans, flashes, total = iter_clip(seed, minutes, fps)
    dets: list[int] = []
    times = []
    prev_cut = False
    for fr, img, ts in stream:
        t = time.perf_counter()
        st = detector.update(img, ts)
        times.append(time.perf_counter() - t)
        if st.is_cut and not prev_cut:
            dets.append(fr)
        prev_cut = st.is_cut
    per, fp = match(dets, trans)
    per0, fp0 = match(dets, trans, tol=0, grad_late=0)
    tp0 = sum(v[0] for v in per0.values())
    p0 = tp0 / max(1, tp0 + len(fp0))
    r0 = tp0 / max(1, len(trans))
    f10 = 2 * p0 * r0 / max(1e-9, p0 + r0)
    tp = sum(v[0] for v in per.values())
    p = tp / max(1, tp + len(fp))
    r = tp / max(1, len(trans))
    f1 = 2 * p * r / max(1e-9, p + r)
    flash_frames = {f0 + k for f0, n in flashes for k in range(n)}
    in_flash = sum(1 for d in fp if any(abs(d - x) <= 1 for x in flash_frames))
    ms = np.array(times) * 1e3
    if verbose:
        print(f"seed={seed} frames={total} transitions={len(trans)} detections={len(dets)}")
        for k, (h, n) in sorted(per.items()):
            print(f"  recall {k:10s} {h}/{n} = {h / max(1, n):.3f}")
        print(f"  false positives {len(fp)} (flash-related {in_flash} of {len(flashes)} flashes)")
        print(f"  precision={p:.3f} recall={r:.3f} F1={f1:.3f}")
        print(f"  strict (exact hard frame, gradual inside span only): P={p0:.3f} R={r0:.3f} F1={f10:.3f}")
        print(f"  update() ms: median={np.median(ms):.3f} p99={np.percentile(ms, 99):.3f}")
    return {"p": p, "r": r, "f1": f1, "per": per, "fp": fp, "ms_median": float(np.median(ms))}


def main() -> None:
    from maxcine.perception.cuts import CutDetector, CutDetectorConfig

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, nargs="+", default=[7])
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. grad_corr=0.4")
    args = ap.parse_args()
    cfg = CutDetectorConfig()
    for kv in args.set:
        k, v = kv.split("=")
        setattr(cfg, k, type(getattr(cfg, k))(v))
    for s in args.seed:
        evaluate(CutDetector(cfg), s, args.minutes, args.fps)


if __name__ == "__main__":
    main()
