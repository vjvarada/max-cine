"""Render a gallery of the MC-3.4 environments (rain, snow, fog, dust, leaves) to mp4 clips.

Offscreen only (a standalone GL context, no window); falls back to the CPU twins without GL.
Each clip is 960x540 at 30 fps, about 8 s, with the TV as a dark rectangle in the middle and a slow
camera pan in the middle of the clip. A second clip, `*_x4.mp4`, boosts the environment four times so it
shows on a monitor; the real intensity is dim on purpose.

    uv run python -m tools.env_gallery_a [--out DIR] [--seconds 8] [--only rain fog]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import moderngl
import numpy as np

from maxcine.perception.motion import MotionState
from maxcine.render.environments import EnvParams
from maxcine.render.environments.a import ENVIRONMENTS
from maxcine.render.particles import TvFrame

SIZE = (960, 540)
FPS = 30
BOOST = 4.0
OUT_DIR = Path("C:/Users/VijayRaghavVarada/Documents/maxcine-env-gallery/a")
WALL = np.array([0.012, 0.014, 0.020], np.float32)  # a dim wall, linear
PAN_W_S = 0.35


def pan_at(t: float, seconds: float) -> float:
    """A slow pan in the middle of the clip: a smooth bump of PAN_W_S about its centre, 2 s wide."""
    u = (t - (seconds / 2 - 1.0)) / 2.0
    return PAN_W_S * math.sin(math.pi * u) ** 2 if 0.0 <= u <= 1.0 else 0.0


def read_texture(tex: moderngl.Texture) -> np.ndarray:
    w, h = tex.size
    return np.frombuffer(tex.read(), np.float16).reshape(h, w, 4)[::-1].astype(np.float32)


def compose(layer_rgba: np.ndarray, tv: TvFrame, boost: float) -> np.ndarray:
    """The wall (dim, linear), the environment over it, a dark TV rectangle; 8-bit BGR, gamma 2.2."""
    img = layer_rgba * boost
    a = np.clip(img[..., 3:4], 0.0, 1.0)
    wall = WALL * (3.0 if boost > 1 else 1.0)
    out = wall * (1.0 - a) + img[..., :3]
    quad = np.round(tv.corners).astype(np.int32)
    cv2.fillConvexPoly(out, quad, (0.0, 0.0, 0.0))
    srgb = np.clip(out, 0.0, 1.0) ** (1.0 / 2.2)
    return (srgb[..., ::-1] * 255.0 + 0.5).astype(np.uint8)


def make_context() -> moderngl.Context | None:
    try:
        return moderngl.create_standalone_context(require=330)
    except Exception as exc:  # no GL here: use the CPU twins
        print(f"no OpenGL 3.3 context ({exc}); rendering on the CPU")
        return None


def render_clip(name: str, ctx: moderngl.Context | None, out_dir: Path, seconds: float) -> list[Path]:
    layer = ENVIRONMENTS[name]()
    layer.set_params(EnvParams())  # the defaults: density 0.5, intensity 0.2
    layer.setup(ctx, SIZE)
    tv = TvFrame.default(SIZE)
    quad = [tuple(c) for c in tv.corners]
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.mp4", out_dir / f"{name}_x4.mp4"]
    writers = [cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE) for p in paths]
    if not all(w.isOpened() for w in writers):
        raise RuntimeError("cv2.VideoWriter could not open the mp4 output")
    dt = 1.0 / FPS
    for i in range(int(seconds * FPS)):
        t = i * dt
        motion = MotionState(0, pan_w_s=pan_at(t, seconds), confidence=0.9)
        inputs = {"tv_quad_wall": quad, "motion": motion, "render_size": SIZE}
        if ctx is None:
            rgba = layer.render_cpu(inputs, t, dt)
        else:
            rgba = read_texture(layer.render(ctx, inputs, t, dt))
        for writer, boost in zip(writers, (1.0, BOOST), strict=True):
            writer.write(compose(rgba, tv, boost))
    for writer in writers:
        writer.release()
    layer.release()
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--only", nargs="*", choices=list(ENVIRONMENTS), default=list(ENVIRONMENTS))
    args = ap.parse_args()
    ctx = make_context()
    for name in args.only:
        for path in render_clip(name, ctx, args.out, args.seconds):
            print(path)
    if ctx is not None:
        ctx.release()


if __name__ == "__main__":
    main()
