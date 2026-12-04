"""Render a gallery video of every MC-3.5 environment (embers, sparks, stars, underwater), offscreen.

Each environment is drawn at 960x540, 30 fps, about 8 s, on a headless GL context (no window). The TV area
is a dark rectangle; a slow camera pan runs through the middle of the clip so the camera coupling shows.
Two files per environment go to a folder outside the repo:

- `<id>.mp4`: the environment at its default, dim intensity (0.2), as the wall would show it.
- `<id>_x4.mp4`: the same, boosted x4 so it reads on a monitor.

    uv run python -m tools.env_gallery_b [--out DIR] [--seconds 8] [--cpu]

`--cpu` uses the NumPy twins instead of GL (slow, for machines without GL 3.3).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import moderngl
import numpy as np

from maxcine.perception.motion import MotionState
from maxcine.render.environments import EnvParams
from maxcine.render.environments.b import ENVIRONMENTS

SIZE = (960, 540)
FPS = 30
BOOST = 4.0
DEFAULT_OUT = Path.home() / "Documents" / "maxcine-env-gallery" / "b"
TV_QUAD = [(288, 135), (672, 135), (672, 405), (288, 405)]  # a centred 16:9 TV, 40 % of the width
TV_GREY = 0.03  # the TV shows a dark picture


def pan_motion(t: float, seconds: float) -> MotionState:
    """A slow pan right then back, centred in the clip: a smooth bump of 0.25 TV widths per second."""
    centre, width = seconds / 2.0, seconds / 5.0
    bump = float(np.exp(-0.5 * ((t - centre) / width) ** 2))
    return MotionState(0, pan_w_s=0.25 * bump, zoom_rate=0.0, confidence=0.9)


def to_bgr(img: np.ndarray, boost: float) -> np.ndarray:
    """Premultiplied linear RGBA over a black wall with a dark TV -> sRGB-ish 8-bit BGR."""
    h, w = img.shape[:2]
    rgb = img[..., :3] * boost
    tv = np.zeros((h, w), bool)
    (x0, y0), (x1, y1) = TV_QUAD[0], TV_QUAD[2]
    tv[int(y0) : int(y1), int(x0) : int(x1)] = True
    rgb = np.where(tv[..., None], np.maximum(rgb, TV_GREY), rgb)
    srgb = np.clip(rgb, 0.0, 1.0) ** (1 / 2.2)
    return (srgb[..., ::-1] * 255.0 + 0.5).astype(np.uint8)


def read_gl(tex: moderngl.Texture) -> np.ndarray:
    w, h = tex.size
    return np.frombuffer(tex.read(), np.float16).reshape(h, w, 4)[::-1].astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = None if args.cpu else moderngl.create_standalone_context(require=330)
    frames = int(round(args.seconds * FPS))
    for name, cls in ENVIRONMENTS.items():
        layer = cls(EnvParams())  # the defaults: intensity 0.2, density 0.5
        layer.setup(ctx, SIZE)
        writers = {
            suffix: cv2.VideoWriter(
                str(args.out / f"{name}{suffix}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE
            )
            for suffix in ("", "_x4")
        }
        peak = 0.0
        for i in range(frames):
            t = i / FPS
            inputs = {"motion": pan_motion(t, args.seconds), "tv_quad_wall": TV_QUAD}
            img = (
                layer.render_cpu(inputs, t, 1 / FPS)
                if ctx is None
                else read_gl(layer.render(ctx, inputs, t, 1 / FPS))
            )
            peak = max(peak, float(img[..., :3].max()))
            writers[""].write(to_bgr(img, 1.0))
            writers["_x4"].write(to_bgr(img, BOOST))
        for wtr in writers.values():
            wtr.release()
        layer.release()
        print(f"{name}: {frames} frames, peak {peak:.3f} -> {args.out / name}.mp4 and {name}_x4.mp4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
