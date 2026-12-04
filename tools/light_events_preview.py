"""Render the light-events scenarios offscreen to mp4 (and a x4 boosted version), for review.

    uv run python tools/light_events_preview.py [--out DIR] [--size 640x360] [--cpu] [--bench N]

Default output: C:/Users/VijayRaghavVarada/Documents/maxcine-light-events/. Each scenario gets
<name>.mp4 and <name>_x4.mp4 (the wall light multiplied by 4 so faint events can be judged).
The TV picture is pasted into the TV rectangle. Uses a standalone GL context (no window); --cpu
uses the NumPy twin instead. --bench N prints the GPU timer p50/p95 at 1920x1080 over N frames.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from maxcine.render.layers.light_events import LightEventsLayer
from maxcine.render.layers.light_events.clips import SCENARIOS, iter_clip

DEFAULT_OUT = Path("C:/Users/VijayRaghavVarada/Documents/maxcine-light-events")


def _gl_context():
    import moderngl

    return moderngl.create_standalone_context(require=330)


def render_scenario(name, size, out_dir, ctx, fps=60, seconds=10.0, bpm=150.0):
    w, h = size
    layer = LightEventsLayer({"intensity": 1.0})
    layer.setup(ctx, size)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writers = {k: cv2.VideoWriter(str(out_dir / f"{name}{k}.mp4"), fourcc, fps, size) for k in ("", "_x4")}
    for t, dt, inp in iter_clip(name, seconds=seconds, fps=fps, size=size, bpm=bpm):
        if ctx is None:
            light = layer.render_cpu(inp, t, dt)[..., :3]
        else:
            tex = layer.render(ctx, inp, t, dt)
            light = np.frombuffer(tex.read(), np.float16).reshape(h, w, 4)[::-1, :, :3].astype(np.float32)
        q = np.asarray(inp["tv_quad_wall"])
        x0, y0 = q.min(axis=0).astype(int)
        x1, y1 = q.max(axis=0).astype(int)
        tv = cv2.resize(inp["capture_frame"].small, (x1 - x0, y1 - y0))
        for key, gain in (("", 1.0), ("_x4", 4.0)):
            img = np.clip(light * gain * 255.0, 0, 255).astype(np.uint8)
            img[y0:y1, x0:x1] = tv
            writers[key].write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    for wr in writers.values():
        wr.release()
    layer.release()


def bench(ctx, frames):
    size = (1920, 1080)
    layer = LightEventsLayer({"intensity": 1.0})
    layer.setup(ctx, size)
    q = ctx.query(time=True)
    ms = []
    gen = iter_clip("explosion", seconds=(frames + 90) / 60 + 1, size=size)
    for i, (t, dt, inp) in enumerate(gen):
        ctx.finish()
        with q:
            layer.render(ctx, inp, t, dt)
        ctx.finish()
        if i >= 90 and len(ms) < frames:
            ms.append(q.elapsed / 1e6)
    print(
        f"GPU {ctx.info['GL_RENDERER']}: p50 {np.percentile(ms, 50):.3f} ms, "
        f"p95 {np.percentile(ms, 95):.3f} ms over {len(ms)} frames"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--size", default="640x360")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--bench", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = None if args.cpu else _gl_context()
    if args.bench:
        bench(ctx or _gl_context(), args.bench)
        return
    size = tuple(int(v) for v in args.size.split("x"))
    for name in SCENARIOS:
        render_scenario(name, size, args.out, ctx)
        print("wrote", args.out / f"{name}.mp4", "and _x4")


if __name__ == "__main__":
    main()
