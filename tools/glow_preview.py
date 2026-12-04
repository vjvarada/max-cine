"""Render the glow and edge-extension layers headless around a TV rectangle, for review.

    uv run python tools/glow_preview.py --out <png> [--image <png/jpg>] [--size 1280x720]
        [--tv-rect cx,cy,w,h] [--letterbox] [--no-tv] [--bench FRAMES]

Without --image it draws a colourful synthetic picture. The TV picture is pasted into the TV
rectangle so the wall can be judged next to it (the real renderer masks the TV instead).
--bench times both layers per frame with a fresh capture frame each time, and prints the result.
It feeds a `capture_frame` input as live_glow does (no readback); --readback times the fallback that
reads `tv_small` back from the GPU instead.
Write previews outside the repository: never commit captured screen images.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import moderngl
import numpy as np
from PIL import Image, ImageDraw

from maxcine.render.layers import wall_light_layers

SMALL, MEDIUM = (256, 144), (640, 360)


def synthetic_picture(width: int = 1280, height: int = 720) -> np.ndarray:
    """A sunset over water: warm sky at the top, a sun, green hills, blue water at the bottom, and a
    teal tint on the left and a magenta tint on the right, so every side has its own colour."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    v, u = y / height, x / width
    t = np.clip(v / 0.5, 0, 1)[..., None]
    sky = np.array([70, 40, 140]) * (1 - t) + np.array([255, 150, 60]) * t
    hills = np.array([45, 120, 55]) * (1.1 - 0.4 * np.clip((v - 0.5) / 0.2, 0, 1))[..., None]
    shimmer = 18 * np.sin(u * 60 + v * 30)[..., None]
    water = np.array([25, 75, 155]) + shimmer
    horizon = (0.5 + 0.05 * np.sin(u * 7.0))[..., None]
    img = np.where(v[..., None] < horizon, sky, hills)
    img = np.where(v[..., None] > 0.68, water, img)
    sun = ((u - 0.68) * width / height) ** 2 + (v - 0.38) ** 2 < 0.0049
    img[sun] = (255, 232, 160)
    wl = (np.clip(1 - u / 0.3, 0, 1) ** 2 * 0.45)[..., None]
    wr = (np.clip((u - 0.7) / 0.3, 0, 1) ** 2 * 0.45)[..., None]
    img = img * (1 - wl) + np.array([20, 150, 150]) * wl
    img = img * (1 - wr) + np.array([170, 20, 110]) * wr
    return np.clip(img, 0, 255).astype(np.uint8)


def letterboxed(img: np.ndarray, aspect: float = 2.39) -> np.ndarray:
    """The picture squeezed into a 16:9 frame with black bars top and bottom."""
    h, w = img.shape[:2]
    inner = int(round(w / aspect))
    pic = np.asarray(Image.fromarray(img).resize((w, inner), Image.BILINEAR))
    out = np.zeros_like(img)
    top = (h - inner) // 2
    out[top : top + inner] = pic
    return out


def upload_rgb(ctx: moderngl.Context, array: np.ndarray) -> moderngl.Texture:
    """Same contract as the core's upload_rgb: row 0 is the top, stored GL-native (flipped)."""
    h, w = array.shape[:2]
    tex = ctx.texture((w, h), 3, dtype="f1", alignment=1)
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    tex.repeat_x = tex.repeat_y = False
    tex.write(np.ascontiguousarray(array[::-1]), alignment=1)
    return tex


def read_rgba(tex: moderngl.Texture) -> np.ndarray:
    """An RGBA8 texture as H x W x 4 floats in 0..1, row 0 at the top."""
    w, h = tex.size
    return np.frombuffer(tex.read(), np.uint8).reshape(h, w, 4)[::-1].astype(np.float32) / 255.0


def over(top: np.ndarray, below: np.ndarray) -> np.ndarray:
    """Premultiplied 'over', as the layer stack composites."""
    return top + below * (1.0 - top[..., 3:4])


def tv_quad(rect: tuple[float, float, float, float]) -> list[list[float]]:
    cx, cy, w, h = rect
    return [
        [cx - w / 2, cy - h / 2],
        [cx + w / 2, cy - h / 2],
        [cx + w / 2, cy + h / 2],
        [cx - w / 2, cy + h / 2],
    ]


def _resize(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(img).resize(size, Image.BILINEAR))


def render_preview(
    ctx: moderngl.Context, picture: np.ndarray, size: tuple[int, int], rect, frames: int = 60
) -> np.ndarray:
    glow, edge = wall_light_layers()
    glow.setup(ctx, size)
    edge.setup(ctx, size)
    inputs = {
        "tv_small": upload_rgb(ctx, _resize(picture, SMALL)),
        "tv_medium": upload_rgb(ctx, _resize(picture, MEDIUM)),
        "tv_quad_wall": tv_quad(rect),
        "render_size": size,
        "room_profile": {},
    }
    for i in range(frames):  # let the smoothing settle
        g = glow.render(ctx, inputs, i / 60, 1 / 60)
        e = edge.render(ctx, inputs, i / 60, 1 / 60)
    wall = over(read_rgba(e), read_rgba(g))
    for layer in (glow, edge):
        layer.release()
    inputs["tv_small"].release()
    inputs["tv_medium"].release()
    return wall


def compose(wall: np.ndarray, picture: np.ndarray, rect, show_tv: bool) -> Image.Image:
    out = Image.fromarray((np.clip(wall[..., :3], 0, 1) * 255 + 0.5).astype(np.uint8))
    if show_tv:
        cx, cy, w, h = rect
        x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
        out.paste(Image.fromarray(picture).resize((int(round(w)), int(round(h))), Image.BILINEAR), (x0, y0))
        ImageDraw.Draw(out).rectangle(
            [x0 - 3, y0 - 3, x0 + int(round(w)) + 2, y0 + int(round(h)) + 2], outline=(18, 18, 18), width=3
        )
    return out


def bench(
    ctx: moderngl.Context,
    picture: np.ndarray,
    size: tuple[int, int],
    rect,
    frames: int,
    readback: bool = False,
) -> dict:
    """Per-frame cost of both layers with a fresh capture frame each frame.

    By default the frame also goes in as `capture_frame` (the live path); with `readback` it does not,
    so the layers read `tv_small` back from the GPU.
    """
    glow, edge = wall_light_layers()
    glow.setup(ctx, size)
    edge.setup(ctx, size)
    shots = [np.roll(picture, s * 37, axis=1) for s in range(8)]
    smalls = [_resize(p, SMALL) for p in shots]
    mediums = [_resize(p, MEDIUM) for p in shots]
    small_tex = upload_rgb(ctx, smalls[0])
    medium_tex = upload_rgb(ctx, mediums[0])
    inputs = {
        "tv_small": small_tex,
        "tv_medium": medium_tex,
        "tv_quad_wall": tv_quad(rect),
        "render_size": size,
    }
    query = ctx.query(time=True)
    wall_ms, gpu_ms, cpu_ms, busy_ms = [], [], [], []
    for i in range(frames + 30):
        small_tex.write(np.ascontiguousarray(smalls[i % 8][::-1]), alignment=1)  # what upload_rgb does
        medium_tex.write(np.ascontiguousarray(mediums[i % 8][::-1]), alignment=1)
        if not readback:
            inputs["capture_frame"] = SimpleNamespace(
                small=smalls[i % 8], medium=mediums[i % 8], frame_index=i, timestamp_ns=i
            )
        ctx.finish()
        t0 = time.perf_counter()
        with query:
            glow.render(ctx, inputs, i / 60, 1 / 60)
            edge.render(ctx, inputs, i / 60, 1 / 60)
        ctx.finish()
        t1 = time.perf_counter()
        if i >= 30:  # skip warm-up
            cpu = glow.cpu_ms + edge.cpu_ms
            wall_ms.append((t1 - t0) * 1000)
            gpu_ms.append(query.elapsed / 1e6)
            cpu_ms.append(cpu)
            busy_ms.append(max(0.0, query.elapsed / 1e6 - cpu))  # the GPU idles during the CPU stage
    for layer in (glow, edge):
        layer.release()
    small_tex.release()
    medium_tex.release()

    def stats(xs):
        xs = sorted(xs)
        return {"median": statistics.median(xs), "p99": xs[min(len(xs) - 1, int(len(xs) * 0.99))]}

    return {
        "wall_clock_ms": stats(wall_ms),
        "gpu_timer_ms": stats(gpu_ms),
        "cpu_stage_ms": stats(cpu_ms),
        "gpu_busy_ms": stats(busy_ms),
        "frames": frames,
    }


def _parse_size(text: str) -> tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--image", type=Path, help="a PNG or JPG for the TV picture (default: synthetic)")
    ap.add_argument("--out", type=Path, help="where to write the preview PNG")
    ap.add_argument("--size", type=_parse_size, default=(1280, 720), help="render size, WxH")
    ap.add_argument("--tv-rect", help="cx,cy,w,h of the TV in render pixels (default: centred, 16:9)")
    ap.add_argument("--letterbox", action="store_true", help="put the picture in 2.39:1 letterbox bars")
    ap.add_argument("--no-tv", action="store_true", help="leave the TV area as the layers drew it")
    ap.add_argument("--bench", type=int, metavar="FRAMES", help="time both layers over FRAMES frames")
    ap.add_argument("--readback", action="store_true", help="bench the tv_small readback fallback")
    args = ap.parse_args(argv)
    if args.out is None and args.bench is None:
        ap.error("give --out, --bench or both")

    size = args.size
    if args.tv_rect:
        rect = tuple(float(v) for v in args.tv_rect.split(","))
        if len(rect) != 4:
            ap.error("--tv-rect needs cx,cy,w,h")
    else:
        w = size[0] * 0.42
        rect = (size[0] / 2, size[1] / 2, w, w * 9 / 16)

    if args.image:
        picture = np.asarray(Image.open(args.image).convert("RGB"))
    else:
        picture = synthetic_picture()
    if args.letterbox:
        picture = letterboxed(_resize(picture, (1280, 720)))

    try:
        ctx = moderngl.create_standalone_context(require=330)
    except Exception as err:  # noqa: BLE001 - any failure means no usable GL here
        print(f"glow_preview: no OpenGL 3.3 context: {err}", file=sys.stderr)
        return 2
    print(f"GL: {ctx.info['GL_RENDERER']}")

    if args.out:
        wall = render_preview(ctx, picture, size, rect)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        compose(wall, picture, rect, show_tv=not args.no_tv).save(args.out)
        print(f"wrote {args.out}")
    if args.bench:
        result = bench(ctx, picture, size, rect, args.bench, readback=args.readback)
        path = "tv_small readback" if args.readback else "capture_frame, no readback"
        print(f"bench {size[0]}x{size[1]}, both layers, {path}, {args.bench} frames (median / p99, ms):")
        labels = {
            "wall_clock_ms": "wall-clock, CPU + GPU, waited to finish",
            "gpu_timer_ms": "GPU timer around both renders",
            "cpu_stage_ms": "CPU stage: analysis, letterbox, zones, ring",
            "gpu_busy_ms": "GPU busy: timer minus CPU stage",
        }
        for key, label in labels.items():
            print(f"  {label:<44} {result[key]['median']:5.2f} / {result[key]['p99']:5.2f}")
    ctx.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
