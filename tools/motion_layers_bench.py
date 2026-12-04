"""Measure the MC-2.5 layers: GPU time per frame (GL timer queries), plus the CPU time of each step.

Headless (a standalone GL context). It reports the GPU the context ran on: on a hybrid laptop that
is usually the integrated GPU, which is slower than the NVIDIA one the renderer targets.

    uv run python -m tools.motion_layers_bench [--frames 300]
"""

from __future__ import annotations

import argparse
import statistics
import time

import moderngl

from maxcine.perception.motion import MotionState
from maxcine.render.layers.motion_grid import MotionGridLayer
from maxcine.render.layers.particles import ParticlesLayer
from maxcine.render.particles import (
    BoxEmitter,
    CameraFlow,
    CameraWind,
    Gravity,
    ParticleSystem,
    Turbulence,
    TvFrame,
)

SIZES = ((1280, 720), (1920, 1080))
DT = 1 / 60
BUDGET_MS = 2.0


def motion(i: int) -> MotionState:
    return MotionState(
        0,
        pan_w_s=0.3,
        tilt_w_s=-0.1,
        zoom_rate=0.4 if (i // 90) % 2 else -0.4,
        roll_rad_s=0.1,
        confidence=0.9,
    )


def stats(xs: list[float]) -> str:
    xs = sorted(xs)
    return f"median {statistics.median(xs):6.3f}  p95 {xs[int(0.95 * (len(xs) - 1))]:6.3f}  max {xs[-1]:6.3f}"


def bench_layer(ctx: moderngl.Context, make, size, frames: int) -> dict[str, list[float]]:
    layer = make()
    layer.setup(ctx, size)
    out: dict[str, list[float]] = {"gpu": [], "cpu_advance": [], "cpu_draw": []}
    query = ctx.query(time=True)
    for i in range(60 + frames):
        inputs = {"motion": motion(i)}
        t0 = time.perf_counter()
        layer.advance(inputs, DT)
        t1 = time.perf_counter()
        with query:
            layer.draw_gl(ctx)
        t2 = time.perf_counter()
        gpu_ms = query.elapsed / 1e6  # waits for the GPU
        if i >= 60:
            out["gpu"].append(gpu_ms)
            out["cpu_advance"].append((t1 - t0) * 1000)
            out["cpu_draw"].append((t2 - t1) * 1000)
    layer.release()
    return out


def bench_engine(ctx: moderngl.Context, n: int, frames: int, size=(1920, 1080)) -> dict[str, list[float]]:
    """Particle-count scaling of the shared engine (for MC-3.4 and MC-3.5 sizing)."""
    w, h = size
    flow = CameraFlow(response_s=0.0)
    flow.update(motion(0), DT, TvFrame.default(size))
    s = ParticleSystem(
        n,
        [BoxEmitter(rect=(0, 0, w, h), keep_alive=n, lifetime=(2, 4), size=(1, 3))],
        [Gravity((0, 200)), Turbulence(20, 200), CameraWind(flow)],
        bounds=(0, 0, w, h),
        margin=4,
        seed=1,
    )
    tex = ctx.texture(size, 4, dtype="f2")
    fbo = ctx.framebuffer(color_attachments=[tex])
    query = ctx.query(time=True)
    out: dict[str, list[float]] = {"gpu": [], "cpu_update": [], "cpu_draw": []}
    for i in range(30 + frames):
        t0 = time.perf_counter()
        s.update(DT)
        t1 = time.perf_counter()
        with query:
            fbo.clear(0, 0, 0, 0)
            s.draw(ctx, fbo, alpha=0.5)
        t2 = time.perf_counter()
        gpu_ms = query.elapsed / 1e6
        if i >= 30:
            out["gpu"].append(gpu_ms)
            out["cpu_update"].append((t1 - t0) * 1000)
            out["cpu_draw"].append((t2 - t1) * 1000)
    s.release()
    fbo.release()
    tex.release()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", type=int, default=300)
    args = ap.parse_args()
    ctx = moderngl.create_standalone_context(require=330)
    print(f"GL: {ctx.info['GL_RENDERER']} | {ctx.info['GL_VERSION']}")
    print(f"budget: {BUDGET_MS} ms GPU per layer per frame; {args.frames} frames after warm-up (ms)\n")
    layers = {
        "motion_grid (lines)": lambda: MotionGridLayer(),
        "motion_grid (dots)": lambda: MotionGridLayer({"style": "dots"}),
        "particles (120)": lambda: ParticlesLayer(),
    }
    worst = 0.0
    for size in SIZES:
        for name, make in layers.items():
            r = bench_layer(ctx, make, size, args.frames)
            p95 = sorted(r["gpu"])[int(0.95 * (len(r["gpu"]) - 1))]
            worst = max(worst, p95)
            print(f"{size[0]}x{size[1]} {name:22s} GPU {stats(r['gpu'])}")
            print(f"{'':33s} CPU advance {stats(r['cpu_advance'])} | draw+submit {stats(r['cpu_draw'])}")
    print("\nshared engine scaling at 1920x1080 (gravity + turbulence + camera wind):")
    for n in (1_000, 10_000, 50_000):
        r = bench_engine(ctx, n, min(args.frames, 120))
        print(f"  {n:6d} particles: GPU {stats(r['gpu'])}")
        print(f"{'':20s} CPU update {stats(r['cpu_update'])} | draw+upload {stats(r['cpu_draw'])}")
    verdict = "PASS" if worst <= BUDGET_MS else "FAIL"
    print(f"\nworst layer GPU p95: {worst:.3f} ms -> {verdict} (budget {BUDGET_MS} ms)")
    return 0 if worst <= BUDGET_MS else 1


if __name__ == "__main__":
    raise SystemExit(main())
