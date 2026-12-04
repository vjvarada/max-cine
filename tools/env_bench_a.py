"""Measure the GPU time of each MC-3.4 environment (A) per frame, with GL timer queries.

Headless (a standalone GL context, no window). Reports the GPU the context ran on: on a hybrid
laptop that is usually the integrated GPU, slower than the NVIDIA one the renderer targets. The budget
is 2 ms at the 95th percentile at 1920x1080, at the default density 0.5 and at density 1.0. The exit
code is 1 when a case is over budget.

    uv run python -m tools.env_bench_a [--frames 300] [--size 1920 1080]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

import moderngl

from maxcine.perception.motion import MotionState
from maxcine.render.environments import EnvParams
from maxcine.render.environments.a import ENVIRONMENTS

DT = 1 / 60
BUDGET_MS = 2.0
DENSITIES = (0.5, 1.0)
WARMUP = 60


def motion(i: int) -> MotionState:
    return MotionState(
        0,
        pan_w_s=0.3,
        tilt_w_s=-0.1,
        zoom_rate=0.4 if (i // 90) % 2 else -0.4,
        roll_rad_s=0.1,
        confidence=0.9,
    )


def percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[round(q * (len(xs) - 1))]


def bench(ctx: moderngl.Context, name: str, size: tuple[int, int], density: float, frames: int):
    layer = ENVIRONMENTS[name]()
    layer.set_params(EnvParams(density=density, intensity=1.0))  # worst case: full alpha
    layer.setup(ctx, size)
    query = ctx.query(time=True)
    gpu, cpu = [], []
    for i in range(WARMUP + frames):
        t0 = time.perf_counter()
        layer.advance({"motion": motion(i)}, DT)
        t1 = time.perf_counter()
        with query:
            layer._fbo.use()
            layer._fbo.clear(0.0, 0.0, 0.0, 0.0)
            layer._draw_gl(ctx)
        ms = query.elapsed / 1e6  # waits for the GPU
        if i >= WARMUP:
            gpu.append(ms)
            cpu.append((t1 - t0) * 1000)
    layer.release()
    return gpu, cpu


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--size", type=int, nargs=2, default=(1920, 1080))
    args = ap.parse_args()
    size = (args.size[0], args.size[1])
    ctx = moderngl.create_standalone_context(require=330)
    print(f"GPU: {ctx.info['GL_RENDERER']}  |  {size[0]}x{size[1]}, {args.frames} frames, intensity 1.0")
    print(
        f"{'env':8} {'density':>7} {'GPU median':>11} {'GPU p95':>9} {'GPU max':>9} {'CPU step':>9}"
        f"   budget {BUDGET_MS} ms"
    )
    over = False
    for name in ENVIRONMENTS:
        for density in DENSITIES:
            gpu, cpu = bench(ctx, name, size, density, args.frames)
            p95 = percentile(gpu, 0.95)
            flag = "" if p95 <= BUDGET_MS else "  OVER"
            over |= p95 > BUDGET_MS
            print(
                f"{name:8} {density:7.1f} {statistics.median(gpu):10.3f}  {p95:8.3f}  {max(gpu):8.3f}  "
                f"{statistics.median(cpu):7.2f}ms{flag}"
            )
    ctx.release()
    return 1 if over else 0


if __name__ == "__main__":
    sys.exit(main())
