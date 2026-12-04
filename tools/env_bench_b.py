"""Measure the GPU time of the MC-3.5 environments (embers, sparks, stars, underwater) per frame.

GL timer queries on a headless standalone context, at 1920x1080, at density 0.5 and 1.0 (intensity 1.0,
the worst case, with a camera pan moving the scene). The query wraps the draw only (clear, particles or
shader); the simulation is NumPy on the CPU and is reported separately. Budget: 2 ms GPU p95 each.

    uv run python -m tools.env_bench_b [--frames 300]

It reports the GPU the context ran on: on a hybrid laptop that is usually the integrated GPU, which is
slower than the NVIDIA one the renderer targets.
"""

from __future__ import annotations

import argparse
import statistics
import time

import moderngl

from maxcine.perception.motion import MotionState
from maxcine.render.environments import EnvParams
from maxcine.render.environments.b import ENVIRONMENTS

SIZE = (1920, 1080)
DT = 1 / 60
BUDGET_MS = 2.0
DENSITIES = (0.5, 1.0)
WARMUP = 60


def p95(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[int(0.95 * (len(xs) - 1))]


def bench(ctx: moderngl.Context, cls: type, density: float, frames: int) -> dict[str, list[float]]:
    layer = cls(EnvParams(density=density, intensity=1.0))
    layer.setup(ctx, SIZE)
    query = ctx.query(time=True)
    out: dict[str, list[float]] = {"gpu": [], "cpu_advance": []}
    for i in range(WARMUP + frames):
        motion = MotionState(0, pan_w_s=0.3 * (1 if (i // 120) % 2 else -1), zoom_rate=0.1, confidence=0.9)
        t0 = time.perf_counter()
        layer.advance({"motion": motion}, DT)
        t1 = time.perf_counter()
        with query:
            layer.draw_gl(ctx)
        gpu_ms = query.elapsed / 1e6  # waits for the GPU
        if i >= WARMUP:
            out["gpu"].append(gpu_ms)
            out["cpu_advance"].append((t1 - t0) * 1000)
    layer.release()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", type=int, default=300)
    args = ap.parse_args()
    ctx = moderngl.create_standalone_context(require=330)
    print(f"GL: {ctx.info['GL_RENDERER']} | {ctx.info['GL_VERSION']}")
    print(
        f"{SIZE[0]}x{SIZE[1]}, intensity 1.0, {args.frames} frames after warm-up; budget {BUDGET_MS} ms GPU p95\n"
    )
    worst = 0.0
    for name, cls in ENVIRONMENTS.items():
        for density in DENSITIES:
            r = bench(ctx, cls, density, args.frames)
            g = p95(r["gpu"])
            worst = max(worst, g)
            print(
                f"{name:11s} density {density:.1f}: GPU median {statistics.median(r['gpu']):6.3f}  "
                f"p95 {g:6.3f}  max {max(r['gpu']):6.3f} ms | CPU advance median "
                f"{statistics.median(r['cpu_advance']):5.2f} ms"
            )
    verdict = "PASS" if worst <= BUDGET_MS else "FAIL"
    print(f"\nworst GPU p95: {worst:.3f} ms -> {verdict} (budget {BUDGET_MS} ms)")
    return 0 if worst <= BUDGET_MS else 1


if __name__ == "__main__":
    raise SystemExit(main())
