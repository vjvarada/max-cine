"""Measure motion-analysis cost per frame on this CPU at the small and medium analysis sizes."""

from __future__ import annotations

import statistics
import time

from maxcine.perception.motion import MotionAnalyzer
from tests.synth_motion import clip

DT_NS = 33_333_333


def bench(size: tuple[int, int], n: int = 120) -> tuple[float, float]:
    frames = list(clip("pan", 3.0, 1.0, n=n, size=size))
    an = MotionAnalyzer()
    for i, f in enumerate(frames[:10]):
        an.update(f, i * DT_NS)
    times = []
    for i, f in enumerate(frames[10:], 10):
        t = time.perf_counter()
        an.update(f, i * DT_NS)
        times.append((time.perf_counter() - t) * 1000)
    return statistics.mean(times), sorted(times)[int(0.95 * len(times))]


if __name__ == "__main__":
    for name, size in (("small 256x144", (256, 144)), ("medium 640x360", (640, 360))):
        mean, p95 = bench(size)
        print(f"{name}: mean {mean:.2f} ms, p95 {p95:.2f} ms, achievable {1000 / mean:.0f} Hz")
