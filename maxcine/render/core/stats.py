"""Frame statistics: present intervals, dropped frames and per-frame cost. Pure numpy, no GL.

Definitions (they are printed with the numbers, so a reader does not have to guess):
- interval: time between two consecutive returns from the buffer swap (vsync on).
- dropped: for each interval longer than 1.5 refresh periods, round(interval / period) - 1 missed
  vblanks. A late wake-up that the swap queue absorbs (a long interval, then a short one) can still
  count, so this errs towards over-counting.
- vblank_deficit: round(elapsed / period) - intervals, the cross-check over the whole run. It is
  only as exact as the nominal refresh rate; `measured_hz` shows the real cadence.
- cpu_ms: CPU time from the top of the frame to the swap call (events, on_frame, stage submission,
  present). gpu_ms: GPU time of the pipeline and present, from a timer query.
  frame_ms: max(cpu_ms, gpu_ms), the cost that must fit inside a refresh period.
- The first `warmup_s` seconds after the first swap are excluded (window creation, shader compiles).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

DROP_FACTOR = 1.5


def _pct(values: np.ndarray, q: float) -> float | None:
    values = values[~np.isnan(values)]
    return float(np.percentile(values, q)) if values.size else None


def _round(v: float | None, nd: int = 3) -> float | None:
    return None if v is None else round(v, nd)


def dropped_in(intervals_s: np.ndarray, period_s: float) -> int:
    """Missed vblanks implied by the intervals (see the module docstring)."""
    iv = np.asarray(intervals_s, dtype=np.float64)
    late = iv[iv > DROP_FACTOR * period_s]
    return int(np.sum(np.maximum(np.rint(late / period_s) - 1, 1))) if late.size else 0


class FrameStats:
    """Collects one sample per presented frame and summarises a run."""

    def __init__(self, refresh_hz: float, warmup_s: float = 1.0):
        if refresh_hz <= 0:
            raise ValueError("refresh_hz must be positive")
        self.refresh_hz = float(refresh_hz)
        self.period_s = 1.0 / self.refresh_hz
        self.warmup_s = warmup_s
        self.swap_times: list[float] = []
        self.cpu_ms: list[float] = []
        self.gpu_ms: list[float] = []
        self._first_swap: float | None = None
        self._first_counted: int | None = None
        self.live_dropped = 0

    @property
    def count(self) -> int:
        return len(self.swap_times)

    def record(self, swap_time_s: float, cpu_ms: float) -> int:
        """Add a frame that returned from the swap at swap_time_s. Returns the frame index."""
        index = len(self.swap_times)
        if self._first_swap is None:
            self._first_swap = swap_time_s
        if self._first_counted is None and swap_time_s - self._first_swap >= self.warmup_s:
            self._first_counted = index
        elif self._first_counted is not None:
            interval = swap_time_s - self.swap_times[-1]
            if interval > DROP_FACTOR * self.period_s:
                self.live_dropped += max(int(round(interval / self.period_s)) - 1, 1)
        self.swap_times.append(swap_time_s)
        self.cpu_ms.append(cpu_ms)
        self.gpu_ms.append(math.nan)
        return index

    def set_gpu_ms(self, index: int, gpu_ms: float) -> None:
        """GPU timer results arrive a few frames late; attach one to its frame."""
        self.gpu_ms[index] = gpu_ms

    def recent_frame_ms(self, n: int) -> np.ndarray:
        """max(cpu, gpu) for the last n frames (a missing GPU sample counts as its CPU time)."""
        cpu = np.asarray(self.cpu_ms[-n:], dtype=np.float64)
        gpu = np.asarray(self.gpu_ms[-n:], dtype=np.float64)
        return np.fmax(cpu, gpu)

    def summary(self) -> dict[str, Any]:
        first = self._first_counted
        base = {
            "refresh_hz_nominal": self.refresh_hz,
            "period_ms": round(self.period_s * 1000, 3),
            "warmup_s": self.warmup_s,
            "frames_total": self.count,
        }
        if first is None or self.count - first < 2:
            return {**base, "frames": max(self.count - (first or self.count), 0), "note": "run too short"}
        swaps = np.asarray(self.swap_times[first:], dtype=np.float64)
        intervals = np.diff(swaps)
        elapsed = float(swaps[-1] - swaps[0])
        cpu = np.asarray(self.cpu_ms[first:], dtype=np.float64)
        gpu = np.asarray(self.gpu_ms[first:], dtype=np.float64)
        frame = np.fmax(cpu, gpu)
        iv_ms = intervals * 1000
        return {
            **base,
            "frames": int(swaps.size),
            "warmup_frames_excluded": int(first),
            "seconds": round(elapsed, 3),
            "measured_hz": round(intervals.size / elapsed, 4) if elapsed > 0 else None,
            "dropped": dropped_in(intervals, self.period_s),
            "late_intervals": int(np.sum(intervals > DROP_FACTOR * self.period_s)),
            "vblank_deficit": int(round(elapsed / self.period_s)) - int(intervals.size),
            "interval_ms": {
                "p1": _round(_pct(iv_ms, 1)),
                "p50": _round(_pct(iv_ms, 50)),
                "p99": _round(_pct(iv_ms, 99)),
                "max": _round(float(iv_ms.max())),
            },
            "frame_ms": {
                "p50": _round(_pct(frame, 50)),
                "p99": _round(_pct(frame, 99)),
                "max": _round(float(np.nanmax(frame))),
            },
            "cpu_ms": {"p50": _round(_pct(cpu, 50)), "p99": _round(_pct(cpu, 99))},
            "gpu_ms": {
                "p50": _round(_pct(gpu, 50)),
                "p99": _round(_pct(gpu, 99)),
                "samples": int(np.sum(~np.isnan(gpu))),
            },
        }
