"""Clock conversion and delay statistics. Pure Python: unit-tested without a GPU.

Desktop Duplication reports `LastPresentTime` in QueryPerformanceCounter ticks. Windows.Graphics.Capture
reports `SystemRelativeTime` as QPC time in 100 ns units. `time.perf_counter_ns()` on Windows is also
QPC, scaled to ns. `QpcClock` converts with integer maths and applies an offset measured at start-up,
so the conversion stays right even if a future Python changes the perf_counter origin.
"""

from __future__ import annotations

import statistics
import time
from collections import deque
from collections.abc import Callable

import numpy as np

NS_PER_S = 1_000_000_000


def qpc_ticks_to_ns(ticks: int, frequency: int) -> int:
    """QPC ticks to ns, exactly (integer maths, no float rounding)."""
    if frequency <= 0:
        raise ValueError("QPC frequency must be positive")
    whole, rest = divmod(ticks, frequency)
    return whole * NS_PER_S + rest * NS_PER_S // frequency


def hns_to_ns(hns: int) -> int:
    """100 ns units (a WinRT TimeSpan) to ns."""
    return hns * 100


def measure_offset_ns(
    read_ticks: Callable[[], int],
    read_perf_ns: Callable[[], int],
    frequency: int,
    samples: int = 9,
) -> int:
    """Offset to add to a converted QPC time to land in the perf_counter_ns domain.

    Each sample brackets one perf_counter read between two QPC reads and uses the midpoint;
    the median of the samples rejects a pre-empted read.
    """
    offsets = []
    for _ in range(samples):
        a = qpc_ticks_to_ns(read_ticks(), frequency)
        p = read_perf_ns()
        b = qpc_ticks_to_ns(read_ticks(), frequency)
        offsets.append(p - (a + b) // 2)
    return int(statistics.median(offsets))


class QpcClock:
    """Converts QPC-domain times from the capture APIs to the `time.perf_counter_ns()` domain."""

    def __init__(self, frequency: int, offset_ns: int = 0):
        self.frequency = frequency
        self.offset_ns = offset_ns

    @classmethod
    def calibrated(cls) -> QpcClock:
        from . import _win  # Windows only

        freq = _win.qpc_frequency()
        return cls(freq, measure_offset_ns(_win.qpc_ticks, time.perf_counter_ns, freq))

    def ticks_to_perf_ns(self, ticks: int) -> int:
        return qpc_ticks_to_ns(ticks, self.frequency) + self.offset_ns

    def hns_to_perf_ns(self, hns: int) -> int:
        return hns_to_ns(hns) + self.offset_ns


class LatencyHistogram:
    """Fixed-memory delay histogram for a whole run, plus the most recent samples.

    Memory does not grow with run length (a 10-minute or 10-hour run costs the same), which matters
    because the done-when checks RAM stability. Bins of `bin_ns` cover [`lo_ns`, `hi_ns`); values
    outside count as underflow or overflow but still update the exact min and max. The range starts
    below zero because a backend's frame time can be later than our clock read (Windows.Graphics.Capture
    stamps frames with the compositor's target display time).
    """

    def __init__(self, bin_ns: int = 20_000, lo_ns: int = -100_000_000, hi_ns: int = 200_000_000,
                 recent: int = 1024):
        self.bin_ns = bin_ns
        self.lo_ns = lo_ns
        self.bins = np.zeros((hi_ns - lo_ns) // bin_ns, dtype=np.int64)
        self.underflow = 0
        self.overflow = 0
        self.negative = 0
        self.count = 0
        self.total_ns = 0
        self.min_ns: int | None = None
        self.max_ns: int | None = None
        self.recent: deque[int] = deque(maxlen=recent)

    def add(self, value_ns: int) -> None:
        self.count += 1
        self.total_ns += value_ns
        self.recent.append(value_ns)
        self.min_ns = value_ns if self.min_ns is None else min(self.min_ns, value_ns)
        self.max_ns = value_ns if self.max_ns is None else max(self.max_ns, value_ns)
        self.negative += value_ns < 0
        i = (value_ns - self.lo_ns) // self.bin_ns
        if i < 0:
            self.underflow += 1
        elif i >= len(self.bins):
            self.overflow += 1
        else:
            self.bins[i] += 1

    def percentile_ns(self, q: float) -> int | None:
        """The q-th percentile (0-100) over the whole run: the upper edge of its bin, kept within
        [min, max]. Accurate to one bin."""
        if self.count == 0:
            return None
        rank = max(1, int(np.ceil(self.count * q / 100.0)))
        if rank <= self.underflow:
            return self.min_ns
        cum = np.cumsum(self.bins) + self.underflow
        i = int(np.searchsorted(cum, rank))
        if i >= len(self.bins):
            return self.max_ns
        edge = self.lo_ns + (i + 1) * self.bin_ns
        return max(self.min_ns, min(edge, self.max_ns))

    def recent_percentile_ns(self, q: float) -> int | None:
        if not self.recent:
            return None
        return int(np.percentile(np.fromiter(self.recent, dtype=np.int64), q))

    def summary_ms(self) -> dict[str, float | int | None]:
        def ms(v: int | None) -> float | None:
            return None if v is None else round(v / 1e6, 3)

        return {
            "count": self.count,
            "p50_ms": ms(self.percentile_ns(50)),
            "p99_ms": ms(self.percentile_ns(99)),
            "mean_ms": ms(self.total_ns // self.count) if self.count else None,
            "min_ms": ms(self.min_ns),
            "max_ms": ms(self.max_ns),
            "recent_p50_ms": ms(self.recent_percentile_ns(50)),
            "recent_p99_ms": ms(self.recent_percentile_ns(99)),
            "negative": self.negative,
            "underflow": self.underflow,
            "overflow": self.overflow,
        }
