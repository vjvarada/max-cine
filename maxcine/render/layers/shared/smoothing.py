"""Exponential smoothing over time, scaled by the frame time so it does not depend on the frame rate."""

from __future__ import annotations

import math

import numpy as np

MAX_SMOOTHING_MS = 150.0


def ema_alpha(dt: float, smoothing_ms: float) -> float:
    """The blend weight of the new value for one frame: 1 - exp(-dt / tau).

    `smoothing_ms` is the time constant tau: after tau the output has moved 63% of a step, after
    2.3 tau 90%. 0 turns smoothing off (weight 1). A frame with no elapsed time (dt <= 0) changes
    nothing (weight 0).
    """
    if smoothing_ms <= 0.0:
        return 1.0
    if dt <= 0.0:
        return 0.0
    return 1.0 - math.exp(-dt / (smoothing_ms / 1000.0))


class Ema:
    """An exponentially smoothed numpy value. It starts at `initial` (black), never at the first input,
    so a capture that starts on a bright frame fades in instead of flashing."""

    def __init__(self, shape: tuple[int, ...], initial: float = 0.0):
        self.value = np.full(shape, initial, dtype=np.float32)

    def update(self, target: np.ndarray, dt: float, smoothing_ms: float) -> np.ndarray:
        a = ema_alpha(dt, smoothing_ms)
        if a >= 1.0:
            self.value = np.asarray(target, dtype=np.float32).copy()
        elif a > 0.0:
            self.value += (np.asarray(target, dtype=np.float32) - self.value) * a
        return self.value
