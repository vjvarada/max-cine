"""TV flash analyser (WCAG 2.3.1 style) and the wall damping that follows from it.

The analyser reads `CaptureFrame.small`, takes the relative luminance (linear light, 0 black to 1
white) of the whole frame and of its four quadrants (each 25% of the area, the WCAG region size),
and counts luminance transitions: a swing of at least `MIN_SWING` (10% of white) in the opposite
direction to the last one, measured from the last extremum (hysteresis, so noise does not count).
Two transitions are one flash. More than 3 flashes in any 1 s window is the WCAG limit.

`damping` runs 0..1 and is deliberately earlier than the limit: it starts at 1 flash per second and
reaches 1 at 3 flashes per second. It rises fast (dimming is the safe direction), then holds and
releases slowly so it does not chatter near the limit. `wall_damping()` turns it into a gain for
the wall; the same call can later feed the flash limiter (MC-1.4) or the renderer's intensity.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from maxcine.render.layers.shared.colour import SRGB8_TO_LINEAR

MIN_SWING = 0.10  # of white, in linear relative luminance
WINDOW_S = 1.0
FLASH_LIMIT = 3.0  # flashes per second (WCAG 2.3.1: more than 3 is a failure)
RISK_START_TRANSITIONS = 2.0  # 1 flash/s: damping starts
RISK_FULL_TRANSITIONS = 6.0  # 3 flashes/s: damping is 1
ATTACK_TAU_S = 0.05
HOLD_S = 1.5
RELEASE_TAU_S = 1.0
DEFAULT_DIM = 0.3  # wall gain at full damping
_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def wall_damping(damping: float, dim: float = DEFAULT_DIM) -> float:
    """Wall gain (1 = no change) for a damping value: 1 at damping 0, `dim` at damping 1.

    Damping can only reduce the light: the result is always in [min(dim, 1), 1].
    """
    d = float(np.clip(np.nan_to_num(damping, nan=1.0), 0.0, 1.0))
    dim = float(np.clip(dim, 0.0, 1.0))
    return 1.0 - d * (1.0 - dim)


@dataclass(frozen=True)
class FlashAnalysis:
    damping: float  # 0..1, held and released; apply with wall_damping()
    risk: float  # 0..1, the instantaneous value before hold and release
    flashes_per_s: float  # transitions in the last second / 2, worst region
    luminance: float  # mean linear relative luminance of the frame
    flashing: bool  # more than FLASH_LIMIT flashes per second right now


class _Transitions:
    """Counts opposing swings of at least MIN_SWING from the last extremum."""

    def __init__(self) -> None:
        self.ref: float | None = None
        self.direction = 0
        self.times: deque[float] = deque()

    def push(self, v: float, t: float) -> None:
        if self.ref is None:
            self.ref = v
            return
        swing = v - self.ref
        if self.direction == 0:
            if abs(swing) >= MIN_SWING:
                self.direction = 1 if swing > 0 else -1
                self.ref = v
                self.times.append(t)
        elif swing * self.direction >= 0:
            self.ref = v  # still moving the same way: follow the extremum
        elif abs(swing) >= MIN_SWING:
            self.direction = -self.direction
            self.ref = v
            self.times.append(t)

    def count(self, t: float) -> int:
        while self.times and self.times[0] <= t - WINDOW_S:
            self.times.popleft()
        return len(self.times)


def frame_luminance(small: np.ndarray) -> np.ndarray:
    """Mean linear relative luminance of the whole frame and its four quadrants: (5,) floats."""
    px = np.asarray(small)[::4, ::4]
    lum = SRGB8_TO_LINEAR[px] @ _LUMA
    h, w = lum.shape
    return np.array(
        [
            lum.mean(),
            lum[: h // 2, : w // 2].mean(),
            lum[: h // 2, w // 2 :].mean(),
            lum[h // 2 :, : w // 2].mean(),
            lum[h // 2 :, w // 2 :].mean(),
        ],
        np.float64,
    )


class TvFlashAnalyser:
    """Estimate the flash risk of the TV content, one `CaptureFrame` at a time."""

    def __init__(self) -> None:
        self._regions = [_Transitions() for _ in range(5)]
        self._last_index: int | None = None
        self._last: FlashAnalysis = FlashAnalysis(0.0, 0.0, 0.0, 0.0, False)
        self._damping = 0.0
        self._t_prev: float | None = None
        self._t_risk = -1e9

    def reset(self) -> None:
        self.__init__()

    @property
    def last(self) -> FlashAnalysis:
        return self._last

    def update(self, frame: Any, t: float | None = None) -> FlashAnalysis:
        """Analyse a frame once (by `frame_index`); repeated calls with it return the last result.

        Time comes from `frame.timestamp_ns` (the capture clock) when it has one, else from `t`.
        Without a frame the damping only releases.
        """
        if frame is None:
            return self._last
        idx = getattr(frame, "frame_index", None)
        if idx is not None and idx == self._last_index:
            return self._last
        ts = getattr(frame, "timestamp_ns", None)
        now = float(ts) * 1e-9 if ts is not None else (0.0 if t is None else float(t))
        lums = frame_luminance(frame.small)
        for tracker, v in zip(self._regions, lums, strict=True):
            tracker.push(float(v), now)
        n = max(tr.count(now) for tr in self._regions)
        span = RISK_FULL_TRANSITIONS - RISK_START_TRANSITIONS
        risk = float(np.clip((n - RISK_START_TRANSITIONS) / span, 0.0, 1.0))
        dt = 0.0 if self._t_prev is None else max(0.0, now - self._t_prev)
        self._t_prev = now
        if risk >= self._damping:
            self._damping += (risk - self._damping) * (1.0 - np.exp(-dt / ATTACK_TAU_S))
            if risk > 0.2:
                self._t_risk = now
        elif now - self._t_risk > HOLD_S:
            self._damping += (risk - self._damping) * (1.0 - np.exp(-dt / RELEASE_TAU_S))
        self._last_index = idx
        self._last = FlashAnalysis(
            damping=float(np.clip(self._damping, 0.0, 1.0)),
            risk=risk,
            flashes_per_s=n / 2.0,
            luminance=float(lums[0]),
            flashing=n / 2.0 > FLASH_LIMIT,
        )
        return self._last
