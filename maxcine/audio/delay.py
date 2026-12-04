"""Ring-buffer delay line that lines the audio features up with the TV picture."""

from __future__ import annotations

from .features import FEATURE_RATE_HZ, AudioFeatures


class DelayLine:
    """Delays a fixed-rate feature stream by `delay_ms`, in whole hops.

    `push` takes one feature frame and returns the frame from `delay_ms` earlier, or None while the
    line is still filling. With a delay of 0 it returns the frame it was given.
    """

    def __init__(self, delay_ms: float = 0.0, rate_hz: int = FEATURE_RATE_HZ) -> None:
        if delay_ms < 0:
            raise ValueError("delay_ms must be 0 or more")
        self.rate_hz = rate_hz
        self._n = round(delay_ms * rate_hz / 1000.0)
        self._ring: list[AudioFeatures | None] = [None] * self._n
        self._pos = 0

    @property
    def delay_frames(self) -> int:
        return self._n

    @property
    def delay_ms(self) -> float:
        return self.delay_frames * 1000.0 / self.rate_hz

    def push(self, frame: AudioFeatures) -> AudioFeatures | None:
        if self._n == 0:
            return frame
        out = self._ring[self._pos]
        self._ring[self._pos] = frame
        self._pos = (self._pos + 1) % self._n
        return out
