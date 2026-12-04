"""Streaming momentary (400 ms) and short-term (3 s) loudness, ITU-R BS.1770 / EBU R128.

K-weighting uses pyloudnorm's filter coefficients (MIT), run as streaming IIR filters.
"""

from __future__ import annotations

import numpy as np
import pyloudnorm
from scipy.signal import lfilter

from .features import SILENCE_LUFS

_OFFSET = -0.691
_MOMENTARY_S = 0.4
_SHORT_TERM_S = 3.0


def _to_lufs(mean_square: float) -> float:
    if mean_square <= 0.0:
        return SILENCE_LUFS
    return max(_OFFSET + 10.0 * np.log10(mean_square), SILENCE_LUFS)


class LoudnessMeter:
    """Feed whole hops of audio; get momentary and short-term LUFS per hop."""

    def __init__(self, sample_rate: int, hop: int, channels: int = 2) -> None:
        self.hop = hop
        self.channels = channels
        meter = pyloudnorm.Meter(sample_rate)
        self._sos = [(f.b, f.a) for f in meter._filters.values()]
        self._zi = [[np.zeros(max(len(b), len(a)) - 1) for _ in range(channels)] for b, a in self._sos]
        hops_per_s = sample_rate / hop
        self._n_m = round(_MOMENTARY_S * hops_per_s)
        self._n_s = round(_SHORT_TERM_S * hops_per_s)
        self._ms = np.zeros(self._n_s)  # mean-square per hop, newest last

    def process(self, audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`audio` has shape (n_hops * hop, channels). Returns (momentary, short_term), one value per hop."""
        x = np.asarray(audio, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        n_hops = x.shape[0] // self.hop
        power = np.zeros(x.shape[0])
        for c in range(x.shape[1]):
            y = x[:, c]
            for s, (b, a) in enumerate(self._sos):
                y, self._zi[s][c] = lfilter(b, a, y, zi=self._zi[s][c])
            power += y * y  # channel gain is 1.0 for L, R and C
        hop_ms = power[: n_hops * self.hop].reshape(n_hops, self.hop).mean(axis=1)
        hist = np.concatenate([self._ms, hop_ms])
        csum = np.concatenate([[0.0], np.cumsum(hist)])
        idx = np.arange(len(self._ms), len(hist)) + 1  # end index (exclusive) of each new hop
        self._ms = hist[-self._n_s :]
        mom = (csum[idx] - csum[idx - self._n_m]) / self._n_m
        short = (csum[idx] - csum[idx - self._n_s]) / self._n_s
        return (
            np.array([_to_lufs(v) for v in mom]),
            np.array([_to_lufs(v) for v in short]),
        )
