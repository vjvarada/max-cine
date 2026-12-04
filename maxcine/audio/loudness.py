"""Streaming momentary (400 ms) and short-term (3 s) loudness, ITU-R BS.1770-4 / EBU R128.

K-weighting is the two standard biquads (high-shelf, then RLB high-pass), coefficients from the
bilinear-transform formulas that reproduce the published 48 kHz values. The cascade is run as an
FFT overlap-save FIR of its impulse response (2048 taps at 48 kHz), which keeps it numpy-only and
within 0.1 dB of the IIR from 20 Hz to 20 kHz. Channel weights: L, R, C 1.0; surrounds 1.41; LFE
excluded. Integrated (gated) loudness is not built.
"""

from __future__ import annotations

import numpy as np

from .features import SILENCE_LUFS
from .layout import Layout, resolve_layout

_OFFSET = -0.691
_MOMENTARY_S = 0.4
_SHORT_TERM_S = 3.0


def k_weight_biquads(sr: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """(b, a) of the BS.1770 high-shelf and RLB high-pass at sample rate `sr`."""
    k = np.tan(np.pi * 1681.9744509555319 / sr)
    q = 0.7071752369554193
    vh = 10 ** (3.99984385397 / 20)
    vb = vh**0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = (
        np.array([vh + vb * k / q + k * k, 2 * (k * k - vh), vh - vb * k / q + k * k]) / a0,
        np.array([1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]),
    )
    k = np.tan(np.pi * 38.13547087613982 / sr)
    q = 0.5003270373253953
    a0 = 1 + k / q + k * k
    hp = (np.array([1.0, -2.0, 1.0]), np.array([1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]))
    return [shelf, hp]


def k_weight_response(sr: float, freqs: np.ndarray) -> np.ndarray:
    """Exact complex frequency response of the K-weighting cascade."""
    z = np.exp(-1j * 2 * np.pi * np.asarray(freqs) / sr)
    h = np.ones_like(z)
    for b, a in k_weight_biquads(sr):
        h = h * (b[0] + b[1] * z + b[2] * z**2) / (a[0] + a[1] * z + a[2] * z**2)
    return h


def k_weight_fir(sr: float, taps: int | None = None) -> np.ndarray:
    """Impulse response of the K-weighting cascade, truncated to `taps` (default 2048 at 48 kHz)."""
    n = taps or max(2048, int(2048 * sr / 48000 + 0.5))
    x = np.zeros(n)
    x[0] = 1.0
    for b, a in k_weight_biquads(sr):
        y = np.zeros(n)
        x1 = x2 = y1 = y2 = 0.0
        for i in range(n):  # one-off at start-up; a few ms
            xi = x[i]
            yi = b[0] * xi + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2
            x2, x1, y2, y1 = x1, xi, y1, yi
            y[i] = yi
        x = y
    return x


def _to_lufs(mean_square: float) -> float:
    if mean_square <= 0.0:
        return SILENCE_LUFS
    return max(_OFFSET + 10.0 * np.log10(mean_square), SILENCE_LUFS)


class LoudnessMeter:
    """Feed whole hops of audio; get momentary and short-term LUFS per hop."""

    def __init__(self, sample_rate: int, hop: int, channels: int = 2, layout: Layout | None = None) -> None:
        self.hop = hop
        self.channels = channels
        self.layout = layout or resolve_layout(channels)
        self._w = self.layout.loudness_weights
        self._active = np.flatnonzero(self._w > 0)
        self._fir = k_weight_fir(sample_rate)
        self._hist = np.zeros((len(self._fir) - 1, len(self._active)))
        self._h_cache: dict[int, np.ndarray] = {}
        hops_per_s = sample_rate / hop
        self._n_m = round(_MOMENTARY_S * hops_per_s)
        self._n_s = round(_SHORT_TERM_S * hops_per_s)
        self._ms = np.zeros(self._n_s)  # mean-square per hop, newest last

    def _k_weight(self, x: np.ndarray) -> np.ndarray:
        """K-weight columns of `x` (n, active channels) by FFT overlap-save, carrying state."""
        n, taps = x.shape[0], len(self._fir)
        buf = np.concatenate([self._hist, x])
        nfft = 1 << (len(buf) - 1).bit_length()
        h = self._h_cache.get(nfft)
        if h is None:
            h = self._h_cache[nfft] = np.fft.rfft(self._fir, nfft)
        y = np.fft.irfft(np.fft.rfft(buf, nfft, axis=0) * h[:, None], nfft, axis=0)
        self._hist = buf[len(buf) - (taps - 1) :]
        return y[taps - 1 : taps - 1 + n]

    def process(self, audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`audio` has shape (n_hops * hop, channels). Returns (momentary, short_term), one value per hop."""
        x = np.asarray(audio, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if x.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {x.shape[1]}")
        n_hops = x.shape[0] // self.hop
        y = self._k_weight(x[: n_hops * self.hop, self._active])
        power = (y * y) @ self._w[self._active]
        hop_ms = power.reshape(n_hops, self.hop).mean(axis=1)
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
