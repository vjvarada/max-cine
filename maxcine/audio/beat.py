"""Streaming tempo and beat-phase tracking from a spectral-flux onset envelope.

Pure numpy, no madmom (non-commercial models). Steps:
1. Log-band spectral flux at one value per hop (the onset envelope).
2. Tempo from the autocorrelation of the last ~8 s of envelope, with a weak prior near 120 BPM.
3. Beat phase from a comb over the envelope at the tracked period, smoothed by a phase-locked anchor.
"""

from __future__ import annotations

import numpy as np

_N_FFT = 1024
_N_BANDS = 24
_WINDOW_S = 8.0
_PHASE_WINDOW_S = 4.0
_MIN_BPM = 60.0
_MAX_BPM = 180.0
_UPDATE_S = 0.5
_FIRST_ESTIMATE_S = 3.0
_PRIOR_BPM = 120.0
_PRIOR_SIGMA_OCT = 0.7
# The flux peak lags the true click by about half the analysis window; calibrated on click tracks.
_ONSET_LATENCY_S = 0.011


class BeatTracker:
    """Feed whole hops of mono audio; get per-hop (bpm, beat_phase, beat_confidence, onset_strength)."""

    def __init__(self, sample_rate: int, hop: int) -> None:
        self.hop = hop
        self.fps = sample_rate / hop
        self._win = np.hanning(_N_FFT + 1)[:-1]
        edges = np.unique(np.geomspace(2, _N_FFT // 2, _N_BANDS + 1).astype(int))
        self._edges = edges[:-1]
        self._carry = np.zeros(_N_FFT - hop)
        self._prev = np.zeros(len(self._edges))
        self._w = int(_WINDOW_S * self.fps)
        self._env = np.zeros(0)
        self._frame = 0  # absolute index of the next hop
        self._since_update = 0
        self._peak = 1e-6  # running max for onset_strength normalisation
        self._period = 0.0  # beat period in hops, 0 = unknown
        self._anchor = 0.0  # absolute hop index (float) of a beat
        self._anchored = False
        self._conf = 0.0
        self._pending: float | None = None
        self._lat = _ONSET_LATENCY_S * self.fps

    def _flux(self, mono: np.ndarray) -> np.ndarray:
        n = len(mono) // self.hop
        x = np.concatenate([self._carry, mono[: n * self.hop]])
        self._carry = x[n * self.hop :]
        idx = np.arange(_N_FFT)[None, :] + self.hop * np.arange(n)[:, None]
        mag = np.abs(np.fft.rfft(x[idx] * self._win, axis=1))
        bands = np.add.reduceat(mag, self._edges, axis=1)
        logb = np.log1p(30.0 * bands / _N_FFT * 8)
        d = np.diff(np.vstack([self._prev, logb]), axis=0)
        self._prev = logb[-1]
        return np.maximum(d, 0.0).sum(axis=1)

    def process(self, mono: np.ndarray) -> np.ndarray:
        """Returns an array (n_hops, 4): bpm, beat_phase, beat_confidence, onset_strength."""
        flux = self._flux(np.asarray(mono, dtype=np.float64))
        n = len(flux)
        out = np.zeros((n, 4))
        for i, f in enumerate(flux):
            self._env = np.append(self._env, f)[-self._w :]
            self._peak = max(f, self._peak * 0.9995)
            self._since_update += 1
            if self._since_update >= _UPDATE_S * self.fps and len(self._env) >= _FIRST_ESTIMATE_S * self.fps:
                self._since_update = 0
                self._update(self._frame)
            out[i, 3] = min(f / self._peak, 1.0)
            if self._period > 0:
                out[i, 0] = 60.0 * self.fps / self._period
                out[i, 1] = ((self._frame - self._anchor) / self._period) % 1.0
                out[i, 2] = self._conf
            self._frame += 1
        return out

    # -- tempo and phase -------------------------------------------------------------------------

    def _update(self, frame: int) -> None:
        env = self._env
        w = len(env)
        x = env - env.mean()
        spec = np.fft.rfft(x, 2 * w)
        ac = np.fft.irfft(spec * np.conj(spec))[:w]
        if ac[0] <= 1e-12:
            return
        ac = ac / ac[0] * (w / (w - np.arange(w)))  # normalise, undo the triangular bias
        lo, hi = int(self.fps * 60 / _MAX_BPM), int(self.fps * 60 / _MIN_BPM)
        lags = np.arange(lo, min(hi, w // 2 - 1) + 1)
        enh = ac[lags] + 0.5 * ac[2 * lags]
        prior = np.exp(-0.5 * (np.log2(60.0 * self.fps / lags / _PRIOR_BPM) / _PRIOR_SIGMA_OCT) ** 2)
        best = int(lags[np.argmax(enh * prior)])
        # parabolic refinement of the raw autocorrelation peak
        a, b, c = ac[best - 1], ac[best], ac[best + 1]
        den = a - 2 * b + c
        period = best + (0.5 * (a - c) / den if den < 0 else 0.0)
        period = float(np.clip(period, best - 1, best + 1))
        conf = float(np.clip(b, 0.0, 1.0))

        if self._period == 0.0:
            self._period = period
        elif abs(period / self._period - 1.0) < 0.04:
            self._period += 0.3 * (period - self._period)
            self._pending = None
        elif self._pending is not None and abs(period / self._pending - 1.0) < 0.04:
            self._period, self._pending = period, None
        else:
            self._pending = period
        self._conf = conf

        # comb phase over the recent envelope at the tracked period
        t = self._period
        k_max = int(_PHASE_WINDOW_S * self.fps / t)
        sm = np.convolve(env, [0.25, 0.5, 0.25], mode="same")
        phis = np.arange(0.0, t, 0.5)
        pos = (w - 1) - phis[:, None] - t * np.arange(k_max + 1)[None, :]
        valid = pos >= 0
        i0 = np.clip(np.floor(pos).astype(int), 0, w - 2)
        fr = pos - i0
        vals = sm[i0] * (1 - fr) + sm[i0 + 1] * fr
        score = np.where(valid, vals, 0.0).sum(axis=1)
        phi = float(phis[int(np.argmax(score))])
        # fractional refinement
        j = int(np.argmax(score))
        if 0 < j < len(score) - 1:
            a, b, c = score[j - 1], score[j], score[j + 1]
            den = a - 2 * b + c
            if den < 0:
                phi += 0.5 * (a - c) / den * 0.5
        beat = frame - phi - self._lat  # absolute hop index of the latest beat (window ends at `frame`)
        if not self._anchored:
            self._anchor, self._anchored = beat, True
            return
        n = round((beat - self._anchor) / t)
        err = beat - (self._anchor + n * t)
        if abs(err) > 0.25 * t:
            self._anchor = beat
        else:
            self._anchor += n * t + 0.3 * err
