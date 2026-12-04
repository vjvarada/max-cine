"""Streaming shot-cut detector. No look-ahead: the verdict for a frame uses that frame and the past.

Per frame: block-reduce the 144x256 `small` frame to 36x64, take luma, normalise it (zero mean,
unit variance) so a flash or brightness change does not look like a cut, and score
1 - correlation with the previous frame. A hard cut is a score above both an absolute floor and a
multiple of the trailing average (the AdaptiveDetector idea, trailing window only). Gradual
transitions and fades are handled separately. All windows are in seconds, from `timestamp_ns`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32) / 16.0
_ROWS = np.arange(0, 144, 4)
_COLS = np.arange(0, 256, 4)


_PAD = (72, 128)
_DY, _DX = 6, 40
_YS = np.arange(-_DY, _DY + 1) % _PAD[0]
_XS = np.arange(-_DX, _DX + 1) % _PAD[1]
_OVER = np.zeros((2 * _DY + 1, 2 * _DX + 1), dtype=np.float32)
for _i, _dy in enumerate(range(-_DY, _DY + 1)):
    for _j, _dx in enumerate(range(-_DX, _DX + 1)):
        _OVER[_i, _j] = (36 - abs(_dy)) * (64 - abs(_dx))


def _best_shift_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Best correlation of `a` against `b` over small translations (non-circular, overlap-normalised)."""
    cc = np.fft.irfft2(np.fft.rfft2(a, _PAD) * np.conj(np.fft.rfft2(b, _PAD)), s=_PAD)
    win = cc[np.ix_(_YS, _XS)]
    return float((win / _OVER).max())


def _colour_hist(sums: np.ndarray) -> np.ndarray:
    q = (sums >> 8).astype(np.intp)  # sums are 16-pixel sums of 0..255: >>8 gives 0..15
    idx = (q[..., 0] >> 2) * 16 + (q[..., 1] >> 2) * 4 + (q[..., 2] >> 2)
    return np.bincount(idx.ravel(), minlength=64) / idx.size


def _colour_shift(a: np.ndarray, b: np.ndarray) -> float:
    """Half the L1 distance between coarse colour histograms (0 same, 1 disjoint). A pan keeps it low."""
    return 0.5 * float(np.abs(_colour_hist(a) - _colour_hist(b)).sum())


@dataclass(frozen=True)
class CutState:
    is_cut: bool  # True only on the first frame of a new shot
    shot_id: int
    score: float
    shot_start_ns: int


@dataclass
class CutDetectorConfig:
    hard_floor: float = 0.55
    hard_ratio: float = 1.8
    min_shot_s: float = 0.4
    trail_s: float = 1.0
    dark_std: float = 8.0  # below this the frame has no usable structure (fade through black)
    grad_lag_s: float = 0.4  # baseline for gradual transitions
    grad_corr: float = 0.5  # gradual cut when even the best-shift correlation with the baseline is below this
    fade_corr: float = 0.5
    grad_refractory_s: float = 0.8  # a blend is slow: do not re-fire while the last one is still running
    grad_colour: float = 0.15  # a gradual cut must also change the colour distribution
    flash_score: float = 0.2  # structure change that, with a brightness step, holds the verdict
    flash_max_frames: int = 3  # a brightness step lasting longer than this is a lighting change, not a flash
    flash_jump: float = 30.0  # mean-luma step (0..255) that makes a frame a flash suspect


@dataclass
class CutDetector:
    config: CutDetectorConfig = field(default_factory=CutDetectorConfig)
    on_cut: list = field(default_factory=list)

    def __post_init__(self):
        self.shot_id = 0
        self.shot_start_ns = 0
        self._prev_z: np.ndarray | None = None
        self._trail: deque = deque()
        self._started = False
        self._hist: deque = deque()  # (ts, z) over the last ~1.5 * grad_lag
        self._dark = False
        self._good_mean = 0.0
        self._skipped = 0
        self.last_reason = ""
        self._pending: tuple[int, np.ndarray, float] | None = None  # flash suspect, held one frame
        self._pre_dark_z: np.ndarray | None = None

    def _publish(self, state: CutState) -> CutState:
        if state.is_cut:
            for cb in self.on_cut:
                cb(state)
        return state

    def _new_shot(self, start_ns: int, z: np.ndarray, sums: np.ndarray) -> None:
        self.shot_id += 1
        self.shot_start_ns = start_ns
        self._hist.clear()
        self._hist.append((start_ns, z, sums))

    def _hold_or_release(self, z, sums, mean, ts, long_enough) -> CutState | None:
        """Flash guard. A brightness step that also destroys the structure could be a flash or a cut.

        There is no look-ahead, so the verdict is held for one frame (inside the 1-frame allowance):
        if the next frame is the old picture again it was a flash, otherwise it was a cut.
        Returns a state when the frame is consumed here, or None to continue the normal path.
        """
        c = self.config
        if self._pending is not None:
            p_ts, p_z, p_mean = self._pending
            self._pending = None
            if 1.0 - float((z * self._prev_z).mean()) < 1.0 - c.grad_corr:  # old picture is back: flash
                return None
            self._new_shot(p_ts, z, sums)
            self._prev_z = z
            self._good_mean = mean
            self._trail.clear()
            return CutState(True, self.shot_id, 1.0, self.shot_start_ns)
        if abs(mean - self._good_mean) > c.flash_jump and self._skipped < c.flash_max_frames:
            score = 1.0 - float((z * self._prev_z).mean())
            self._skipped += 1
            if score > c.flash_score and long_enough:
                self._pending = (ts, z, mean)
            # A brightness step is never trusted as a reference frame, so a flash cannot poison the
            # baseline the next frames are compared with.
            return CutState(False, self.shot_id, score, self.shot_start_ns)
        self._skipped = 0
        return None

    def update(self, frame_rgb: np.ndarray, timestamp_ns: int) -> CutState:
        c = self.config
        sums = np.add.reduceat(np.add.reduceat(frame_rgb, _ROWS, axis=0, dtype=np.uint16), _COLS, axis=1)
        luma = sums @ _LUMA
        mean = float(luma.mean())
        std = float(luma.std())
        z = (luma - mean) / max(std, 1e-3)
        if not self._started:
            self._started = True
            self._good_mean = mean
            self.shot_start_ns = timestamp_ns
            self._prev_z = z
            self._hist.append((timestamp_ns, z, sums))
            return self._publish(CutState(False, self.shot_id, 0.0, self.shot_start_ns))
        long_enough = timestamp_ns - self.shot_start_ns >= c.min_shot_s * 1e9
        score = 0.0
        is_cut = False
        if std < c.dark_std:
            # fade through black: remember the last good frame, score nothing
            if not self._dark:
                self._pre_dark_z = self._prev_z
            self._dark = True
            self._prev_z = None
            self._hist.clear()
            return self._publish(CutState(False, self.shot_id, 0.0, self.shot_start_ns))
        if not self._dark:
            held = self._hold_or_release(z, sums, mean, timestamp_ns, long_enough)
            if held is not None:
                return self._publish(held)
        if self._dark:
            self._dark = False
            ref = self._pre_dark_z
            score = 1.0 - float((z * ref).mean()) if ref is not None else 1.0
            self._prev_z = z
            self._trail.clear()
            self._hist.append((timestamp_ns, z, sums))
            if score > 1.0 - c.fade_corr and long_enough:
                is_cut = True
        else:
            score = 1.0 - float((z * self._prev_z).mean())
            self._prev_z = z
            while self._trail and timestamp_ns - self._trail[0][0] > c.trail_s * 1e9:
                self._trail.popleft()
            trail_mean = float(np.mean([s for _, s in self._trail])) if self._trail else 0.0
            self._trail.append((timestamp_ns, score))
            if score > c.hard_floor and score > c.hard_ratio * trail_mean and long_enough:
                is_cut = True
                self.last_reason = "hard"
            # gradual: compare with the frame ~grad_lag ago, allowing any circular shift (a pan keeps
            # a high best-shift correlation; a blend into another shot does not)
            lag_ns = c.grad_lag_s * 1e9
            while len(self._hist) > 1 and timestamp_ns - self._hist[1][0] >= lag_ns:
                self._hist.popleft()
            grad_ok = timestamp_ns - self.shot_start_ns >= c.grad_refractory_s * 1e9
            if not is_cut and grad_ok and self._hist and timestamp_ns - self._hist[0][0] >= lag_ns:
                _, zr, sr = self._hist[0]
                if float((z * zr).mean()) < c.grad_corr:
                    if _best_shift_corr(z, zr) < c.grad_corr and _colour_shift(sums, sr) > c.grad_colour:
                        is_cut = True
                        self.last_reason = "gradual"
            self._hist.append((timestamp_ns, z, sums))
        self._good_mean = mean
        if is_cut:
            self._new_shot(timestamp_ns, z, sums)
        return self._publish(CutState(is_cut, self.shot_id, score, self.shot_start_ns))
