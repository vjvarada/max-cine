"""Letterbox and pillarbox detection on the small analysis frame. Pure numpy, no GL.

A bar is a run of dark rows (or columns) that starts at the frame edge. A row is dark when fewer
than `max_bright_fraction` of its pixels are brighter than the luma threshold, so a subtitle line
inside a bar does not end the bar.

Two kinds of hysteresis keep the result steady:
- in value: a row already inside the current bar stays dark up to `threshold + hysteresis`;
- in time: `LetterboxTracker` adopts a new bar size only after `hold_frames` measurements agree.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32) / 255.0


@dataclass(frozen=True)
class Bars:
    """Bar sizes in pixels of the analysed frame, one per side."""

    top: int = 0
    bottom: int = 0
    left: int = 0
    right: int = 0

    def close_to(self, other: Bars, tolerance: int) -> bool:
        return (
            abs(self.top - other.top) <= tolerance
            and abs(self.bottom - other.bottom) <= tolerance
            and abs(self.left - other.left) <= tolerance
            and abs(self.right - other.right) <= tolerance
        )

    def active_area(self, width: int, height: int) -> tuple[float, float, float, float]:
        """The picture inside the bars as (x0, y0, x1, y1) in 0..1, y down."""
        return (self.left / width, self.top / height, 1.0 - self.right / width, 1.0 - self.bottom / height)


NO_BARS = Bars()


def luma(frame: np.ndarray) -> np.ndarray:
    """Rec. 709 luma of an H x W x 3 uint8 sRGB frame, on the encoded values, in 0..1."""
    return frame @ _LUMA


def _leading_dark(dark: np.ndarray) -> int:
    """How many entries at the start are True."""
    lit = np.flatnonzero(~dark)
    return int(lit[0]) if lit.size else int(dark.size)


def _dark_lines(
    bright_frac_lo: np.ndarray,
    bright_frac_hi: np.ndarray,
    current_start: int,
    current_end: int,
    max_bright_fraction: float,
) -> np.ndarray:
    """Dark flags per line. Lines inside the current bars use the higher (sticky) threshold."""
    n = bright_frac_lo.size
    in_bar = np.zeros(n, dtype=bool)
    in_bar[:current_start] = True
    if current_end:
        in_bar[n - current_end :] = True
    frac = np.where(in_bar, bright_frac_hi, bright_frac_lo)
    return frac < max_bright_fraction


def measure_bars(
    frame: np.ndarray,
    threshold: float = 0.08,
    hysteresis: float = 0.03,
    max_bright_fraction: float = 0.2,
    max_side_fraction: float = 0.3,
    current: Bars | None = None,
) -> Bars | None:
    """Measure the bars of one H x W x 3 uint8 frame (row 0 at the top).

    Returns None when the frame says nothing reliable: it is (almost) all dark, or a bar would be
    wider than `max_side_fraction` of the frame, which is a dark scene rather than a letterbox.
    """
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"measure_bars needs an H x W x 3 frame, got {frame.shape}")
    cur = current or NO_BARS
    y = luma(frame)
    h, w = y.shape
    lit_lo = y > threshold
    lit_hi = y > threshold + hysteresis

    rows = _dark_lines(lit_lo.mean(axis=1), lit_hi.mean(axis=1), cur.top, cur.bottom, max_bright_fraction)
    if rows.all():
        return None
    top = _leading_dark(rows)
    bottom = _leading_dark(rows[::-1])

    # Columns are judged on the rows between the horizontal bars only.
    band = slice(top, h - bottom)
    cols = _dark_lines(
        lit_lo[band].mean(axis=0), lit_hi[band].mean(axis=0), cur.left, cur.right, max_bright_fraction
    )
    left = _leading_dark(cols)
    right = _leading_dark(cols[::-1])

    if max(top, bottom) > max_side_fraction * h or max(left, right) > max_side_fraction * w:
        return None
    return Bars(top, bottom, left, right)


class LetterboxTracker:
    """Keeps the current bars of a stream of frames, with value and time hysteresis.

    The first reliable measurement is adopted at once. After that a different measurement must
    repeat, within `tolerance_px`, for `hold_frames` frames in a row. Unreliable frames (a fade to
    black, a dark scene) change nothing.
    """

    def __init__(
        self,
        threshold: float = 0.08,
        hysteresis: float = 0.03,
        max_bright_fraction: float = 0.2,
        max_side_fraction: float = 0.3,
        hold_frames: int = 10,
        tolerance_px: int = 2,
    ):
        self.threshold = threshold
        self.hysteresis = hysteresis
        self.max_bright_fraction = max_bright_fraction
        self.max_side_fraction = max_side_fraction
        self.hold_frames = max(1, hold_frames)
        self.tolerance_px = tolerance_px
        self.bars: Bars = NO_BARS
        self._seeded = False
        self._candidate: Bars | None = None
        self._count = 0

    def reset(self) -> None:
        self.bars = NO_BARS
        self._seeded = False
        self._candidate = None
        self._count = 0

    def update(self, frame: np.ndarray) -> Bars:
        measured = measure_bars(
            frame,
            threshold=self.threshold,
            hysteresis=self.hysteresis,
            max_bright_fraction=self.max_bright_fraction,
            max_side_fraction=self.max_side_fraction,
            current=self.bars if self._seeded else None,
        )
        if measured is None:
            return self.bars
        if not self._seeded:
            self.bars, self._seeded = measured, True
            return self.bars
        if measured.close_to(self.bars, self.tolerance_px):
            self._candidate, self._count = None, 0
            return self.bars
        if self._candidate is not None and measured.close_to(self._candidate, self.tolerance_px):
            self._count += 1
        else:
            self._candidate, self._count = measured, 1
        if self._count >= self.hold_frames:
            self.bars = measured
            self._candidate, self._count = None, 0
        return self.bars
