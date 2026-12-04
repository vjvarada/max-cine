"""Pure position extrapolation between SMTC timeline updates."""

from __future__ import annotations


def extrapolate_position(
    timeline_pos_s: float,
    last_updated_s: float,
    now_s: float,
    rate: float = 1.0,
    playing: bool = True,
    duration_s: float | None = None,
) -> float:
    """Position at `now_s` given the timeline position reported at `last_updated_s`.

    All times are seconds on one clock (epoch). A fresh timeline update (new position and
    last_updated) or a seek simply replaces the anchor, so the result restarts from it.
    Paused media does not advance. The result is clamped to [0, duration].
    """
    pos = timeline_pos_s
    if playing:
        pos += max(0.0, now_s - last_updated_s) * rate
    if duration_s is not None:
        pos = min(pos, duration_s)
    return max(0.0, pos)
