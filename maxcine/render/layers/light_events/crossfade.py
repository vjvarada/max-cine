"""Cross-fade at shot cuts: a weight from the old look to the new one, never a hard switch.

Integration point for other layers (not wired in by this slice):

    xf = CutCrossfade()                       # once per layer
    ...
    w = xf.update(inputs.get("cut_state"), dt)   # every frame, before drawing
    look = xf.mix(new_look)                   # scalars or numpy arrays: previous*(1-w) + new*w

`mix` is exact when the layer's output is linear in `look` (the glow's colour levels are). The cut
is keyed on a change of `shot_id`: `is_cut` can be true for several render frames of one capture
frame and must not hold the weight at 0. A cut that arrives mid-fade restarts from the blend that
is on the wall now, not from the older snapshot, so the output stays continuous.
"""

from __future__ import annotations

from typing import Any

import numpy as np

MIN_DURATION_S = 0.3
MAX_DURATION_S = 0.6


class CutCrossfade:
    def __init__(self, duration_s: float = 0.45) -> None:
        self.duration_s = float(np.clip(duration_s, MIN_DURATION_S, MAX_DURATION_S))
        self._progress = 1.0
        self._shot_id: int | None = None
        self._previous: Any = None
        self._live: Any = None
        self._shown: Any = None

    @property
    def weight(self) -> float:
        """0 = the old look, 1 = the new look. Smoothstep of the progress."""
        p = self._progress
        return p * p * (3.0 - 2.0 * p)

    @property
    def fading(self) -> bool:
        return self._progress < 1.0

    @property
    def previous(self) -> Any:
        """The captured look being faded away from (None before the first cut)."""
        return self._previous

    def update(self, cut_state: Any, dt: float) -> float:
        """Advance by `dt` seconds and return the weight. `cut_state` may be None."""
        shot = getattr(cut_state, "shot_id", None)
        if shot is not None and shot != self._shot_id:
            first = self._shot_id is None
            self._shot_id = shot
            if not first:
                self._start()
        dt = float(np.clip(np.nan_to_num(dt, nan=0.0), 0.0, 0.25))
        self._progress = min(1.0, self._progress + dt / self.duration_s)
        return self.weight

    def _start(self) -> None:
        base = self._shown if self._shown is not None else self._live
        if base is None:
            return
        self._previous = np.copy(base) if isinstance(base, np.ndarray) else base
        self._progress = 0.0

    def mix(self, look: Any) -> Any:
        """Record `look` as the live one and return the blend that belongs on the wall now."""
        self._live = np.copy(look) if isinstance(look, np.ndarray) else look
        if self._previous is None or self._progress >= 1.0:
            out = look
        else:
            w = self.weight
            out = self._previous * (1.0 - w) + look * w
        self._shown = np.copy(out) if isinstance(out, np.ndarray) else out
        return out
