"""Particle storage: fixed-capacity structure-of-arrays, compacted in place."""

from __future__ import annotations

import numpy as np

# Field name -> components per particle. Positions are render-target px (y down), velocities px/s.
FIELDS: dict[str, int] = {
    "pos": 2,
    "vel": 2,
    "age": 1,  # seconds since birth
    "life": 1,  # lifetime in seconds
    "size": 1,  # base radius in px, before size_over_life
    "depth": 1,  # 0 = far, 1 = near (parallax, and whatever else a layer maps it to)
    "color": 3,  # RGB 0..1, straight (not premultiplied)
    "seed": 1,  # random 0..1 per particle: a stable id and a phase for per-particle variation
}


class Particles:
    """The live particles. Each field property is a view of the first `n` rows; forces edit it in place."""

    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        self.n = 0
        self._data = {
            k: np.zeros((self.capacity, c) if c > 1 else self.capacity, dtype=np.float32)
            for k, c in FIELDS.items()
        }

    def _view(self, name: str) -> np.ndarray:
        return self._data[name][: self.n]

    pos = property(lambda self: self._view("pos"))
    vel = property(lambda self: self._view("vel"))
    age = property(lambda self: self._view("age"))
    life = property(lambda self: self._view("life"))
    size = property(lambda self: self._view("size"))
    depth = property(lambda self: self._view("depth"))
    color = property(lambda self: self._view("color"))
    seed = property(lambda self: self._view("seed"))

    def __len__(self) -> int:
        return self.n

    def keep(self, mask: np.ndarray) -> None:
        """Drop every live particle whose mask entry is False, keeping the order of the rest."""
        idx = np.flatnonzero(mask)
        k = len(idx)
        if k == self.n:
            return
        for arr in self._data.values():
            arr[:k] = arr[idx]
        self.n = k

    def append(self, batch: dict[str, np.ndarray]) -> int:
        """Add particles from a dict of field arrays (all with the same length). Returns how many fit."""
        m = len(batch["pos"])
        m = min(m, self.capacity - self.n)
        if m <= 0:
            return 0
        for name, arr in self._data.items():
            arr[self.n : self.n + m] = batch[name][:m]
        self.n += m
        return m
