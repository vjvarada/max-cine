"""Over-life curves and colour palettes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class Curve:
    """Piecewise-linear curve on [0, 1], from (x, y) keyframes. Evaluated at life fraction age / life."""

    def __init__(self, points: Sequence[tuple[float, float]]) -> None:
        pts = sorted((float(x), float(y)) for x, y in points)
        if not pts:
            raise ValueError("a curve needs at least one keyframe")
        self.xs = np.array([p[0] for p in pts])
        self.ys = np.array([p[1] for p in pts])

    @classmethod
    def constant(cls, value: float) -> Curve:
        return cls([(0.0, value), (1.0, value)])

    @classmethod
    def fade(cls, fade_in: float = 0.2, fade_out: float = 0.25, peak: float = 1.0) -> Curve:
        """0 at birth, `peak` from `fade_in` to `1 - fade_out`, 0 at death. Births and deaths never pop."""
        return cls([(0.0, 0.0), (fade_in, peak), (1.0 - fade_out, peak), (1.0, 0.0)])

    def __call__(self, x: np.ndarray | float) -> np.ndarray:
        return np.interp(x, self.xs, self.ys)


class Palette:
    """A set of RGB colours (0..1), each picked with a weight when a particle is born."""

    def __init__(self, colors: Sequence[Sequence[float]], weights: Sequence[float] | None = None) -> None:
        self.colors = np.asarray(colors, dtype=np.float32).reshape(-1, 3)
        if len(self.colors) == 0:
            raise ValueError("a palette needs at least one colour")
        w = np.ones(len(self.colors)) if weights is None else np.asarray(weights, dtype=np.float64)
        if len(w) != len(self.colors) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("palette weights must be non-negative, one per colour, and not all zero")
        self.weights = w / w.sum()

    @classmethod
    def white(cls) -> Palette:
        return cls([(1.0, 1.0, 1.0)])

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        idx = rng.choice(len(self.colors), size=n, p=self.weights)
        return self.colors[idx]
