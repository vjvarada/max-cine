"""Emitters: where particles are born, how many, and with which starting attributes.

An emitter spawns from three sources each update: a steady `rate` (particles per second, with
the fraction carried over), a `keep_alive` top-up (spawn until the system holds that many), and
one-off `burst(n)` requests. Subclasses only say where a particle is born.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .curves import Palette

Range = tuple[float, float]


def _uniform(rng: np.random.Generator, r: Range, n: int) -> np.ndarray:
    return rng.uniform(r[0], r[1], n).astype(np.float32) if r[1] > r[0] else np.full(n, r[0], np.float32)


@dataclass(kw_only=True)
class Emitter:
    rate: float = 0.0  # particles per second
    keep_alive: int = 0  # top the whole system up to this many live particles (0 = off)
    lifetime: Range = (2.0, 4.0)  # seconds
    size: Range = (2.0, 4.0)  # base radius, px
    velocity: tuple[Range, Range] = ((0.0, 0.0), (0.0, 0.0))  # initial (vx range, vy range), px/s
    depth: Range = (0.0, 1.0)  # 0 far .. 1 near
    size_follows_depth: bool = False  # True: size = lerp(size, depth) so near particles are bigger
    palette: Palette | None = None  # None: the system palette
    _carry: float = field(default=0.0, repr=False)
    _burst: int = field(default=0, repr=False)

    def burst(self, n: int) -> None:
        """Spawn `n` extra particles at the next update."""
        self._burst += max(int(n), 0)

    def count(self, dt: float, alive: int) -> int:
        """How many to spawn this update, given `alive` particles already in the system."""
        self._carry += max(self.rate, 0.0) * max(dt, 0.0)
        n = int(self._carry)
        self._carry -= n
        n += self._burst
        self._burst = 0
        if self.keep_alive > 0:
            n = max(n, self.keep_alive - alive)
        return n

    def positions(self, rng: np.random.Generator, n: int) -> np.ndarray:
        raise NotImplementedError

    def spawn(self, rng: np.random.Generator, n: int, palette: Palette) -> dict[str, np.ndarray]:
        depth = _uniform(rng, self.depth, n)
        if self.size_follows_depth:
            lo, hi = self.depth
            u = (depth - lo) / (hi - lo) if hi > lo else np.zeros(n, np.float32)
            size = (self.size[0] + (self.size[1] - self.size[0]) * u).astype(np.float32)
        else:
            size = _uniform(rng, self.size, n)
        vel = np.stack([_uniform(rng, self.velocity[0], n), _uniform(rng, self.velocity[1], n)], axis=1)
        return {
            "pos": self.positions(rng, n).astype(np.float32),
            "vel": vel,
            "age": np.zeros(n, np.float32),
            "life": np.maximum(_uniform(rng, self.lifetime, n), 1e-3),
            "size": size,
            "depth": depth,
            "color": (self.palette or palette).sample(rng, n),
            "seed": rng.random(n, dtype=np.float32),
        }


@dataclass(kw_only=True)
class BoxEmitter(Emitter):
    """Uniform over an axis-aligned rectangle (x0, y0, x1, y1) in render-target px."""

    rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)

    def positions(self, rng: np.random.Generator, n: int) -> np.ndarray:
        x0, y0, x1, y1 = self.rect
        return np.stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)], axis=1)


@dataclass(kw_only=True)
class PointEmitter(Emitter):
    """Uniform over a disc of `radius` px around `centre` (radius 0 = a point)."""

    centre: tuple[float, float] = (0.0, 0.0)
    radius: float = 0.0

    def positions(self, rng: np.random.Generator, n: int) -> np.ndarray:
        r = self.radius * np.sqrt(rng.random(n))
        a = rng.uniform(0.0, 2.0 * np.pi, n)
        return np.stack([self.centre[0] + r * np.cos(a), self.centre[1] + r * np.sin(a)], axis=1)


@dataclass(kw_only=True)
class LineEmitter(Emitter):
    """Uniform along the segment p0 -> p1 (for example the top edge, for rain or snow)."""

    p0: tuple[float, float] = (0.0, 0.0)
    p1: tuple[float, float] = (1.0, 0.0)

    def positions(self, rng: np.random.Generator, n: int) -> np.ndarray:
        u = rng.random(n)[:, None]
        p0, p1 = np.asarray(self.p0, np.float64), np.asarray(self.p1, np.float64)
        return p0 + u * (p1 - p0)
