"""Forces. Each one edits the live particles in place once per update.

A force may change `vel` (an acceleration, integrated by the system afterwards) or `pos` directly
(a carrier, such as the camera motion or turbulence drift). Units are px and seconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .camera_flow import CameraFlow
from .state import Particles


class Force(Protocol):
    def apply(self, p: Particles, dt: float, t: float) -> None: ...


@dataclass
class Gravity:
    """Constant acceleration, px/s^2. +y is down."""

    accel: tuple[float, float] = (0.0, 400.0)

    def apply(self, p: Particles, dt: float, t: float) -> None:
        p.vel[:] += np.asarray(self.accel, np.float32) * dt


@dataclass
class Drag:
    """Velocity decays as exp(-coeff * dt)."""

    coeff: float = 1.0

    def apply(self, p: Particles, dt: float, t: float) -> None:
        p.vel[:] *= math.exp(-max(self.coeff, 0.0) * dt)


@dataclass
class Wind:
    """Air moving at `velocity` px/s. Particles relax toward it at rate `coupling` (1/s)."""

    velocity: tuple[float, float] = (0.0, 0.0)
    coupling: float = 1.0

    def apply(self, p: Particles, dt: float, t: float) -> None:
        k = 1.0 - math.exp(-max(self.coupling, 0.0) * dt)
        p.vel[:] += (np.asarray(self.velocity, np.float32) - p.vel) * k


@dataclass
class Turbulence:
    """Divergence-free drift (the curl of a few moving sine waves), carried on the position.

    `strength` is the typical drift speed in px/s, `scale` the eddy size in px, `speed` how fast
    the field changes (rad/s). The field is coherent: neighbours drift together.
    """

    strength: float = 10.0
    scale: float = 200.0
    speed: float = 0.3
    seed: int = 0
    _waves: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        waves = []
        for mult in (1.0, 1.73, 2.91):
            a = rng.uniform(0, 2 * np.pi)
            k = mult / max(self.scale, 1e-6)
            waves.append(
                [
                    k * math.cos(a),
                    k * math.sin(a),
                    self.speed * rng.uniform(0.5, 1.5),
                    rng.uniform(0, 2 * np.pi),
                ]
            )
        self._waves = np.asarray(waves)

    def field(self, pts: np.ndarray, t: float) -> np.ndarray:
        """Drift velocity at points (N, 2), px/s."""
        pts = np.asarray(pts, dtype=np.float64)
        out = np.zeros(pts.shape, dtype=np.float64)
        norm = self.strength / math.sqrt(len(self._waves))
        for kx, ky, w, ph in self._waves:
            c = np.cos(kx * pts[..., 0] + ky * pts[..., 1] + w * t + ph)
            kk = math.hypot(kx, ky)
            out[..., 0] += c * ky / kk
            out[..., 1] -= c * kx / kk
        return out * norm

    def apply(self, p: Particles, dt: float, t: float) -> None:
        if self.strength != 0 and p.n:
            p.pos[:] += (self.field(p.pos, t) * dt).astype(np.float32)


@dataclass
class CameraWind:
    """Carries particles with the film's camera motion, with parallax by depth.

    The flow at a particle is scaled by lerp(parallax[0], parallax[1], depth), so near particles
    (depth 1) move faster than far ones. With `coupling` None the motion is carried directly (dust
    fixed in the world); with a coupling rate (1/s) the velocity relaxes toward the flow instead,
    so heavy particles (rain) lag behind a camera move.
    """

    flow: CameraFlow
    parallax: tuple[float, float] = (0.5, 1.5)
    coupling: float | None = None

    def factor(self, depth: np.ndarray) -> np.ndarray:
        lo, hi = self.parallax
        return lo + (hi - lo) * np.asarray(depth, dtype=np.float64)

    def apply(self, p: Particles, dt: float, t: float) -> None:
        if not p.n or self.flow.tv is None:
            return
        v = self.flow.velocity(p.pos) * self.factor(p.depth)[:, None]
        if self.coupling is None:
            p.pos[:] += (v * dt).astype(np.float32)
        else:
            k = 1.0 - math.exp(-max(self.coupling, 0.0) * dt)
            p.vel[:] += ((v - p.vel) * k).astype(np.float32)
