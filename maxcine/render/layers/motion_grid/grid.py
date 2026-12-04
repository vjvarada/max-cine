"""World-anchored lattice: its accumulated motion, and the NumPy reference of the shader.

The lattice is fixed in the film's world. A wall pixel p maps to lattice space as

    q = R(-angle) (p - c - offset) / 2**frac

with c the TV centre. Two lattices are drawn in q: a coarse one with the rest `period` and a fine
one with half of it, weighted (1 - frac) and frac. Zooming in grows frac; when it reaches 1 the
fine lattice has become the coarse one, so frac wraps to 0 with no visible change (an endless
zoom). Line widths and dot radii are in lattice units too, so coverage, and with it luminance,
stays close to constant as the lattice zooms.

`offset` is wrapped by whole coarse-lattice steps measured in lattice space, which leaves both
lattices exactly where they were, so a long pan never loses float precision and never pops.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from maxcine.render.particles import CameraFlow, smoothstep


def _rot(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


@dataclass
class GridMotion:
    frac: float = 0.0  # fractional octave of the accumulated zoom, [0, 1)
    angle: float = 0.0  # accumulated content rotation, rad (y-down matrix sense)
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))  # lattice origin - TV centre, px

    def step(self, flow: CameraFlow, dt: float, period: float) -> None:
        """Compose this frame's content motion (a similarity about the TV centre) onto the lattice."""
        s, phi, t = flow.increment(dt)
        self.offset = s * (_rot(phi) @ self.offset) + t
        self.angle = math.remainder(self.angle + phi, 2.0 * math.pi)
        self.frac += math.log2(s)
        self.frac -= math.floor(self.frac)
        self.wrap(period)

    def wrap(self, period: float) -> None:
        if period <= 0:
            return
        scale = 2.0**self.frac
        q = _rot(-self.angle) @ self.offset / scale
        q -= period * np.floor(q / period + 0.5)
        self.offset = scale * (_rot(self.angle) @ q)

    def reset(self) -> None:
        self.frac, self.angle, self.offset = 0.0, 0.0, np.zeros(2)


@dataclass(frozen=True)
class GridParams:
    """Everything the shader needs for one frame, in render-target px."""

    size: tuple[int, int]
    centre: tuple[float, float]
    offset: tuple[float, float]
    angle: float
    frac: float
    period: float
    width: float  # lines: full line width at rest; dots: dot radius at rest (px)
    dots: bool
    edges: np.ndarray  # (4, 4) TvFrame.edges()
    fade_px: float
    color: tuple[float, float, float]
    intensity: float


def _lattice(q: np.ndarray, period: float, half_width: float, aa: float, dots: bool) -> np.ndarray:
    d = np.abs(q - period * np.floor(q / period + 0.5))
    if dots:
        return 1.0 - smoothstep(half_width - aa, half_width + aa, np.hypot(d[..., 0], d[..., 1]))
    c = 1.0 - smoothstep(half_width - aa, half_width + aa, d)
    return np.maximum(c[..., 0], c[..., 1])


def grid_alpha(params: GridParams) -> np.ndarray:
    """(H, W) coverage times fade times intensity, row 0 at the top. Mirrors FRAGMENT in layer.py."""
    w, h = params.size
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    p = np.stack([xs + 0.5, ys + 0.5], axis=-1)
    e = params.edges  # same signed distance as TvFrame.outside_distance
    dist = ((p[..., None, 0] - e[:, 0]) * e[:, 2] + (p[..., None, 1] - e[:, 1]) * e[:, 3]).max(axis=-1)
    fade = smoothstep(0.0, max(params.fade_px, 1e-3), dist)
    s = 2.0**params.frac
    r = p - np.asarray(params.centre) - np.asarray(params.offset)
    ca, sa = math.cos(params.angle), math.sin(params.angle)
    q = np.stack([ca * r[..., 0] + sa * r[..., 1], -sa * r[..., 0] + ca * r[..., 1]], axis=-1) / s
    aa = 0.5 / s
    hw = params.width if params.dots else 0.5 * params.width
    a = params.frac * _lattice(q, 0.5 * params.period, 0.5 * hw, aa, params.dots)
    a = a + (1.0 - params.frac) * _lattice(q, params.period, hw, aa, params.dots)
    return (a * fade * params.intensity).astype(np.float32)


def grid_rgba(params: GridParams) -> np.ndarray:
    """(H, W, 4) float32 premultiplied RGBA, row 0 at the top."""
    a = grid_alpha(params)
    rgb = a[..., None] * np.asarray(params.color, np.float32)
    return np.concatenate([rgb, a[..., None]], axis=-1).astype(np.float32)
