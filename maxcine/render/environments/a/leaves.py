"""Leaves: a few tumbling quads in autumn tones, tinted by the palette."""

from __future__ import annotations

import numpy as np

from maxcine.render.particles.state import Particles

from . import sprites
from .particle_env import ParticleEnv, frac

AUTUMN = np.array([(0.75, 0.35, 0.12), (0.80, 0.55, 0.15), (0.55, 0.50, 0.15), (0.60, 0.22, 0.10)])
MAX_SPIN = 1.8  # rad/s about the leaf's normal
FLUTTER = (1.5, 3.5)  # rad/s of the flip about its long axis (|cos| doubles it: at most ~1.1 Hz)


class LeavesLayer(ParticleEnv):
    name = "leaves"
    MODE = sprites.LEAF
    BASE_COUNT = 26
    MIN_COUNT = 8
    SIZE = (12.0, 26.0)  # half-length, px
    MIN_HALF = 1.0
    DEPTH_ALPHA = (0.5, 1.0)
    PARALLAX = (0.5, 1.4)
    FALL = (70.0, 140.0)
    AIR_COUPLING = 1.5
    WIND_GAIN = 1.5
    GUST = 0.02
    TURB = (40.0, 0.3, 0.3)
    LIFETIME = (14.0, 28.0)
    GAIN = 0.75

    def shape(self, p: Particles):
        seed = p.seed.astype(np.float64)
        age = p.age.astype(np.float64)
        angle = 2 * np.pi * frac(seed * 11.3 + 0.2) + (frac(seed * 13.7) - 0.5) * 2 * MAX_SPIN * age
        w_f = FLUTTER[0] + (FLUTTER[1] - FLUTTER[0]) * frac(seed * 31.1 + 0.4)
        flip = np.abs(np.cos(w_f * age + 2 * np.pi * frac(seed * 5.9)))
        hx = p.size.astype(np.float64)
        hy = hx * 0.5 * (0.15 + 0.85 * flip)
        d = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        return d, np.stack([hx, hy], axis=1), 0.6 + 0.4 * flip

    def colors(self) -> np.ndarray:
        pal = super().colors()
        norm = pal / np.maximum(pal.max(axis=1, keepdims=True), 1e-3)  # the palette's hue, not its level
        p = self.system.particles
        base = AUTUMN[np.minimum((frac(p.seed.astype(np.float64) * 7.77) * 4).astype(int), 3)]
        return np.clip(base * (0.55 + 0.45 * norm), 0.0, 1.0)
