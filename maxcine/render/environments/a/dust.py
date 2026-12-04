"""Dust: tiny motes that drift and catch the light (a slow glint, never faster than 0.6 Hz)."""

from __future__ import annotations

import numpy as np

from maxcine.render.particles.state import Particles

from . import sprites
from .particle_env import ParticleEnv, frac

MAX_GLINT_HZ = 0.6


class DustLayer(ParticleEnv):
    name = "dust"
    MODE = sprites.DISC
    SOFTNESS = 0.8
    BASE_COUNT = 600
    SIZE = (1.0, 2.6)
    MIN_HALF = 0.8
    DEPTH_ALPHA = (0.4, 1.0)
    PARALLAX = (0.35, 1.5)
    FALL = (-2.0, 4.0)
    AIR_COUPLING = 1.0
    WIND_GAIN = 0.6
    TURB = (9.0, 0.25, 0.25)
    GAIN = 1.0

    def extra_weight(self, p: Particles) -> np.ndarray:
        seed = p.seed.astype(np.float64)
        hz = 0.1 + (MAX_GLINT_HZ - 0.1) * frac(seed * 31.7 + 0.11)
        phase = 2 * np.pi * frac(seed * 53.3 + 0.7)
        s = 0.5 + 0.5 * np.sin(2 * np.pi * hz * self.time + phase)
        return 0.3 + 0.7 * s**3  # mostly dim, with a slow glint
