"""Snow: soft discs drifting down with turbulence."""

from __future__ import annotations

from . import sprites
from .particle_env import ParticleEnv


class SnowLayer(ParticleEnv):
    name = "snow"
    MODE = sprites.DISC
    SOFTNESS = 0.85
    BASE_COUNT = 1600
    SIZE = (2.0, 5.5)
    MIN_HALF = 1.2
    DEPTH_ALPHA = (0.35, 0.9)
    PARALLAX = (0.4, 1.3)
    FALL = (45.0, 100.0)
    AIR_COUPLING = 2.0
    TURB = (22.0, 0.22, 0.35)
    GAIN = 0.8
