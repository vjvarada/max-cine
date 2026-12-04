"""Rain: thin streaks with motion blur, slanted by the wind and the camera."""

from __future__ import annotations

import numpy as np

from maxcine.render.particles.state import Particles

from . import sprites
from .particle_env import ParticleEnv

EXPOSURE_S = 0.03  # the streak is the distance a drop covers in this time


class RainLayer(ParticleEnv):
    name = "rain"
    MODE = sprites.STREAK
    BASE_COUNT = 3200
    SIZE = (0.5, 1.1)  # half-width, px
    MIN_HALF = 0.8
    DEPTH_ALPHA = (0.4, 0.9)
    PARALLAX = (0.5, 1.2)
    FALL = (1100.0, 1700.0)
    AIR_COUPLING = 8.0
    WIND_GAIN = 1.0
    GUST = 0.03
    GAIN = 0.6
    LIFETIME = (6.0, 14.0)

    def shape(self, p: Particles):
        # The drop moves with its own velocity plus the camera flow: that is the slant a viewer sees.
        v = p.vel.astype(np.float64) + self.flow.velocity(p.pos) * self.camera_wind.factor(p.depth)[:, None]
        speed = np.maximum(np.linalg.norm(v, axis=1), 1e-6)
        d = np.where(speed[:, None] > 1.0, v / speed[:, None], [0.0, 1.0])
        half = np.stack([np.maximum(speed * EXPOSURE_S * 0.5, 1.0), p.size.astype(np.float64)], axis=1)
        return d, half, np.ones(p.n)
