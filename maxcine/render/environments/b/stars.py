"""Stars: a deep field with gentle twinkle and depth parallax (near stars move faster on a camera pan)."""

from __future__ import annotations

import numpy as np

from maxcine.render.particles import BoxEmitter, Curve

from .common import ParticleEnvLayer, ShadedSystem, sinusoid

COUNT_1080 = 1400
TWINKLE_HZ = (0.1, 0.7)  # <= 1 Hz, smooth
TWINKLE_AMP = 0.3
FOREVER_S = 1.0e8


class StarsLayer(ParticleEnvLayer):
    name = "stars"
    parallax = (0.08, 1.0)  # far stars barely move, near ones follow the camera fully; zoom warps out gently
    softness = 0.9
    prewarm_s = 0.1
    default_colors = ((0.8, 0.88, 1.0), (1.0, 1.0, 1.0), (1.0, 0.92, 0.8))

    def make_system(self, w, h, px, seed, forces, palette):
        n = max(int(round(COUNT_1080 * w * h / (1920 * 1080))), 16)
        emitter = BoxEmitter(
            rect=(0.0, 0.0, float(w), float(h)),
            keep_alive=n,
            lifetime=(FOREVER_S, FOREVER_S),
            size=(0.6 * px, 2.0 * px),
            depth=(0.0, 1.0),
            size_follows_depth=True,
        )

        return ShadedSystem(
            capacity=n,
            emitters=[emitter],
            forces=forces,
            alpha_over_life=Curve.constant(1.0),
            palette=palette,
            bounds=(0.0, 0.0, float(w), float(h)),
            boundary="wrap",
            margin=24.0 * px,
            softness=self.softness,
            min_radius=1.0,
            seed=seed,
            shade=shade,
        )


def shade(rows: np.ndarray, p, t: float) -> np.ndarray:
    """Near stars are brighter; every star twinkles smoothly at <= 1 Hz."""
    rows[:, 6] *= (0.35 + 0.65 * p.depth) * sinusoid(p.seed, t, *TWINKLE_HZ, TWINKLE_AMP)
    return rows
