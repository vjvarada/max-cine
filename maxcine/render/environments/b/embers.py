"""Embers: warm orange motes rising with turbulence, cooling to red, then fading."""

from __future__ import annotations

import numpy as np

from maxcine.render.particles import BoxEmitter, Curve, Turbulence

from .common import ParticleEnvLayer, ShadedSystem, sinusoid

COUNT_1080 = 600  # live embers on a 1920x1080 wall at density 1
LIFE_S = (6.0, 11.0)
FLICKER_HZ = (0.3, 0.9)  # per-ember flicker rate, <= 1 Hz
FLICKER_AMP = 0.25  # +-25 % of brightness, smooth
COOL = np.array([1.0, 0.16, 0.08], np.float32)  # colour multiplier at the end of life: deep red


class EmbersLayer(ParticleEnvLayer):
    name = "embers"
    parallax = (0.6, 1.3)
    softness = 0.7
    default_colors = ((1.0, 0.62, 0.2), (1.0, 0.45, 0.12), (1.0, 0.75, 0.35))

    def make_system(self, w, h, px, seed, forces, palette):
        n = max(int(round(COUNT_1080 * w * h / (1920 * 1080))), 8)
        mean_life = 0.5 * (LIFE_S[0] + LIFE_S[1])
        emitter = BoxEmitter(
            rect=(0.0, h, float(w), h + 10.0 * px),
            rate=n / mean_life,
            lifetime=LIFE_S,
            size=(2.0 * px, 4.6 * px),
            velocity=((-12.0 * px, 12.0 * px), (-150.0 * px, -70.0 * px)),
            depth=(0.0, 1.0),
            size_follows_depth=True,
        )
        return ShadedSystem(
            capacity=int(n * 1.4) + 8,
            emitters=[emitter],
            forces=[Turbulence(strength=28.0 * px, scale=0.18 * h, speed=0.5, seed=seed), *forces],
            size_over_life=Curve([(0.0, 1.0), (1.0, 0.45)]),
            alpha_over_life=Curve.fade(0.1, 0.5),  # in over >= 0.6 s, so an ember never pops in
            palette=palette,
            bounds=(0.0, 0.0, float(w), float(h)),
            boundary="kill",
            margin=16.0 * px,
            softness=self.softness,
            min_radius=1.2,
            seed=seed,
            shade=shade,
        )


def shade(rows: np.ndarray, p, t: float) -> np.ndarray:
    """Cool from the birth colour to deep red over life; flicker smoothly at <= 1 Hz."""
    x = np.clip(p.age / p.life, 0.0, 1.0)
    heat = (1.0 - x)[:, None] ** 1.2
    rows[:, 3:6] *= COOL + (1.0 - COOL) * heat.astype(np.float32)
    rows[:, 6] *= sinusoid(p.seed, t, *FLICKER_HZ, FLICKER_AMP)
    return rows
