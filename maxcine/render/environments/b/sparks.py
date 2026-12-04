"""Sparks: brief bright streaks that drift up, fade in and out, and never strobe."""

from __future__ import annotations

import numpy as np

from maxcine.render.particles import BoxEmitter, Curve, Drag, Gravity, Turbulence

from .common import ParticleEnvLayer, ShadedSystem

COUNT_1080 = 110  # live sparks on a 1920x1080 wall at density 1
LIFE_S = (0.9, 2.0)
FADE_IN_FRAC = 0.2  # of the life; with the shortest life this is >= 0.18 s (never pops in)
FADE_OUT_FRAC = 0.55
STREAK_S = 0.2  # the tail trails the head by this much travel time
STREAK_MAX_PX = 44.0
STREAK_STEPS = 10  # discs per streak
MIN_FADE_IN_S = LIFE_S[0] * FADE_IN_FRAC


class SparksLayer(ParticleEnvLayer):
    name = "sparks"
    parallax = (0.6, 1.3)
    softness = 0.8
    prewarm_s = 3.0
    default_colors = ((1.0, 0.85, 0.5), (1.0, 0.7, 0.3), (1.0, 0.93, 0.7))

    def make_system(self, w, h, px, seed, forces, palette):
        n = max(int(round(COUNT_1080 * w * h / (1920 * 1080))), 6)
        mean_life = 0.5 * (LIFE_S[0] + LIFE_S[1])
        emitter = BoxEmitter(
            rect=(0.0, 0.45 * h, float(w), 1.02 * h),
            rate=n / mean_life,
            lifetime=LIFE_S,
            size=(1.8 * px, 3.2 * px),
            velocity=((-50.0 * px, 50.0 * px), (-230.0 * px, -90.0 * px)),
            depth=(0.0, 1.0),
            size_follows_depth=True,
        )
        streak = STREAK_MAX_PX * px
        return ShadedSystem(
            capacity=int(n * 1.5) + 8,
            emitters=[emitter],
            forces=[
                Gravity((0.0, 60.0 * px)),
                Drag(0.7),
                Turbulence(strength=30.0 * px, scale=0.15 * h, speed=0.6, seed=seed),
                *forces,
            ],
            alpha_over_life=Curve.fade(FADE_IN_FRAC, FADE_OUT_FRAC),
            palette=palette,
            bounds=(0.0, 0.0, float(w), float(h)),
            boundary="kill",
            margin=streak + 16.0 * px,
            softness=self.softness,
            min_radius=1.2,
            seed=seed,
            shade=lambda rows, p, t: streaks(rows, p, streak),
        )


def streaks(rows: np.ndarray, p, max_len: float) -> np.ndarray:
    """Expand each spark into a tapering streak of discs trailing behind its velocity."""
    n = len(rows)
    vel = p.vel.astype(np.float64)
    speed = np.hypot(vel[:, 0], vel[:, 1])
    direction = vel / np.maximum(speed, 1e-6)[:, None]
    length = np.minimum(speed * STREAK_S, max_len)
    s = np.linspace(0.0, 1.0, STREAK_STEPS)  # 0 head .. 1 tail
    out = np.repeat(rows, STREAK_STEPS, axis=0).reshape(n, STREAK_STEPS, 7)
    out[:, :, 0:2] = rows[:, None, 0:2] - direction[:, None, :] * (length[:, None] * s[None, :])[..., None]
    out[:, :, 2] = rows[:, None, 2] * (1.0 - 0.5 * s)[None, :]
    out[:, :, 6] = rows[:, None, 6] * (0.5 * (1.0 - s) ** 1.4)[None, :]
    # a head that has slowed to a stop is a plain dot; the colour cools toward orange with the age
    x = np.clip(p.age / p.life, 0.0, 1.0)[:, None, None]
    out[:, :, 4] *= 1.0 - 0.35 * x[..., 0]
    out[:, :, 5] *= 1.0 - 0.6 * x[..., 0]
    return out.reshape(n * STREAK_STEPS, 7)
