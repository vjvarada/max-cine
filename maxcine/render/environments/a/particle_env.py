"""ParticleEnv: an environment made of particles from the shared MC-2.5 engine.

The engine simulates (emitters, forces, wrap bounds, camera flow); this class adds what the
environments share on top: density as a smooth per-particle visibility, the eased palette, the fade
around the TV and at the wall border, and drawing as oriented sprites (see sprites.py).

Every element's brightness is a smooth function of time: a fixed per-particle depth brightness, the
life fade, the TV and border fades (smooth in position), and at most a sub-3 Hz pulse (dust).
"""

from __future__ import annotations

import math

import moderngl
import numpy as np

from maxcine.render.particles import (
    BoxEmitter,
    CameraWind,
    Curve,
    ParticleSystem,
    Turbulence,
    border_fade,
)
from maxcine.render.particles.state import Particles

from . import sprites
from .common import PALETTE_SLOTS, EnvLayer

REF_AREA = 1920 * 1080
VIS_BAND = 0.15  # width of the density ramp over the per-particle seed, so density is a smooth dial


def frac(x: np.ndarray) -> np.ndarray:
    return x - np.floor(x)


class Terminal:
    """Relax the velocity toward the air (wind) plus the fall speed of the particle's depth."""

    def __init__(self, layer: ParticleEnv) -> None:
        self.layer = layer

    def apply(self, p: Particles, dt: float, t: float) -> None:
        L = self.layer
        k = 1.0 - math.exp(-L.AIR_COUPLING * dt)
        lo, hi = L.FALL
        fall = (lo + (hi - lo) * p.depth.astype(np.float64)) * L.px
        wind = L.wind_px() * L.WIND_GAIN
        wind = wind + np.array([L.GUST * L.size[0] * math.sin(2 * math.pi * t / 7.0), 0.0])
        target = np.stack([np.full(p.n, wind[0]), wind[1] + fall], axis=1)
        p.vel[:] += ((target - p.vel) * k).astype(np.float32)


class ParticleEnv(EnvLayer):
    # Look, at 1080 lines (sizes and speeds scale with the wall height).
    MODE = sprites.DISC
    SOFTNESS = 0.7
    BASE_COUNT = 1000  # live particles at 1080p; the density dial shows a share of them
    MIN_COUNT = 8
    LIFETIME = (8.0, 16.0)  # s; at its end a particle fades out and is reborn elsewhere
    LIFE_FADE = (0.08, 0.08)
    SIZE = (2.0, 5.0)  # radius / half-width, px, far..near
    MIN_HALF = 1.0  # px (absolute): a half-width below this is drawn at this width, dimmed by the area ratio
    DEPTH_ALPHA = (0.5, 1.0)  # alpha multiplier far..near
    PARALLAX = (0.5, 1.4)  # camera-motion multiplier far..near
    FALL = (50.0, 100.0)  # px/s, far..near
    AIR_COUPLING = 2.0  # 1/s: how fast the velocity follows the air
    WIND_GAIN = 1.0
    GUST = 0.0  # slow sinusoidal gust, wall widths/s
    TURB = (0.0, 0.2, 0.3)  # strength px/s, eddy size as a fraction of the height, speed rad/s
    GAIN = 1.0  # peak alpha at intensity 1.0; the wall must never outshine the TV
    BORDER_FADE = 0.05  # fraction of the wall height
    TV_FADE = 0.08  # fraction of the TV width

    system: ParticleSystem | None = None
    px: float = 1.0

    # -- content --------------------------------------------------------------------------------

    def _setup_content(self) -> None:
        w, h = self.size
        self.px = h / 1080.0
        n = max(self.MIN_COUNT, round(self.BASE_COUNT * w * h / REF_AREA))
        m = self._margin()
        s_lo, s_hi = self.SIZE
        emitter = BoxEmitter(
            rect=(-m, -m, w + m, h + m),
            keep_alive=n,
            lifetime=self.LIFETIME,
            size=(s_lo * self.px, s_hi * self.px),
            velocity=((-5.0, 5.0), (self.FALL[0] * self.px, self.FALL[1] * self.px)),
            depth=(0.0, 1.0),
            size_follows_depth=True,
        )
        self.camera_wind = CameraWind(self.flow, parallax=self.PARALLAX)
        forces = [Terminal(self)]
        strength, scale, speed = self.TURB
        if strength > 0:
            forces.append(Turbulence(strength * self.px, scale * h, speed, seed=self.params.seed))
        forces.append(self.camera_wind)
        fin, fout = self.LIFE_FADE
        self.system = ParticleSystem(
            capacity=n,
            emitters=[emitter],
            forces=forces,
            alpha_over_life=Curve.fade(fin, fout),
            bounds=(0.0, 0.0, float(w), float(h)),
            boundary="wrap",
            margin=m,
            seed=self.params.seed,
        )
        self.system.update(0.0)  # spawn the lot, then spread the ages so births and deaths are staggered
        p = self.system.particles
        p.age[:] = self.system.rng.uniform(0.0, 0.95, p.n).astype(np.float32) * p.life
        self._sprites: sprites.SpriteRenderer | None = None

    def _margin(self) -> float:
        return 0.06 * self.size[1] + self.SIZE[1] * self.px * 2

    def _release_content(self) -> None:
        if getattr(self, "_sprites", None) is not None:
            self._sprites.release()
            self._sprites = None

    def _advance(self, dt: float) -> None:
        cc = float(self._eased.value[2])
        lo, hi = self.PARALLAX
        self.camera_wind.parallax = (lo * cc, hi * cc)
        self.system.update(dt)

    # -- per-particle look ----------------------------------------------------------------------

    def visibility(self) -> np.ndarray:
        """Density as a per-particle share: 0 at density 0, 1 at density 1, smooth in between."""
        d = float(self._eased.value[0])
        u = (d * (1.0 + VIS_BAND) - self.system.particles.seed.astype(np.float64)) / VIS_BAND
        u = np.clip(u, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    def spatial_fade(self) -> np.ndarray:
        p = self.system.particles
        fade = self.tv.edge_fade(p.pos, self.TV_FADE * self.tv.width)
        return fade * border_fade(p.pos, self.size, self.BORDER_FADE * self.size[1])

    def colors(self) -> np.ndarray:
        """(n, 3) straight colour: each particle takes one of the eased palette slots."""
        p = self.system.particles
        slot = np.minimum((frac(p.seed.astype(np.float64) * 97.13 + 0.37) * PALETTE_SLOTS).astype(int), 3)
        return self.current_palette[slot]

    def extra_weight(self, p: Particles) -> np.ndarray | float:
        """Per-environment brightness factor over time (dust twinkle). Slower than 3 Hz."""
        return 1.0

    def element_alpha(self) -> np.ndarray:
        """Each live particle's alpha this frame (n,): what the flash tests watch, keyed by `seed`."""
        p = self.system.particles
        life = self.system.alpha_over_life(p.age / p.life)
        depth = self.DEPTH_ALPHA[0] + (self.DEPTH_ALPHA[1] - self.DEPTH_ALPHA[0]) * p.depth.astype(np.float64)
        inten = float(self._eased.value[1])
        return np.clip(
            life * depth * self.visibility() * self.spatial_fade() * self.extra_weight(p) * inten * self.GAIN,
            0,
            1,
        )

    def shape(self, p: Particles) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(dir (n,2), half extents (n,2), shade (n,)) of each sprite. Default: round discs."""
        r = np.maximum(p.size.astype(np.float64), 0.0)
        n = p.n
        return np.tile([1.0, 0.0], (n, 1)), np.stack([r, r], axis=1), np.ones(n)

    def rows(self) -> np.ndarray:
        """(m, 11) sprite rows for the particles that are visible this frame."""
        p = self.system.particles
        if p.n == 0:
            return np.zeros((0, sprites.FLOATS), np.float32)
        alpha = self.element_alpha()
        d, half, shade = self.shape(p)
        hy = half[:, 1]
        min_h = self.MIN_HALF  # absolute px: thin things stay as wide as a pixel allows
        wide = np.maximum(hy, min_h)
        alpha = alpha * np.where(
            hy < min_h, np.maximum(hy, 0.0) / wide, 1.0
        )  # thin sprites keep their energy
        half = np.stack([wide if self.MODE == sprites.DISC else half[:, 0], wide], axis=1)
        keep = alpha > 1e-4
        out = np.empty((int(keep.sum()), sprites.FLOATS), np.float32)
        out[:, 0:2] = p.pos[keep]
        out[:, 2:4] = half[keep]
        out[:, 4:6] = d[keep]
        out[:, 6:9] = self.colors()[keep]
        out[:, 9] = alpha[keep]
        out[:, 10] = shade[keep]
        return out

    # -- drawing --------------------------------------------------------------------------------

    def _draw_gl(self, ctx: moderngl.Context) -> None:
        if self._sprites is None or self._sprites.ctx is not ctx:
            self._release_content()
            self._sprites = sprites.SpriteRenderer(ctx, self.system.particles.capacity)
        self._sprites.draw(self._fbo, self.rows(), self.MODE, self.SOFTNESS)

    def _draw_cpu(self) -> np.ndarray:
        return sprites.rasterize(self.rows(), self.MODE, self.size, self.SOFTNESS)
