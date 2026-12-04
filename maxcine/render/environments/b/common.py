"""Shared machinery of the MC-3.5 environments: eased parameters, the render target, the particle layer.

`EnvLayer` is the base of every environment: it owns the eased `EnvParams`, the camera flow, the TV frame
and the fp16 wall texture. `ParticleEnvLayer` adds a `ParticleSystem` from the MC-2.5 engine, with the
GL path and a NumPy twin (`render_cpu`). Space and texture layout follow `maxcine/render/particles`.

Parameters never step. A `set_params` change starts a smoothstep ramp of `RAMP_S` seconds from the
current value to the new one, for density, intensity, camera coupling and wind.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import moderngl
import numpy as np

from maxcine.render.particles import (
    CameraFlow,
    CameraWind,
    Palette,
    ParticleSystem,
    TvFrame,
    border_fade,
)

from ..base import EnvParams

MAX_DT = 0.1
RAMP_S = 0.8  # a parameter change takes this long, smoothstep eased (zero slope at both ends)
DENSITY_SOFT = 0.6  # density gates each particle by its seed over this band, so each fades over >= 0.27 s
TV_FADE = 0.08  # fade-in distance outside the TV edge, fraction of the TV width
BORDER_FADE = 0.05  # fade-out distance inside the wall border, fraction of the wall height
MAX_FLICKER_HZ = 1.0  # twinkle and flicker never exceed this, and are smooth sinusoids
DEFAULT_PALETTE = EnvParams().palette


def ref_scale(size: tuple[int, int]) -> float:
    """Pixel scale against a 1080-line wall."""
    return size[1] / 1080.0


def frac(x: np.ndarray) -> np.ndarray:
    return x - np.floor(x)


def sinusoid(seed: np.ndarray, t: float, f_lo: float, f_hi: float, amp: float) -> np.ndarray:
    """Smooth per-particle brightness factor 1 + amp * sin(2 pi f t + phase), f in [f_lo, f_hi] <= 1 Hz."""
    f = f_lo + (f_hi - f_lo) * frac(seed.astype(np.float64) * 31.7)
    phase = 2.0 * math.pi * frac(seed.astype(np.float64) * 97.13)
    return 1.0 + amp * np.sin(2.0 * math.pi * f * t + phase)


def density_gate(seed: np.ndarray, density: float) -> np.ndarray:
    """Per-particle visibility for a density 0..1: 0 for every particle at 0, 1 for every one at 1.

    Each particle has a stable seed in [0, 1); it shows once density passes its seed, over a soft band, so
    a density change fades particles in and out instead of popping them.
    """
    d = density * (1.0 + DENSITY_SOFT)
    x = np.clip((d - seed.astype(np.float64)) / DENSITY_SOFT, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def smooth01(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


class EnvLayer:
    """Base layer: eased params, camera flow, TV frame, wall texture. Subclasses draw."""

    name = ""

    def __init__(self, params: EnvParams | None = None) -> None:
        self.params = (params or self.default_params()).clamped()
        self._from = self._to = self._vec(self.params)
        self._cur = self._to.copy()
        self._elapsed = RAMP_S
        self._fresh = True  # until the first frame, params apply at once
        self.flow = CameraFlow()
        self.size: tuple[int, int] | None = None
        self.tv: TvFrame | None = None
        self.time = 0.0
        self._ctx: moderngl.Context | None = None
        self._tex: moderngl.Texture | None = None
        self._fbo: moderngl.Framebuffer | None = None

    @classmethod
    def default_params(cls) -> EnvParams:
        return EnvParams()

    # -- params -----------------------------------------------------------------------------------

    @staticmethod
    def _vec(p: EnvParams) -> np.ndarray:
        return np.array([p.density, p.intensity, p.camera_coupling, p.wind[0], p.wind[1]], np.float64)

    def set_params(self, params: EnvParams) -> None:
        """Change the parameters; the new values ease in over `RAMP_S`. The seed applies at `setup`."""
        self.params = params.clamped()
        if self._fresh:
            self._from = self._to = self._vec(self.params)
            self._cur = self._to.copy()
            return
        self._from = self._cur.copy()
        self._to = self._vec(self.params)
        self._elapsed = 0.0

    @property
    def density(self) -> float:
        return float(self._cur[0])

    @property
    def intensity(self) -> float:
        return float(self._cur[1])

    @property
    def coupling(self) -> float:
        return float(self._cur[2])

    @property
    def wind(self) -> np.ndarray:
        return self._cur[3:5]

    def _ease(self, dt: float) -> None:
        self._elapsed += dt
        self._cur = self._from + (self._to - self._from) * smooth01(self._elapsed / RAMP_S)

    def _palette_colours(self, inputs: Mapping[str, Any], default: tuple) -> np.ndarray:
        """The TV palette input, else `EnvParams.palette` if the caller changed it, else `default`."""
        pal = inputs.get("palette") if inputs else None
        if pal is not None:
            try:
                arr = np.asarray(pal, np.float64).reshape(-1, 3)
                if len(arr) and np.all(np.isfinite(arr)):
                    return np.clip(arr, 0.0, 1.0)
            except (TypeError, ValueError):
                pass
        if tuple(self.params.palette) != tuple(DEFAULT_PALETTE):
            return np.asarray(self.params.palette, np.float64).reshape(-1, 3)
        return np.asarray(default, np.float64).reshape(-1, 3)

    # -- protocol ---------------------------------------------------------------------------------

    def setup(self, ctx: moderngl.Context | None, size: tuple[int, int]) -> None:
        """Allocate for a wall of `size` (w, h). `ctx` None sets up the CPU path only."""
        self.release()
        self.size = (int(size[0]), int(size[1]))
        self.tv = TvFrame.default(self.size)
        self.time = 0.0
        self.flow.reset()
        self.flow.tv = None
        self._build(self.size, self.params.seed)
        if ctx is None:
            return
        self._ctx = ctx
        self._tex = ctx.texture(self.size, 4, dtype="f2")
        self._fbo = ctx.framebuffer(color_attachments=[self._tex])
        self._build_gl(ctx)

    def render(
        self, ctx: moderngl.Context, inputs: Mapping[str, Any], t: float, dt: float
    ) -> moderngl.Texture:
        self.advance(inputs, dt)
        return self.draw_gl(ctx)

    def release(self) -> None:
        self._release_gl()
        for obj in (self._fbo, self._tex):
            if obj is not None:
                obj.release()
        self._fbo = self._tex = None
        self._ctx = None

    # -- per frame --------------------------------------------------------------------------------

    def advance(self, inputs: Mapping[str, Any], dt: float) -> None:
        """Ease the params, follow the camera and step the scene by one frame."""
        if self.size is None:
            raise RuntimeError("call setup() first")
        dt = float(np.clip(dt if np.isfinite(dt) else 0.0, 0.0, MAX_DT))
        inputs = inputs or {}
        if self._fresh:
            self._fresh = False
            self._cur = self._to.copy()
            self._elapsed = RAMP_S
        else:
            self._ease(dt)
        self.time += dt
        self.tv = TvFrame.from_inputs(inputs, self.size)
        self.flow.update(inputs.get("motion"), dt, self.tv)
        self._step(inputs, dt)

    def draw_gl(self, ctx: moderngl.Context) -> moderngl.Texture:
        if self._fbo is None or ctx is not self._ctx:
            self._rebind(ctx)
        self._fbo.use()
        self._fbo.clear(0.0, 0.0, 0.0, 0.0)
        self._draw(ctx, self._fbo)
        return self._tex

    def _rebind(self, ctx: moderngl.Context) -> None:
        """A different GL context: rebuild the GL objects and keep the simulation."""
        self._release_gl()
        for obj in (self._fbo, self._tex):
            if obj is not None:
                obj.release()
        self._ctx = ctx
        self._tex = ctx.texture(self.size, 4, dtype="f2")
        self._fbo = ctx.framebuffer(color_attachments=[self._tex])
        self._build_gl(ctx)

    def render_cpu(self, inputs: Mapping[str, Any], t: float, dt: float) -> np.ndarray:
        """CPU twin of `render`: (H, W, 4) float32 premultiplied RGBA, row 0 at the top."""
        self.advance(inputs, dt)
        return self.draw_cpu()

    # -- subclass hooks ---------------------------------------------------------------------------

    def _build(self, size: tuple[int, int], seed: int) -> None:
        raise NotImplementedError

    def _build_gl(self, ctx: moderngl.Context) -> None:
        pass

    def _release_gl(self) -> None:
        pass

    def _step(self, inputs: Mapping[str, Any], dt: float) -> None:
        raise NotImplementedError

    def _draw(self, ctx: moderngl.Context, fbo: moderngl.Framebuffer) -> None:
        raise NotImplementedError

    def draw_cpu(self) -> np.ndarray:
        raise NotImplementedError


class ShadedSystem(ParticleSystem):
    """A `ParticleSystem` whose drawn rows pass through `shade(rows, particles, t)` first.

    The engine has no colour over life or streaks; `shade` adds them (and flicker) on the instance rows
    `x, y, radius, r, g, b, a` before they reach the GPU or the CPU rasteriser, so both paths agree.
    It may return more rows than particles (a streak is several discs).
    """

    def __init__(
        self,
        *args: Any,
        shade: Callable[[np.ndarray, Any, float], np.ndarray] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.shade = shade

    def render_data(self, alpha: float = 1.0, weights: np.ndarray | None = None) -> np.ndarray:
        rows = super().render_data(alpha, weights)
        if self.shade is not None and len(rows):
            rows = self.shade(rows, self.particles, self.time)
            rows[:, 6] = np.clip(rows[:, 6], 0.0, 1.0)
        return rows


class WallWind:
    """Ambient wind as a carrier force: shifts every particle by `velocity` px/s."""

    def __init__(self) -> None:
        self.velocity = np.zeros(2, np.float64)

    def apply(self, p: Any, dt: float, t: float) -> None:
        if p.n and (self.velocity[0] or self.velocity[1]):
            p.pos[:] += (self.velocity * dt).astype(np.float32)


class ParticleEnvLayer(EnvLayer):
    """An environment made of particles from the MC-2.5 engine. Subclasses give the system and the shading."""

    parallax = (0.5, 1.3)  # camera-motion multiplier far..near, times camera_coupling
    softness = 0.6
    prewarm_s = 8.0
    default_colors: tuple = ((1.0, 1.0, 1.0),)

    def __init__(self, params: EnvParams | None = None) -> None:
        super().__init__(params)
        self.system: ShadedSystem | None = None
        self._camera_wind: CameraWind | None = None
        self._wind = WallWind()
        self._colors: np.ndarray | None = None

    # subclass: build the ShadedSystem (without CameraWind / WallWind, added here)
    def make_system(
        self, w: int, h: int, px: float, seed: int, forces: list, palette: Palette
    ) -> ShadedSystem:
        raise NotImplementedError

    def _build(self, size: tuple[int, int], seed: int) -> None:
        w, h = size
        self._camera_wind = CameraWind(self.flow, parallax=tuple(v * self.coupling for v in self.parallax))
        self._wind = WallWind()
        self._colors = self._palette_colours({}, self.default_colors)
        self.system = self.make_system(
            w, h, ref_scale(size), seed, [self._camera_wind, self._wind], Palette(self._colors)
        )
        self.system.prewarm(self.prewarm_s)

    def _release_gl(self) -> None:
        if self.system is not None:
            self.system.release()

    def _step(self, inputs: Mapping[str, Any], dt: float) -> None:
        w, h = self.size
        lo, hi = self.parallax
        self._camera_wind.parallax = (lo * self.coupling, hi * self.coupling)
        self._wind.velocity = self.wind.astype(np.float64) * w
        colors = self._palette_colours(inputs, self.default_colors)
        if colors.shape != self._colors.shape or not np.allclose(colors, self._colors):
            self._colors = colors
            self.system.palette = Palette(colors)  # new particles are born in the new colours
        self.system.update(dt)

    def weights(self) -> np.ndarray:
        """Per-particle alpha: density gate, faded near and inside the TV and at the wall border."""
        p = self.system.particles
        w, h = self.size
        fade = self.tv.edge_fade(p.pos, TV_FADE * self.tv.width)
        fade = fade * border_fade(p.pos, self.size, BORDER_FADE * h)
        return fade * density_gate(p.seed, self.density)

    def _draw(self, ctx: moderngl.Context, fbo: moderngl.Framebuffer) -> None:
        if self.intensity > 0 and self.system.count:
            self.system.draw(ctx, fbo, alpha=self.intensity, weights=self.weights())

    def draw_cpu(self) -> np.ndarray:
        w, h = self.size
        if self.intensity <= 0 or not self.system.count:
            return np.zeros((h, w, 4), np.float32)
        return self.system.rasterize(self.size, alpha=self.intensity, weights=self.weights())
