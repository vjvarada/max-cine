"""Shared machinery of the environment layers: eased parameters, the camera flow, the TV area, textures.

An environment is a renderer Layer (name, setup, render, release) plus `set_params`. This base
holds what all five share, so each environment file only says how its picture is made.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import moderngl
import numpy as np

from maxcine.render.environments.base import EnvParams
from maxcine.render.particles import CameraFlow, TvFrame

MAX_DT = 0.1
EASE_TAU_S = 0.15  # two cascaded low-passes of this time constant: a step takes ~0.6 s to reach 90 %
WALL_FOLLOW = 0.4  # fraction of the TV width over which an element fades in outside the TV edge
PALETTE_SLOTS = 4  # palettes are laid out as 4 colours (cycled), so an eased palette has a fixed shape
_N_SCALARS = 5  # density, intensity, camera_coupling, wind x, wind y


class Eased:
    """A vector that follows its target through two cascaded low-passes: no step, zero initial slope.

    Retargeting every frame is fine (a palette read from the TV picture does), unlike a timed ramp.
    """

    def __init__(self, value: np.ndarray, tau: float = EASE_TAU_S) -> None:
        self.tau = tau
        self.target = np.asarray(value, np.float64).copy()
        self.mid = self.target.copy()
        self.value = self.target.copy()

    def snap(self, value: np.ndarray) -> None:
        self.target = np.asarray(value, np.float64).copy()
        self.mid = self.target.copy()
        self.value = self.target.copy()

    def step(self, dt: float) -> np.ndarray:
        k = 1.0 - math.exp(-max(dt, 0.0) / self.tau)
        self.mid = self.mid + (self.target - self.mid) * k
        self.value = self.value + (self.mid - self.value) * k
        return self.value


def palette_slots(colors: Any) -> np.ndarray | None:
    """(4, 3) linear RGB from a list of colours (cycled to fill 4 slots), or None when unusable."""
    try:
        arr = np.asarray(colors, dtype=np.float64).reshape(-1, 3)
    except (TypeError, ValueError):
        return None
    if len(arr) == 0 or not np.all(np.isfinite(arr)):
        return None
    arr = np.clip(arr, 0.0, 1.0)
    return arr[np.arange(PALETTE_SLOTS) % len(arr)]


def pack(params: EnvParams, palette: np.ndarray) -> np.ndarray:
    p = params.clamped()
    scalars = [p.density, p.intensity, p.camera_coupling, p.wind[0], p.wind[1]]
    return np.concatenate([np.asarray(scalars, np.float64), palette.ravel()])


class EnvLayer:
    """Base of the environment layers. Subclasses implement `_setup_content`, `_advance` and the draws."""

    name = "env"

    def __init__(self, params: EnvParams | None = None) -> None:
        self.params = (params or EnvParams()).clamped()
        self._palette_params = palette_slots(self.params.palette)
        self._eased = Eased(pack(self.params, self._palette_params))
        self._fresh = True  # no frame yet: the first set_params snaps instead of easing
        self.flow = CameraFlow(response_s=0.2)
        self.size: tuple[int, int] | None = None
        self.tv: TvFrame | None = None
        self.time = 0.0
        self._ctx: moderngl.Context | None = None
        self._tex: moderngl.Texture | None = None
        self._fbo: moderngl.Framebuffer | None = None

    # -- parameters -----------------------------------------------------------------------------

    def set_params(self, params: EnvParams) -> None:
        """Take new parameters. They ease in over about 0.6 s; before the first frame they snap."""
        old_seed = self.params.seed
        self.params = params.clamped()
        self._palette_params = palette_slots(self.params.palette)
        if self._fresh:
            self._eased.snap(pack(self.params, self._palette_params))
        if self.params.seed != old_seed and self.size is not None:
            self._reseed()

    @property
    def current(self) -> EnvParams:
        """The parameters as eased right now (the palette as its 4 slots, in `current_palette`)."""
        v = self._eased.value
        return EnvParams(
            density=float(v[0]),
            intensity=float(v[1]),
            palette=tuple(map(tuple, self.current_palette.tolist())),
            wind=(float(v[3]), float(v[4])),
            camera_coupling=float(v[2]),
            seed=self.params.seed,
        )

    @property
    def current_palette(self) -> np.ndarray:
        return self._eased.value[_N_SCALARS:].reshape(PALETTE_SLOTS, 3)

    def _ease(self, inputs: Mapping[str, Any], dt: float) -> None:
        pal = palette_slots(inputs.get("palette")) if inputs.get("palette") is not None else None
        pal = self._palette_params if pal is None else pal
        self._eased.target = pack(self.params, pal)
        self._eased.step(dt)

    # -- protocol -------------------------------------------------------------------------------

    def setup(self, ctx: moderngl.Context | None, size: tuple[int, int]) -> None:
        """Allocate for a wall of `size` (w, h). `ctx` None sets up the CPU path only."""
        self.release()
        self.size = (int(size[0]), int(size[1]))
        self.tv = TvFrame.default(self.size)
        self.time = 0.0
        self._setup_content()
        if ctx is not None:
            self._attach(ctx)

    def _attach(self, ctx: moderngl.Context) -> None:
        self._ctx = ctx
        self._tex = ctx.texture(self.size, 4, dtype="f2")
        self._fbo = ctx.framebuffer(color_attachments=[self._tex])

    def render(
        self, ctx: moderngl.Context, inputs: Mapping[str, Any], t: float, dt: float
    ) -> moderngl.Texture:
        self.advance(inputs, dt)
        if self._fbo is None or ctx is not self._ctx:
            self._free_gl()
            self._attach(ctx)
        self._fbo.use()
        self._fbo.clear(0.0, 0.0, 0.0, 0.0)
        self._draw_gl(ctx)
        return self._tex

    def render_cpu(self, inputs: Mapping[str, Any], t: float, dt: float) -> np.ndarray:
        """CPU twin of `render`: (H, W, 4) float32 premultiplied RGBA, row 0 at the top."""
        self.advance(inputs, dt)
        return self._draw_cpu()

    def release(self) -> None:
        self._free_gl()
        self._release_content()
        self._ctx = None

    def _free_gl(self) -> None:
        for obj in (self._fbo, self._tex):
            if obj is not None:
                obj.release()
        self._fbo = self._tex = None

    # -- per frame ------------------------------------------------------------------------------

    def advance(self, inputs: Mapping[str, Any] | None, dt: float) -> None:
        """Ease the parameters, follow the camera, then step the content one frame."""
        if self.size is None:
            raise RuntimeError("call setup() first")
        dt = float(np.clip(dt if np.isfinite(dt) else 0.0, 0.0, MAX_DT))
        inputs = inputs or {}
        self._fresh = False
        self.time += dt
        self._ease(inputs, dt)
        self.tv = TvFrame.from_inputs(inputs, self.size)
        self.flow.update(inputs.get("motion"), dt, self.tv)
        self._advance(dt)

    def wind_px(self) -> np.ndarray:
        """Ambient wind in wall px/s (the parameter is in wall widths per second)."""
        v = self._eased.value
        return np.array([v[3], v[4]], np.float64) * self.size[0]

    # -- hooks ----------------------------------------------------------------------------------

    def _setup_content(self) -> None:
        raise NotImplementedError

    def _release_content(self) -> None:
        pass

    def _reseed(self) -> None:
        self._setup_content()

    def _advance(self, dt: float) -> None:
        raise NotImplementedError

    def _draw_gl(self, ctx: moderngl.Context) -> None:
        raise NotImplementedError

    def _draw_cpu(self) -> np.ndarray:
        raise NotImplementedError
