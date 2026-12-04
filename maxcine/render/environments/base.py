"""Shared parameters for wall environments (MC-3.4 environments A, MC-3.5 environments B).

Pinned by the coordinator so both packages build in parallel against one contract. Change it only
through the coordinator.

Each environment is a renderer Layer (see `maxcine.render.core`, pinned protocol):

    name: str
    setup(ctx, size) -> None
    render(ctx, inputs, t, dt) -> moderngl.Texture    # premultiplied RGBA, wall space
    release() -> None

and also:

    set_params(params: EnvParams) -> None    # takes effect smoothly (eased), never as a step

Inputs an environment may read from `inputs` (all optional except render_size):
    "render_size"   (w, h) of the wall canvas
    "tv_quad_wall"  the TV quad in wall pixels (TL, TR, BR, BL); elements fade out near and inside it
    "motion"        maxcine.perception.motion.MotionState; use maxcine.render.particles.CameraFlow
    "palette"       list of linear-RGB colours from the TV picture; overrides EnvParams.palette when set

Each package (environments.a, environments.b) exports ENVIRONMENTS: dict[str, type], mapping a
stable id ("rain", "embers", ...) to its layer class, constructible with no arguments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

RGB = tuple[float, float, float]


@dataclass
class EnvParams:
    """Parameters shared by every environment. All are eased in by the layer, never applied as a step."""

    density: float = 0.5
    """0..1: the relative amount of elements (drops, flakes, embers, stars)."""

    intensity: float = 0.2
    """0..1: overall brightness. Dim by default; the wall must never outshine the TV."""

    palette: tuple[RGB, ...] = ((0.85, 0.88, 0.92),)
    """Linear-RGB colours, 0..1. An input "palette" from the TV picture overrides it when present."""

    wind: tuple[float, float] = (0.0, 0.0)
    """Ambient wind in wall widths per second: +x right, +y down."""

    camera_coupling: float = 1.0
    """0..1: how strongly the film's camera motion (MotionState via CameraFlow) carries the scene."""

    seed: int = 0

    def clamped(self) -> EnvParams:
        """A copy with every value in range. Non-finite values (NaN, inf) fall back to the defaults."""
        default = EnvParams()

        def finite(v: float, fallback: float) -> float:
            v = float(v)
            return v if math.isfinite(v) else fallback

        def unit(v: float, fallback: float) -> float:
            return min(1.0, max(0.0, finite(v, fallback)))

        palette = tuple(
            tuple(unit(c, d) for c, d in zip(rgb, default.palette[0], strict=False))
            for rgb in self.palette
            if len(rgb) == 3
        )
        return EnvParams(
            density=unit(self.density, default.density),
            intensity=unit(self.intensity, default.intensity),
            palette=palette or default.palette,
            wind=(finite(self.wind[0], 0.0), finite(self.wind[1], 0.0)),
            camera_coupling=unit(self.camera_coupling, default.camera_coupling),
            seed=int(finite(self.seed, 0.0)),
        )
