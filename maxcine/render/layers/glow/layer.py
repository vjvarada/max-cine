"""The glow layer: soft light from the colours just inside the TV edge, falling off outward.

Per frame: take the small TV frame from the shared analyser (the capture frame's array, or a
readback of `tv_small`), find the letterbox, average the active picture into edge zones in linear
light, smooth them over time, build the blurred ring of edge
colours (see `zones`), and draw one full-screen pass that `zones.glow_image` mirrors exactly.
"""

from __future__ import annotations

import time
from typing import Any

import moderngl
import numpy as np

from maxcine.render.layers.glow.zones import (
    GLSL_RING,
    GRID,
    RING,
    ROWS,
    edge_zones,
    spread_texels,
    tv_aspect,
    zones_to_levels,
)
from maxcine.render.layers.shared.analysis import TvAnalyser
from maxcine.render.layers.shared.colour import GLSL_SRGB
from maxcine.render.layers.shared.geometry import FALLOFF_K, GLSL_GEOMETRY
from maxcine.render.layers.shared.gl import HalfRes, Pass, data_texture
from maxcine.render.layers.shared.quad import QuadUniforms
from maxcine.render.layers.shared.settings import GlowSettings
from maxcine.render.layers.shared.smoothing import Ema

GLOW_FS = (
    """
#version 330
uniform float u_reach;
uniform float u_intensity;
out vec4 f_color;
"""
    + GLSL_GEOMETRY
    + GLSL_SRGB
    + GLSL_RING
    + f"""
void main() {{
    vec2 p = wall_pixel();
    float d = distance_outside(p) / u_tv_h;
    vec3 colour = ring_colour(tv_uv(p), d);
    float x = d / u_reach;
    float w = exp(-{FALLOFF_K:.1f} * x * x) * u_intensity;
    f_color = vec4(linear_to_srgb(colour * w), linear_to_srgb(w));
}}
"""
)


class GlowLayer:
    """A renderer layer (see `maxcine.render.core.layer.Layer`). Change `settings` at any time."""

    name = "glow"

    def __init__(self, settings: GlowSettings | None = None, analyser: TvAnalyser | None = None):
        self.settings = settings or GlowSettings()
        self.analyser = analyser or TvAnalyser()
        self._ema = Ema((GRID[1], GRID[0], 3))
        self._ctx: moderngl.Context | None = None
        self._zones_of: object = None
        self._zones: np.ndarray | None = None
        self.cpu_ms = 0.0  # last frame's CPU stage: analysis (unless shared), zones, ring upload

    def setup(self, ctx: moderngl.Context, size: tuple[int, int]) -> None:
        self._ctx = ctx
        self.size = size
        self._res = HalfRes(ctx, size)
        self._pass = Pass(ctx, GLOW_FS, samplers=("u_ring",))
        self._ring = data_texture(ctx, (RING, ROWS))
        self._ring.repeat_x = True  # the ring closes on itself
        self._quad = QuadUniforms(self._pass, size, self._res.drawn_size)

    def render(self, ctx: moderngl.Context, inputs: dict[str, Any], t: float, dt: float) -> moderngl.Texture:
        quad = inputs.get("tv_quad_wall")
        if quad is None or not self._quad.update(quad):
            return self._res.clear()
        t0 = time.perf_counter()
        frame = self.analyser.analyse(self, inputs)
        if frame is None:  # no capture_frame and no tv_small yet
            return self._res.clear()
        s = self.settings.clamped()
        if frame is not self._zones_of:  # a still screen re-uses the zones of its one analysis
            self._zones, self._zones_of = edge_zones(frame.rgb, frame.area), frame
        zones = self._ema.update(self._zones, dt, s.smoothing_ms)
        aspect = tv_aspect(quad)
        self._ring.write(zones_to_levels(zones, aspect).tobytes())
        self._pass.set("u_aspect", aspect)
        self._pass.set("u_spread", spread_texels(aspect))
        self._pass.set("u_reach", s.reach)
        self._pass.set("u_intensity", s.intensity)
        self.cpu_ms = (time.perf_counter() - t0) * 1000.0
        ctx.enable_only(moderngl.NOTHING)
        self._pass.draw(self._res.half, self._ring)
        return self._res.upscale()

    def smoothed_zones(self) -> np.ndarray:
        """The current smoothed zone grid (rows x cols x 3, linear, row 0 at the top)."""
        return self._ema.value.copy()

    def release(self) -> None:
        if self._ctx is None:
            return
        self._pass.release()
        self._ring.release()
        self._res.release()
        self._ctx = None
