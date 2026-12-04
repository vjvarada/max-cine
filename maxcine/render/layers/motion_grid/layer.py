"""MotionGridLayer: an IllumiRoom-style lattice on the wall that moves with the film's camera.

Layer protocol (pinned by MC-1.5): `setup(ctx, size)`, `render(ctx, inputs, t, dt)` returning a
premultiplied-RGBA texture of the render-target size, `release()`. Inputs read: `"motion"` (a
MotionState, or None), `"tv_quad_wall"` (TL, TR, BR, BL in render-target px, y down).

The returned texture uses the GL layout: render-target pixel (x, y down) is texel (x, H - 1 - y),
so drawing it with a standard full-screen quad shows the top at the top. `render` leaves the
layer's own framebuffer bound and blending disabled; the caller binds its target afterwards.

`render_cpu` runs the same maths in NumPy, for tests and headless tools without a GPU.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import moderngl
import numpy as np

from maxcine.render.particles import CameraFlow, TvFrame

from .config import MotionGridConfig
from .grid import MIN_DOT_RADIUS, MIN_LINE_WIDTH, GridMotion, GridParams, grid_rgba

MAX_DT = 0.1  # a stall longer than this is treated as one 100 ms step, so nothing jumps

VERTEX = """
#version 330
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

# Mirrors grid.grid_alpha. Keep the two in step (tests/test_motion_layers_gl.py compares them).
FRAGMENT = """
#version 330
uniform vec2 u_size;
uniform vec2 u_centre;
uniform vec2 u_offset;
uniform float u_angle;
uniform float u_frac;
uniform float u_period;
uniform float u_width;
uniform int u_dots;
uniform vec4 u_edges[4];
uniform float u_fade_px;
uniform float u_border_px;
uniform vec3 u_color;
uniform float u_intensity;
out vec4 f_color;
const float MIN_LINE_WIDTH = @MIN_LINE_WIDTH@;
const float MIN_DOT_RADIUS = @MIN_DOT_RADIUS@;

// Exact 1 px box-filter coverage across a line (phase invariant); see grid._lattice.
float lattice(vec2 q, float period, float size_q, float scale) {
    vec2 d = abs(q - period * floor(q / period + 0.5)) * scale;
    float size = size_q * scale;
    if (u_dots == 1) {
        float r = max(size, MIN_DOT_RADIUS);
        float gain = (size / r) * (size / r);
        return clamp(r + 0.5 - length(d), 0.0, 1.0) * gain;
    }
    float h = max(size, 0.5 * MIN_LINE_WIDTH);
    vec2 c = clamp(min(d + h, vec2(0.5)) - max(d - h, vec2(-0.5)), 0.0, 1.0) * (size / h);
    return max(c.x, c.y);
}

void main() {
    vec2 p = vec2(gl_FragCoord.x, u_size.y - gl_FragCoord.y);
    float dist = -1e9;
    for (int i = 0; i < 4; i++) {
        dist = max(dist, dot(p - u_edges[i].xy, u_edges[i].zw));
    }
    float fade = smoothstep(0.0, u_fade_px, dist);
    float border = min(min(p.x, u_size.x - p.x), min(p.y, u_size.y - p.y));
    fade *= smoothstep(0.0, u_border_px, border);
    if (fade <= 0.0 || u_intensity <= 0.0) {
        f_color = vec4(0.0);
        return;
    }
    float s = exp2(u_frac);
    vec2 r = p - u_centre - u_offset;
    float ca = cos(u_angle);
    float sa = sin(u_angle);
    vec2 q = vec2(ca * r.x + sa * r.y, -sa * r.x + ca * r.y) / s;
    float size = (u_dots == 1) ? u_width : 0.5 * u_width;
    float a = u_frac * lattice(q, 0.5 * u_period, 0.5 * size, s)
            + (1.0 - u_frac) * lattice(q, u_period, size, s);
    a *= fade * u_intensity;
    f_color = vec4(u_color * a, a);
}
""".replace("@MIN_LINE_WIDTH@", repr(float(MIN_LINE_WIDTH))).replace(
    "@MIN_DOT_RADIUS@", repr(float(MIN_DOT_RADIUS))
)


class MotionGridLayer:
    name = "motion_grid"

    def __init__(self, config: MotionGridConfig | Mapping[str, Any] | None = None) -> None:
        cfg = config if isinstance(config, MotionGridConfig) else MotionGridConfig.from_dict(config)
        self.config = cfg
        self.enabled = cfg.enabled
        self.intensity = cfg.intensity
        self.flow = CameraFlow(response_s=cfg.response_s, min_confidence=cfg.min_confidence)
        self.grid = GridMotion()
        self.size: tuple[int, int] | None = None
        self.tv: TvFrame | None = None
        self._ctx: moderngl.Context | None = None
        self._tex: moderngl.Texture | None = None
        self._fbo: moderngl.Framebuffer | None = None
        self._prog: moderngl.Program | None = None
        self._vao: moderngl.VertexArray | None = None

    # -- protocol -------------------------------------------------------------------------------

    def setup(self, ctx: moderngl.Context | None, size: tuple[int, int]) -> None:
        """Allocate for a render target of `size` (w, h). `ctx` None sets up the CPU path only."""
        self.release()
        self.size = (int(size[0]), int(size[1]))
        self.tv = TvFrame.default(self.size)
        if ctx is None:
            return
        self._ctx = ctx
        self._tex = ctx.texture(self.size, 4, dtype="f2")
        self._fbo = ctx.framebuffer(color_attachments=[self._tex])
        self._prog = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self._vao = ctx.vertex_array(self._prog, [])

    def render(
        self, ctx: moderngl.Context, inputs: Mapping[str, Any], t: float, dt: float
    ) -> moderngl.Texture:
        self.advance(inputs, dt)
        return self.draw_gl(ctx)

    def release(self) -> None:
        for obj in (self._vao, self._prog, self._fbo, self._tex):
            if obj is not None:
                obj.release()
        self._vao = self._prog = self._fbo = self._tex = None
        self._ctx = None

    # -- simulation -----------------------------------------------------------------------------

    def advance(self, inputs: Mapping[str, Any], dt: float) -> None:
        """Follow the camera for one frame. Runs while disabled too, so re-enabling never jumps."""
        if self.size is None:
            raise RuntimeError("call setup() first")
        dt = float(np.clip(dt if np.isfinite(dt) else 0.0, 0.0, MAX_DT))
        inputs = inputs or {}
        self.tv = TvFrame.from_inputs(inputs, self.size)
        self.flow.update(inputs.get("motion"), dt, self.tv)
        self.grid.step(self.flow, dt, self.period)

    @property
    def period(self) -> float:
        tv = self.tv or TvFrame.default(self.size)
        return self.config.spacing * tv.width

    def params(self) -> GridParams:
        cfg, tv = self.config, self.tv or TvFrame.default(self.size)
        px = self.size[1] / 1080.0
        on = self.enabled and self.intensity > 0
        return GridParams(
            size=self.size,
            centre=tuple(tv.centre),
            offset=tuple(self.grid.offset),
            angle=self.grid.angle,
            frac=self.grid.frac,
            period=self.period,
            width=(cfg.dot_radius_px if cfg.style == "dots" else cfg.line_width_px) * px,
            dots=cfg.style == "dots",
            edges=tv.edges(),
            fade_px=max(cfg.edge_fade * tv.width, 1e-3),
            border_px=max(cfg.border_fade * self.size[1], 1e-3),
            color=cfg.color,
            intensity=float(np.clip(self.intensity, 0.0, 1.0)) if on else 0.0,
        )

    # -- drawing --------------------------------------------------------------------------------

    def draw_gl(self, ctx: moderngl.Context) -> moderngl.Texture:
        if self._fbo is None or ctx is not self._ctx:
            self.setup(ctx, self.size)
        prm = self.params()
        self._fbo.use()
        if prm.intensity <= 0:
            self._fbo.clear(0.0, 0.0, 0.0, 0.0)
        else:
            prog = self._prog
            prog["u_size"].value = (float(prm.size[0]), float(prm.size[1]))
            prog["u_centre"].value = prm.centre
            prog["u_offset"].value = prm.offset
            prog["u_angle"].value = prm.angle
            prog["u_frac"].value = prm.frac
            prog["u_period"].value = prm.period
            prog["u_width"].value = prm.width
            prog["u_dots"].value = int(prm.dots)
            prog["u_edges"].write(prm.edges.astype("f4").tobytes())
            prog["u_fade_px"].value = prm.fade_px
            prog["u_border_px"].value = prm.border_px
            prog["u_color"].value = prm.color
            prog["u_intensity"].value = prm.intensity
            ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
            self._vao.render(moderngl.TRIANGLES, vertices=3)
        return self._tex

    def render_cpu(self, inputs: Mapping[str, Any], t: float, dt: float) -> np.ndarray:
        """CPU twin of `render`: (H, W, 4) float32 premultiplied RGBA, row 0 at the top."""
        self.advance(inputs, dt)
        return self.draw_cpu()

    def draw_cpu(self) -> np.ndarray:
        prm = self.params()
        if prm.intensity <= 0:
            return np.zeros((prm.size[1], prm.size[0], 4), np.float32)
        return grid_rgba(prm)
