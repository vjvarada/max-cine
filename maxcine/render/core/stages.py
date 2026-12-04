"""The GL stages after the layer stack: intensity, warp, mask, overlay and the final-stage slot.

Every stage takes the previous stage's texture and returns its own. All coordinates are y-down
pixels (see `geometry.py`). Wall space is the render target; output space is projector pixels.
"""

from __future__ import annotations

from typing import Any, Protocol

import moderngl
import numpy as np

from maxcine.render.core import geometry
from maxcine.render.core.glutil import (
    BLIT_FS,
    GLSL_COORDS,
    FullscreenPass,
    RenderTarget,
    mat3_bytes,
    plain_state,
)
from maxcine.render.core.layer import Layer


class Stage(Protocol):
    """One slot of the pipeline. `run` returns the texture the next slot reads."""

    def run(self, src: moderngl.Texture | None, inputs: dict[str, Any], t: float, dt: float) -> Any: ...


INTENSITY_FS = """
#version 330
uniform sampler2D u_src;
uniform float u_intensity;
out vec4 f_color;
void main() { f_color = texelFetch(u_src, ivec2(gl_FragCoord.xy), 0) * u_intensity; }
"""

WARP_FS = (
    """
#version 330
uniform sampler2D u_src;
uniform mat3 u_out_to_wall;
uniform vec2 u_wall_size;
uniform vec2 u_out_size;
out vec4 f_color;
"""
    + GLSL_COORDS
    + """
void main() {
    vec2 p = ydown(gl_FragCoord.xy, u_out_size);
    vec3 h = u_out_to_wall * vec3(p, 1.0);
    if (h.z <= 0.0) { f_color = vec4(0.0); return; }
    vec2 c = h.xy / h.z;
    if (c.x < 0.0 || c.y < 0.0 || c.x > u_wall_size.x || c.y > u_wall_size.y) {
        f_color = vec4(0.0);
        return;
    }
    f_color = texture(u_src, uv_of(c, u_wall_size));
}
"""
)

MASK_FS = (
    """
#version 330
uniform sampler2D u_src;
uniform vec3 u_planes[4];
uniform float u_feather;
uniform vec2 u_size;
out vec4 f_color;
"""
    + GLSL_COORDS
    + """
void main() {
    vec2 p = ydown(gl_FragCoord.xy, u_size);
    float d = dot(u_planes[0].xy, p) + u_planes[0].z;
    for (int i = 1; i < 4; ++i) d = max(d, dot(u_planes[i].xy, p) + u_planes[i].z);
    float m = u_feather > 0.0 ? clamp(d / u_feather, 0.0, 1.0) : (d > 0.0 ? 1.0 : 0.0);
    f_color = texelFetch(u_src, ivec2(gl_FragCoord.xy), 0) * m;
}
"""
)


class IntensityStage:
    """Multiplies the composited layers (premultiplied, so alpha too) by `intensity`, 0 to 1."""

    def __init__(self, ctx: moderngl.Context, size: tuple[int, int], intensity: float = 1.0):
        self.ctx = ctx
        self.intensity = intensity
        self._target = RenderTarget.create(ctx, size)
        self._pass = FullscreenPass(ctx, INTENSITY_FS)

    def run(self, src, inputs, t, dt):
        self._target.fbo.use()
        plain_state(self.ctx)
        src.use(0)
        self._pass.set("u_intensity", float(min(max(self.intensity, 0.0), 1.0)))
        self._pass.draw()
        return self._target.texture

    def release(self) -> None:
        self._pass.release()
        self._target.release()


class WarpStage:
    """Corner-pin: maps the wall-space render target onto `wall_warp_quad` in output pixels.

    Each output pixel samples the wall texture at H^-1(p); outside the wall it is black.
    """

    def __init__(self, ctx: moderngl.Context, wall_size: tuple[int, int], out_size: tuple[int, int]):
        self.ctx = ctx
        self.wall_size = wall_size
        self.out_size = out_size
        self._target = RenderTarget.create(ctx, out_size)
        self._pass = FullscreenPass(ctx, WARP_FS)
        self._pass.set("u_wall_size", tuple(float(v) for v in wall_size))
        self._pass.set("u_out_size", tuple(float(v) for v in out_size))
        self.wall_to_out = np.eye(3)
        self.set_quad(geometry.rect_quad(*out_size))

    def set_quad(self, wall_warp_quad) -> None:
        """Set where the 4 corners of the wall (TL, TR, BR, BL) land, in output pixels."""
        self.wall_to_out = geometry.homography(geometry.rect_quad(*self.wall_size), wall_warp_quad)
        self._pass.set_bytes("u_out_to_wall", mat3_bytes(geometry.invert_h(self.wall_to_out)))

    def run(self, src, inputs, t, dt):
        self._target.fbo.use()
        plain_state(self.ctx)
        src.use(0)
        self._pass.draw()
        return self._target.texture

    def release(self) -> None:
        self._pass.release()
        self._target.release()


class MaskStage:
    """Blacks out the TV in output space: the TV quad grown by `dilation_px`, then a linear
    `feather_px` ramp outward. Nothing inside the dilated quad is lit."""

    def __init__(self, ctx: moderngl.Context, size: tuple[int, int]):
        self.ctx = ctx
        self._target = RenderTarget.create(ctx, size)
        self._pass = FullscreenPass(ctx, MASK_FS)
        self._pass.set("u_size", tuple(float(v) for v in size))
        self.tv_quad = None

    def set_mask(self, tv_quad, dilation_px: float, feather_px: float) -> None:
        planes = geometry.edge_planes(geometry.dilate_quad(tv_quad, dilation_px))
        self.tv_quad = np.asarray(tv_quad, dtype=np.float64)
        self._pass.set_bytes("u_planes", planes.astype("f4").tobytes())
        self._pass.set("u_feather", float(feather_px))

    def run(self, src, inputs, t, dt):
        if self.tv_quad is None:
            raise RuntimeError("MaskStage.set_mask was never called: no TV quad, so the TV would be lit")
        self._target.fbo.use()
        plain_state(self.ctx)
        src.use(0)
        self._pass.draw()
        return self._target.texture

    def release(self) -> None:
        self._pass.release()
        self._target.release()


class OverlayStage:
    """Draws overlay layers over the masked frame, in output space. Pass-through when there are none.

    It holds the caller's overlay (`Renderer.set_overlay`) and the built-in frame-time overlay.
    The overlay is drawn before the final-stage slot, so the final stage governs every lit pixel.
    """

    def __init__(self, ctx: moderngl.Context, size: tuple[int, int]):
        self.ctx = ctx
        self.size = size
        self.overlay: Layer | None = None
        self.stats_overlay: Layer | None = None
        self._target = RenderTarget.create(ctx, size)
        self._blit = FullscreenPass(ctx, BLIT_FS)

    def run(self, src, inputs, t, dt):
        layers = [layer for layer in (self.overlay, self.stats_overlay) if layer is not None]
        if not layers:
            return src
        textures = [layer.render(self.ctx, inputs, t, dt) for layer in layers]
        self._target.fbo.use()
        plain_state(self.ctx)
        src.use(0)
        self._blit.draw()
        plain_state(self.ctx, blend=True)
        for tex in textures:
            tex.use(0)
            self._blit.draw()
        plain_state(self.ctx)
        return self._target.texture

    def release(self) -> None:
        for layer in (self.overlay, self.stats_overlay):
            if layer is not None:
                layer.release()
        self._blit.release()
        self._target.release()


class PassThroughStage:
    """The final-stage slot's default: returns its input unchanged.

    The flash-safety limiter (MC-1.4) drops into this slot later with `Pipeline.set_stage("final", ...)`.
    """

    def run(self, src, inputs, t, dt):
        return src

    def release(self) -> None:
        pass
