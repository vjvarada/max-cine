"""The mirror layer: the TV picture copied straight onto the wall, scaled to fill it. No analysis.

The simplest effect: the projector shows the same frame as the TV, filling the wall canvas. The
renderer's mask stage then blacks out the TV area (the calibrated `tv_quad` with its dilation and
feather), so nothing is projected onto the TV itself.

Input: `tv_medium`, the capture's 640x360 frame as a GL-native texture (see `maxcine.app.pipeline`).
Settings: `layers.mirror` in the config: `enabled` (default off), `intensity`, `blur`, `fit`:
- "fill": keep the picture's shape and fill the wall, cropping what overflows (default);
- "stretch": stretch the picture to the wall's shape.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import moderngl

from maxcine.render.core.glutil import BLIT_FS, FullscreenPass, RenderTarget, plain_state

MIRROR_FS = """
#version 330
uniform sampler2D u_src;
uniform vec2 u_scale;      // the part of the picture shown, per axis (1 = all of it)
uniform vec2 u_radius;     // blur radius in source uv (0 = sharp)
uniform vec2 u_half_texel; // keeps taps off the border, where bilinear would wrap to the far edge
uniform float u_lod;      // mip level the taps read (the blur's coarse part)
uniform float u_intensity;
in vec2 v_uv;
out vec4 f_color;
const int N = 24;          // golden-angle disc of taps over a mip level: smooth, heavy, cheap
void main() {
    vec2 uv = (v_uv - 0.5) * u_scale + 0.5;
    vec3 c = vec3(0.0);
    if (u_radius.x <= 0.0) {
        c = texture(u_src, clamp(uv, u_half_texel, 1.0 - u_half_texel)).rgb;
    } else {
        float wsum = 0.0;
        for (int i = 0; i < N; i++) {
            float r = sqrt((float(i) + 0.5) / float(N));
            float a = float(i) * 2.39996323;
            float w = exp(-2.0 * r * r);  // Gaussian-like weight over the disc
            vec2 tap = clamp(uv + r * vec2(cos(a), sin(a)) * u_radius, u_half_texel, 1.0 - u_half_texel);
            c += w * textureLod(u_src, tap, u_lod).rgb;
            wsum += w;
        }
        c /= wsum;
    }
    f_color = vec4(c * u_intensity, u_intensity);  // premultiplied
}
"""

MAX_LOD = 6.0  # blur = 1 reads mip level 6 (1/64 size) with taps 1.5 texels of that level apart

FITS = ("fill", "stretch")


@dataclass
class MirrorSettings:
    enabled: bool = False
    intensity: float = 1.0
    fit: str = "fill"
    blur: float = 0.5  # 0 sharp .. 1 very soft

    def clamped(self) -> MirrorSettings:
        return MirrorSettings(
            enabled=bool(self.enabled),
            intensity=min(max(float(self.intensity), 0.0), 1.0),
            fit=self.fit if self.fit in FITS else "fill",
            blur=min(max(float(self.blur), 0.0), 1.0),
        )

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> MirrorSettings:
        block = ((config or {}).get("layers") or {}).get("mirror") or {}
        known = {k: v for k, v in block.items() if k in ("enabled", "intensity", "fit", "blur")}
        return cls(**known).clamped()


def fill_scale(src_size: tuple[int, int], dst_size: tuple[int, int], fit: str) -> tuple[float, float]:
    """The fraction of the source shown on each axis, so the picture fills the destination."""
    if fit == "stretch":
        return (1.0, 1.0)
    src_aspect = src_size[0] / max(src_size[1], 1)
    dst_aspect = dst_size[0] / max(dst_size[1], 1)
    if dst_aspect > src_aspect:  # the wall is wider: use the full width, crop top and bottom
        return (1.0, src_aspect / dst_aspect)
    return (dst_aspect / src_aspect, 1.0)  # the wall is taller: crop the sides


class MirrorLayer:
    """A renderer layer (see `maxcine.render.core.layer.Layer`). Change `settings` at any time."""

    name = "mirror"

    def __init__(self, settings: MirrorSettings | None = None):
        self.settings = (settings or MirrorSettings()).clamped()
        self.ctx: moderngl.Context | None = None

    def setup(self, ctx: moderngl.Context, size: tuple[int, int]) -> None:
        self.ctx = ctx
        self.size = size
        self._target = RenderTarget.create(ctx, size)
        self._pass = FullscreenPass(ctx, MIRROR_FS)
        self._blit = FullscreenPass(ctx, BLIT_FS)
        self._copy: RenderTarget | None = None

    def render(self, ctx: moderngl.Context, inputs: dict[str, Any], t: float, dt: float) -> moderngl.Texture:
        s = self.settings.clamped()
        src = inputs.get("tv_medium")
        self._target.fbo.use()
        plain_state(ctx)
        if not s.enabled or s.intensity <= 0.0 or src is None:
            self._target.fbo.clear(0.0, 0.0, 0.0, 0.0)
            return self._target.texture
        if s.blur > 0.0:
            src = self._mip_copy(ctx, src)
        src.use(0)
        self._pass.set("u_src", 0)
        self._pass.set("u_scale", fill_scale(src.size, self.size, s.fit))
        self._pass.set("u_intensity", s.intensity)
        w, h = src.size
        lod = s.blur * MAX_LOD
        texels = 1.5 * 2.0**lod if s.blur > 0.0 else 0.0  # the disc radius, in source texels
        self._pass.set("u_lod", lod)
        self._pass.set("u_radius", (texels / max(w, 1), texels / max(h, 1)))
        self._pass.set("u_half_texel", (0.5 / max(w, 1), 0.5 / max(h, 1)))
        self._pass.draw()
        return self._target.texture

    def _mip_copy(self, ctx: moderngl.Context, src: moderngl.Texture) -> moderngl.Texture:
        """The source copied into a private texture with a mip chain (the shared input is not touched)."""
        if self._copy is None or self._copy.size != src.size:
            if self._copy is not None:
                self._copy.release()
            self._copy = RenderTarget.create(ctx, src.size)
            self._copy.texture.repeat_x = self._copy.texture.repeat_y = False
        self._copy.fbo.use()
        plain_state(ctx)
        src.use(0)
        self._blit.set("u_src", 0)
        self._blit.draw()
        self._copy.texture.build_mipmaps()
        self._target.fbo.use()
        return self._copy.texture

    def release(self) -> None:
        if self.ctx is None:
            return
        self._pass.release()
        self._blit.release()
        self._target.release()
        if self._copy is not None:
            self._copy.release()
        self.ctx = None


__all__ = ["FITS", "MAX_LOD", "MirrorLayer", "MirrorSettings", "fill_scale"]
