"""The mirror layer: the TV picture copied straight onto the wall, scaled to fill it. No analysis.

The simplest effect: the projector shows the same frame as the TV, filling the wall canvas. The
renderer's mask stage then blacks out the TV area (the calibrated `tv_quad` with its dilation and
feather), so nothing is projected onto the TV itself.

Input: `tv_medium`, the capture's 640x360 frame as a GL-native texture (see `maxcine.app.pipeline`).
Settings: `layers.mirror` in the config: `enabled` (default off), `intensity`, `fit`:
- "fill": keep the picture's shape and fill the wall, cropping what overflows (default);
- "stretch": stretch the picture to the wall's shape.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import moderngl

from maxcine.render.core.glutil import FullscreenPass, RenderTarget, plain_state

MIRROR_FS = """
#version 330
uniform sampler2D u_src;
uniform vec2 u_scale;      // the part of the picture shown, per axis (1 = all of it)
uniform float u_intensity;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec2 uv = (v_uv - 0.5) * u_scale + 0.5;
    vec3 c = texture(u_src, uv).rgb;
    f_color = vec4(c * u_intensity, u_intensity);  // premultiplied
}
"""

FITS = ("fill", "stretch")


@dataclass
class MirrorSettings:
    enabled: bool = False
    intensity: float = 1.0
    fit: str = "fill"

    def clamped(self) -> MirrorSettings:
        return MirrorSettings(
            enabled=bool(self.enabled),
            intensity=min(max(float(self.intensity), 0.0), 1.0),
            fit=self.fit if self.fit in FITS else "fill",
        )

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> MirrorSettings:
        block = ((config or {}).get("layers") or {}).get("mirror") or {}
        known = {k: v for k, v in block.items() if k in ("enabled", "intensity", "fit")}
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

    def render(self, ctx: moderngl.Context, inputs: dict[str, Any], t: float, dt: float) -> moderngl.Texture:
        s = self.settings.clamped()
        src = inputs.get("tv_medium")
        self._target.fbo.use()
        plain_state(ctx)
        if not s.enabled or s.intensity <= 0.0 or src is None:
            self._target.fbo.clear(0.0, 0.0, 0.0, 0.0)
            return self._target.texture
        src.use(0)
        self._pass.set("u_src", 0)
        self._pass.set("u_scale", fill_scale(src.size, self.size, s.fit))
        self._pass.set("u_intensity", s.intensity)
        self._pass.draw()
        return self._target.texture

    def release(self) -> None:
        if self.ctx is None:
            return
        self._pass.release()
        self._target.release()
        self.ctx = None


__all__ = ["FITS", "MirrorLayer", "MirrorSettings", "fill_scale"]
