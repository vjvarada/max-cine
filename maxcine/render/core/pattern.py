"""The built-in debug test-pattern layer (wall space).

A grid every 80 px, a 4 px border, a different colour in each corner (red TL, green TR, blue BR,
yellow BL) so the orientation is unambiguous, a centred circle to check the aspect, colour bars,
and a slow vertical sweep that shows judder. Nothing in it flashes.
"""

from __future__ import annotations

from typing import Any

import moderngl

from maxcine.render.core.glutil import GLSL_COORDS, FullscreenPass, RenderTarget, plain_state

PATTERN_FS = (
    """
#version 330
uniform vec2 u_size;
uniform float u_t;
out vec4 f_color;
"""
    + GLSL_COORDS
    + """
vec3 bar(float i) {
    vec3 c[8] = vec3[8](vec3(1), vec3(1,1,0), vec3(0,1,1), vec3(0,1,0),
                        vec3(1,0,1), vec3(1,0,0), vec3(0,0,1), vec3(0));
    return c[int(clamp(i, 0.0, 7.0))];
}
void main() {
    vec2 p = ydown(gl_FragCoord.xy, u_size);
    vec2 s = u_size;
    vec3 col = vec3(0.08, 0.08, 0.10) + 0.10 * vec3(p.x / s.x, p.y / s.y, 0.0);

    vec2 g = mod(p, 80.0);
    if (g.x < 1.5 || g.y < 1.5) col = vec3(0.45);

    float r = length(p - 0.5 * s);
    float radius = 0.42 * s.y;
    if (abs(r - radius) < 1.5) col = vec3(0.9);

    if (p.y > 0.70 * s.y && p.y < 0.80 * s.y && p.x > 0.10 * s.x && p.x < 0.90 * s.x) {
        col = 0.75 * bar(floor((p.x - 0.10 * s.x) / (0.80 * s.x) * 8.0));
    }

    float box = 0.06 * s.y;
    if (p.x < box && p.y < box) col = vec3(1, 0, 0);
    if (p.x > s.x - box && p.y < box) col = vec3(0, 1, 0);
    if (p.x > s.x - box && p.y > s.y - box) col = vec3(0, 0.3, 1);
    if (p.x < box && p.y > s.y - box) col = vec3(1, 1, 0);

    if (p.x < 4.0 || p.y < 4.0 || p.x > s.x - 4.0 || p.y > s.y - 4.0) col = vec3(1);

    float sweep = mod(u_t * 0.25, 1.0) * s.x;
    if (abs(p.x - sweep) < 6.0 && p.y > 0.2 * s.y && p.y < 0.3 * s.y) col = vec3(1);

    f_color = vec4(col, 1.0);
}
"""
)


class TestPatternLayer:
    """An opaque test pattern at the render-target size."""

    __test__ = False  # not a pytest class
    name = "test_pattern"

    def __init__(self) -> None:
        self.ctx: moderngl.Context | None = None

    def setup(self, ctx: moderngl.Context, size: tuple[int, int]) -> None:
        self.ctx = ctx
        self._target = RenderTarget.create(ctx, size)
        self._pass = FullscreenPass(ctx, PATTERN_FS)
        self._pass.set("u_size", (float(size[0]), float(size[1])))

    def render(self, ctx: moderngl.Context, inputs: dict[str, Any], t: float, dt: float) -> moderngl.Texture:
        self._target.fbo.use()
        plain_state(ctx)
        self._pass.set("u_t", float(t))
        self._pass.draw()
        return self._target.texture

    def release(self) -> None:
        if self.ctx is None:
            return
        self._pass.release()
        self._target.release()
        self.ctx = None
