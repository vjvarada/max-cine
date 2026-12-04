"""Underwater: slow caustics and light shafts over a soft blue-green gradient, as a full-screen shader.

The pattern is a few domain-warped ridged sine layers (caustics), slanted slow shafts and a vertical
gradient. Everything moves slowly (features cross a 32 px block in about a second or more), so no region
oscillates fast. `density` sets the strength of the caustics and shafts; the gradient is always there.

The shader draws at `render_scale` of the wall size and a second pass upsamples it with a bilinear filter
(caustics are soft; this keeps the cost down on an integrated GPU). `render_cpu` is the NumPy twin, always
at full size, for tests and headless tools.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import moderngl
import numpy as np

from maxcine.render.particles import border_fade

from ..base import EnvParams
from .common import BORDER_FADE, TV_FADE, EnvLayer

DEEP = (0.01, 0.16, 0.28)
LIGHT = (0.14, 0.72, 0.78)
TIME_SCALE = 1.0
CAMERA_SLIDE = 0.5  # the pattern follows this fraction of the camera flow at the TV centre
TINT_TAU = 0.6  # s, easing of the colours

VERTEX = """
#version 330
in vec2 in_pos;
void main() { gl_Position = vec4(in_pos, 0.0, 1.0); }
"""

PATTERN = """
#version 330
uniform vec2 u_wall;        // wall size, px
uniform vec2 u_scale;       // this target size / wall size
uniform vec2 u_target;      // this target size, px
uniform float u_t;
uniform vec2 u_off;         // pattern offset, wall px (camera)
uniform float u_density;
uniform float u_intensity;
uniform vec3 u_deep;
uniform vec3 u_light;
uniform vec4 u_edges[4];    // TV edge: point (ax, ay) and outward normal (nx, ny), wall px
uniform float u_tv_fade;    // px
uniform float u_border_fade;
out vec4 f_color;

void main() {
    vec2 p = vec2(gl_FragCoord.x, u_target.y - gl_FragCoord.y) / u_scale;   // wall px, y down
    float h = u_wall.y;
    vec2 uv = (p - u_off) / h;
    vec2 q = uv * 7.0;
    float c = 0.0;
    for (int i = 0; i < 3; i++) {
        float fi = float(i);
        q += 1.1 * vec2(sin(q.y * 1.2 + u_t * (0.30 + 0.08 * fi) + 1.7 * fi),
                        cos(q.x * 1.1 - u_t * (0.27 + 0.07 * fi) + 2.3 * fi));
        c += 1.0 - abs(sin(q.x * 1.3 + q.y * 0.9 + 0.7 * fi));
    }
    c /= 3.0;
    float caustic = min(pow(c, 2.5) * 3.0, 1.0);
    vec2 s = p / h;
    float a = s.x + 0.35 * s.y;
    float shaft = 0.5 + 0.5 * sin(a * 7.0 + 1.5 * sin(a * 2.3 + u_t * 0.11) + u_t * 0.07);
    shaft = pow(shaft, 3.0) * exp(-1.4 * s.y);
    float grad = mix(0.75, 0.2, smoothstep(0.0, 1.0, s.y));
    float b = 0.30 * grad + u_density * (0.85 * caustic * (1.0 - 0.5 * s.y) + 0.10 * shaft);
    float d = -1e9;
    for (int i = 0; i < 4; i++) d = max(d, dot(p - u_edges[i].xy, u_edges[i].zw));
    float tv = smoothstep(0.0, max(u_tv_fade, 1e-6), d);
    float edge = min(min(p.x, u_wall.x - p.x), min(p.y, u_wall.y - p.y));
    float bd = smoothstep(0.0, max(u_border_fade, 1e-6), edge);
    float alpha = clamp(u_intensity * tv * bd * b, 0.0, 1.0);
    vec3 col = mix(u_deep, u_light, clamp(b * 1.5, 0.0, 1.0));
    f_color = vec4(col * alpha, alpha);
}
"""

UPSAMPLE = """
#version 330
uniform sampler2D u_tex;
uniform vec2 u_size;
out vec4 f_color;
void main() { f_color = texture(u_tex, gl_FragCoord.xy / u_size); }
"""


def pattern_cpu(w: int, h: int, t: float, off: np.ndarray, density: float) -> tuple[np.ndarray, np.ndarray]:
    """NumPy twin of the shader's pattern: returns (b, wall p grid) with b the brightness, shape (h, w)."""
    x = np.arange(w, dtype=np.float64) + 0.5
    y = np.arange(h, dtype=np.float64) + 0.5
    px, py = np.meshgrid(x, y)
    uvx, uvy = (px - off[0]) / h, (py - off[1]) / h
    qx, qy = uvx * 7.0, uvy * 7.0
    c = np.zeros_like(qx)
    for i in range(3):
        fi = float(i)
        nx = qx + 1.1 * np.sin(qy * 1.2 + t * (0.30 + 0.08 * fi) + 1.7 * fi)
        ny = qy + 1.1 * np.cos(qx * 1.1 - t * (0.27 + 0.07 * fi) + 2.3 * fi)
        qx, qy = nx, ny
        c += 1.0 - np.abs(np.sin(qx * 1.3 + qy * 0.9 + 0.7 * fi))
    c /= 3.0
    caustic = np.minimum(c**2.5 * 3.0, 1.0)
    sx, sy = px / h, py / h
    a = sx + 0.35 * sy
    shaft = 0.5 + 0.5 * np.sin(a * 7.0 + 1.5 * np.sin(a * 2.3 + t * 0.11) + t * 0.07)
    shaft = shaft**3.0 * np.exp(-1.4 * sy)
    s = np.clip(sy, 0.0, 1.0)
    grad = 0.75 + (0.2 - 0.75) * (s * s * (3.0 - 2.0 * s))
    b = 0.30 * grad + density * (0.85 * caustic * (1.0 - 0.5 * sy) + 0.10 * shaft)
    return b, np.stack([px, py], axis=-1)


class UnderwaterLayer(EnvLayer):
    name = "underwater"

    def __init__(self, params: EnvParams | None = None, render_scale: float = 0.5) -> None:
        super().__init__(params)
        self.render_scale = float(np.clip(render_scale, 0.25, 1.0))
        self.offset = np.zeros(2, np.float64)
        self._tint = np.array([DEEP, LIGHT], np.float64)
        self._tint_target = self._tint.copy()
        self._gl: dict[str, Any] = {}

    def _build(self, size, seed) -> None:
        self.offset = np.zeros(2, np.float64) + float(seed % 997) * 13.0  # the seed picks the pattern phase
        self._tint = self._tint_target = np.array(self._colours({}), np.float64)

    def _colours(self, inputs: Mapping[str, Any]) -> np.ndarray:
        pal = self._palette_colours(inputs, (LIGHT,))
        light = pal[0]
        deep = pal[-1] if len(pal) > 1 else (np.asarray(DEEP) if np.allclose(light, LIGHT) else light * 0.15)
        return np.array([deep, light], np.float64)

    def _step(self, inputs: Mapping[str, Any], dt: float) -> None:
        self._tint_target = self._colours(inputs)
        self._tint += (self._tint_target - self._tint) * (1.0 - math.exp(-dt / TINT_TAU))
        if self.flow.tv is not None:
            v = self.flow.velocity(self.tv.centre[None, :])[0]
            self.offset += v * dt * CAMERA_SLIDE * self.coupling
        self.offset += self.wind * self.size[0] * dt

    # -- GL ---------------------------------------------------------------------------------------

    def _build_gl(self, ctx: moderngl.Context) -> None:
        g = self._gl
        w, h = self.size
        self._small = (max(int(w * self.render_scale), 1), max(int(h * self.render_scale), 1))
        g["quad"] = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32).tobytes())
        g["pattern"] = ctx.program(vertex_shader=VERTEX, fragment_shader=PATTERN)
        g["pattern_vao"] = ctx.vertex_array(g["pattern"], [(g["quad"], "2f", "in_pos")])
        g["tex"] = ctx.texture(self._small, 4, dtype="f2")
        g["tex"].filter = (moderngl.LINEAR, moderngl.LINEAR)
        g["tex"].repeat_x = g["tex"].repeat_y = False
        g["fbo"] = ctx.framebuffer(color_attachments=[g["tex"]])
        g["up"] = ctx.program(vertex_shader=VERTEX, fragment_shader=UPSAMPLE)
        g["up_vao"] = ctx.vertex_array(g["up"], [(g["quad"], "2f", "in_pos")])

    def _release_gl(self) -> None:
        for key in ("pattern_vao", "up_vao", "fbo", "tex", "pattern", "up", "quad"):
            obj = self._gl.pop(key, None)
            if obj is not None:
                obj.release()

    def _draw(self, ctx: moderngl.Context, fbo: moderngl.Framebuffer) -> None:
        if self.intensity <= 0:
            return
        g = self._gl
        w, h = self.size
        sw, sh = self._small
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
        prog = g["pattern"]
        prog["u_wall"].value = (float(w), float(h))
        prog["u_scale"].value = (sw / w, sh / h)
        prog["u_target"].value = (float(sw), float(sh))
        prog["u_t"].value = float(self.time * TIME_SCALE)
        prog["u_off"].value = (float(self.offset[0]), float(self.offset[1]))
        prog["u_density"].value = self.density
        prog["u_intensity"].value = self.intensity
        prog["u_deep"].value = tuple(float(v) for v in self._tint[0])
        prog["u_light"].value = tuple(float(v) for v in self._tint[1])
        prog["u_edges"].write(self.tv.edges().astype(np.float32).tobytes())
        prog["u_tv_fade"].value = TV_FADE * self.tv.width
        prog["u_border_fade"].value = BORDER_FADE * h
        g["fbo"].use()
        g["pattern_vao"].render(moderngl.TRIANGLE_STRIP)
        fbo.use()
        g["tex"].use(0)
        g["up"]["u_tex"].value = 0
        g["up"]["u_size"].value = (float(w), float(h))
        g["up_vao"].render(moderngl.TRIANGLE_STRIP)

    # -- CPU twin ---------------------------------------------------------------------------------

    def draw_cpu(self) -> np.ndarray:
        w, h = self.size
        if self.intensity <= 0:
            return np.zeros((h, w, 4), np.float32)
        b, p = pattern_cpu(w, h, self.time * TIME_SCALE, self.offset, self.density)
        d = self.tv.outside_distance(p)
        tv = _smoothstep(0.0, max(TV_FADE * self.tv.width, 1e-6), d)
        bd = border_fade(p, self.size, BORDER_FADE * h)
        alpha = np.clip(self.intensity * tv * bd * b, 0.0, 1.0)
        col = self._tint[0] + (self._tint[1] - self._tint[0]) * np.clip(b * 1.5, 0.0, 1.0)[..., None]
        out = np.empty((h, w, 4), np.float32)
        out[..., :3] = col * alpha[..., None]
        out[..., 3] = alpha
        return out


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)
