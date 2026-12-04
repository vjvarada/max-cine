"""Fog: slow, low-contrast banks. A full-screen shader of layered value noise.

Two noise layers drift at different speeds (a parallax, and the pattern slowly morphs), carried by
the ambient wind and the film's camera pan. The noise is drawn at a sixth of the wall resolution
(fog is soft) and upsampled bilinearly, which keeps the cost far below the 2 ms budget.

The hash is an integer one, identical in the shader and in the NumPy twin (`render_cpu`), and the
lattice repeats every 4096 cells so the drift offsets can wrap without a seam.
"""

from __future__ import annotations

import moderngl
import numpy as np

from .common import EnvLayer

LOW_DIV = 6  # the fog is computed at 1/6 of the wall size
SCALE = 3.0  # lattice cells per wall height at the first octave
X_STRETCH = 0.55  # < 1 stretches the banks horizontally
OCTAVES = 3
PERIOD = 4096
GAIN = 0.6  # peak alpha at intensity 1.0
TV_FADE = 0.15  # fraction of the TV width
BORDER_FADE = 0.05  # fraction of the wall height
# Layer A and B: camera parallax, ambient drift px/s at 1080 lines (B drifts the other way: it morphs).
LAYERS = ((0.5, (14.0, 1.5)), (0.3, (-9.0, 0.8)))
MIX = (0.6, 0.4)

VERTEX = """
#version 330
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

FOG_FRAGMENT = """
#version 330
in vec2 v_uv;
uniform vec2 u_wall;      // wall size px
uniform vec2 u_off_a;     // lattice offsets of the two layers
uniform vec2 u_off_b;
uniform float u_lo;       // coverage threshold from density
uniform float u_alpha;    // intensity * gain * density gate
uniform vec3 u_color;
uniform vec4 u_edges[4];  // TV edges: point (x, y) and outward normal (x, y), wall px
uniform float u_tv_fade;  // px
uniform float u_border_fade;
out vec4 f_color;

float rnd(ivec2 c, uint s) {
    uvec2 u = uvec2(c & 4095);
    uint h = u.x * 374761393u + u.y * 668265263u + s * 2246822519u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return float(h & 16777215u) / 16777215.0;
}
float vnoise(vec2 p, uint s) {
    vec2 i = floor(p);
    vec2 f = p - i;
    vec2 u = f * f * (3.0 - 2.0 * f);
    ivec2 c = ivec2(i);
    float a = rnd(c, s), b = rnd(c + ivec2(1, 0), s);
    float d = rnd(c + ivec2(0, 1), s), e = rnd(c + ivec2(1, 1), s);
    return mix(mix(a, b, u.x), mix(d, e, u.x), u.y);
}
float fbm(vec2 p, uint s) {
    float sum = 0.0, amp = 0.5, norm = 0.0;
    for (int k = 0; k < 3; k++) {
        sum += amp * vnoise(p, s + uint(k));
        norm += amp;
        amp *= 0.5;
        p *= 2.0;
    }
    return sum / norm;
}
void main() {
    vec2 pos = vec2(v_uv.x, 1.0 - v_uv.y) * u_wall;
    vec2 q = vec2(pos.x / u_wall.y * 0.55, pos.y / u_wall.y) * 3.0;
    vec2 wp = q * 0.8 + u_off_b;
    q += 0.5 * vec2(vnoise(wp, 9u) - 0.5, vnoise(wp + vec2(7.3, 3.1), 10u) - 0.5);  // domain warp
    float field = 0.6 * fbm(q + u_off_a, 0u) + 0.4 * fbm(q + u_off_b, 5u);
    float m = smoothstep(u_lo, u_lo + 0.4, field);
    float sd = -1e9;
    for (int i = 0; i < 4; i++) {
        sd = max(sd, dot(pos - u_edges[i].xy, u_edges[i].zw));
    }
    float border = min(min(pos.x, u_wall.x - pos.x), min(pos.y, u_wall.y - pos.y));
    float a = m * u_alpha * smoothstep(0.0, u_tv_fade, sd) * smoothstep(0.0, u_border_fade, border);
    f_color = vec4(u_color * a, a);
}
"""

UP_FRAGMENT = """
#version 330
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 f_color;
void main() { f_color = texture(u_tex, v_uv); }
"""


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rnd(cx: np.ndarray, cy: np.ndarray, s: int) -> np.ndarray:
    u = np.uint32
    x = (cx.astype(np.int64) & 4095).astype(np.uint32)
    y = (cy.astype(np.int64) & 4095).astype(np.uint32)
    h = x * u(374761393) + y * u(668265263) + u((s * 2246822519) & 0xFFFFFFFF)
    h = (h ^ (h >> u(13))) * u(1274126177)
    h = h ^ (h >> u(16))
    return (h & u(16777215)).astype(np.float64) / 16777215.0


def _vnoise(px: np.ndarray, py: np.ndarray, s: int) -> np.ndarray:
    ix, iy = np.floor(px), np.floor(py)
    fx, fy = px - ix, py - iy
    ux, uy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = _rnd(ix, iy, s), _rnd(ix + 1, iy, s)
    d, e = _rnd(ix, iy + 1, s), _rnd(ix + 1, iy + 1, s)
    return (a + (b - a) * ux) + ((d + (e - d) * ux) - (a + (b - a) * ux)) * uy


def _fbm(px: np.ndarray, py: np.ndarray, s: int) -> np.ndarray:
    total, amp, norm = 0.0, 0.5, 0.0
    for k in range(OCTAVES):
        total = total + amp * _vnoise(px, py, s + k)
        norm += amp
        amp *= 0.5
        px, py = px * 2.0, py * 2.0
    return total / norm


class FogLayer(EnvLayer):
    name = "fog"

    def _setup_content(self) -> None:
        w, h = self.size
        self.px = h / 1080.0
        self.low = (max(w // LOW_DIV, 16), max(h // LOW_DIV, 9))
        rng = np.random.default_rng(self.params.seed)
        self.off = rng.uniform(0, PERIOD, (2, 2))  # lattice offsets of layers A and B
        self._gl: dict | None = None

    def _release_content(self) -> None:
        gl = getattr(self, "_gl", None)
        if gl:
            for obj in gl.values():
                obj.release()
        self._gl = None

    def _advance(self, dt: float) -> None:
        v = self._eased.value
        cc = float(v[2])
        h = self.size[1]
        lattice_per_px = np.array([X_STRETCH, 1.0]) * SCALE / h
        cam = self.flow.translation_velocity
        for i, (parallax, drift) in enumerate(LAYERS):
            vel = cam * parallax * cc + np.asarray(drift) * self.px + self.wind_px() * (0.8 - 0.3 * i)
            self.off[i] = np.mod(self.off[i] - vel * lattice_per_px * dt, PERIOD)

    # -- shared per-frame values ----------------------------------------------------------------

    def _lo(self) -> float:
        d = float(self._eased.value[0])
        return 0.62 - 0.4 * d

    def _alpha(self) -> float:
        d, inten = float(self._eased.value[0]), float(self._eased.value[1])
        gate = float(_smoothstep(0.0, 0.1, d))  # density 0 is no fog at all
        return float(np.clip(inten, 0, 1)) * GAIN * gate

    def _color(self) -> np.ndarray:
        return self.current_palette.mean(axis=0)

    # -- drawing --------------------------------------------------------------------------------

    def _ensure_gl(self, ctx: moderngl.Context) -> dict:
        if self._gl is not None and self._gl["fog"].ctx is not ctx:
            self._release_content()
        if self._gl is None:
            quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32).tobytes())
            fog = ctx.program(vertex_shader=VERTEX, fragment_shader=FOG_FRAGMENT)
            up = ctx.program(vertex_shader=VERTEX, fragment_shader=UP_FRAGMENT)
            tex = ctx.texture(self.low, 4, dtype="f2")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
            self._gl = {
                "quad": quad,
                "fog": fog,
                "up": up,
                "tex": tex,
                "fbo": ctx.framebuffer(color_attachments=[tex]),
                "vao_fog": ctx.vertex_array(fog, [(quad, "2f", "in_pos")]),
                "vao_up": ctx.vertex_array(up, [(quad, "2f", "in_pos")]),
            }
        return self._gl

    def _draw_gl(self, ctx: moderngl.Context) -> None:
        gl = self._ensure_gl(ctx)
        w, h = self.size
        prog = gl["fog"]
        prog["u_wall"].value = (float(w), float(h))
        prog["u_off_a"].value = tuple(float(x) for x in self.off[0])
        prog["u_off_b"].value = tuple(float(x) for x in self.off[1])
        prog["u_lo"].value = self._lo()
        prog["u_alpha"].value = self._alpha()
        prog["u_color"].value = tuple(float(c) for c in self._color())
        prog["u_edges"].write(self.tv.edges().astype("f4").tobytes())
        prog["u_tv_fade"].value = TV_FADE * self.tv.width
        prog["u_border_fade"].value = BORDER_FADE * h
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
        gl["fbo"].use()
        gl["vao_fog"].render(moderngl.TRIANGLE_STRIP)
        self._fbo.use()
        gl["tex"].use(0)
        gl["up"]["u_tex"].value = 0
        gl["vao_up"].render(moderngl.TRIANGLE_STRIP)

    def _draw_cpu(self) -> np.ndarray:
        import cv2

        w, h = self.size
        lw, lh = self.low
        xs = (np.arange(lw) + 0.5) / lw * w
        ys = (np.arange(lh) + 0.5) / lh * h
        px, py = np.meshgrid(xs, ys)
        qx, qy = px / h * X_STRETCH * SCALE, py / h * SCALE
        wx, wy = qx * 0.8 + self.off[1][0], qy * 0.8 + self.off[1][1]  # domain warp, as in the shader
        qx = qx + 0.5 * (_vnoise(wx, wy, 9) - 0.5)
        qy = qy + 0.5 * (_vnoise(wx + 7.3, wy + 3.1, 10) - 0.5)
        field = MIX[0] * _fbm(qx + self.off[0][0], qy + self.off[0][1], 0) + MIX[1] * _fbm(
            qx + self.off[1][0], qy + self.off[1][1], 5
        )
        lo = self._lo()
        m = _smoothstep(lo, lo + 0.4, field)
        sd = self.tv.outside_distance(np.stack([px, py], axis=-1))
        border = np.minimum(np.minimum(px, w - px), np.minimum(py, h - py))
        a = (
            m
            * self._alpha()
            * _smoothstep(0, TV_FADE * self.tv.width, sd)
            * _smoothstep(0, BORDER_FADE * h, border)
        )
        low = np.concatenate([self._color() * a[..., None], a[..., None]], axis=-1).astype(np.float32)
        return cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR)
