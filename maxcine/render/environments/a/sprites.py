"""Oriented soft sprites: discs, motion-blur streaks and leaves, on the GPU and as a NumPy twin.

The shared particle engine (`maxcine.render.particles`) draws round discs only. Rain needs streaks
along the velocity and leaves need a tumbling quad, so the environments draw their own instances:
one oriented quad per particle, shaded by `mode`. Each row is

    x, y, hx, hy, dx, dy, r, g, b, a, shade

with the centre (px, y down), the half extents along the direction (hx) and across it (hy), the unit
direction, the straight colour, the alpha, and a brightness multiplier (leaf shading). Output is
premultiplied RGBA blended "over", like the engine. Texture layout as in the engine: a render-target
pixel (x, y) lands on texel (x, H-1-y).
"""

from __future__ import annotations

import moderngl
import numpy as np

DISC, STREAK, LEAF = 0, 1, 2
FLOATS = 11

VERTEX = """
#version 330
in vec2 in_corner;
in vec2 in_pos;
in vec2 in_half;
in vec2 in_dir;
in vec4 in_color;
in float in_shade;
uniform vec2 u_size;
out vec2 v_c;
out vec4 v_color;
out float v_shade;
void main() {
    vec2 perp = vec2(-in_dir.y, in_dir.x);
    vec2 p = in_pos + in_dir * (in_corner.x * in_half.x) + perp * (in_corner.y * in_half.y);
    gl_Position = vec4(p.x / u_size.x * 2.0 - 1.0, 1.0 - p.y / u_size.y * 2.0, 0.0, 1.0);
    v_c = in_corner;
    v_color = in_color;
    v_shade = in_shade;
}
"""

FRAGMENT = """
#version 330
in vec2 v_c;
in vec4 v_color;
in float v_shade;
uniform int u_mode;
uniform float u_softness;
out vec4 f_color;
void main() {
    float cov;
    float shade = 1.0;
    if (u_mode == 0) {
        cov = 1.0 - smoothstep(1.0 - u_softness, 1.0, length(v_c));
    } else if (u_mode == 1) {
        float along = smoothstep(-1.0, 0.6, v_c.x) * (1.0 - smoothstep(0.8, 1.0, v_c.x));
        cov = along * (1.0 - smoothstep(0.2, 1.0, abs(v_c.y)));
    } else {
        float w = max(1.0 - v_c.x * v_c.x, 0.0);
        float e = abs(v_c.y) / max(pow(w, 0.8), 1e-3);
        cov = 1.0 - smoothstep(0.75, 1.0, e);
        shade = v_shade * (0.8 + 0.2 * (1.0 - abs(v_c.y)));
    }
    float a = v_color.a * cov;
    f_color = vec4(v_color.rgb * shade * a, a);
}
"""


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def coverage(mode: int, cx: np.ndarray, cy: np.ndarray, softness: float):
    """The fragment shader's coverage and shade for quad coordinates (cx, cy) in [-1, 1]."""
    if mode == DISC:
        soft = float(np.clip(softness, 0.01, 1.0))
        return 1.0 - _smoothstep(1.0 - soft, 1.0, np.hypot(cx, cy)), 1.0
    if mode == STREAK:
        along = _smoothstep(-1.0, 0.6, cx) * (1.0 - _smoothstep(0.8, 1.0, cx))
        return along * (1.0 - _smoothstep(0.2, 1.0, np.abs(cy))), 1.0
    w = np.maximum(1.0 - cx * cx, 0.0)
    e = np.abs(cy) / np.maximum(np.power(w, 0.8), 1e-3)
    return 1.0 - _smoothstep(0.75, 1.0, e), (0.8 + 0.2 * (1.0 - np.abs(cy)))


class SpriteRenderer:
    """GL resources for one context. Grows its instance buffer as needed."""

    def __init__(self, ctx: moderngl.Context, capacity: int = 256) -> None:
        self.ctx = ctx
        self.program = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self.quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32).tobytes())
        self.capacity = 0
        self.instances: moderngl.Buffer | None = None
        self.vao: moderngl.VertexArray | None = None
        self._grow(max(capacity, 1))

    def _grow(self, capacity: int) -> None:
        if self.vao is not None:
            self.vao.release()
        if self.instances is not None:
            self.instances.release()
        self.capacity = capacity
        self.instances = self.ctx.buffer(reserve=capacity * FLOATS * 4, dynamic=True)
        self.vao = self.ctx.vertex_array(
            self.program,
            [
                (self.quad, "2f", "in_corner"),
                (self.instances, "2f 2f 2f 4f 1f/i", "in_pos", "in_half", "in_dir", "in_color", "in_shade"),
            ],
        )

    def draw(self, target: moderngl.Framebuffer, rows: np.ndarray, mode: int, softness: float = 0.7) -> None:
        """Draw (n, 11) rows over `target` (premultiplied over). Leaves the target bound, blending off."""
        n = len(rows)
        if n == 0:
            return
        if n > self.capacity:
            self._grow(max(n, 2 * self.capacity))
        self.instances.write(np.ascontiguousarray(rows, dtype=np.float32).tobytes())
        target.use()
        w, h = target.size
        self.program["u_size"].value = (float(w), float(h))
        self.program["u_mode"].value = int(mode)
        self.program["u_softness"].value = float(np.clip(softness, 0.01, 1.0))
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)  # the y flip reverses the winding
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        self.vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=n)
        self.ctx.disable(moderngl.BLEND)

    def release(self) -> None:
        for obj in (self.vao, self.instances, self.quad, self.program):
            if obj is not None:
                obj.release()
        self.vao = self.instances = None


def rasterize(
    rows: np.ndarray, mode: int, size: tuple[int, int], softness: float = 0.7, out: np.ndarray | None = None
) -> np.ndarray:
    """CPU twin of `SpriteRenderer.draw`: (H, W, 4) float32 premultiplied RGBA, row 0 at the top."""
    w, h = size
    img = np.zeros((h, w, 4), np.float32) if out is None else out
    for x, y, hx, hy, dx, dy, r, g, b, a, shade in rows:
        if a <= 0 or hx <= 0 or hy <= 0:
            continue
        ext_x = abs(dx) * hx + abs(dy) * hy
        ext_y = abs(dy) * hx + abs(dx) * hy
        xa, xb = max(int(np.floor(x - ext_x)), 0), min(int(np.ceil(x + ext_x)) + 1, w)
        ya, yb = max(int(np.floor(y - ext_y)), 0), min(int(np.ceil(y + ext_y)) + 1, h)
        if xa >= xb or ya >= yb:
            continue
        px = (np.arange(xa, xb) + 0.5 - x)[None, :]
        py = (np.arange(ya, yb) + 0.5 - y)[:, None]
        cx = (px * dx + py * dy) / hx  # along the direction
        cy = (-px * dy + py * dx) / hy  # across it
        inside = (np.abs(cx) <= 1.0) & (np.abs(cy) <= 1.0)
        cov, shade_map = coverage(mode, cx, cy, softness)
        cov = (a * cov * inside).astype(np.float32)
        sh = shade * shade_map if mode == LEAF else 1.0
        src = np.stack([r * sh * cov, g * sh * cov, b * sh * cov, cov], axis=-1)
        patch = img[ya:yb, xa:xb]
        patch[:] = src + patch * (1.0 - cov[..., None])
    return img
