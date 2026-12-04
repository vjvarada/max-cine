"""GPU drawing of particles: one instanced soft quad per particle, premultiplied "over" blending.

Imported lazily by `ParticleSystem.draw`, so the simulation and the CPU path need no GL.
Texture orientation: a render-target pixel (x, y down) lands on texel (x, H - 1 - y), the
normal GL layout, so a texture drawn with a standard full-screen quad shows the top at the top.
"""

from __future__ import annotations

import moderngl
import numpy as np

INSTANCE_FLOATS = 7  # x, y, radius, r, g, b, a

VERTEX = """
#version 330
in vec2 in_corner;
in vec2 in_pos;
in float in_radius;
in vec3 in_color;
in float in_alpha;
uniform vec2 u_size;
out vec2 v_corner;
out vec4 v_color;
void main() {
    vec2 p = in_pos + in_corner * in_radius;
    gl_Position = vec4(p.x / u_size.x * 2.0 - 1.0, 1.0 - p.y / u_size.y * 2.0, 0.0, 1.0);
    v_corner = in_corner;
    v_color = vec4(in_color, in_alpha);
}
"""

FRAGMENT = """
#version 330
in vec2 v_corner;
in vec4 v_color;
uniform float u_softness;
out vec4 f_color;
void main() {
    float r = length(v_corner);
    float a = v_color.a * (1.0 - smoothstep(1.0 - u_softness, 1.0, r));
    f_color = vec4(v_color.rgb * a, a);
}
"""


class ParticleRenderer:
    """GL resources for one context. Grows its instance buffer as needed."""

    def __init__(self, ctx: moderngl.Context, capacity: int = 1024) -> None:
        self.ctx = ctx
        self.program = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        corners = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
        self.quad = ctx.buffer(corners.tobytes())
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
        self.instances = self.ctx.buffer(reserve=capacity * INSTANCE_FLOATS * 4, dynamic=True)
        self.vao = self.ctx.vertex_array(
            self.program,
            [
                (self.quad, "2f", "in_corner"),
                (self.instances, "2f 1f 3f 1f/i", "in_pos", "in_radius", "in_color", "in_alpha"),
            ],
        )

    def draw(self, target: moderngl.Framebuffer, data: np.ndarray, softness: float) -> None:
        """Draw (n, 7) instance rows over `target`. Leaves blending disabled and `target` bound.

        Depth test and face culling are switched off first: the y flip to GL space reverses the quad
        winding, so culling left on by a caller would drop every particle.
        """
        n = len(data)
        if n == 0:
            return
        if n > self.capacity:
            self._grow(max(n, 2 * self.capacity))
        self.instances.write(np.ascontiguousarray(data, dtype=np.float32).tobytes())
        target.use()
        w, h = target.size
        self.program["u_size"].value = (float(w), float(h))
        self.program["u_softness"].value = float(np.clip(softness, 0.01, 1.0))
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        self.vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=n)
        self.ctx.disable(moderngl.BLEND)

    def release(self) -> None:
        for obj in (self.vao, self.instances, self.quad, self.program):
            if obj is not None:
                obj.release()
        self.vao = self.instances = None
