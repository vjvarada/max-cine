"""Small GL helpers shared by the stages, the layers and the overlay: full-screen passes and targets."""

from __future__ import annotations

from dataclasses import dataclass

import moderngl
import numpy as np

# One triangle that covers the viewport. v_uv runs 0..1 across the viewport, v = 0 at the bottom.
FULLSCREEN_VS = """
#version 330
out vec2 v_uv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    v_uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

# Shared GLSL: the y-down pixel coordinate of this fragment, and the uv of a y-down pixel point.
GLSL_COORDS = """
vec2 ydown(vec2 frag, vec2 size) { return vec2(frag.x, size.y - frag.y); }
vec2 uv_of(vec2 p, vec2 size) { return vec2(p.x / size.x, 1.0 - p.y / size.y); }
"""

BLIT_FS = """
#version 330
uniform sampler2D u_src;
in vec2 v_uv;
out vec4 f_color;
void main() { f_color = texture(u_src, v_uv); }
"""


class FullscreenPass:
    """A fragment shader drawn over the whole viewport of the bound framebuffer."""

    def __init__(self, ctx: moderngl.Context, fragment_shader: str):
        self.ctx = ctx
        self.program = ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=fragment_shader)
        self.vao = ctx.vertex_array(self.program, [])

    def set(self, name: str, value) -> None:
        if name in self.program:
            self.program[name].value = value

    def set_bytes(self, name: str, data: bytes) -> None:
        if name in self.program:
            self.program[name].write(data)

    def draw(self) -> None:
        self.vao.render(moderngl.TRIANGLES, vertices=3)

    def release(self) -> None:
        self.vao.release()
        self.program.release()


@dataclass
class RenderTarget:
    """An RGBA texture and the framebuffer that draws into it."""

    texture: moderngl.Texture
    fbo: moderngl.Framebuffer

    @classmethod
    def create(cls, ctx: moderngl.Context, size: tuple[int, int], dtype: str = "f1") -> RenderTarget:
        tex = ctx.texture(size, 4, dtype=dtype)
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = tex.repeat_y = False
        return cls(tex, ctx.framebuffer(color_attachments=[tex]))

    @property
    def size(self) -> tuple[int, int]:
        return self.texture.size

    def release(self) -> None:
        self.fbo.release()
        self.texture.release()


def mat3_bytes(h: np.ndarray) -> bytes:
    """A numpy 3x3 (row-major) as bytes for a GLSL mat3 uniform (column-major)."""
    return np.ascontiguousarray(np.asarray(h, dtype=np.float64).T, dtype="f4").tobytes()


def plain_state(ctx: moderngl.Context, blend: bool = False) -> None:
    """Reset the state a layer may have left: no depth or cull; premultiplied 'over' if blend."""
    ctx.enable_only(moderngl.BLEND if blend else moderngl.NOTHING)
    if blend:
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        ctx.blend_equation = moderngl.FUNC_ADD
