"""Small moderngl helpers for the layers: full-screen passes, render targets and readback.

Textures follow the renderer's convention: GL-native, the TOP row of an image at v = 1. The core
has equivalent helpers (`glutil`); these stay local until the layers can import the core.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import moderngl
import numpy as np

# One triangle that covers the viewport; v_uv runs 0..1 across it, v = 0 at the bottom.
FULLSCREEN_VS = """
#version 330
out vec2 v_uv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    v_uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""


class Pass:
    """A fragment shader drawn over the whole viewport of the bound framebuffer."""

    def __init__(self, ctx: moderngl.Context, fragment_shader: str, samplers: tuple[str, ...] = ()):
        self.program = ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=fragment_shader)
        self.vao = ctx.vertex_array(self.program, [])
        for unit, name in enumerate(samplers):
            self.set(name, unit)

    def set(self, name: str, value: Any) -> None:
        if name in self.program:
            self.program[name].value = value

    def set_bytes(self, name: str, data: bytes) -> None:
        if name in self.program:
            self.program[name].write(data)

    def draw(self, target: Target, *textures: moderngl.Texture) -> None:
        target.fbo.use()
        for unit, tex in enumerate(textures):
            tex.use(location=unit)
        self.vao.render(moderngl.TRIANGLES, vertices=3)

    def release(self) -> None:
        self.vao.release()
        self.program.release()


@dataclass
class Target:
    """A texture and the framebuffer that draws into it. Linear filtering, clamped to the edge."""

    texture: moderngl.Texture
    fbo: moderngl.Framebuffer

    @classmethod
    def create(
        cls, ctx: moderngl.Context, size: tuple[int, int], components: int = 4, dtype: str = "f1"
    ) -> Target:
        tex = ctx.texture(size, components, dtype=dtype)
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = tex.repeat_y = False
        fbo = ctx.framebuffer(color_attachments=[tex])
        fbo.clear(0.0, 0.0, 0.0, 0.0)
        return cls(tex, fbo)

    @property
    def size(self) -> tuple[int, int]:
        return self.texture.size

    def clear(self) -> None:
        self.fbo.clear(0.0, 0.0, 0.0, 0.0)

    def release(self) -> None:
        self.fbo.release()
        self.texture.release()


BLIT_FS = """
#version 330
uniform sampler2D u_src;
in vec2 v_uv;
out vec4 f_color;
void main() { f_color = texture(u_src, v_uv); }
"""


class HalfRes:
    """Draw at half the output size (float16, so no extra rounding), then upscale bilinearly.

    The layers' light is smooth, so this halves the cost of the per-pixel pass and looks the same.
    The upscale blends display-encoded values, which is close to linear in the light; the GL cut
    tests (flat and structured pictures) check the smoothing bound on the upscaled output.
    """

    def __init__(self, ctx: moderngl.Context, size: tuple[int, int]):
        self.size = size
        self.drawn_size = (max(1, (size[0] + 1) // 2), max(1, (size[1] + 1) // 2))
        self.half = Target.create(ctx, self.drawn_size, dtype="f2")
        self.out = Target.create(ctx, size)
        self._blit = Pass(ctx, BLIT_FS, samplers=("u_src",))

    def upscale(self) -> moderngl.Texture:
        self._blit.draw(self.out, self.half.texture)
        return self.out.texture

    def clear(self) -> moderngl.Texture:
        self.half.clear()
        self.out.clear()
        return self.out.texture

    def release(self) -> None:
        self._blit.release()
        self.half.release()
        self.out.release()


def data_texture(ctx: moderngl.Context, size: tuple[int, int]) -> moderngl.Texture:
    """A small float RGB texture for CPU-made data (the glow zones), bilinear, clamped."""
    tex = ctx.texture(size, 3, dtype="f4")
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    tex.repeat_x = tex.repeat_y = False
    return tex


def write_top_down(tex: moderngl.Texture, array: np.ndarray) -> None:
    """Write an H x W x C array whose row 0 is the top, flipped to GL-native order."""
    tex.write(np.ascontiguousarray(array[::-1], dtype=np.float32 if tex.dtype == "f4" else None))


def read_rgb_top_down(tex: moderngl.Texture) -> np.ndarray:
    """Read an RGB8 texture back as H x W x 3 uint8 with row 0 at the top of the image."""
    w, h = tex.size
    data = np.frombuffer(tex.read(alignment=1), dtype=np.uint8)
    return data.reshape(h, w, tex.components)[::-1, :, :3]
