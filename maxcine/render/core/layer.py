"""The layer API and the layer stack: the first stage of the pipeline.

A layer draws premultiplied RGBA into its own texture. The stack composites the layers "over", in
`add_layer` order (the first layer is at the bottom), into one wall-space texture.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import moderngl

from maxcine.render.core.glutil import BLIT_FS, FullscreenPass, RenderTarget, plain_state


@runtime_checkable
class Layer(Protocol):
    """One layer of the stack, or the overlay.

    - `setup` is called once, with the size the layer must render at: the render target (wall
      space) for a stack layer, `Renderer.output_size` for the overlay.
    - `render` returns a premultiplied-RGBA texture of exactly that size, stored GL-native (top row
      at v = 1, see `textures.py`). It may bind any framebuffer; the caller restores its own.
    - `inputs` holds the frame inputs (see `Renderer.set_input`): "tv_small", "tv_medium",
      "tv_quad_out", "tv_quad_wall", "render_size", "room_profile".
    """

    name: str

    def setup(self, ctx: moderngl.Context, size: tuple[int, int]) -> None: ...

    def render(
        self, ctx: moderngl.Context, inputs: dict[str, Any], t: float, dt: float
    ) -> moderngl.Texture: ...

    def release(self) -> None: ...


class LayerStack:
    """The "layers" stage: composites its layers over transparent black at the render-target size."""

    name = "layers"

    def __init__(self, ctx: moderngl.Context, size: tuple[int, int]):
        self.ctx = ctx
        self.size = size
        self.layers: list[Layer] = []
        self._target = RenderTarget.create(ctx, size)
        self._blit = FullscreenPass(ctx, BLIT_FS)

    def add_layer(self, layer: Layer) -> None:
        layer.setup(self.ctx, self.size)
        self.layers.append(layer)

    def remove_layer(self, layer: Layer) -> None:
        self.layers.remove(layer)
        layer.release()

    def run(
        self, src: moderngl.Texture | None, inputs: dict[str, Any], t: float, dt: float
    ) -> moderngl.Texture:
        textures = [layer.render(self.ctx, inputs, t, dt) for layer in self.layers]
        self._target.fbo.use()
        self._target.fbo.clear(0.0, 0.0, 0.0, 0.0)
        if textures:
            plain_state(self.ctx, blend=True)
            for tex in textures:
                tex.use(0)
                self._blit.draw()
            plain_state(self.ctx)
        return self._target.texture

    def release(self) -> None:
        for layer in self.layers:
            layer.release()
        self.layers.clear()
        self._blit.release()
        self._target.release()
