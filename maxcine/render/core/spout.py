"""Optional Spout sender of the final frame, for debugging (watch it in any Spout receiver).

It sends the final-stage slot's texture, the same frame that is presented. SpoutGL is imported
only when a sender is created, so the renderer runs where Spout is not installed.
"""

from __future__ import annotations

import moderngl

GL_TEXTURE_2D = 0x0DE1


class SpoutSender:
    def __init__(self, name: str = "maxcine"):
        try:
            import SpoutGL
        except ImportError as err:  # pragma: no cover - depends on the platform
            raise RuntimeError("Spout needs the SpoutGL package (Windows only)") from err
        self.name = name
        self._sender = SpoutGL.SpoutSender()
        self._sender.setSenderName(name)

    def send(self, ctx: moderngl.Context, texture: moderngl.Texture) -> bool:
        """Share the texture with Spout receivers. GL textures are bottom-up, so it is flipped."""
        bound = ctx.fbo
        width, height = texture.size
        ok = bool(self._sender.sendTexture(texture.glo, GL_TEXTURE_2D, width, height, True, 0))
        bound.use()
        return ok

    def release(self) -> None:
        self._sender.releaseSender()
