"""The live wiring, in one place: capture -> layers -> renderer. Used by `LiveBackend` and tools/live_glow.py.

Nothing here imports the renderer, capture or layers at module top level; the caller passes what it
has (or the lazy defaults are imported on first use), so importing `maxcine.app` stays light.

Threading. `WallLight.on_frame` and `WallLight.apply_config` run on the render thread (the Renderer
calls `on_frame` there, with the GL context current). Call nothing here from another thread.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class FrameFeeder:
    """The newest capture frame as layer inputs. Uploads only when a new frame arrived.

    `capture.latest()` returns the same frame object (same `frame_index`) while the screen is still,
    so a still screen costs no uploads. The textures are reused frame to frame.
    """

    def __init__(self, ctx: Any, upload_rgb: Callable[..., Any], capture: Any):
        self.ctx, self.upload_rgb, self.capture = ctx, upload_rgb, capture
        self.small = self.medium = None
        self.last_index: int | None = None
        self.uploads = 0

    def inputs(self) -> dict[str, Any] | None:
        frame = self.capture.latest()
        if frame is None:
            return None
        if frame.frame_index != self.last_index:
            self.small = self.upload_rgb(self.ctx, frame.small, self.small)
            self.medium = self.upload_rgb(self.ctx, frame.medium, self.medium)
            self.last_index = frame.frame_index
            self.uploads += 1
        return {"capture_frame": frame, "tv_small": self.small, "tv_medium": self.medium}


class WallLight:
    """The mirror, the glow and the edge extension on a renderer, fed from a capture source."""

    def __init__(
        self,
        renderer: Any,
        config: dict[str, Any],
        capture: Any,
        *,
        upload_rgb=None,
        layers=None,
        mirror=None,
    ):
        if upload_rgb is None:
            from maxcine.render.core import upload_rgb
        if layers is None:
            from maxcine.render.layers import wall_light_layers as layers
        if mirror is None:
            from maxcine.render.layers.mirror import MirrorLayer, MirrorSettings

            mirror = MirrorLayer(MirrorSettings.from_config(config))
        self.renderer = renderer
        self.mirror = mirror  # the straight TV copy, at the very bottom (off unless layers.mirror.enabled)
        self.glow, self.edge = layers(config)  # one shared analyser inside
        renderer.intensity = float(config["intensity"])
        renderer.add_layer(self.mirror)
        renderer.add_layer(self.glow)  # the glow over the mirror, the edge extension over it
        renderer.add_layer(self.edge)
        self.feeder = FrameFeeder(renderer.ctx, upload_rgb, capture)

    def on_frame(self, t: float = 0.0, dt: float = 0.0) -> None:
        for key, value in (self.feeder.inputs() or {}).items():
            self.renderer.set_input(key, value)

    def apply_config(self, config: dict[str, Any]) -> None:
        """Intensity and the layers' settings from a new config; takes effect on the next frame."""
        from maxcine.render.layers import EdgeExtendSettings, GlowSettings

        self.renderer.intensity = float(config["intensity"])
        self.glow.settings = GlowSettings.from_config(config)
        self.edge.settings = EdgeExtendSettings.from_config(config)
        if hasattr(self.mirror, "settings"):
            from maxcine.render.layers.mirror import MirrorSettings

            self.mirror.settings = MirrorSettings.from_config(config)
