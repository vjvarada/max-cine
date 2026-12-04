"""Live glow: capture the TV and light the wall around it on the projector.

    uv run python tools/live_glow.py [--config config/standin.json] [--profile <room profile>]
        [--seconds N]

It resolves the TV and projector outputs from the config's display_roles, captures the TV, and on
every rendered frame uploads the newest capture frame as `tv_small` and `tv_medium`, under the glow
and edge-extension layers.

Needs MC-1.5 (`maxcine.render.core`) and MC-1.6 (`maxcine.capture`) merged. Until then it prints
what is missing and exits 0.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any

from maxcine.displays import resolve_role
from maxcine.profile import load_config, load_room_profile
from maxcine.render.layers import wall_light_layers

ROOT = Path(__file__).resolve().parents[1]
NEEDS = "live_glow needs MC-1.5 (renderer core) and MC-1.6 (capture) merged; missing: {err}"


def _integration_imports() -> tuple[Any, Any, Any, Any]:
    """The pinned names this tool runs on. Raises ImportError until both slices are merged.

    Loaded by name so that the import order does not change when the modules appear.
    """
    capture = importlib.import_module("maxcine.capture")
    core = importlib.import_module("maxcine.render.core")
    try:
        return capture.CaptureConfig, capture.open_capture, core.Renderer, core.upload_rgb
    except AttributeError as err:  # the package exists but the slice that fills it is not merged
        raise ImportError(str(err)) from err


class FrameFeeder:
    """Uploads the newest capture frame as `tv_small` and `tv_medium`, only when a new one arrived.

    `capture.latest()` returns the same frame object (same `frame_index`) while the screen is still,
    so a still screen costs no uploads. The textures are reused frame to frame.
    """

    def __init__(self, ctx: Any, upload_rgb: Any, capture: Any):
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
        return {"tv_small": self.small, "tv_medium": self.medium}


# --- The renderer calls that MC-1.5 has not published yet. Check these two at integration. ---------


def _open_renderer(renderer_cls: Any, config: dict, profile: dict, projector: Any) -> Any:
    """ASSUMED: `Renderer(config=..., room_profile=..., output=<maxcine.displays.Output>)`."""
    return renderer_cls(config=config, room_profile=profile, output=projector)


def _run(renderer: Any, on_frame: Any, seconds: float | None) -> None:
    """ASSUMED: `renderer.run(on_frame=..., seconds=...)` presents vsync'd frames until closed (or for
    `seconds`) and calls `on_frame()` before each one."""
    renderer.run(on_frame=on_frame, seconds=seconds)


# ---------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "standin.json")
    ap.add_argument(
        "--profile", type=Path, default=ROOT / "schemas" / "examples" / "room-profile.example.json"
    )
    ap.add_argument("--seconds", type=float, help="stop after this long (default: until closed)")
    args = ap.parse_args(argv)

    try:
        capture_config_cls, open_capture, renderer_cls, upload_rgb = _integration_imports()
    except ImportError as err:
        print(NEEDS.format(err=err))
        return 0

    config = load_config(args.config)
    profile = load_room_profile(args.profile)
    tv = resolve_role(config, "tv")
    projector = resolve_role(config, "projector")
    print(f"TV: {tv.device_name} {tv.edid_name}; projector: {projector.device_name} {projector.edid_name}")

    capture = open_capture(capture_config_cls(device=tv.device_name))
    capture.start()
    renderer = _open_renderer(renderer_cls, config, profile, projector)
    try:
        glow, edge = wall_light_layers(config)
        renderer.add_layer(glow)  # the glow at the bottom, the edge extension over it
        renderer.add_layer(edge)
        feeder = FrameFeeder(renderer.ctx, upload_rgb, capture)

        def on_frame() -> None:
            inputs = feeder.inputs()
            for key, value in (inputs or {}).items():
                renderer.set_input(key, value)

        _run(renderer, on_frame, args.seconds)
    finally:
        capture.stop()
        renderer.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
