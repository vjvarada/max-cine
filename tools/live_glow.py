"""Live glow: capture the TV and light the wall around it on the projector.

    uv run python tools/live_glow.py [--config config/standin.json] [--profile config/room-standin.json]
        [--seconds N] [--overlay] [--require-gpu TEXT]

It resolves the TV and projector outputs from the config's display_roles, captures the TV, and on
every rendered frame hands the newest capture frame to the layers: as `capture_frame` (the glow and
the letterbox read its numpy arrays, with no GPU readback) and uploaded as `tv_small` and
`tv_medium` (the edge extension samples `tv_medium` on the GPU). The glow sits under the edge
extension. The config's top-level `intensity` goes to the renderer's intensity stage.

It opens a full-screen window on the projector. Needs MC-1.5 (`maxcine.render.core`) merged; until
then it prints what is missing and exits 0, before it captures or opens anything.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any

from maxcine.capture import CaptureConfig, CaptureFrame, CaptureSource, open_capture
from maxcine.displays import resolve_role
from maxcine.profile import load_config, load_room_profile
from maxcine.render.layers import wall_light_layers

ROOT = Path(__file__).resolve().parents[1]
NEEDS = "live_glow needs MC-1.5 merged (renderer core); missing: {err}"


def _render_core() -> tuple[Any, Any]:
    """`Renderer` and `upload_rgb` from maxcine.render.core. Raises ImportError until MC-1.5 merges.

    Loaded by name so that the import order does not change when the module appears.
    """
    core = importlib.import_module("maxcine.render.core")
    try:
        return core.Renderer, core.upload_rgb
    except AttributeError as err:  # the package exists but the slice that fills it is not merged
        raise ImportError(str(err)) from err


class FrameFeeder:
    """The newest capture frame as layer inputs. Uploads only when a new frame arrived.

    `capture.latest()` returns the same frame object (same `frame_index`) while the screen is still,
    so a still screen costs no uploads. The textures are reused frame to frame.
    """

    def __init__(self, ctx: Any, upload_rgb: Any, capture: CaptureSource):
        self.ctx, self.upload_rgb, self.capture = ctx, upload_rgb, capture
        self.small = self.medium = None
        self.last_index: int | None = None
        self.uploads = 0

    def inputs(self) -> dict[str, Any] | None:
        frame: CaptureFrame | None = self.capture.latest()
        if frame is None:
            return None
        if frame.frame_index != self.last_index:
            self.small = self.upload_rgb(self.ctx, frame.small, self.small)
            self.medium = self.upload_rgb(self.ctx, frame.medium, self.medium)
            self.last_index = frame.frame_index
            self.uploads += 1
        return {"capture_frame": frame, "tv_small": self.small, "tv_medium": self.medium}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "standin.json")
    ap.add_argument("--profile", type=Path, default=ROOT / "config" / "room-standin.json")
    ap.add_argument("--seconds", type=float, help="stop after this long (default: until Escape)")
    ap.add_argument("--overlay", action="store_true", help="show the renderer's frame-time overlay")
    ap.add_argument("--require-gpu", metavar="TEXT", help="fail unless the GL renderer contains TEXT")
    args = ap.parse_args(argv)

    try:
        renderer_cls, upload_rgb = _render_core()
    except ImportError as err:
        print(NEEDS.format(err=err))
        return 0

    config = load_config(args.config)
    profile = load_room_profile(args.profile)
    tv = resolve_role(config, "tv")
    projector = resolve_role(config, "projector")
    print(f"TV: {tv.device_name} {tv.edid_name}; projector: {projector.device_name} {projector.edid_name}")

    capture = open_capture(CaptureConfig(device=tv.device_name))  # returns a started source
    try:
        print(f"capture: {capture.stats().get('backend')} on {capture.stats().get('device')}")
        with renderer_cls(projector, profile, require_gpu=args.require_gpu) as renderer:
            renderer.intensity = float(config["intensity"])
            glow, edge = wall_light_layers(config)
            renderer.add_layer(glow)  # the glow at the bottom, the edge extension over it
            renderer.add_layer(edge)
            if args.overlay:
                renderer.set_stats_overlay(True)
            feeder = FrameFeeder(renderer.ctx, upload_rgb, capture)

            def on_frame(t: float, dt: float) -> None:  # render thread, GL context current
                for key, value in (feeder.inputs() or {}).items():
                    renderer.set_input(key, value)

            gl, monitor = renderer.gl_info["renderer"], renderer.monitor.describe()
            print(f"GL: {gl}; render {renderer.render_size}, monitor {monitor}")
            sys.stdout.flush()
            stats = renderer.run(seconds=args.seconds, on_frame=on_frame)
    finally:
        capture.stop()

    if stats.get("note"):
        print(f"stats: {stats['note']} ({stats['frames_total']} frames)")
        return 1
    print(
        f"stats: {stats['measured_hz']} Hz measured over {stats['seconds']} s, {stats['frames']} frames, "
        f"dropped {stats['dropped']}; frame_ms {stats['frame_ms']}; uploads {feeder.uploads}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
