"""Live glow: capture the TV and light the wall around it on the projector.

    uv run python tools/live_glow.py [--config config/standin.json] [--profile config/room-standin.json]
        [--seconds N] [--overlay] [--require-gpu TEXT] [--no-gpu-timing] [--json]

It resolves the TV and projector outputs from the config's display_roles, captures the TV, and on
every rendered frame hands the newest capture frame to the layers: as `capture_frame` (the glow and
the letterbox read its numpy arrays, with no GPU readback) and uploaded as `tv_small` and
`tv_medium` (the edge extension samples `tv_medium` on the GPU). The glow sits under the edge
extension. The config's top-level `intensity` goes to the renderer's intensity stage.

It opens a borderless full-screen window on the projector. Escape (with the window focused) or
--seconds ends it; it then prints the render and capture stats.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from maxcine.capture import CaptureConfig, CaptureFrame, CaptureSource, open_capture
from maxcine.displays import resolve_role
from maxcine.profile import load_config, load_room_profile
from maxcine.render.core import Renderer, upload_rgb
from maxcine.render.layers import wall_light_layers

ROOT = Path(__file__).resolve().parents[1]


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
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "standin.json")
    ap.add_argument("--profile", type=Path, default=ROOT / "config" / "room-standin.json")
    ap.add_argument("--seconds", type=float, help="stop after this long (default: until Escape)")
    ap.add_argument("--overlay", action="store_true", help="show the renderer's frame-time overlay")
    ap.add_argument("--require-gpu", metavar="TEXT", help="fail unless the GL renderer contains TEXT")
    ap.add_argument("--no-gpu-timing", action="store_true", help="no GPU timer queries (if they stall)")
    ap.add_argument("--json", action="store_true", help="also print the full stats as JSON")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    profile = load_room_profile(args.profile)
    tv = resolve_role(config, "tv")
    projector = resolve_role(config, "projector")
    print(f"TV: {tv.device_name} {tv.edid_name}; projector: {projector.device_name} {projector.edid_name}")

    capture = open_capture(CaptureConfig(device=tv.device_name))  # returns a started source
    try:
        cap = capture.stats()
        print(f"capture: {cap.get('backend')} on {cap.get('device')}")
        with Renderer(
            projector, profile, require_gpu=args.require_gpu, gpu_timing=not args.no_gpu_timing
        ) as renderer:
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
        cap = capture.stats()
    finally:
        capture.stop()

    if args.json:
        print(json.dumps({"render": stats, "capture": _capture_summary(cap)}, indent=2, default=str))
    if stats.get("note"):
        print(f"stats: {stats['note']} ({stats['frames_total']} frames)")
        return 1
    fm = stats["frame_ms"]
    print(
        f"render: {stats['measured_hz']} Hz over {stats['seconds']} s, {stats['frames']} frames, "
        f"dropped {stats['dropped']} (strict {stats['dropped_strict']}), "
        f"frame_ms p50 {fm['p50']} p99 {fm['p99']} max {fm['max']}"
    )
    print(
        f"capture: {cap.get('fps_avg')} fps average ({cap.get('frames')} frames, {cap.get('backend')}); "
        f"uploads {feeder.uploads}; analyses {glow.analyser.analyses}, readbacks {glow.analyser.reads}"
    )
    return 0


def _capture_summary(cap: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "backend",
        "device",
        "frames",
        "fps_avg",
        "fps_recent",
        "latency_kind",
        "latency",
        "interval",
        "process",
    )
    return {k: cap.get(k) for k in keys}


if __name__ == "__main__":
    sys.exit(main())
