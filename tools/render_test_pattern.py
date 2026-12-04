"""Run the projector renderer with the test pattern and print the frame stats at exit.

    uv run python tools/render_test_pattern.py --monitor \\\\.\\DISPLAY2 --seconds 600
    uv run python tools/render_test_pattern.py --config config/standin.json --seconds 60 --empty

--monitor takes a glfw index, a device name (\\\\.\\DISPLAY2), "x,y,w,h", or a unique glfw name.
--config resolves the projector role from a config file instead (maxcine.displays).
--empty runs with an empty layer stack and no overlay: the warp, mask and final stages only.
Escape on the projector window stops it early.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maxcine.render.core import Renderer, TestPatternLayer, default_room_profile  # noqa: E402


def _monitor(args: argparse.Namespace):
    if args.config:
        from maxcine.displays import resolve_role
        from maxcine.profile import load_config

        return resolve_role(load_config(args.config), "projector")
    return args.monitor


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--monitor", help="glfw index, device name, 'x,y,w,h' or unique glfw name")
    where.add_argument("--config", type=Path, help="config file; uses its projector display role")
    ap.add_argument("--seconds", type=float, default=None, help="stop after N seconds (default: Escape)")
    ap.add_argument("--profile", type=Path, help="room profile (default: 1280x720 stand-in)")
    ap.add_argument("--empty", action="store_true", help="no layers and no overlay")
    ap.add_argument("--no-overlay", action="store_true", help="hide the frame-time overlay")
    ap.add_argument("--intensity", type=float, default=1.0)
    ap.add_argument("--spout", metavar="NAME", help="also send the final frame to Spout under NAME")
    ap.add_argument("--warmup", type=float, default=1.0, help="seconds excluded from the stats")
    ap.add_argument("--require-gpu", metavar="TEXT", help="fail unless the GL renderer contains TEXT")
    ap.add_argument("--json", action="store_true", help="print the full stats as JSON")
    args = ap.parse_args(argv)

    if args.profile:
        from maxcine.profile import load_room_profile

        profile = load_room_profile(args.profile)
    else:
        profile = default_room_profile(1280, 720)

    with Renderer(_monitor(args), profile, require_gpu=args.require_gpu, warmup_s=args.warmup) as renderer:
        renderer.intensity = args.intensity
        if not args.empty:
            renderer.add_layer(TestPatternLayer())
            renderer.set_stats_overlay(not args.no_overlay)
        if args.spout:
            renderer.enable_spout(args.spout)
        m, gl = renderer.monitor, renderer.gl_info
        print(f"GL: {gl['renderer']} | {gl['vendor']} | {gl['version']}")
        print(f"monitor: {m.describe()}; framebuffer {renderer.framebuffer_size}")
        print(
            f"render target {renderer.render_size}, output {renderer.output_size}, "
            f"stack: {'empty' if args.empty else 'test pattern'}, "
            f"overlay: {'off' if args.empty or args.no_overlay else 'on'}, refresh {renderer.refresh_hz:g} Hz"
        )
        sys.stdout.flush()
        stats = renderer.run(seconds=args.seconds)

    if stats.get("note"):
        print(f"stats: {stats['note']} ({stats['frames_total']} frames)")
        return 1
    fm, iv = stats["frame_ms"], stats["interval_ms"]
    print(
        f"frames {stats['frames']} in {stats['seconds']} s "
        f"(+{stats['warmup_frames_excluded']} warm-up excluded)\n"
        f"dropped {stats['dropped']} (late intervals {stats['late_intervals']}, "
        f"vblank deficit {stats['vblank_deficit']})\n"
        f"frame time p50 {fm['p50']} ms, p99 {fm['p99']} ms, max {fm['max']} ms "
        f"(cpu p99 {stats['cpu_ms']['p99']}, gpu p99 {stats['gpu_ms']['p99']})\n"
        f"refresh {stats['refresh_hz_nominal']:g} Hz nominal, {stats['measured_hz']} Hz measured; "
        f"interval p1 {iv['p1']} p50 {iv['p50']} p99 {iv['p99']} max {iv['max']} ms"
    )
    if args.json:
        print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
