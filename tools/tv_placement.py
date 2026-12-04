"""Show, set or interactively edit where the TV sits in the projector image (the room profile).

    uv run python tools/tv_placement.py show --profile config/room-standin.json
    uv run python tools/tv_placement.py set  --profile config/room-standin.json --cx 640 --cy 360
        --w 640 --h 360
    uv run python tools/tv_placement.py set  --profile config/room-standin.json --cx 50 --cy 50
        --w 50 --h 50 --percent
    uv run python tools/tv_placement.py edit --profile config/room-standin.json [--config config/standin.json]

`set` writes tv_rect and tv_quad (rotation defaults to 0). Percent is of the projector resolution.
`edit` opens the live editor on the projector display (needs the renderer, MC-1.5).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from maxcine.calib.manual import geometry as geo
from maxcine.calib.manual.profile_io import default_profile, load_profile, save_profile

DEFAULT_RESOLUTION = (1280, 720)


def _size(profile: dict) -> tuple[int, int]:
    res = profile["projector_resolution"]
    return res["width"], res["height"]


def show(path: str) -> int:
    profile = load_profile(path)
    size = _size(profile)
    rect = profile.get("tv_rect") or geo.quad_to_rect(profile["tv_quad"])
    pct = geo.rect_to_percent(rect, size)
    print(f"projector {size[0]}x{size[1]}  ({'tv_rect' if 'tv_rect' in profile else 'tv_quad only'})")
    print(
        f"TV px : cx={rect['cx']:.1f} cy={rect['cy']:.1f} w={rect['width']:.1f} h={rect['height']:.1f} "
        f"rot={rect['rotation_deg']:.2f}"
    )
    print(f"TV %  : cx={pct['cx']:.1f} cy={pct['cy']:.1f} w={pct['width']:.1f} h={pct['height']:.1f}")
    print("tv_quad       :", [[round(x, 1), round(y, 1)] for x, y in profile["tv_quad"]])
    print("wall_warp_quad:", profile["wall_warp_quad"])
    print("mask          :", profile["mask"])
    return 0


def set_placement(args: argparse.Namespace) -> int:
    path = Path(args.profile)
    profile = load_profile(path) if path.exists() else default_profile(*DEFAULT_RESOLUTION)
    size = _size(profile)
    rect = {"cx": args.cx, "cy": args.cy, "width": args.w, "height": args.h, "rotation_deg": args.rot}
    if args.percent:
        rect = geo.percent_to_rect(rect, size)
    rect = geo.clamp_rect(rect, size)
    profile["tv_rect"] = rect
    profile["tv_quad"] = geo.rect_to_quad(rect).tolist()
    save_profile(path, profile)
    return show(str(path))


def edit(args: argparse.Namespace) -> int:
    try:
        from maxcine.render.core.renderer import Renderer
    except ImportError:
        print("needs MC-1.5 merged (maxcine.render.core is not importable yet)")
        return 0
    from maxcine.calib.manual import PlacementEditor
    from maxcine.displays import resolve_role

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    monitor = resolve_role(config, "projector")
    path = Path(args.profile)
    width, height = monitor.native_resolution
    profile = load_profile(path) if path.exists() else default_profile(width, height)
    renderer = Renderer(monitor, profile)
    editor = PlacementEditor(renderer, profile, path)
    editor.attach()
    print("Tab mode | arrows move | +/- scale | [ ] rotate | G grid | S save | R revert | Esc exit")
    renderer.run(on_frame=editor.on_frame)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show")
    s.add_argument("--profile", required=True)
    st = sub.add_parser("set")
    st.add_argument("--profile", required=True)
    for name in ("cx", "cy", "w", "h"):
        st.add_argument(f"--{name}", type=float, required=True)
    st.add_argument("--rot", type=float, default=0.0, help="degrees clockwise (default 0)")
    st.add_argument("--percent", action="store_true", help="cx, cy, w, h are percent of the projector size")
    e = sub.add_parser("edit")
    e.add_argument("--profile", required=True)
    e.add_argument("--config", default="config/standin.json")
    args = ap.parse_args(argv)
    if args.cmd == "show":
        return show(args.profile)
    if args.cmd == "set":
        return set_placement(args)
    return edit(args)


if __name__ == "__main__":
    sys.exit(main())
