"""Room-profile I/O for the placement editor: build, validate, save atomically, load."""

from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from maxcine.profile import SCHEMA_DIR, ProfileError, load_room_profile

from .geometry import rect_to_quad

DEFAULT_MASK = {"dilation_px": 20.0, "feather_px": 30.0}


def default_profile(width: int, height: int) -> dict[str, Any]:
    """A starting profile: a centred TV rect (half the width, 16:9), wall = full output."""
    tv_w = width / 2.0
    rect = {
        "cx": width / 2.0,
        "cy": height / 2.0,
        "width": tv_w,
        "height": tv_w * 9 / 16,
        "rotation_deg": 0.0,
    }
    return {
        "projector_resolution": {"width": width, "height": height},
        "tv_rect": rect,
        "tv_quad": rect_to_quad(rect).tolist(),
        "wall_warp_quad": [
            [0.0, 0.0],
            [float(width), 0.0],
            [float(width), float(height)],
            [0.0, float(height)],
        ],
        "mask": dict(DEFAULT_MASK),
    }


def validate(profile: dict[str, Any]) -> None:
    """Raise ProfileError unless the profile matches schemas/room-profile.schema.json."""
    schema = json.loads((SCHEMA_DIR / "room-profile.schema.json").read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema).iter_errors(profile), key=lambda e: list(e.path))
    if errors:
        raise ProfileError(
            "; ".join(f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors)
        )


def save_profile(path: str | Path, profile: dict[str, Any]) -> None:
    """Validate, then write via a temp file in the same folder and an atomic rename.

    `tv_quad` is always written. `tv_rect` is written only if the profile still has one. Numbers are
    stored as plain floats so a save and a reload give the same profile.
    """
    out = copy.deepcopy(profile)
    if "tv_rect" in out and out["tv_rect"] is None:
        del out["tv_rect"]
    out["tv_quad"] = [[float(x), float(y)] for x, y in out["tv_quad"]]
    out["wall_warp_quad"] = [[float(x), float(y)] for x, y in out["wall_warp_quad"]]
    validate(out)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=target.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load_profile(path: str | Path) -> dict[str, Any]:
    """Load and validate a room profile; `tv_quad` is always present."""
    return load_room_profile(path)
