"""Load and validate the config and the room profile, and convert tv_rect to tv_quad."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

SCHEMA_DIR = Path(__file__).resolve().parents[1] / "schemas"
QUAD_TOLERANCE_PX = 0.5

Point = tuple[float, float]


class ProfileError(ValueError):
    """A file does not match its schema, or its two TV forms disagree."""


def _load(path: str | Path, schema_name: str) -> dict[str, Any]:
    schema = json.loads((SCHEMA_DIR / schema_name).read_text(encoding="utf-8"))
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema).iter_errors(data), key=lambda e: list(e.path))
    if errors:
        detail = "; ".join(f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors)
        raise ProfileError(f"{path}: {detail}")
    return data


def load_config(path: str | Path) -> dict[str, Any]:
    """Load the config file and validate it against schemas/config.schema.json."""
    return _load(path, "config.schema.json")


def tv_rect_to_quad(rect: dict[str, float]) -> list[Point]:
    """Convert a tv_rect to 4 corners: top-left, top-right, bottom-right, bottom-left.

    The rotation is clockwise on screen (y points down), about the centre.
    """
    half_w, half_h = rect["width"] / 2, rect["height"] / 2
    angle = math.radians(rect["rotation_deg"])
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    corners = [(-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h)]
    return [
        (rect["cx"] + dx * cos_a - dy * sin_a, rect["cy"] + dx * sin_a + dy * cos_a)
        for dx, dy in corners
    ]


def load_room_profile(path: str | Path) -> dict[str, Any]:
    """Load the room profile, validate it, and return it with `tv_quad` always set.

    If only `tv_rect` is given, `tv_quad` is derived from it. If both are given, they must
    agree to within QUAD_TOLERANCE_PX at every corner.
    """
    profile = _load(path, "room-profile.schema.json")
    if "tv_rect" in profile:
        derived = tv_rect_to_quad(profile["tv_rect"])
        if "tv_quad" in profile:
            for given, want in zip(profile["tv_quad"], derived, strict=True):
                if math.dist(given, want) > QUAD_TOLERANCE_PX:
                    raise ProfileError(f"{path}: tv_quad and tv_rect disagree: {given} vs {want}")
        else:
            profile["tv_quad"] = [list(p) for p in derived]
    return profile
