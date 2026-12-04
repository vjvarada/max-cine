"""Manual placement: TV corners, wall corners, TV mask, and the room profile that stores them."""

from .editor import PlacementEditor
from .geometry import (
    apply_homography,
    clamp_points,
    clamp_rect,
    corner_pin_matrix,
    homography,
    percent_to_rect,
    quad_to_rect,
    rect_to_percent,
    rect_to_quad,
    tv_mask,
)
from .overlay import PlacementOverlay
from .profile_io import default_profile, load_profile, save_profile, validate

__all__ = [
    "PlacementEditor",
    "PlacementOverlay",
    "apply_homography",
    "clamp_points",
    "clamp_rect",
    "corner_pin_matrix",
    "default_profile",
    "homography",
    "load_profile",
    "percent_to_rect",
    "quad_to_rect",
    "rect_to_percent",
    "rect_to_quad",
    "save_profile",
    "tv_mask",
    "validate",
]
