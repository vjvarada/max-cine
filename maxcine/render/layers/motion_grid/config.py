"""Settings of the motion-grid layer: `layers.motion_grid` in the config file."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

STYLES = ("lines", "dots")


@dataclass(frozen=True)
class MotionGridConfig:
    enabled: bool = True
    intensity: float = 0.15  # dim by default (IllumiRoom: keep peripheral effects subtle)
    style: str = "lines"  # "lines" or "dots"
    spacing: float = 0.1  # lattice spacing at rest, as a fraction of the TV width
    line_width_px: float = 1.5  # line width at rest, px at 1080 lines (scaled with the target height)
    dot_radius_px: float = 2.5  # dot radius at rest, px at 1080 lines
    edge_fade: float = 0.15  # fade-in distance outside the TV edge, as a fraction of the TV width
    border_fade: float = 0.1  # fade-out distance inside the target's border, fraction of its height
    color: tuple[float, float, float] = (0.85, 0.9, 1.0)
    response_s: float = 0.12  # easing time constant of the camera motion, s
    min_confidence: float = 0.3  # below this the motion eases to zero

    def __post_init__(self) -> None:
        if self.style not in STYLES:
            raise ValueError(f"motion_grid.style must be one of {STYLES}, not {self.style!r}")
        if not 0.0 <= self.intensity <= 1.0:
            raise ValueError("motion_grid.intensity must be in 0..1")
        if self.spacing <= 0 or self.line_width_px <= 0 or self.dot_radius_px <= 0:
            raise ValueError("motion_grid spacing, line width and dot radius must be positive")
        if len(self.color) != 3:
            raise ValueError("motion_grid.color must be 3 numbers")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> MotionGridConfig:
        data = dict(data or {})
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown motion_grid settings: {sorted(unknown)}")
        if "color" in data:
            data["color"] = tuple(float(c) for c in data["color"])
        return cls(**data)
