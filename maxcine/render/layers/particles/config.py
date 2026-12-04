"""Settings of the camera-carried particles layer: `layers.particles` in the config file."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

_PAIRS = ("size_px", "lifetime_s", "parallax")


@dataclass(frozen=True)
class ParticlesConfig:
    enabled: bool = True
    intensity: float = 0.2  # dim by default
    count: int = 120  # live particles kept on the wall
    size_px: tuple[float, float] = (1.5, 6.0)  # radius far..near, px at 1080 lines
    lifetime_s: tuple[float, float] = (5.0, 10.0)
    parallax: tuple[float, float] = (0.35, 1.6)  # camera-motion multiplier far..near
    drift_px_s: float = 6.0  # gentle turbulence drift, px/s at 1080 lines
    softness: float = 0.6  # 0 hard disc .. 1 soft from the centre
    edge_fade: float = 0.08  # fade-in distance outside the TV edge, fraction of the TV width
    border_fade: float = 0.1  # fade-out distance inside the target's border, fraction of its height
    colors: tuple[tuple[float, float, float], ...] = ((1.0, 0.96, 0.88), (0.88, 0.94, 1.0))
    response_s: float = 0.12  # easing time constant of the camera motion, s
    min_confidence: float = 0.3  # below this the motion eases to zero

    def __post_init__(self) -> None:
        if not 0.0 <= self.intensity <= 1.0:
            raise ValueError("particles.intensity must be in 0..1")
        if self.count < 0:
            raise ValueError("particles.count must be >= 0")
        for name in _PAIRS:
            lo, hi = getattr(self, name)
            if lo > hi or lo < 0:
                raise ValueError(f"particles.{name} must be [low, high] with 0 <= low <= high")
        if self.lifetime_s[0] <= 0:
            raise ValueError("particles.lifetime_s must be positive")
        if not self.colors or any(len(c) != 3 for c in self.colors):
            raise ValueError("particles.colors must be a non-empty list of RGB triples")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ParticlesConfig:
        data = dict(data or {})
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown particles settings: {sorted(unknown)}")
        for name in _PAIRS:
            if name in data:
                data[name] = tuple(float(v) for v in data[name])
        if "colors" in data:
            data["colors"] = tuple(tuple(float(v) for v in c) for c in data["colors"])
        return cls(**data)
