"""Settings of the light-events layer: `layers.light_events` in the config file."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any


@dataclass(frozen=True)
class LightEventsConfig:
    enabled: bool = True
    intensity: float = 0.3  # dim by default; the intensity policy is MC-2.7's

    def __post_init__(self) -> None:
        if not 0.0 <= self.intensity <= 1.0:
            raise ValueError("light_events.intensity must be in 0..1")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> LightEventsConfig:
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown light_events settings: {sorted(unknown)}")
        return cls(**data)
