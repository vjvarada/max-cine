"""Layer settings: the `layers.glow` and `layers.edge_extend` blocks of the config, with defaults.

The defaults here must equal the `default` values in schemas/config.schema.json (a test checks).
The config's top-level `intensity` is NOT read here: the renderer's intensity stage applies it.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

from maxcine.render.layers.shared.smoothing import MAX_SMOOTHING_MS


def _clamp(v: float, lo: float, hi: float) -> float:
    return min(max(float(v), lo), hi)


@dataclass
class GlowSettings:
    enabled: bool = True  # off draws nothing (intensity 0)
    intensity: float = 0.8  # 0..1; 0 draws nothing
    smoothing_ms: float = 100.0  # 0..150; time constant of the smoothing over time
    reach: float = 0.9  # TV heights from the TV edge to where the light falls to 5%

    def clamped(self) -> GlowSettings:
        return GlowSettings(
            enabled=bool(self.enabled),
            intensity=_clamp(self.intensity, 0.0, 1.0) if self.enabled else 0.0,
            smoothing_ms=_clamp(self.smoothing_ms, 0.0, MAX_SMOOTHING_MS),
            reach=_clamp(self.reach, 1e-3, 3.0),
        )

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> GlowSettings:
        return cls(**_block(config, "glow", cls)).clamped()


@dataclass
class EdgeExtendSettings:
    enabled: bool = True
    intensity: float = 0.7
    smoothing_ms: float = 100.0
    reach: float = 0.45
    blur: float = 0.5  # 0..1: blur at the TV edge; it always grows with distance

    def clamped(self) -> EdgeExtendSettings:
        return EdgeExtendSettings(
            enabled=bool(self.enabled),
            intensity=_clamp(self.intensity, 0.0, 1.0) if self.enabled else 0.0,
            smoothing_ms=_clamp(self.smoothing_ms, 0.0, MAX_SMOOTHING_MS),
            reach=_clamp(self.reach, 1e-3, 3.0),
            blur=_clamp(self.blur, 0.0, 1.0),
        )

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> EdgeExtendSettings:
        return cls(**_block(config, "edge_extend", cls)).clamped()


def _block(config: dict[str, Any] | None, key: str, cls: type) -> dict[str, float | bool]:
    block = ((config or {}).get("layers") or {}).get(key) or {}
    names = {f.name for f in fields(cls)}
    return {k: (bool(v) if k == "enabled" else float(v)) for k, v in block.items() if k in names}
