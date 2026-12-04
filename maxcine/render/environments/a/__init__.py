"""Environments A (MC-3.4): rain, snow, fog, dust and falling leaves. See AGENTS.md here.

`ENVIRONMENTS` maps each stable id to its layer class, constructible with no arguments. Which one is
shown is decided elsewhere (MC-3.6).
"""

from __future__ import annotations

from .dust import DustLayer
from .fog import FogLayer
from .leaves import LeavesLayer
from .rain import RainLayer
from .snow import SnowLayer

ENVIRONMENTS: dict[str, type] = {
    "rain": RainLayer,
    "snow": SnowLayer,
    "fog": FogLayer,
    "dust": DustLayer,
    "leaves": LeavesLayer,
}

__all__ = ["ENVIRONMENTS", "DustLayer", "FogLayer", "LeavesLayer", "RainLayer", "SnowLayer"]
