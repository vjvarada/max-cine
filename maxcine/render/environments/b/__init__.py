"""Wall environments B (MC-3.5): fire, space and water. See ../base.py for the shared contract.

ENVIRONMENTS maps a stable id to a layer class, constructible with no arguments. Choosing which one to
show is MC-3.6, not here.
"""

from __future__ import annotations

from .embers import EmbersLayer
from .sparks import SparksLayer
from .stars import StarsLayer
from .underwater import UnderwaterLayer

ENVIRONMENTS: dict[str, type] = {
    "embers": EmbersLayer,
    "sparks": SparksLayer,
    "stars": StarsLayer,
    "underwater": UnderwaterLayer,
}

__all__ = ["ENVIRONMENTS", "EmbersLayer", "SparksLayer", "StarsLayer", "UnderwaterLayer"]
