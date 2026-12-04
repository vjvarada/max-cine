"""maxcine.render.layers: content layers for the renderer's layer stack. See AGENTS.md in this folder."""

from __future__ import annotations

from typing import Any

from maxcine.render.layers.edge_extend import EdgeExtendLayer
from maxcine.render.layers.glow import GlowLayer
from maxcine.render.layers.shared import (
    NO_BARS,
    Bars,
    EdgeExtendSettings,
    GlowSettings,
    LetterboxTracker,
    ema_alpha,
    measure_bars,
)
from maxcine.render.layers.shared.analysis import TvAnalyser, TvFrame


def wall_light_layers(config: dict[str, Any] | None = None) -> tuple[GlowLayer, EdgeExtendLayer]:
    """The glow and the edge extension, sharing one analyser, with settings from the config.

    Add them to the stack in this order: the glow at the bottom, the edge extension over it.
    """
    analyser = TvAnalyser()
    return (
        GlowLayer(GlowSettings.from_config(config), analyser),
        EdgeExtendLayer(EdgeExtendSettings.from_config(config), analyser),
    )


__all__ = [
    "NO_BARS",
    "Bars",
    "EdgeExtendLayer",
    "EdgeExtendSettings",
    "GlowLayer",
    "GlowSettings",
    "LetterboxTracker",
    "TvAnalyser",
    "TvFrame",
    "ema_alpha",
    "measure_bars",
    "wall_light_layers",
]
