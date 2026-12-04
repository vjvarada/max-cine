"""Helpers shared by the wall layers: letterbox detection, smoothing, colour, geometry and settings."""

from maxcine.render.layers.shared.letterbox import NO_BARS, Bars, LetterboxTracker, measure_bars
from maxcine.render.layers.shared.settings import EdgeExtendSettings, GlowSettings
from maxcine.render.layers.shared.smoothing import MAX_SMOOTHING_MS, Ema, ema_alpha

__all__ = [
    "MAX_SMOOTHING_MS",
    "NO_BARS",
    "Bars",
    "EdgeExtendSettings",
    "Ema",
    "GlowSettings",
    "LetterboxTracker",
    "ema_alpha",
    "measure_bars",
]
