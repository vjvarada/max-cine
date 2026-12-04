"""Per-frame analysis of the small TV frame, shared by the layers: one readback, one letterbox state.

Both layers need the letterbox bars, and the glow also needs the pixels. Sharing one analyser
reads `tv_small` back from the GPU once per frame and keeps a single, consistent letterbox state.

A cached result is served to each consumer at most once. When a consumer asks again it is a new
frame, so the analyser reads the texture again. This does not rely on `t`, which a caller may repeat.
"""

from __future__ import annotations

from dataclasses import dataclass

import moderngl
import numpy as np

from maxcine.render.layers.shared.gl import read_rgb_top_down
from maxcine.render.layers.shared.letterbox import Bars, LetterboxTracker


@dataclass(frozen=True)
class TvFrame:
    rgb: np.ndarray  # H x W x 3 uint8 sRGB, row 0 at the top
    bars: Bars
    area: tuple[float, float, float, float]  # active picture (x0, y0, x1, y1) in TV uv, y down


class TvAnalyser:
    def __init__(self, tracker: LetterboxTracker | None = None):
        self.tracker = tracker or LetterboxTracker()
        self.reads = 0  # readbacks so far, for tests and stats
        self._frame: TvFrame | None = None
        self._glo: int | None = None
        self._served: set[int] = set()

    def analyse(self, consumer: object, texture: moderngl.Texture) -> TvFrame:
        key = id(consumer)
        if self._frame is not None and key not in self._served and texture.glo == self._glo:
            self._served.add(key)
            return self._frame
        rgb = read_rgb_top_down(texture)
        self.reads += 1
        bars = self.tracker.update(rgb)
        h, w = rgb.shape[:2]
        self._frame = TvFrame(rgb, bars, bars.active_area(w, h))
        self._glo = texture.glo
        self._served = {key}
        return self._frame
