"""Per-frame analysis of the small TV frame, shared by the layers: one letterbox state, one result.

Both layers need the letterbox bars, and the glow also needs the pixels. The source, in order:

1. `inputs["capture_frame"]`: the newest `maxcine.capture.CaptureFrame`. Its `.small` is already a
   numpy array, so there is no GPU readback. A frame whose `frame_index` (and `timestamp_ns`) was
   already analysed is not analysed again: a still screen costs nothing and does not advance the
   letterbox hold counter.
2. Otherwise the `tv_small` texture, read back from the GPU (tests, the preview, or a caller that
   only uploads textures). A cached result is served to each consumer at most once; when a consumer
   asks again it is a new frame, so the texture is read again. This does not rely on `t`, which a
   caller may repeat.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from maxcine.render.layers.shared.gl import read_rgb_top_down
from maxcine.render.layers.shared.letterbox import Bars, LetterboxTracker


@dataclass(frozen=True, eq=False)
class TvFrame:
    rgb: np.ndarray  # H x W x 3 uint8 sRGB, row 0 at the top
    bars: Bars
    area: tuple[float, float, float, float]  # active picture (x0, y0, x1, y1) in TV uv, y down


class TvAnalyser:
    def __init__(self, tracker: LetterboxTracker | None = None):
        self.tracker = tracker or LetterboxTracker()
        self.reads = 0  # GPU readbacks of tv_small so far
        self.analyses = 0  # frames analysed so far, from either source
        self._frame: TvFrame | None = None
        self._key: tuple | None = None
        self._served: set[int] = set()

    def analyse(self, consumer: object, inputs: dict[str, Any]) -> TvFrame | None:
        """The analysis of this frame's TV picture, or None if the inputs hold no picture."""
        capture = inputs.get("capture_frame")
        if capture is not None:
            key = ("capture", capture.frame_index, getattr(capture, "timestamp_ns", None))
            if key != self._key or self._frame is None:
                self._store(key, np.asarray(capture.small))
            return self._frame

        texture = inputs.get("tv_small")
        if texture is None:
            return None
        key = ("texture", texture.glo)
        mine = id(consumer)
        if self._frame is not None and key == self._key and mine not in self._served:
            self._served.add(mine)
            return self._frame
        self.reads += 1
        self._store(key, read_rgb_top_down(texture))
        self._served = {mine}
        return self._frame

    def _store(self, key: tuple, rgb: np.ndarray) -> None:
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"the small TV frame must be H x W x 3 uint8, got {rgb.shape} {rgb.dtype}")
        bars = self.tracker.update(rgb)
        h, w = rgb.shape[:2]
        self._frame = TvFrame(rgb, bars, bars.active_area(w, h))
        self._key = key
        self._served = set()
        self.analyses += 1
