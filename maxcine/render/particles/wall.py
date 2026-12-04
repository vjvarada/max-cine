"""Where the TV sits in render-target space: centre, width, axes and distance from its edge.

Render-target space is pixels with the origin at the top-left and y pointing down. The TV quad
is given as 4 corners in the order TL, TR, BR, BL (the `"tv_quad_wall"` layer input).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

# With no TV quad in the inputs, assume a centred 16:9 TV this wide (fraction of the target width).
DEFAULT_TV_WIDTH_FRACTION = 0.4


def smoothstep(e0: float, e1: float, x: np.ndarray | float) -> np.ndarray:
    """GLSL smoothstep, for the NumPy reference paths (needs e0 < e1)."""
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def border_fade(pts: np.ndarray, size: tuple[int, int], fade_px: float) -> np.ndarray:
    """1 inside the render target, falling smoothly to 0 at its border over `fade_px`.

    Things that move out of frame fade out first instead of vanishing at the edge.
    """
    pts = np.asarray(pts, dtype=np.float64)
    w, h = size
    d = np.minimum(np.minimum(pts[..., 0], w - pts[..., 0]), np.minimum(pts[..., 1], h - pts[..., 1]))
    return smoothstep(0.0, max(fade_px, 1e-3), d)


@dataclass(frozen=True)
class TvFrame:
    """The TV quad in render-target pixels, with the derived centre, size, axes and edges."""

    corners: np.ndarray  # (4, 2) float64: TL, TR, BR, BL

    @classmethod
    def from_quad(cls, quad: Sequence[Sequence[float]]) -> TvFrame:
        corners = np.asarray(quad, dtype=np.float64).reshape(4, 2)
        if not np.all(np.isfinite(corners)):
            raise ValueError("tv quad has a non-finite corner")
        return cls(corners)

    @classmethod
    def default(cls, size: tuple[int, int]) -> TvFrame:
        w, h = size
        tw = DEFAULT_TV_WIDTH_FRACTION * w
        th = tw * 9.0 / 16.0
        cx, cy = w / 2.0, h / 2.0
        return cls.from_quad(
            [
                (cx - tw / 2, cy - th / 2),
                (cx + tw / 2, cy - th / 2),
                (cx + tw / 2, cy + th / 2),
                (cx - tw / 2, cy + th / 2),
            ]
        )

    @classmethod
    def from_inputs(cls, inputs: Mapping[str, Any], size: tuple[int, int]) -> TvFrame:
        """Read `inputs["tv_quad_wall"]`; fall back to the default TV when it is missing or bad."""
        quad = inputs.get("tv_quad_wall") if inputs else None
        if quad is not None:
            try:
                frame = cls.from_quad(quad)
                if frame.width > 1.0:
                    return frame
            except (ValueError, TypeError):
                pass
        return cls.default(size)

    @property
    def centre(self) -> np.ndarray:
        return self.corners.mean(axis=0)

    @property
    def width(self) -> float:
        tl, tr, br, bl = self.corners
        return float(0.5 * (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)))

    @property
    def height(self) -> float:
        tl, tr, br, bl = self.corners
        return float(0.5 * (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)))

    @property
    def ex(self) -> np.ndarray:
        """Unit vector along the TV's x axis (left to right), in render-target space."""
        tl, tr, br, bl = self.corners
        v = (tr - tl) + (br - bl)
        return v / np.linalg.norm(v)

    @property
    def ey(self) -> np.ndarray:
        """Unit vector along the TV's y axis (top to bottom), in render-target space."""
        tl, tr, br, bl = self.corners
        v = (bl - tl) + (br - tr)
        return v / np.linalg.norm(v)

    @property
    def handedness(self) -> float:
        """+1 when the TV axes have the render target's orientation, -1 when mirrored."""
        ex, ey = self.ex, self.ey
        return 1.0 if ex[0] * ey[1] - ex[1] * ey[0] >= 0 else -1.0

    def edges(self) -> np.ndarray:
        """(4, 4) rows of (ax, ay, nx, ny): a point on each edge and its outward unit normal."""
        c = self.centre
        rows = []
        for i in range(4):
            a, b = self.corners[i], self.corners[(i + 1) % 4]
            d = b - a
            n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
            if np.dot(n, c - a) > 0:
                n = -n
            rows.append([a[0], a[1], n[0], n[1]])
        return np.asarray(rows, dtype=np.float64)

    def outside_distance(self, pts: np.ndarray) -> np.ndarray:
        """Signed distance in px from the TV boundary: > 0 outside, < 0 inside.

        Exact inside and along the edges; outside a corner it is the larger edge distance.
        """
        pts = np.asarray(pts, dtype=np.float64)
        e = self.edges()
        d = (pts[..., None, 0] - e[:, 0]) * e[:, 2] + (pts[..., None, 1] - e[:, 1]) * e[:, 3]
        return d.max(axis=-1)

    def edge_fade(self, pts: np.ndarray, fade_px: float) -> np.ndarray:
        """0 inside the TV, rising smoothly to 1 at `fade_px` outside its edge."""
        return smoothstep(0.0, max(fade_px, 1e-6), self.outside_distance(pts))
