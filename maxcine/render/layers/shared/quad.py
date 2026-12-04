"""Feeds the TV quad to the uniforms of `GLSL_GEOMETRY`, recomputing only when the quad moves."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from maxcine.render.layers.shared.geometry import as_quad, mat3_bytes, orientation, tv_height, wall_to_tv_uv
from maxcine.render.layers.shared.gl import Pass


class QuadUniforms:
    def __init__(self, gl_pass: Pass, size: tuple[int, int], drawn_size: tuple[int, int] | None = None):
        """`size` is the layer's output size; `drawn_size` the target the pass draws (default: size)."""
        self._pass = gl_pass
        drawn = drawn_size or size
        self._pass.set("u_size", (float(size[0]), float(size[1])))
        self._pass.set("u_px_scale", (size[0] / drawn[0], size[1] / drawn[1]))
        self._key: tuple[float, ...] | None = None
        self._ok = False

    def update(self, quad: Sequence[Sequence[float]]) -> bool:
        """Set the uniforms for this quad. False if the quad is degenerate (nothing to draw)."""
        q = as_quad(quad)
        key = tuple(q.ravel().tolist())
        if key == self._key:
            return self._ok
        self._key = key
        try:
            h = wall_to_tv_uv(q)
        except ValueError:
            self._ok = False
            return False
        tv_h = tv_height(q)
        self._ok = bool(tv_h > 1e-6 and np.all(np.isfinite(h)))
        if self._ok:
            self._pass.set_bytes("u_wall_to_uv", mat3_bytes(h))
            self._pass.set_bytes("u_quad", q.astype("f4").tobytes())
            self._pass.set("u_orient", orientation(q))
            self._pass.set("u_tv_h", tv_h)
        return self._ok
