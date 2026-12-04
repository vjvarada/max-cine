"""ParticleSystem: NumPy simulation, GPU drawing, and a CPU rasteriser for tests and headless tools."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np

from .curves import Curve, Palette
from .emitters import Emitter
from .forces import Force
from .state import Particles
from .wall import smoothstep

if TYPE_CHECKING:
    import moderngl

Boundary = Literal["kill", "wrap", "none"]


class ParticleSystem:
    """A pool of particles with emitters, standing forces, over-life curves and a palette.

    Per frame: `update(dt, forces)` then `draw(ctx, target)` (GPU) or `rasterize(size)` (CPU).
    `bounds` is (x0, y0, x1, y1) in render-target px; with `boundary="kill"` a particle dies once it
    is `margin` px outside, with "wrap" it re-enters on the opposite side.
    """

    def __init__(
        self,
        capacity: int,
        emitters: Sequence[Emitter] = (),
        forces: Sequence[Force] = (),
        *,
        size_over_life: Curve | None = None,
        alpha_over_life: Curve | None = None,
        palette: Palette | None = None,
        bounds: tuple[float, float, float, float] | None = None,
        boundary: Boundary = "kill",
        margin: float = 0.0,
        softness: float = 0.5,
        min_radius: float = 1.0,
        seed: int = 0,
    ) -> None:
        self.particles = Particles(capacity)
        self.emitters = list(emitters)
        self.forces = list(forces)
        self.size_over_life = size_over_life or Curve.constant(1.0)
        self.alpha_over_life = alpha_over_life or Curve.fade()
        self.palette = palette or Palette.white()
        self.bounds = bounds
        self.boundary = boundary
        self.margin = margin
        self.softness = softness  # 0 = hard disc edge, 1 = soft from the centre
        self.min_radius = min_radius  # smaller particles draw at this radius, dimmed to keep their energy
        self.rng = np.random.default_rng(seed)
        self.time = 0.0
        self._gl = None

    @property
    def count(self) -> int:
        return self.particles.n

    def update(self, dt: float, forces: Iterable[Force] = ()) -> None:
        """Age, apply the standing forces then `forces`, integrate, apply bounds, then emit."""
        dt = max(float(dt), 0.0)
        p = self.particles
        self.time += dt
        if p.n:
            p.age[:] += dt
            p.keep(p.age < p.life)
        for f in (*self.forces, *forces):
            if p.n:
                f.apply(p, dt, self.time)
        if p.n:
            p.pos[:] += p.vel * dt
            self._apply_bounds()
        for e in self.emitters:
            n = e.count(dt, p.n)
            if n > 0:
                n = min(n, p.capacity - p.n)
                if n > 0:
                    p.append(e.spawn(self.rng, n, self.palette))

    def prewarm(self, seconds: float, step: float = 1 / 30) -> None:
        """Run the standing forces for `seconds`, so the system starts in its steady state."""
        for _ in range(max(int(seconds / step), 0)):
            self.update(step)

    def _apply_bounds(self) -> None:
        if self.bounds is None or self.boundary == "none":
            return
        p = self.particles
        x0, y0, x1, y1 = self.bounds
        m = self.margin
        if self.boundary == "wrap":
            lo = np.array([x0 - m, y0 - m], np.float32)
            span = np.array([x1 - x0 + 2 * m, y1 - y0 + 2 * m], np.float32)
            p.pos[:] = lo + np.mod(p.pos - lo, span)
        else:
            x, y = p.pos[:, 0], p.pos[:, 1]
            p.keep((x >= x0 - m) & (x <= x1 + m) & (y >= y0 - m) & (y <= y1 + m))

    def render_data(self, alpha: float = 1.0, weights: np.ndarray | None = None) -> np.ndarray:
        """(n, 7) float32 rows of x, y, radius, r, g, b, a (straight alpha), as drawn this frame.

        `weights` is an optional per-particle alpha multiplier (n,), for example a mask a layer
        computes. Radii below `min_radius` are raised to it and their alpha lowered by the area
        ratio, so tiny particles do not twinkle as they cross pixels.
        """
        p = self.particles
        n = p.n
        out = np.empty((n, 7), np.float32)
        if n == 0:
            return out
        x = p.age / p.life
        radius = p.size * self.size_over_life(x)
        a = self.alpha_over_life(x) * alpha
        if weights is not None:
            a = a * np.asarray(weights, dtype=np.float64)
        r = np.maximum(radius, self.min_radius)
        a = a * np.square(np.maximum(radius, 0.0) / r)
        out[:, 0:2] = p.pos
        out[:, 2] = r
        out[:, 3:6] = p.color
        out[:, 6] = np.clip(a, 0.0, 1.0)
        return out

    def draw(
        self,
        ctx: moderngl.Context,
        target: moderngl.Framebuffer,
        alpha: float = 1.0,
        weights: np.ndarray | None = None,
    ) -> None:
        """Draw the particles over `target` (premultiplied over). Does not clear it."""
        from .gl import ParticleRenderer

        if self._gl is None or self._gl.ctx is not ctx:
            self.release()
            self._gl = ParticleRenderer(ctx, self.particles.capacity)
        self._gl.draw(target, self.render_data(alpha, weights), self.softness)

    def rasterize(
        self,
        size: tuple[int, int],
        alpha: float = 1.0,
        weights: np.ndarray | None = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """CPU reference of `draw`: (H, W, 4) float32 premultiplied RGBA, row 0 at the top."""
        w, h = size
        img = np.zeros((h, w, 4), np.float32) if out is None else out
        soft = float(np.clip(self.softness, 0.01, 1.0))
        for x, y, r, cr, cg, cb, a in self.render_data(alpha, weights):
            if a <= 0:
                continue
            xa, xb = max(int(np.floor(x - r)), 0), min(int(np.ceil(x + r)) + 1, w)
            ya, yb = max(int(np.floor(y - r)), 0), min(int(np.ceil(y + r)) + 1, h)
            if xa >= xb or ya >= yb:
                continue
            gx = (np.arange(xa, xb) + 0.5 - x) / r
            gy = (np.arange(ya, yb) + 0.5 - y) / r
            d = np.hypot(gx[None, :], gy[:, None])
            cov = (a * (1.0 - smoothstep(1.0 - soft, 1.0, d)) * (d <= 1.0)).astype(np.float32)
            src = np.stack([cr * cov, cg * cov, cb * cov, cov], axis=-1)
            patch = img[ya:yb, xa:xb]
            patch[:] = src + patch * (1.0 - cov[..., None])
        return img

    def release(self) -> None:
        if self._gl is not None:
            self._gl.release()
            self._gl = None
