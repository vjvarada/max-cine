"""ParticlesLayer: sparse dust and bokeh on the wall, carried by the film's camera with parallax.

Built on the shared engine in `maxcine.render.particles`. Near particles (depth 1) are bigger,
brighter and move faster than far ones. Same layer protocol, inputs and texture layout as
`MotionGridLayer`; `render_cpu` is the NumPy twin for tests and headless tools.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import moderngl
import numpy as np

from maxcine.render.particles import (
    BoxEmitter,
    CameraFlow,
    CameraWind,
    Curve,
    Palette,
    ParticleSystem,
    Turbulence,
    TvFrame,
    border_fade,
)

from .config import ParticlesConfig

MAX_DT = 0.1
NEAR_ALPHA = (0.45, 1.0)  # alpha multiplier far..near
MIN_RADIUS = 1.5  # px: smaller specks draw this big, dimmed to keep their energy (no twinkle)


class ParticlesLayer:
    name = "particles"

    def __init__(self, config: ParticlesConfig | Mapping[str, Any] | None = None, seed: int = 0) -> None:
        cfg = config if isinstance(config, ParticlesConfig) else ParticlesConfig.from_dict(config)
        self.config = cfg
        self.enabled = cfg.enabled
        self.intensity = cfg.intensity
        self.seed = seed
        self.flow = CameraFlow(response_s=cfg.response_s, min_confidence=cfg.min_confidence)
        self.system: ParticleSystem | None = None
        self.size: tuple[int, int] | None = None
        self.tv: TvFrame | None = None
        self._ctx: moderngl.Context | None = None
        self._tex: moderngl.Texture | None = None
        self._fbo: moderngl.Framebuffer | None = None

    # -- protocol -------------------------------------------------------------------------------

    def setup(self, ctx: moderngl.Context | None, size: tuple[int, int]) -> None:
        """Allocate for a render target of `size` (w, h). `ctx` None sets up the CPU path only."""
        self.release()
        w, h = self.size = (int(size[0]), int(size[1]))
        self.tv = TvFrame.default(self.size)
        self.system = self._build_system(w, h)
        if ctx is None:
            return
        self._ctx = ctx
        self._tex = ctx.texture(self.size, 4, dtype="f2")
        self._fbo = ctx.framebuffer(color_attachments=[self._tex])

    def render(
        self, ctx: moderngl.Context, inputs: Mapping[str, Any], t: float, dt: float
    ) -> moderngl.Texture:
        self.advance(inputs, dt)
        return self.draw_gl(ctx)

    def release(self) -> None:
        if self.system is not None:
            self.system.release()
        for obj in (self._fbo, self._tex):
            if obj is not None:
                obj.release()
        self._fbo = self._tex = None
        self._ctx = None

    # -- simulation -----------------------------------------------------------------------------

    def _build_system(self, w: int, h: int) -> ParticleSystem:
        cfg = self.config
        px = h / 1080.0
        r_max = cfg.size_px[1] * px
        emitter = BoxEmitter(
            rect=(0.0, 0.0, float(w), float(h)),
            keep_alive=cfg.count,
            lifetime=cfg.lifetime_s,
            size=(cfg.size_px[0] * px, r_max),
            depth=(0.0, 1.0),
            size_follows_depth=True,
        )
        forces = [
            CameraWind(self.flow, parallax=cfg.parallax),
            Turbulence(strength=cfg.drift_px_s * px, scale=0.25 * h, speed=0.25, seed=self.seed),
        ]
        return ParticleSystem(
            capacity=max(cfg.count, 1),
            emitters=[emitter],
            forces=forces,
            alpha_over_life=Curve.fade(0.25, 0.3),
            palette=Palette(cfg.colors),
            bounds=(0.0, 0.0, float(w), float(h)),
            boundary="kill",
            margin=r_max + 2.0,
            softness=cfg.softness,
            min_radius=MIN_RADIUS,
            seed=self.seed,
        )

    def advance(self, inputs: Mapping[str, Any], dt: float) -> None:
        """Follow the camera and step the particles for one frame (also while disabled)."""
        if self.system is None:
            raise RuntimeError("call setup() first")
        dt = float(np.clip(dt if np.isfinite(dt) else 0.0, 0.0, MAX_DT))
        inputs = inputs or {}
        self.tv = TvFrame.from_inputs(inputs, self.size)
        self.flow.update(inputs.get("motion"), dt, self.tv)
        self.system.update(dt)

    def weights(self) -> np.ndarray:
        """Per-particle alpha: faded out near and inside the TV and at the border, brighter when near."""
        p = self.system.particles
        fade = self.tv.edge_fade(p.pos, self.config.edge_fade * self.tv.width)
        fade = fade * border_fade(p.pos, self.size, self.config.border_fade * self.size[1])
        lo, hi = NEAR_ALPHA
        return fade * (lo + (hi - lo) * p.depth)

    def _alpha(self) -> float:
        return float(np.clip(self.intensity, 0.0, 1.0)) if self.enabled else 0.0

    # -- drawing --------------------------------------------------------------------------------

    def draw_gl(self, ctx: moderngl.Context) -> moderngl.Texture:
        if self._fbo is None or ctx is not self._ctx:
            state = self.system
            self.setup(ctx, self.size)
            self.system = state  # keep the simulation across a context change
        self._fbo.use()
        self._fbo.clear(0.0, 0.0, 0.0, 0.0)
        alpha = self._alpha()
        if alpha > 0 and self.system.count:
            self.system.draw(ctx, self._fbo, alpha=alpha, weights=self.weights())
        return self._tex

    def render_cpu(self, inputs: Mapping[str, Any], t: float, dt: float) -> np.ndarray:
        """CPU twin of `render`: (H, W, 4) float32 premultiplied RGBA, row 0 at the top."""
        self.advance(inputs, dt)
        return self.draw_cpu()

    def draw_cpu(self) -> np.ndarray:
        w, h = self.size
        alpha = self._alpha()
        if alpha <= 0 or not self.system.count:
            return np.zeros((h, w, 4), np.float32)
        return self.system.rasterize(self.size, alpha=alpha, weights=self.weights())
