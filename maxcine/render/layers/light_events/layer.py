"""LightEventsLayer: lightning, explosion and fire flicker on the wall, damped by TV flashes.

Inputs (beyond the core's `tv_quad_wall` and `render_size`):
- `capture_frame`: the newest `CaptureFrame`; `.small` feeds the flash analyser and the TV look.
- `audio_features` (new key): the latest `maxcine.audio.AudioFeatures`, or absent.
- `cut_state` (new key): the latest `maxcine.perception.cuts.CutState`, or absent.

Output: premultiplied RGBA, display-encoded, alpha 0 (pure added light: over the glow it can only
brighten, never darken). All three events are smooth swells (see events.py); the wall gain from the
flash analyser (`wall_damping`) multiplies them, so a flashing TV dims the wall.
`render_cpu` is the NumPy twin of the shader.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import moderngl
import numpy as np

from maxcine.render.layers.shared.gl import FULLSCREEN_VS

from .config import LightEventsConfig
from .crossfade import CutCrossfade
from .events import COLOURS, LightEvents, tv_look
from .flash import DEFAULT_DIM, TvFlashAnalyser, wall_damping

BLOCK_DAMPING = 0.5  # no new event starts above this damping
GAIN_TAU_DOWN_S = 0.12
GAIN_TAU_UP_S = 0.8
REACH = (1.1, 0.6, 0.5)  # falloff per TV height: explosion, lightning, fire
FIRE_FREQ = (2.3, 4.1)  # spatial cycles across the wall

FRAGMENT = """
#version 330
uniform vec2 u_size;
uniform vec2 u_c;
uniform vec2 u_half;
uniform vec3 u_lv;
uniform vec2 u_ph;
uniform vec3 u_col0;
uniform vec3 u_col1;
uniform vec3 u_col2;
uniform vec3 u_reach;
uniform vec2 u_fq;
out vec4 frag;
void main() {
    vec2 p = vec2(gl_FragCoord.x, u_size.y - gl_FragCoord.y);
    float s = max(2.0 * u_half.y, 1.0);
    float d = length(max(abs(p - u_c) - u_half, 0.0)) / s;
    float yw = smoothstep(0.0, 1.0, clamp((p.y - (u_c.y + 0.5 * u_half.y)) / (0.5 * s), 0.0, 1.0));
    float n = 0.5 + 0.25 * sin(6.283185307 * u_fq.x * p.x / u_size.x + u_ph.x)
                  + 0.25 * sin(6.283185307 * u_fq.y * p.x / u_size.x + u_ph.y);
    float f0 = exp(-d * u_reach.x);
    float f1 = exp(-d * u_reach.y);
    float f2 = yw * exp(-d * u_reach.z) * n;
    vec3 rgb = u_lv.x * f0 * u_col0 + u_lv.y * f1 * u_col1 + u_lv.z * f2 * u_col2;
    frag = vec4(min(rgb, 1.0), 0.0);
}
"""


def tv_rect(inputs: Mapping[str, Any], size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Centre and half extents (x, y, pixels, y down) of the TV's bounding box in wall space."""
    quad = inputs.get("tv_quad_wall") if inputs else None
    if quad is None:
        w, h = size
        return np.array([w / 2, h * 0.4]), np.array([w * 0.2, w * 0.2 * 9 / 16])
    q = np.asarray(quad, np.float64).reshape(4, 2)
    lo, hi = q.min(axis=0), q.max(axis=0)
    return (lo + hi) / 2, np.maximum((hi - lo) / 2, 1.0)


def field_cpu(levels, size, centre, half, phase) -> np.ndarray:
    """CPU twin of the fragment shader: (H, W, 4) float32, row 0 at the top."""
    w, h = size
    ys, xs = np.mgrid[0:h, 0:w]
    px, py = xs + 0.5, ys + 0.5
    s = max(2.0 * half[1], 1.0)
    dx = np.maximum(np.abs(px - centre[0]) - half[0], 0.0)
    dy = np.maximum(np.abs(py - centre[1]) - half[1], 0.0)
    d = np.hypot(dx, dy) / s
    t = np.clip((py - (centre[1] + 0.5 * half[1])) / (0.5 * s), 0.0, 1.0)
    yw = t * t * (3.0 - 2.0 * t)
    n = (
        0.5
        + 0.25 * np.sin(2 * np.pi * FIRE_FREQ[0] * px / w + phase[0])
        + 0.25 * np.sin(2 * np.pi * FIRE_FREQ[1] * px / w + phase[1])
    )
    fields = (np.exp(-d * REACH[0]), np.exp(-d * REACH[1]), yw * np.exp(-d * REACH[2]) * n)
    rgb = sum(float(levels[i]) * fields[i][..., None] * COLOURS[i] for i in range(3))
    out = np.zeros((h, w, 4), np.float32)
    out[..., :3] = np.minimum(rgb, 1.0)
    return out


class LightEventsLayer:
    name = "light_events"

    def __init__(
        self,
        config: LightEventsConfig | Mapping[str, Any] | None = None,
        *,
        dim: float = DEFAULT_DIM,
        damping: bool = True,
    ) -> None:
        cfg = config if isinstance(config, LightEventsConfig) else LightEventsConfig.from_dict(config)
        self.config = cfg
        self.enabled = cfg.enabled
        self.intensity = cfg.intensity
        self.dim = dim
        self.use_damping = damping  # False only for reference runs in tests and tools
        self.analyser = TvFlashAnalyser()
        self.events = LightEvents()
        self.crossfade = CutCrossfade()
        self.gain = 1.0
        self.levels = np.zeros(3, np.float32)
        self.size: tuple[int, int] | None = None
        self.centre, self.half = np.zeros(2), np.ones(2)
        self._ctx: moderngl.Context | None = None
        self._prog: moderngl.Program | None = None
        self._vao: moderngl.VertexArray | None = None
        self._tex: moderngl.Texture | None = None
        self._fbo: moderngl.Framebuffer | None = None

    # -- protocol -------------------------------------------------------------------------------

    def setup(self, ctx: moderngl.Context | None, size: tuple[int, int]) -> None:
        self.release()
        self.size = (int(size[0]), int(size[1]))
        self.centre, self.half = tv_rect({}, self.size)
        if ctx is None:
            return
        self._ctx = ctx
        self._tex = ctx.texture(self.size, 4, dtype="f2")
        self._tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._fbo = ctx.framebuffer(color_attachments=[self._tex])
        self._prog = ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=FRAGMENT)
        self._vao = ctx.vertex_array(self._prog, [])
        for i in range(3):
            self._prog[f"u_col{i}"].value = tuple(float(v) for v in COLOURS[i])
        self._prog["u_reach"].value = REACH
        self._prog["u_fq"].value = FIRE_FREQ
        self._prog["u_size"].value = tuple(float(v) for v in self.size)

    def render(
        self, ctx: moderngl.Context, inputs: Mapping[str, Any], t: float, dt: float
    ) -> moderngl.Texture:
        self.advance(inputs, t, dt)
        return self.draw_gl(ctx)

    def release(self) -> None:
        for obj in (self._vao, self._prog, self._fbo, self._tex):
            if obj is not None:
                obj.release()
        self._vao = self._prog = self._fbo = self._tex = None
        self._ctx = None

    # -- simulation -----------------------------------------------------------------------------

    @property
    def alpha(self) -> float:
        return float(np.clip(self.intensity, 0.0, 1.0)) if self.enabled else 0.0

    def advance(self, inputs: Mapping[str, Any], t: float, dt: float) -> np.ndarray:
        """Step the analysers and events one frame (also while disabled). Returns the final levels."""
        if self.size is None:
            raise RuntimeError("call setup() first")
        inputs = inputs or {}
        dt = float(np.clip(dt if np.isfinite(dt) else 0.0, 0.0, 0.25))
        self.centre, self.half = tv_rect(inputs, self.size)
        frame = inputs.get("capture_frame")
        analysis = self.analyser.update(frame, t)
        damping = analysis.damping if self.use_damping else 0.0
        target = wall_damping(damping, self.dim)
        tau = GAIN_TAU_DOWN_S if target < self.gain else GAIN_TAU_UP_S
        self.gain += (target - self.gain) * (1.0 - np.exp(-dt / tau))
        look = tv_look(frame.small) if frame is not None else None
        blocked = self.use_damping and analysis.damping > BLOCK_DAMPING
        raw = self.events.update(
            inputs.get("audio_features"),
            look,
            t,
            dt,
            blocked=blocked,
            scale=1.0 - 0.5 * analysis.damping if self.use_damping else 1.0,
        )
        self.crossfade.update(inputs.get("cut_state"), dt)
        self.levels = np.asarray(self.crossfade.mix(raw * (self.gain * self.alpha)), np.float32)
        return self.levels

    # -- drawing --------------------------------------------------------------------------------

    def draw_gl(self, ctx: moderngl.Context) -> moderngl.Texture:
        if self._fbo is None or ctx is not self._ctx:
            self.setup(ctx, self.size)
        self._fbo.use()
        self._fbo.clear(0.0, 0.0, 0.0, 0.0)
        if float(self.levels.max()) > 0.0:
            ctx.disable(moderngl.BLEND)
            prog = self._prog
            prog["u_c"].value = (float(self.centre[0]), float(self.centre[1]))
            prog["u_half"].value = (float(self.half[0]), float(self.half[1]))
            prog["u_lv"].value = tuple(float(v) for v in self.levels)
            prog["u_ph"].value = self.events.fire_phase
            self._vao.render(moderngl.TRIANGLES, vertices=3)
        return self._tex

    def render_cpu(self, inputs: Mapping[str, Any], t: float, dt: float) -> np.ndarray:
        """CPU twin of `render`: (H, W, 4) float32 premultiplied RGBA, row 0 at the top."""
        self.advance(inputs, t, dt)
        return self.draw_cpu()

    def draw_cpu(self) -> np.ndarray:
        w, h = self.size
        if float(self.levels.max()) <= 0.0:
            return np.zeros((h, w, 4), np.float32)
        return field_cpu(self.levels, self.size, self.centre, self.half, self.events.fire_phase)


def light_events_layer(config: Mapping[str, Any] | None = None) -> LightEventsLayer:
    """The layer with settings from the full config (`layers.light_events`), like `wall_light_layers`.

    Add it above the glow layers; it needs the `audio_features` and `cut_state` inputs set on the
    renderer (both optional).
    """
    block = ((config or {}).get("layers") or {}).get("light_events")
    return LightEventsLayer(LightEventsConfig.from_dict(block))
