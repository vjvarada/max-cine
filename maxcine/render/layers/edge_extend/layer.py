"""The edge-extension layer: the TV picture's outer band stretched outward from each edge, heavily blurred.

Passes per frame, all small except the last:
1. prep: crop the active picture (inside any letterbox bars) out of `tv_medium`, box-downsample it
   to 160 x 90, decode to linear light, and blend it into the smoothed history (exponential, dt).
2. pyramid: 4 levels (160x90, 80x45, 40x23, 20x12), each one pass: a 4 x 4 grid of bilinear
   taps with Gaussian weights over the level above (a 2x box down, then a blur). The taps mirror at
   the picture edge, so each level is the blur of the mirrored picture, as the wall shows it.
3. final, at half the render size, then a bilinear upscale: map each wall pixel to TV uv, mirror
   it once about the TV edge back into the picture, sample the pyramid at a blur level that grows
   with distance, and fade with distance. Corners mirror on both axes, so they join both sides
   without a seam.

Everything after the smoothing is linear in the smoothed picture, and the falloff is applied in
linear light, so the light on the wall never jumps more in one frame than the smoothing allows.
"""

from __future__ import annotations

import time
from typing import Any

import moderngl

from maxcine.render.layers.shared.analysis import TvAnalyser
from maxcine.render.layers.shared.colour import GLSL_SRGB
from maxcine.render.layers.shared.geometry import FALLOFF_K, GLSL_GEOMETRY
from maxcine.render.layers.shared.gl import HalfRes, Pass, Target
from maxcine.render.layers.shared.quad import QuadUniforms
from maxcine.render.layers.shared.settings import EdgeExtendSettings
from maxcine.render.layers.shared.smoothing import ema_alpha

LEVELS = ((160, 90), (80, 45), (40, 23), (20, 12))
STRETCH_DEPTH = 0.5  # sampling depth into the picture, per unit of distance outside it
STRETCH_BAND = 0.10  # the deepest the wall ever samples: the outer 10% of the picture
LOD_GROWTH = 1.5  # pyramid levels added per `reach` of distance from the TV edge

PREP_FS = (
    """
#version 330
uniform sampler2D u_src;   // tv_medium, GL-native
uniform sampler2D u_prev;  // the smoothed picture so far, linear
uniform vec4 u_area;       // active picture (x0, y0, x1, y1) in TV uv, y down
uniform vec2 u_dst_size;
uniform float u_alpha;     // weight of the new frame
in vec2 v_uv;
out vec4 f_color;
"""
    + GLSL_SRGB
    + """
vec3 fetch(vec2 pic) {
    vec2 tv = mix(u_area.xy, u_area.zw, pic);
    return srgb_to_linear(texture(u_src, vec2(tv.x, 1.0 - tv.y)).rgb);
}
void main() {
    vec2 pic = vec2(v_uv.x, 1.0 - v_uv.y);
    vec2 q = 0.25 / u_dst_size;  // 4 bilinear taps = a 4 x 4 box of tv_medium texels
    vec3 c = 0.25 * (fetch(pic + vec2(-q.x, -q.y)) + fetch(pic + vec2(q.x, -q.y))
                   + fetch(pic + vec2(-q.x, q.y)) + fetch(pic + vec2(q.x, q.y)));
    vec3 prev = texture(u_prev, v_uv).rgb;
    f_color = vec4(mix(prev, c, u_alpha), 1.0);
}
"""
)

# One pass per pyramid level: 4 x 4 bilinear taps, 1 destination texel apart, Gaussian weights
# (sigma 1 destination texel). Drawn from the level above it is a 2x box down plus the blur; drawn
# from the same size (level 0) it is the blur alone.
DOWN_BLUR_FS = """
#version 330
uniform sampler2D u_src;
uniform vec2 u_texel;  // one destination texel, in uv
in vec2 v_uv;
out vec4 f_color;
const float O[4] = float[](-1.5, -0.5, 0.5, 1.5);
const float W[4] = float[](0.1784, 0.3216, 0.3216, 0.1784);  // exp(-o^2 / 2), normalised
vec2 mirror(vec2 uv) { return 1.0 - abs(1.0 - abs(uv)); }
void main() {
    vec3 c = vec3(0.0);
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 4; i++) {
            vec2 uv = mirror(v_uv + vec2(O[i], O[j]) * u_texel);
            c += texture(u_src, uv).rgb * (W[i] * W[j]);
        }
    }
    f_color = vec4(c, 1.0);
}
"""

FINAL_FS = (
    """
#version 330
uniform sampler2D u_l0;
uniform sampler2D u_l1;
uniform sampler2D u_l2;
uniform sampler2D u_l3;
uniform float u_reach;
uniform float u_intensity;
uniform float u_lod0;
uniform float u_lod_growth;
out vec4 f_color;
"""
    + GLSL_GEOMETRY
    + GLSL_SRGB
    + f"""
vec3 level(int i, vec2 st) {{
    if (i <= 0) return texture(u_l0, st).rgb;
    if (i == 1) return texture(u_l1, st).rgb;
    if (i == 2) return texture(u_l2, st).rgb;
    return texture(u_l3, st).rgb;
}}
void main() {{
    vec2 p = wall_pixel();
    vec2 uv = tv_uv(p);
    float d = distance_outside(p) / u_tv_h;
    // Stretch the picture's outer band outward (Ambilight-like), never a mirrored copy: the
    // sampling depth into the picture grows with distance but stops at a thin band, so the far
    // wall carries the edge colours, softly blurred, and no shapes from inside the picture.
    vec2 o = max(-uv, 0.0) + max(uv - 1.0, 0.0);
    vec2 depth = min(o * {STRETCH_DEPTH:.3f}, vec2({STRETCH_BAND:.3f}));
    vec2 m = mix(uv, depth, vec2(lessThan(uv, vec2(0.0))));
    m = mix(m, 1.0 - depth, vec2(greaterThan(uv, vec2(1.0))));
    m = clamp(m, 0.0, 1.0);
    vec2 st = vec2(m.x, 1.0 - m.y);  // pyramid textures are GL-native
    float lod = clamp(u_lod0 + u_lod_growth * d / u_reach, 0.0, {len(LEVELS) - 1:.1f});
    int i = int(floor(lod));
    vec3 colour = mix(level(i, st), level(min(i + 1, {len(LEVELS) - 1}), st), lod - float(i));
    float x = d / u_reach;
    float w = exp(-{FALLOFF_K:.1f} * x * x) * u_intensity;
    f_color = vec4(linear_to_srgb(colour * w), linear_to_srgb(w));
}}
"""
)


class EdgeExtendLayer:
    """A renderer layer (see `maxcine.render.core.layer.Layer`). Change `settings` at any time."""

    name = "edge_extend"

    def __init__(self, settings: EdgeExtendSettings | None = None, analyser: TvAnalyser | None = None):
        self.settings = settings or EdgeExtendSettings()
        self.analyser = analyser or TvAnalyser()
        self._ctx: moderngl.Context | None = None
        self.cpu_ms = 0.0  # last frame's CPU stage: the readback and letterbox, unless shared

    def setup(self, ctx: moderngl.Context, size: tuple[int, int]) -> None:
        self._ctx = ctx
        self.size = size
        self._res = HalfRes(ctx, size)
        # Ping-pong history in 32-bit float, so slow smoothing does not stall on rounding.
        self._hist = [Target.create(ctx, LEVELS[0], dtype="f4") for _ in range(2)]
        self._cur = 0
        self._levels = [Target.create(ctx, s, dtype="f2") for s in LEVELS]
        self._prep = Pass(ctx, PREP_FS, samplers=("u_src", "u_prev"))
        self._prep.set("u_dst_size", (float(LEVELS[0][0]), float(LEVELS[0][1])))
        self._down_blur = Pass(ctx, DOWN_BLUR_FS, samplers=("u_src",))
        self._final = Pass(ctx, FINAL_FS, samplers=("u_l0", "u_l1", "u_l2", "u_l3"))
        self._quad = QuadUniforms(self._final, size, self._res.drawn_size)

    def render(self, ctx: moderngl.Context, inputs: dict[str, Any], t: float, dt: float) -> moderngl.Texture:
        medium, quad = inputs.get("tv_medium"), inputs.get("tv_quad_wall")
        if medium is None or quad is None or not self._quad.update(quad):
            return self._res.clear()
        t0 = time.perf_counter()
        frame = self.analyser.analyse(self, inputs)
        self.cpu_ms = (time.perf_counter() - t0) * 1000.0
        if frame is None:  # no capture_frame and no tv_small yet
            return self._res.clear()
        s = self.settings.clamped()
        area = frame.area
        ctx.enable_only(moderngl.NOTHING)

        prev, nxt = self._hist[self._cur], self._hist[1 - self._cur]
        self._prep.set("u_area", area)
        self._prep.set("u_alpha", ema_alpha(dt, s.smoothing_ms))
        self._prep.draw(nxt, medium, prev.texture)
        self._cur = 1 - self._cur

        src = nxt.texture
        for level in self._levels:
            w, h = level.size
            self._down_blur.set("u_texel", (1.0 / w, 1.0 / h))
            self._down_blur.draw(level, src)
            src = level.texture

        self._final.set("u_reach", s.reach)
        self._final.set("u_intensity", s.intensity)
        self._final.set("u_lod0", 0.5 + 1.5 * s.blur)
        self._final.set("u_lod_growth", LOD_GROWTH)
        self._final.draw(self._res.half, *(lv.texture for lv in self._levels))
        return self._res.upscale()

    def release(self) -> None:
        if self._ctx is None:
            return
        for p in (self._prep, self._down_blur, self._final):
            p.release()
        for t in (*self._hist, *self._levels):
            t.release()
        self._res.release()
        self._ctx = None
