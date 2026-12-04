"""GL tests of the glow and edge-extension layers. They skip where no OpenGL 3.3 context exists (CI)."""

from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pytest

moderngl = pytest.importorskip("moderngl")

from maxcine.render.layers import (  # noqa: E402
    EdgeExtendLayer,
    EdgeExtendSettings,
    GlowLayer,
    GlowSettings,
    wall_light_layers,
)
from maxcine.render.layers.glow.zones import edge_ring, edge_zones, glow_image, ring_levels, tv_aspect  # noqa: E402
from maxcine.render.layers.shared.colour import srgb_to_linear  # noqa: E402
from maxcine.render.layers.shared.geometry import distance_outside  # noqa: E402
from maxcine.render.layers.shared.smoothing import ema_alpha  # noqa: E402

SIZE = (320, 180)
# A 16:9 TV, off-centre vertically, so a flip of y anywhere shows up.
QUAD = [[100.0, 40.0], [220.0, 40.0], [220.0, 107.5], [100.0, 107.5]]
LEFT, ABOVE, LEFT_MID = (97, 73), (160, 37), (85, 73)  # pixels (x, y down) outside the TV
BELOW, RIGHT = (160, 110), (223, 73)
LUMA = np.array([0.2126, 0.7152, 0.0722])


@runtime_checkable
class LayerDouble(Protocol):
    """Test double of the pinned `maxcine.render.core.layer.Layer` protocol (MC-1.5)."""

    name: str

    def setup(self, ctx: Any, size: tuple[int, int]) -> None: ...

    def render(self, ctx: Any, inputs: dict[str, Any], t: float, dt: float) -> Any: ...

    def release(self) -> None: ...


@pytest.fixture(scope="module")
def ctx():
    try:
        context = moderngl.create_standalone_context(require=330)
    except Exception as err:  # noqa: BLE001 - any failure means no usable GL here
        pytest.skip(f"no OpenGL 3.3 standalone context: {err}")
    yield context
    context.release()


def upload_rgb(ctx, array, texture=None):
    """Test double of the core's upload_rgb: row 0 is the top, stored GL-native (flipped)."""
    h, w = array.shape[:2]
    if texture is None:
        texture = ctx.texture((w, h), 3, dtype="f1", alignment=1)
        texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        texture.repeat_x = texture.repeat_y = False
    texture.write(np.ascontiguousarray(array[::-1]), alignment=1)
    return texture


def read_rgba(tex):
    w, h = tex.size
    return np.frombuffer(tex.read(), np.uint8).reshape(h, w, 4)[::-1].astype(np.float64) / 255.0


def picture(fill, size):
    """An H x W x 3 uint8 picture from fill(v, u) -> RGB, with u, v in 0..1 (v down)."""
    w, h = size
    v, u = np.mgrid[0:h, 0:w]
    return np.clip(fill((v + 0.5) / h, (u + 0.5) / w), 0, 255).astype(np.uint8)


def flat(rgb):
    return lambda v, u: np.broadcast_to(np.array(rgb, float), v.shape + (3,))


class Feed:
    """Uploads pictures as tv_small and tv_medium, and renders layers frame by frame."""

    def __init__(self, ctx, layers, size=SIZE, quad=QUAD):
        self.ctx, self.layers = ctx, layers
        for layer in layers:
            layer.setup(ctx, size)
        self.small = self.medium = None
        self.inputs = {"tv_quad_wall": quad, "tv_quad_out": quad, "render_size": size, "room_profile": {}}
        self.t = 0.0

    def show(self, fill):
        self.small = upload_rgb(self.ctx, picture(fill, (256, 144)), self.small)
        self.medium = upload_rgb(self.ctx, picture(fill, (640, 360)), self.medium)
        self.inputs["tv_small"], self.inputs["tv_medium"] = self.small, self.medium

    def frame(self, dt=1 / 60):
        self.t += dt
        return [read_rgba(layer.render(self.ctx, self.inputs, self.t, dt)) for layer in self.layers]

    def close(self):
        for layer in self.layers:
            layer.release()
        for tex in (self.small, self.medium):
            if tex is not None:
                tex.release()


def over(top, below):
    return top + below * (1.0 - top[..., 3:4])


def luminance(img, pixels):
    return np.array([srgb_to_linear(img[y, x, :3]) @ LUMA for x, y in pixels])


def instant_glow(**kw):
    return GlowLayer(GlowSettings(smoothing_ms=0, **kw))


def instant_edge(**kw):
    return EdgeExtendLayer(EdgeExtendSettings(smoothing_ms=0, **kw))


# --- contract ------------------------------------------------------------------------------------


def test_layers_satisfy_the_layer_protocol():
    assert isinstance(GlowLayer(), LayerDouble) and GlowLayer.name == "glow"
    assert isinstance(EdgeExtendLayer(), LayerDouble) and EdgeExtendLayer.name == "edge_extend"


def test_render_returns_an_rgba8_texture_of_the_render_size(ctx):
    feed = Feed(ctx, [GlowLayer(), EdgeExtendLayer()])
    feed.show(flat((200, 100, 50)))
    for layer in feed.layers:
        tex = layer.render(ctx, feed.inputs, 0.0, 1 / 60)
        assert tex.size == SIZE and tex.components == 4 and tex.dtype == "f1"
    feed.close()


def test_missing_inputs_give_transparent_black(ctx):
    feed = Feed(ctx, [GlowLayer(), EdgeExtendLayer()])
    for img in feed.frame():  # no tv_small / tv_medium yet
        assert np.count_nonzero(img) == 0
    feed.close()


def test_intensity_zero_gives_black(ctx):
    feed = Feed(ctx, [instant_glow(intensity=0.0), instant_edge(intensity=0.0)])
    feed.show(lambda v, u: np.stack([255 * u, 255 * v, 255 - 255 * u], axis=-1))
    for _ in range(5):
        imgs = feed.frame()
    for img in imgs:
        assert np.count_nonzero(img) == 0
    feed.close()


def test_release_is_safe_twice(ctx):
    for layer in (GlowLayer(), EdgeExtendLayer()):
        layer.setup(ctx, SIZE)
        layer.release()
        layer.release()


# --- the glow shader matches its CPU reference ----------------------------------------------------


def test_glow_matches_the_cpu_reference(ctx):
    fill = lambda v, u: np.stack([255 * u, 200 * (v < 0.5), 255 * (1 - u) * (v >= 0.3)], axis=-1)  # noqa: E731
    settings = GlowSettings(intensity=0.9, smoothing_ms=0, reach=0.9)
    glow = GlowLayer(settings)
    feed = Feed(ctx, [glow])
    feed.show(fill)
    (out,) = feed.frame()
    zones = edge_zones(picture(fill, (256, 144)), (0, 0, 1, 1))
    levels = ring_levels(edge_ring(zones, tv_aspect(np.array(QUAD))))
    quad = np.array(QUAD)

    # 1. The shader, drawn at half size into float16, against the reference at the same points.
    half = glow._res.half.texture
    hw, hh = half.size
    drawn = np.frombuffer(half.read(), np.float16).reshape(hh, hw, 4)[::-1].astype(np.float64)
    ys, xs = np.mgrid[0:hh, 0:hw]
    pts = np.stack([(xs + 0.5) * SIZE[0] / hw, (ys + 0.5) * SIZE[1] / hh], axis=-1)
    ref = glow_image(levels, quad, SIZE, settings, points=pts)
    # Compare the wall outside the TV. Inside (masked by the renderer) the nearest edge is a tie on
    # the diagonals, which the GPU and numpy may break differently.
    wall = distance_outside(quad, pts) > 0.5
    assert wall.sum() > 0.8 * wall.size
    assert np.abs(drawn - ref)[wall].max() <= 2e-3  # float16 storage and GPU float maths

    # 2. The upscaled output against the full-size reference: the upscale adds no offset or flip.
    ys, xs = np.mgrid[0 : SIZE[1], 0 : SIZE[0]]
    full = np.stack([xs + 0.5, ys + 0.5], axis=-1)
    ref = glow_image(levels, quad, SIZE, settings, points=full)
    wall = distance_outside(quad, full) > 2.0
    err = np.abs(out - ref)[wall]
    assert err.max() <= 4 / 255 and np.percentile(err, 99) <= 1.5 / 255
    feed.close()


# --- orientation: what is at the top of the picture lights the wall above the TV ------------------


@pytest.mark.parametrize("make", [instant_glow, instant_edge])
def test_top_of_picture_goes_above_the_tv(ctx, make):
    feed = Feed(ctx, [make()])
    feed.show(lambda v, u: np.where((v < 0.5)[..., None], [230, 20, 20], [20, 20, 230]))
    (img,) = feed.frame()
    above, below = img[ABOVE[1], ABOVE[0]], img[BELOW[1], BELOW[0]]
    assert above[0] > 3 * above[2], above
    assert below[2] > 3 * below[0], below
    feed.close()


@pytest.mark.parametrize("make", [instant_glow, instant_edge])
def test_left_of_picture_goes_left_of_the_tv(ctx, make):
    feed = Feed(ctx, [make()])
    feed.show(lambda v, u: np.where((u < 0.5)[..., None], [20, 230, 20], [230, 20, 20]))
    (img,) = feed.frame()
    left, right = img[LEFT[1], LEFT[0]], img[RIGHT[1], RIGHT[0]]
    assert left[1] > 3 * left[0], left
    assert right[0] > 3 * right[1], right
    feed.close()


def test_edge_extension_mirrors_outward(ctx):
    # A bright line just inside the top edge appears just above the TV, not far above it.
    feed = Feed(ctx, [instant_edge(blur=0.0)])
    feed.show(lambda v, u: np.where(((v > 0.02) & (v < 0.12))[..., None], [240, 240, 240], [10, 10, 10]))
    (img,) = feed.frame()
    near = luminance(img, [(160, 35)])[0]  # 5 px above the top edge (0.07 TV heights)
    far = luminance(img, [(160, 18)])[0]  # 22 px above (0.33 TV heights)
    assert near > 2 * far
    feed.close()


def test_edge_extension_never_copies_the_middle_of_the_picture(ctx):
    # A bright object in the middle of a dark picture must not appear on the wall: only the outer
    # band is stretched outward, there is no mirrored copy of the picture beside the TV. The two
    # pixels sit where a mirror image of the object would land (half a TV width / height out).
    feed = Feed(ctx, [instant_edge(blur=0.0, reach=3.0, intensity=1.0)])
    feed.show(
        lambda v, u: np.where(
            ((v > 0.3) & (v < 0.7) & (u > 0.3) & (u < 0.7))[..., None], [250, 250, 250], [10, 10, 10]
        )
    )
    (img,) = feed.frame()
    assert luminance(img, [(44, 73), (160, 12)]).max() < 0.05
    feed.close()


# --- letterbox ------------------------------------------------------------------------------------


@pytest.mark.parametrize("make", [instant_glow, instant_edge])
def test_a_top_only_bar_is_skipped(ctx, make):
    # Black bar over the top 1/6 of the frame, a red picture below it.
    feed = Feed(ctx, [make()])
    feed.show(lambda v, u: np.where((v < 1 / 6)[..., None], [0, 0, 0], [220, 40, 40]))
    (img,) = feed.frame()
    above, left = img[ABOVE[1], ABOVE[0]], img[LEFT[1], LEFT[0]]
    assert above[0] > 0.6 * left[0], (above, left)  # not the black bar mirrored onto the wall
    feed.close()


# --- the shared analyser --------------------------------------------------------------------------


def test_shared_analyser_reads_once_per_frame_and_never_goes_stale(ctx):
    glow, edge = wall_light_layers()
    feed = Feed(ctx, [glow, edge])
    feed.show(flat((100, 100, 100)))
    for _ in range(5):
        feed.frame()
    assert glow.analyser is edge.analyser and glow.analyser.reads == 5
    # A caller that repeats t (as a timing loop might) still gets a fresh read for a new frame.
    feed.show(flat((200, 10, 10)))
    glow.render(ctx, feed.inputs, feed.t, 0.0)
    assert glow.analyser.reads == 6
    assert glow.analyser.analyse(object(), {"tv_small": feed.small}).rgb[0, 0, 0] == 200
    feed.close()


class FakeCaptureFrame:
    """The fields of `maxcine.capture.CaptureFrame` that the layers read."""

    def __init__(self, fill, index):
        self.small = picture(fill, (256, 144))
        self.medium = picture(fill, (640, 360))
        self.frame_index = index
        self.timestamp_ns = 1_000_000 * index


def test_capture_frame_input_skips_the_readback_and_matches_it(ctx):
    fill = lambda v, u: np.stack([255 * u, 200 * (v < 0.5), 255 * (1 - u) * (v >= 0.3)], axis=-1)  # noqa: E731
    via_texture = Feed(ctx, [instant_glow(), instant_edge()])
    via_texture.show(fill)
    expected = via_texture.frame()
    via_texture.close()

    glow, edge = instant_glow(), instant_edge()
    edge.analyser = glow.analyser
    feed = Feed(ctx, [glow, edge])
    feed.show(fill)  # textures are still uploaded (tv_medium is sampled on the GPU)
    feed.inputs["capture_frame"] = FakeCaptureFrame(fill, 1)
    got = feed.frame()
    assert glow.analyser.reads == 0 and glow.analyser.analyses == 1
    for e, g in zip(expected, got, strict=True):
        assert np.abs(e - g).max() <= 1 / 255
    feed.close()


def test_capture_frame_alone_is_enough_for_the_glow(ctx):
    glow = instant_glow()
    feed = Feed(ctx, [glow])
    feed.inputs["capture_frame"] = FakeCaptureFrame(flat((200, 40, 40)), 1)  # no textures at all
    (img,) = feed.frame()
    assert img[LEFT[1], LEFT[0], 0] > 0.5 and glow.analyser.reads == 0
    feed.close()


def test_a_still_capture_frame_is_analysed_once(ctx):
    glow, edge = wall_light_layers()
    feed = Feed(ctx, [glow, edge])
    feed.show(flat((90, 90, 90)))
    still = FakeCaptureFrame(flat((90, 90, 90)), 7)
    feed.inputs["capture_frame"] = still
    for _ in range(6):
        feed.frame()
    assert glow.analyser.analyses == 1
    feed.inputs["capture_frame"] = FakeCaptureFrame(flat((90, 90, 90)), 8)
    feed.frame()
    assert glow.analyser.analyses == 2 and glow.analyser.reads == 0
    feed.close()


# --- done-when 2 on the GL layers: a hard cut makes no hard flash on the wall ---------------------


def quantum(levels):
    """Light per 8-bit code at the brightest level seen: the measurement's resolution."""
    v = np.clip(np.max(levels), 0, 1 - 1 / 255)
    return float(srgb_to_linear(v + 1 / 255) - srgb_to_linear(v))


def run_cut(ctx, make_layers, lo, hi, smoothing_ms, pixels, n_before=60, n_after=60):
    layers = make_layers(smoothing_ms)
    feed = Feed(ctx, layers)
    out = []
    for i in range(n_before + n_after):
        level = lo if i < n_before else hi
        feed.show(flat((level, level, level)))
        imgs = feed.frame()
        wall = imgs[0] if len(imgs) == 1 else over(imgs[1], imgs[0])
        out.append((luminance(wall, pixels), np.array([wall[y, x, :3].max() for x, y in pixels])))
    feed.close()
    return np.array([o[0] for o in out]), np.array([o[1] for o in out]), n_before


MAKERS = {
    "glow": lambda ms: [GlowLayer(GlowSettings(intensity=1.0, smoothing_ms=ms))],
    "edge_extend": lambda ms: [EdgeExtendLayer(EdgeExtendSettings(intensity=1.0, smoothing_ms=ms))],
    "both": lambda ms: list(
        wall_light_layers({"layers": {"glow": {"smoothing_ms": ms}, "edge_extend": {"smoothing_ms": ms}}})
    ),
}


@pytest.mark.parametrize("which", ["glow", "edge_extend", "both"])
@pytest.mark.parametrize("lo,hi", [(0, 255), (255, 0)])
def test_hard_cut_is_spread_over_the_smoothing_window(ctx, which, lo, hi):
    smoothing_ms, dt = 100.0, 1 / 60
    pixels = [LEFT, ABOVE, LEFT_MID]
    steady_lo = run_cut(ctx, MAKERS[which], lo, lo, 0, pixels, 1, 1)[0][-1]
    steady_hi = run_cut(ctx, MAKERS[which], hi, hi, 0, pixels, 1, 1)[0][-1]
    step = steady_hi - steady_lo
    assert np.all(np.abs(step) > 0.05), "the cut must move the wall"

    lum, enc, n0 = run_cut(ctx, MAKERS[which], lo, hi, smoothing_ms, pixels)
    q = quantum(enc) * (2 if which == "both" else 1)  # each 8-bit layer rounds once
    assert np.allclose(lum[n0 - 1], steady_lo, atol=q)
    alpha = ema_alpha(dt, smoothing_ms)
    jumps = np.abs(np.diff(lum[n0 - 1 :], axis=0))
    assert np.all(jumps <= alpha * np.abs(step) + q), (jumps.max(axis=0), alpha * np.abs(step))
    progress = (lum[n0:] - steady_lo) / step
    first_63 = np.argmax(progress >= 1 - math.exp(-1) - q / np.abs(step), axis=0)
    assert np.all((first_63 + 1) * dt >= smoothing_ms / 1000 - dt)
    assert np.all(progress[int(5 * smoothing_ms / 1000 / dt)] >= 0.99 - q / np.abs(step))


def test_structured_cut_on_the_composite_stays_between_the_two_pictures(ctx):
    # A cut between two pictures with the halves swapped: each side of the wall changes colour.
    a = lambda v, u: np.where((u < 0.5)[..., None], [230, 30, 30], [30, 30, 230])  # noqa: E731
    b = lambda v, u: np.where((u < 0.5)[..., None], [30, 30, 230], [230, 230, 30])  # noqa: E731
    pixels = [LEFT, RIGHT, ABOVE, BELOW, LEFT_MID]
    smoothing_ms, dt = 100.0, 1 / 60

    def run(first, second, ms, n_before, n_after):
        feed = Feed(
            ctx,
            list(wall_light_layers({"layers": {k: {"smoothing_ms": ms} for k in ("glow", "edge_extend")}})),
        )
        out = []
        for i in range(n_before + n_after):
            feed.show(first if i < n_before else second)
            g, e = feed.frame(dt)
            wall = over(e, g)
            out.append((luminance(wall, pixels), [wall[y, x, :3].max() for x, y in pixels]))
        feed.close()
        return np.array([o[0] for o in out]), np.array([o[1] for o in out])

    steady_a = run(a, a, 0, 1, 1)[0][-1]
    steady_b = run(b, b, 0, 1, 1)[0][-1]
    white = run_cut(ctx, MAKERS["both"], 255, 255, 0, pixels, 1, 1)[0][-1]
    lum, enc = run(a, b, smoothing_ms, 60, 60)
    q = 2 * quantum(enc)  # two 8-bit layers
    after = lum[59:]
    lo, hi = np.minimum(steady_a, steady_b), np.maximum(steady_a, steady_b)
    assert np.all(np.abs(steady_b - steady_a) > 0.02), "the cut must move every sampled pixel"
    assert np.all(after >= lo - q) and np.all(after <= hi + q), "no overshoot past either picture"
    alpha = ema_alpha(dt, smoothing_ms)
    jumps = np.abs(np.diff(after, axis=0))
    assert np.all(jumps <= alpha * white + q)
    assert np.all(jumps <= alpha * np.abs(steady_b - steady_a) * 1.1 + q)


def test_start_up_fades_in_rather_than_flashing(ctx):
    pixels = [LEFT, ABOVE]
    steady = run_cut(ctx, MAKERS["both"], 255, 255, 0, pixels, 1, 1)[0][-1]
    lum, enc, _ = run_cut(ctx, MAKERS["both"], 255, 255, 100, pixels, 0, 3)
    assert np.all(lum[0] <= ema_alpha(1 / 60, 100) * steady + 2 * quantum(enc))
