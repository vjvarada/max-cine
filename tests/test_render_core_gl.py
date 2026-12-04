"""MC-1.5: the GL pipeline, read back pixel by pixel. Skips when no OpenGL 3.3 context can be made
(CI's windows-latest runner has no GPU)."""

import numpy as np
import pytest

moderngl = pytest.importorskip("moderngl")

from maxcine.render.core import (  # noqa: E402
    STAGE_ORDER,
    FrameStats,
    FrameTimeOverlay,
    GLPipeline,
    PassThroughStage,
    Presenter,
    TestPatternLayer,
    apply_h,
    homography,
    invert_h,
    mask_alpha,
    rect_quad,
    upload_rgb,
)
from maxcine.render.core.glutil import RenderTarget  # noqa: E402

W, H = 320, 180
TV = [[100, 50], [220, 50], [220, 130], [100, 130]]
WARP = [[30, 20], [300, 8], [280, 170], [12, 150]]
TOL = 3 / 255


@pytest.fixture(scope="module")
def ctx():
    try:
        context = moderngl.create_standalone_context(require=330)
    except Exception as err:  # no GPU, no driver, or GL below 3.3
        pytest.skip(f"no OpenGL 3.3 context: {err}")
    yield context
    context.release()


def profile(warp=None, tv=TV, dilation=4.0, feather=8.0):
    return {
        "projector_resolution": {"width": W, "height": H},
        "tv_quad": tv,
        "wall_warp_quad": warp if warp is not None else rect_quad(W, H).tolist(),
        "mask": {"dilation_px": dilation, "feather_px": feather},
    }


def read_rgba(tex) -> np.ndarray:
    """A texture as H x W x 4 floats, top row first (y-down)."""
    w, h = tex.size
    return np.frombuffer(tex.read(), dtype=np.uint8).reshape(h, w, 4)[::-1] / 255.0


def pixel_centres(w, h):
    ys, xs = np.mgrid[0:h, 0:w]
    return np.column_stack([xs.ravel() + 0.5, ys.ravel() + 0.5])


class ImageLayer:
    """A layer that shows a fixed premultiplied RGBA float image given top row first."""

    name = "image"

    def __init__(self, image):
        self.image = np.asarray(image, dtype=np.float32)

    def setup(self, ctx, size):
        data = (np.clip(self.image, 0, 1) * 255).round().astype(np.uint8)[::-1]
        self.tex = ctx.texture(size, 4, np.ascontiguousarray(data).tobytes())

    def render(self, ctx, inputs, t, dt):
        return self.tex

    def release(self):
        self.tex.release()


def solid(rgba, size=(W, H)):
    return ImageLayer(np.broadcast_to(np.array(rgba, dtype=np.float32), (size[1], size[0], 4)))


def quadrants():
    img = np.zeros((H, W, 4), dtype=np.float32)
    img[: H // 2, : W // 2] = (1, 0, 0, 1)  # TL red
    img[: H // 2, W // 2 :] = (0, 1, 0, 1)  # TR green
    img[H // 2 :, W // 2 :] = (0, 0, 1, 1)  # BR blue
    img[H // 2 :, : W // 2] = (1, 1, 1, 1)  # BL white
    return img


def render(ctx, prof, layers, intensity=1.0, overlay=None):
    pipe = GLPipeline(ctx, prof, intensity=intensity)
    for layer in layers:
        pipe.add_layer(layer)
    if overlay is not None:
        pipe.set_overlay(overlay)
    out = pipe.render({}, 0.0, 1 / 60)
    return pipe, out


def test_upload_rgb_keeps_the_top_row_on_top_and_reuses_the_texture(ctx):
    img = np.zeros((36, 64, 3), dtype=np.uint8)
    img[:4] = (255, 0, 0)  # top rows red
    img[:, -3:] = (0, 0, 255)  # right columns blue
    tex = upload_rgb(ctx, img)
    back = np.frombuffer(tex.read(alignment=1), dtype=np.uint8).reshape(36, 64, 3)[::-1]
    assert np.array_equal(back, img)
    assert upload_rgb(ctx, img, tex) is tex
    other = upload_rgb(ctx, np.zeros((144, 256, 3), dtype=np.uint8), tex)
    assert other is not tex and other.size == (256, 144)
    with pytest.raises(ValueError):
        upload_rgb(ctx, np.zeros((4, 4, 4), dtype=np.uint8))


def test_identity_warp_masks_the_tv_with_dilation_and_outward_feather(ctx):
    _, out = render(ctx, profile(), [solid((1, 1, 1, 1))])
    got = read_rgba(out)
    want = mask_alpha(pixel_centres(W, H), TV, 4.0, 8.0).reshape(H, W)
    assert np.max(np.abs(got[..., 0] - want)) <= TOL
    # Nothing inside the dilated TV quad is lit: exactly zero.
    inside = want == 0
    assert inside.sum() > (120 + 8) * (80 + 8) * 0.9
    assert got[inside].max() == 0.0


def test_warp_puts_wall_points_where_the_homography_says(ctx):
    tv_out_of_the_way = [[150, 80], [170, 80], [170, 92], [150, 92]]
    _, out = render(
        ctx, profile(warp=WARP, tv=tv_out_of_the_way, dilation=0, feather=0), [ImageLayer(quadrants())]
    )
    got = read_rgba(out)
    h = homography(rect_quad(W, H), WARP)
    expect = {(80, 45): (1, 0, 0), (240, 45): (0, 1, 0), (240, 135): (0, 0, 1), (80, 135): (1, 1, 1)}
    for wall_pt, rgb in expect.items():
        x, y = apply_h(h, wall_pt)
        assert np.allclose(got[int(y), int(x), :3], rgb, atol=TOL), (wall_pt, (x, y))
    # Outside the warp quad the output is black.
    for x, y in [(2, 2), (318, 2), (2, 178), (318, 178)]:
        assert got[y, x].max() == 0.0


def test_mask_is_applied_in_output_space_after_the_warp(ctx):
    pipe, out = render(ctx, profile(warp=WARP), [solid((1, 1, 1, 1))])
    got = read_rgba(out)[..., 0]
    pts = pixel_centres(W, H)
    # Only judge pixels well inside the warp quad, where the warped white is a full 1.0.
    inner = mask_alpha(pts, WARP, -3.0, 0.0).reshape(H, W) == 0
    want = mask_alpha(pts, TV, 4.0, 8.0).reshape(H, W)
    assert np.max(np.abs(got[inner] - want[inner])) <= TOL
    assert got[want == 0].max() == 0.0
    # The inputs layers get: the TV in output pixels, and mapped back into wall space.
    assert np.allclose(pipe.tv_quad_out, TV)
    assert np.allclose(pipe.tv_quad_wall, apply_h(invert_h(homography(rect_quad(W, H), WARP)), TV))


def test_intensity_scales_premultiplied_colour_and_alpha(ctx):
    _, out = render(ctx, profile(), [solid((0.8, 0.4, 0.2, 1.0))], intensity=0.5)
    assert np.allclose(read_rgba(out)[5, 5], (0.4, 0.2, 0.1, 0.5), atol=TOL)


def test_layers_composite_over_in_add_order(ctx):
    _, out = render(ctx, profile(), [solid((1, 0, 0, 1)), solid((0, 0.5, 0, 0.5))])
    assert np.allclose(read_rgba(out)[5, 5], (0.5, 0.5, 0, 1), atol=TOL)


def test_empty_stack_renders_black(ctx):
    _, out = render(ctx, profile(warp=WARP), [])
    assert read_rgba(out).max() == 0.0


class SentinelFinal:
    """A final stage that records its input and outputs magenta everywhere."""

    def __init__(self, ctx):
        self.target = RenderTarget.create(ctx, (W, H))
        self.seen = None

    def run(self, src, inputs, t, dt):
        self.seen = read_rgba(src)
        self.target.fbo.use()
        self.target.fbo.clear(1.0, 0.0, 1.0, 1.0)
        return self.target.texture


def test_final_slot_runs_last_and_is_exactly_what_is_presented(ctx):
    # A white overlay over everything, including the TV: the final stage must still see it last.
    pipe = GLPipeline(ctx, profile(warp=WARP))
    pipe.add_layer(solid((0, 0, 1, 1)))
    pipe.set_overlay(solid((1, 1, 1, 1)))
    final = SentinelFinal(ctx)
    pipe.set_final_stage(final)
    frame = pipe.render({}, 0.0, 1 / 60)
    assert pipe.last_trace == list(STAGE_ORDER)
    assert np.allclose(final.seen, 1.0, atol=TOL)  # it read the overlay's output, the last thing drawn
    # Present onto a portrait screen-sized framebuffer, like the BenQ stand-in.
    screen = RenderTarget.create(ctx, (90, 160))
    Presenter(ctx).present(frame, screen.fbo, screen.size)
    shown = read_rgba(screen.texture)
    assert np.allclose(shown[..., :3], (1, 0, 1), atol=TOL)


def test_default_final_slot_is_a_pass_through(ctx):
    pipe, out = render(ctx, profile(), [solid((1, 1, 1, 1))])
    assert isinstance(pipe.stage("final"), PassThroughStage)
    # No overlay, so the overlay slot passes the mask output on, and the final slot does too.
    assert out is pipe.mask_stage._target.texture


def test_frame_time_overlay_draws_a_panel_top_left_only(ctx):
    stats = FrameStats(60.0, warmup_s=0.0)
    for i in range(120):
        stats.record(i / 60, 0.5 + (i % 7) * 0.1)
    overlay = FrameTimeOverlay(lambda: stats)
    overlay.setup(ctx, (W * 2, H * 2))
    got = read_rgba(overlay.render(ctx, {}, 1.0, 1 / 60))
    assert got[20, 20, 3] > 0.5
    assert got[-5, -5, 3] == 0.0
    panel = overlay.panel_image(stats)
    assert panel[..., :3].max() == 255  # text and graph are drawn


def test_test_pattern_is_opaque_and_red_top_left(ctx):
    layer = TestPatternLayer()
    layer.setup(ctx, (W, H))
    got = read_rgba(layer.render(ctx, {}, 0.0, 0.0))
    assert got[..., 3].min() == 1.0
    assert np.allclose(got[8, 8, :3], (1, 0, 0), atol=TOL)
    assert np.allclose(got[H - 8, W - 8, :3], (0, 0.3, 1), atol=TOL)
