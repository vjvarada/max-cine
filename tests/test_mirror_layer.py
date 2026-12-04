"""The mirror layer: the TV picture copied straight onto the wall, scaled to fill it."""

from __future__ import annotations

import numpy as np
import pytest

from maxcine.render.layers.mirror import MirrorLayer, MirrorSettings, fill_scale


def test_settings_from_config():
    assert MirrorSettings.from_config({}).enabled is False
    s = MirrorSettings.from_config({"layers": {"mirror": {"enabled": True, "intensity": 2.0, "fit": "nope"}}})
    assert s.enabled is True and s.intensity == 1.0 and s.fit == "fill"


def test_fill_scale_keeps_the_shape():
    assert fill_scale((640, 360), (1920, 1080), "fill") == (1.0, 1.0)  # same shape: all of it
    sx, sy = fill_scale((640, 360), (1920, 803), "fill")  # a wider wall: crop top and bottom
    assert sx == 1.0 and sy == pytest.approx((640 / 360) / (1920 / 803))
    sx, sy = fill_scale((640, 360), (1080, 1080), "fill")  # a square wall: crop the sides
    assert sy == 1.0 and sx == pytest.approx(1.0 / (640 / 360))
    assert fill_scale((640, 360), (1080, 1080), "stretch") == (1.0, 1.0)


@pytest.fixture(scope="module")
def ctx():
    moderngl = pytest.importorskip("moderngl")
    try:
        context = moderngl.create_standalone_context(require=330)
    except Exception as err:  # no GPU, no driver, or GL below 3.3
        pytest.skip(f"no OpenGL 3.3 context: {err}")
    yield context
    context.release()


def _source(ctx):
    # GL-native (row 0 at the bottom), as upload_rgb makes it: red bottom half, blue top half.
    img = np.zeros((36, 64, 3), np.uint8)
    img[:18] = (255, 0, 0)
    img[18:] = (0, 0, 255)
    return ctx.texture((64, 36), 3, img.tobytes())


def _render(ctx, layer, src):
    layer.setup(ctx, (192, 108))
    tex = layer.render(ctx, {"tv_medium": src}, 0.0, 1 / 60)
    out = np.frombuffer(tex.read(), np.uint8).reshape(108, 192, 4)
    layer.release()
    return out


def test_mirror_copies_the_picture_upright(ctx):
    src = _source(ctx)
    out = _render(ctx, MirrorLayer(MirrorSettings(enabled=True, blur=0.0)), src)
    assert tuple(out[10, 96, :3]) == (255, 0, 0) and out[10, 96, 3] == 255  # GL row 10: the bottom
    assert tuple(out[100, 96, :3]) == (0, 0, 255)  # GL row 100: the top
    src.release()


def test_mirror_off_draws_nothing(ctx):
    src = _source(ctx)
    out = _render(ctx, MirrorLayer(MirrorSettings(enabled=False)), src)
    assert out.max() == 0
    src.release()


def test_mirror_intensity_is_premultiplied(ctx):
    src = _source(ctx)
    out = _render(ctx, MirrorLayer(MirrorSettings(enabled=True, intensity=0.5, blur=0.0)), src)
    r, a = int(out[10, 96, 0]), int(out[10, 96, 3])
    assert abs(r - 128) <= 1 and abs(a - 128) <= 1
    src.release()


def test_blur_softens_a_hard_edge(ctx):
    src = _source(ctx)  # a hard red/blue edge across the middle
    sharp = _render(ctx, MirrorLayer(MirrorSettings(enabled=True, blur=0.0)), src).astype(int)
    soft = _render(ctx, MirrorLayer(MirrorSettings(enabled=True, blur=0.5)), src).astype(int)
    col = 96
    sharp_step = np.abs(np.diff(sharp[:, col, 0])).max()
    soft_step = np.abs(np.diff(soft[:, col, 0])).max()
    assert soft_step < 0.5 * sharp_step  # the edge is spread over several rows
    r, g, b = soft[2, col, :3]
    assert r >= 245 and g <= 10 and b <= 10  # far from the edge the colour is (nearly) unchanged
    src.release()
