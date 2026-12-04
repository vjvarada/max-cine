"""The 180-degree output flip for a projector mounted upside down (room profile output_rotation_deg)."""

from __future__ import annotations

import numpy as np
import pytest

from maxcine.render.core.renderer import Presenter, Renderer, output_flip

W, H = 8, 6


def test_output_flip_reads_the_profile():
    assert output_flip({}) is False
    assert output_flip({"output_rotation_deg": 0}) is False
    assert output_flip({"output_rotation_deg": 180}) is True
    with pytest.raises(ValueError):
        output_flip({"output_rotation_deg": 90})


def test_mouse_position_unflips_when_the_output_is_flipped():
    from types import SimpleNamespace

    r = Renderer.__new__(Renderer)  # only the coordinate mapping, no window
    r._win_size = (1920, 1080)
    r.pipeline = SimpleNamespace(output_size=(1920, 1080))
    r._flip = False
    assert r._to_output(100.0, 50.0) == (100.0, 50.0)
    r._flip = True
    assert r._to_output(100.0, 50.0) == (1820.0, 1030.0)


@pytest.fixture(scope="module")
def ctx():
    moderngl = pytest.importorskip("moderngl")
    try:
        context = moderngl.create_standalone_context(require=330)
    except Exception as err:  # no GPU, no driver, or GL below 3.3
        pytest.skip(f"no OpenGL 3.3 context: {err}")
    yield context
    context.release()


def _present(ctx, flip: bool) -> np.ndarray:
    rng = np.random.default_rng(1)
    src = rng.integers(0, 256, size=(H, W, 4), dtype=np.uint8)
    src[..., 3] = 255
    tex = ctx.texture((W, H), 4, src.tobytes())
    tex.filter = (ctx.NEAREST, ctx.NEAREST)
    out = ctx.texture((W, H), 4)
    fbo = ctx.framebuffer(color_attachments=[out])
    p = Presenter(ctx)
    p.flip = flip
    p.present(tex, fbo, (W, H))
    got = np.frombuffer(out.read(), dtype=np.uint8).reshape(H, W, 4)
    for o in (p, fbo, out, tex):
        o.release()
    return src, got


def test_unflipped_present_is_identical(ctx):
    src, got = _present(ctx, flip=False)
    assert np.array_equal(got[..., :3], src[..., :3])


def test_flipped_present_rotates_180(ctx):
    src, got = _present(ctx, flip=True)
    assert np.array_equal(got[..., :3], src[::-1, ::-1, :3])
