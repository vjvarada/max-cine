"""The GPU downscale against its NumPy reference, on the WARP software rasteriser.

WARP is part of Windows (also on the CI runner, which has no usable desktop), so this exercises the real
shaders, the format handling and the readback without a screen. Synthetic images only.
"""

import sys

import numpy as np
import pytest

from maxcine.capture import MEDIUM_SIZE, SMALL_SIZE, reference_downscale

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="D3D11 is Windows only")


@pytest.fixture(scope="module")
def gpu():
    try:  # loads d3d11, dxgi and d3dcompiler_47; skip, not error, where they are missing
        from maxcine.capture import _win as w
        from maxcine.capture._gpu import GpuDownscaler

        dev, ctx, _ = w.create_device(None, warp=True)
    except OSError as e:
        pytest.skip(f"no WARP device: {e}")
    g = GpuDownscaler(dev, ctx)
    yield g
    g.close()
    ctx.release()
    dev.release()


def _close_to_reference(got, want):
    diff = np.abs(got.astype(int) - want.astype(int))
    assert diff.max() <= 1, f"max diff {diff.max()}"
    assert diff.mean() < 0.1


@pytest.mark.parametrize("shape", [(1200, 1920), (1080, 1920), (601, 1001), (100, 160)])
def test_8bit_matches_reference(gpu, shape):
    src = np.random.default_rng(sum(shape)).integers(0, 256, shape + (3,), dtype=np.uint8)
    medium, small, hdr = gpu.process_array(src)
    want_m, want_s = reference_downscale(src)
    assert not hdr
    assert medium.shape == (MEDIUM_SIZE[1], MEDIUM_SIZE[0], 3)
    assert small.shape == (SMALL_SIZE[1], SMALL_SIZE[0], 3)
    assert medium.dtype == np.uint8 and not medium.flags.writeable and not small.flags.writeable
    _close_to_reference(medium, want_m)
    _close_to_reference(small, want_s)


def test_channel_order_is_rgb(gpu):
    src = np.zeros((90, 160, 3), dtype=np.uint8)
    src[..., 0] = 255  # pure red, uploaded as BGRA like a desktop
    medium, small, _ = gpu.process_array(src)
    assert (medium == (255, 0, 0)).all() and (small == (255, 0, 0)).all()


def test_hdr_float16_matches_reference(gpu):
    src = np.random.default_rng(7).uniform(-0.2, 3.0, (600, 960, 3)).astype(np.float16)
    medium, small, hdr = gpu.process_array(src, hdr=True, hdr_scale=0.4)
    want_m, want_s = reference_downscale(src, hdr=True, hdr_scale=0.4)
    assert hdr
    _close_to_reference(medium, want_m)
    _close_to_reference(small, want_s)


def _upload(gpu, rgb, bind):
    from maxcine.capture import _win as w

    h, wd = rgb.shape[:2]
    data = np.full((h, wd, 4), 255, dtype=np.uint8)
    data[..., 0], data[..., 1], data[..., 2] = rgb[..., 2], rgb[..., 1], rgb[..., 0]
    data = np.ascontiguousarray(data)
    return gpu._texture(wd, h, w.DXGI_FORMAT_B8G8R8A8_UNORM, bind, init=(data, wd * 4), keep=False)


def test_unbindable_source_is_copied_on_the_gpu(gpu):
    src = np.random.default_rng(3).integers(0, 256, (360, 640, 3), dtype=np.uint8)
    tex = _upload(gpu, src, bind=0)  # no SHADER_RESOURCE bind flag, like some capture surfaces
    try:
        medium, small, _ = gpu.process(tex)
    finally:
        tex.release()
    want_m, want_s = reference_downscale(src)
    _close_to_reference(medium, want_m)
    _close_to_reference(small, want_s)


def test_content_size_limits_the_source_region(gpu):
    from maxcine.capture import _win as w

    src = np.random.default_rng(5).integers(0, 256, (400, 800, 3), dtype=np.uint8)
    padded = np.zeros((480, 1000, 3), dtype=np.uint8)
    padded[:400, :800] = src
    padded[400:, :] = 255  # junk outside the content, as in an oversized frame pool
    padded[:, 800:] = 255
    tex = _upload(gpu, padded, bind=w.D3D11_BIND_SHADER_RESOURCE)
    try:
        medium, small, _ = gpu.process(tex, content_size=(800, 400))
    finally:
        tex.release()
    want_m, want_s = reference_downscale(src)
    _close_to_reference(medium, want_m)
    _close_to_reference(small, want_s)


def test_repeated_frames_and_size_changes(gpu):
    rng = np.random.default_rng(11)
    for shape in [(240, 320), (480, 640), (240, 320)]:  # the row texture is rebuilt per source height
        src = rng.integers(0, 256, shape + (3,), dtype=np.uint8)
        for _ in range(3):
            medium, small, _ = gpu.process_array(src)
        want_m, want_s = reference_downscale(src)
        _close_to_reference(medium, want_m)
        _close_to_reference(small, want_s)
