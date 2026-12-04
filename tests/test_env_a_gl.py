"""GL tests of the MC-3.4 environments A: the shaders match their NumPy twins, orientation, flash safety.

Skipped when no OpenGL 3.3 context can be made (CI has no GPU). Headless: a standalone context, no window.
"""

import moderngl
import numpy as np
import pytest

from maxcine.perception.motion import MotionState
from maxcine.render.environments import EnvParams
from maxcine.render.environments.a import ENVIRONMENTS
from tests.test_env_a import DT, MAX_ABS_JUMP, MAX_HZ, NAMES, luminance, moving, reversals


@pytest.fixture(scope="module")
def ctx():
    try:
        context = moderngl.create_standalone_context(require=330)
    except Exception as exc:  # no driver, no display, too old: all mean "no GL here"
        pytest.skip(f"no OpenGL 3.3 context: {exc}")
    yield context
    context.release()


def read_rgba(tex) -> np.ndarray:
    w, h = tex.size
    return np.frombuffer(tex.read(), np.float16).reshape(h, w, 4)[::-1].astype(np.float32)


def make(ctx, name, size, **params):
    layer = ENVIRONMENTS[name]()
    layer.set_params(EnvParams(**params))
    layer.setup(ctx, size)
    return layer


@pytest.mark.parametrize("name", NAMES)
def test_gl_matches_numpy(ctx, name):
    layer = make(ctx, name, (480, 270), intensity=1.0, density=0.8)
    for i in range(45):
        tex = layer.render(ctx, moving(i), i * DT, DT)
    assert tex.size == (480, 270) and tex.components == 4
    gl, cpu = read_rgba(tex), layer._draw_cpu()
    assert cpu[..., 3].max() > 0
    assert np.abs(gl - cpu).max() < 3e-3  # float16 target
    assert abs(luminance(gl) - luminance(cpu)) < 2e-3 * luminance(cpu) + 1e-7
    layer.release()


@pytest.mark.parametrize("name", NAMES)
def test_gl_tv_corner_is_clear_and_top_is_top(ctx, name):
    layer = make(ctx, name, (320, 180), intensity=1.0, density=1.0)
    quad = [(0, 0), (120, 0), (120, 70), (0, 70)]
    for i in range(90):
        tex = layer.render(ctx, {"tv_quad_wall": quad}, i * DT, DT)
    a = read_rgba(tex)[..., 3]
    assert a[:60, :110].max() < 1e-3
    assert a[100:, 160:].max() > 0
    layer.release()


@pytest.mark.parametrize("density", [0.5, 1.0])
@pytest.mark.parametrize("name", NAMES)
def test_gl_luminance_steady_at_720p_full_intensity(ctx, name, density):
    layer = make(ctx, name, (1280, 720), intensity=1.0, density=density)
    lums = []
    for i in range(180):
        lums.append(luminance(read_rgba(layer.render(ctx, moving(i), i * DT, DT))))
    lums = np.asarray(lums[10:])
    assert lums.mean() > 0
    assert np.abs(np.diff(lums)).max() <= MAX_ABS_JUMP
    layer.release()


def test_gl_fog_pixels_do_not_oscillate_faster_than_3hz(ctx):
    layer = make(ctx, "fog", (320, 180), intensity=1.0, density=1.0)
    frames = [read_rgba(layer.render(ctx, moving(i), i * DT, DT))[::15, ::15, 3] for i in range(210)][10:]
    series = np.stack(frames).reshape(len(frames), -1)
    worst = max(reversals(series[:, k], 1e-5) / 2.0 / (len(series) * DT) for k in range(series.shape[1]))
    assert worst <= MAX_HZ
    layer.release()


@pytest.mark.parametrize("name", NAMES)
def test_gl_parameter_changes_ease_in_without_a_step(ctx, name):
    layer = make(ctx, name, (320, 180), density=0.0, intensity=0.0)
    for i in range(20):
        tex = layer.render(ctx, {}, i * DT, DT)
    assert read_rgba(tex)[..., 3].max() == 0.0
    layer.set_params(EnvParams(density=1.0, intensity=1.0))
    lums = [luminance(read_rgba(layer.render(ctx, moving(i), i * DT, DT))) for i in range(60)]
    assert np.abs(np.diff(lums)).max() <= max(MAX_ABS_JUMP, 0.2 * lums[-1])
    assert np.mean(lums[:5]) < 0.2 * np.mean(lums[-10:])  # barely there in the first sixth of a second
    layer.release()


@pytest.mark.parametrize("name", NAMES)
def test_gl_state_is_left_clean_and_survives_leftover_culling(ctx, name):
    layer = make(ctx, name, (160, 90), intensity=1.0, density=1.0)
    ctx.enable(moderngl.CULL_FACE | moderngl.DEPTH_TEST)
    for i in range(45):
        tex = layer.render(ctx, {"motion": MotionState(0, confidence=0.0)}, i * DT, DT)
    assert read_rgba(tex)[..., 3].max() > 0
    layer.release()
    ctx.disable(moderngl.CULL_FACE | moderngl.DEPTH_TEST)
