"""GL tests of the MC-3.5 environments: shader vs NumPy twin, orientation, 1080p flash rules, GPU budget.

Skipped when no OpenGL 3.3 context can be made (CI has no GPU). Headless: a standalone context, no window.
"""

import moderngl
import numpy as np
import pytest

from maxcine.perception.motion import MotionState
from maxcine.render.environments import EnvParams
from maxcine.render.environments.b import ENVIRONMENTS
from maxcine.render.environments.b.underwater import UnderwaterLayer
from tests.test_env_b import DT, FPS, MAX_GLOBAL_JUMP, STROBE_HZ, block_series, lum, strobe_report

PAN = MotionState(0, pan_w_s=0.3, tilt_w_s=-0.1, zoom_rate=0.25, roll_rad_s=0.2, confidence=0.9)


@pytest.fixture(scope="module")
def ctx():
    try:
        context = moderngl.create_standalone_context(require=330)
    except Exception as exc:  # no driver, no display, too old: all mean "no GL here"
        pytest.skip(f"no OpenGL 3.3 context: {exc}")
    yield context
    context.release()


def read_rgba(tex) -> np.ndarray:
    """Texture -> (H, W, 4) float32 with row 0 at the top (the CPU paths' layout)."""
    w, h = tex.size
    dtype = {"f1": np.uint8, "f2": np.float16, "f4": np.float32}[tex.dtype]
    img = np.frombuffer(tex.read(), dtype=dtype).reshape(h, w, 4)[::-1].astype(np.float32)
    return img / 255.0 if dtype is np.uint8 else img


def build(name: str, **params):
    cls = ENVIRONMENTS[name]
    if name == "underwater":  # full size, so the twin is comparable
        return UnderwaterLayer(EnvParams(**params), render_scale=1.0)
    return cls(EnvParams(**params))


@pytest.mark.parametrize("name", list(ENVIRONMENTS))
def test_gl_matches_numpy(ctx, name):
    layer = build(name, density=1.0, intensity=1.0, seed=3)
    layer.setup(ctx, (480, 270))
    for i in range(45):
        tex = layer.render(ctx, {"motion": PAN}, i * DT, DT)
    assert tex.size == (480, 270) and tex.components == 4
    gl, cpu = read_rgba(tex), layer.draw_cpu()
    assert cpu[..., 3].max() > 0
    tol = 6e-3 if name == "underwater" else 2e-3  # float16 target; the shader's sin differs a little
    assert np.abs(gl - cpu).max() < tol
    assert abs(lum(gl).mean() - lum(cpu).mean()) < 1e-3 * lum(cpu).mean() + 1e-6
    layer.release()


@pytest.mark.parametrize("name", list(ENVIRONMENTS))
def test_gl_orientation_top_is_top(ctx, name):
    """Elements near the TV-free top of the wall must land in the top rows of the texture."""
    layer = build(name, density=0.0 if name == "underwater" else 1.0, intensity=1.0)
    layer.setup(ctx, (480, 270))
    for i in range(30):
        tex = layer.render(ctx, {}, i * DT, DT)
    gl, cpu = read_rgba(tex), layer.draw_cpu()
    half = 135
    assert (gl[:half, :, 3].sum() > gl[half:, :, 3].sum()) == (
        cpu[:half, :, 3].sum() > cpu[half:, :, 3].sum()
    )
    if name == "underwater":  # light from above: the top is brighter than the bottom
        assert gl[:half, :, 3].sum() > 1.5 * gl[half:, :, 3].sum()
    layer.release()


@pytest.mark.parametrize("name", list(ENVIRONMENTS))
def test_gl_global_luminance_never_jumps_1080p(ctx, name):
    layer = build(name, density=1.0, intensity=1.0)
    layer.setup(ctx, (1920, 1080))
    means = [lum(read_rgba(layer.render(ctx, {"motion": PAN}, i * DT, DT))).mean() for i in range(2 * FPS)]
    assert max(means) > 1e-5
    assert np.abs(np.diff(means)).max() <= MAX_GLOBAL_JUMP
    layer.release()


def test_gl_underwater_has_no_strobing_region_1080p(ctx):
    layer = UnderwaterLayer(EnvParams(density=1.0, intensity=1.0))
    layer.setup(ctx, (1920, 1080))
    frames = [read_rgba(layer.render(ctx, {}, i * DT, DT)) for i in range(4 * FPS)]
    dominant, hi_share = strobe_report(block_series(frames))
    assert len(dominant) > 1000
    assert dominant.max() <= STROBE_HZ
    assert hi_share.max() <= 0.05  # smooth, slow water
    layer.release()


@pytest.mark.parametrize("name", list(ENVIRONMENTS))
def test_gl_set_params_eases_no_step(ctx, name):
    """A control layer held at intensity 1.0 runs the same simulation; the ratio is the ease itself."""
    test, control = build(name, density=1.0, intensity=0.0), build(name, density=1.0, intensity=1.0)
    for layer in (test, control):
        layer.setup(ctx, (480, 270))
    total = lambda layer: float(read_rgba(layer.render(ctx, {}, 0, DT))[..., 3].sum())  # noqa: E731
    for _ in range(10):
        total(test), total(control)
    test.set_params(EnvParams(density=1.0, intensity=1.0))
    ratio = [total(test) / total(control) for _ in range(2 * FPS)]
    p = np.concatenate([[0.0], ratio])
    assert np.abs(np.diff(p)).max() <= 0.15 and np.argmax(p >= 0.9) * DT >= 0.5 and p[-1] > 0.99
    test.release()
    control.release()


@pytest.mark.parametrize("name", list(ENVIRONMENTS))
@pytest.mark.parametrize("density", [0.5, 1.0])
def test_gpu_time_within_2ms_at_1080p(ctx, name, density):
    layer = ENVIRONMENTS[name](EnvParams(density=density, intensity=1.0))
    layer.setup(ctx, (1920, 1080))
    try:
        query = ctx.query(time=True)
    except Exception as exc:  # pragma: no cover - driver without timer queries
        pytest.skip(f"no GL timer queries: {exc}")
    p95s = []
    for _attempt in range(2):  # another process on the GPU can inflate one run; the best of two is the cost
        times = []
        for i in range(160):
            layer.advance({"motion": PAN}, 1 / 60)
            with query:
                layer.draw_gl(ctx)
            if i >= 40:
                times.append(query.elapsed / 1e6)
        p95s.append(sorted(times)[int(0.95 * (len(times) - 1))])
        if p95s[-1] <= 2.0:
            break
    layer.release()
    assert min(p95s) <= 2.0
