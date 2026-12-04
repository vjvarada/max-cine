"""GL tests of the MC-2.5 layers: the shaders match their NumPy twins, orientation, steady luminance.

Skipped when no OpenGL 3.3 context can be made (CI has no GPU).
"""

import moderngl
import numpy as np
import pytest

from maxcine.perception.motion import MotionState
from maxcine.render.layers.motion_grid import MotionGridLayer
from maxcine.render.layers.particles import ParticlesLayer
from maxcine.render.particles import BoxEmitter, ParticleSystem
from tests.test_motion_layers import MAX_ABS_JUMP, MAX_REL_JUMP, luminance

DT = 1 / 30
MOTION = MotionState(0, pan_w_s=0.3, tilt_w_s=-0.1, zoom_rate=0.25, roll_rad_s=0.2, confidence=0.9)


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


LAYERS = {
    "grid_lines": lambda: MotionGridLayer(),
    "grid_dots": lambda: MotionGridLayer({"style": "dots"}),
    "particles": lambda: ParticlesLayer(seed=3),
}


@pytest.mark.parametrize("name", list(LAYERS))
def test_gl_matches_numpy(ctx, name):
    layer = LAYERS[name]()
    layer.setup(ctx, (480, 270))
    for i in range(45):
        tex = layer.render(ctx, {"motion": MOTION}, i * DT, DT)
    assert tex.size == (480, 270) and tex.components == 4
    gl, cpu = read_rgba(tex), layer.draw_cpu()
    assert cpu[..., 3].max() > 0
    assert np.abs(gl - cpu).max() < 2e-3  # float16 target
    assert abs(luminance(gl) - luminance(cpu)) < 1e-3 * luminance(cpu) + 1e-7
    layer.release()


@pytest.mark.parametrize("name", list(LAYERS))
def test_gl_orientation_top_is_top(ctx, name):
    # TV in the top-left corner: nothing may be drawn there, and the bottom-right must be lit.
    layer = LAYERS[name]()
    layer.setup(ctx, (320, 180))
    quad = [(0, 0), (120, 0), (120, 70), (0, 70)]
    for i in range(90):
        tex = layer.render(ctx, {"tv_quad_wall": quad}, i * DT, DT)
    img = read_rgba(tex)[..., 3]
    assert img[:65, :115].max() == 0
    assert img[100:, 160:].max() > 0
    layer.release()


@pytest.mark.parametrize("name", list(LAYERS))
def test_gl_luminance_steady_at_720p(ctx, name):
    layer = LAYERS[name]()
    layer.intensity = 1.0
    layer.setup(ctx, (1280, 720))
    lums = []
    for i in range(240 if name == "particles" else 120):
        st = MotionState(0, pan_w_s=0.4, zoom_rate=0.5 if (i // 40) % 2 else -0.5, confidence=0.9)
        lums.append(luminance(read_rgba(layer.render(ctx, {"motion": st}, i * DT, DT))))
    lums = np.asarray(lums[90:] if name == "particles" else lums[1:])
    jumps = np.abs(np.diff(lums))
    assert jumps.max() <= MAX_ABS_JUMP
    assert jumps.max() <= MAX_REL_JUMP * lums.mean()
    layer.release()


def test_disabled_layer_returns_a_clear_texture(ctx):
    for layer in (MotionGridLayer({"enabled": False}), ParticlesLayer({"enabled": False})):
        layer.setup(ctx, (64, 36))
        tex = layer.render(ctx, {"motion": MOTION}, 0.0, DT)
        assert tex.size == (64, 36) and not read_rgba(tex).any()
        layer.release()


def test_engine_draw_blends_over_and_keeps_target(ctx):
    tex = ctx.texture((100, 60), 4, dtype="f4")
    fbo = ctx.framebuffer(color_attachments=[tex])
    fbo.clear(0.0, 0.0, 0.0, 0.0)
    s = ParticleSystem(500, [BoxEmitter(rect=(0, 0, 100, 60), keep_alive=500, size=(2, 5))], seed=5)
    for _ in range(20):
        s.update(DT)
    s.draw(ctx, fbo, alpha=0.7)
    gl = read_rgba(tex)
    cpu = s.rasterize((100, 60), alpha=0.7)
    # Same over-compositing order as the CPU twin; float error grows a little where hundreds overlap.
    assert np.abs(gl - cpu).max() < 3e-3
    assert gl.sum() == pytest.approx(cpu.sum(), rel=1e-3)
    s.release()
    fbo.release()
    tex.release()


@pytest.mark.parametrize("name", list(LAYERS))
def test_layers_draw_with_culling_and_depth_left_on(ctx, name):
    # The y flip reverses the particle quads' winding: a caller's leftover culling must not drop them.
    layer = LAYERS[name]()
    layer.setup(ctx, (160, 90))
    for i in range(45):
        ctx.enable(moderngl.CULL_FACE | moderngl.DEPTH_TEST)
        tex = layer.render(ctx, {"motion": MOTION}, i * DT, DT)
    ctx.disable(moderngl.CULL_FACE | moderngl.DEPTH_TEST)
    assert read_rgba(tex)[..., 3].max() > 0
    layer.release()
