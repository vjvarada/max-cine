"""GL tests of the light-events layer: parity with the CPU twin (incl. orientation) and GPU cost.

Skip where no OpenGL 3.3 context exists. Run singly; the cost test is the only heavy one.
"""

from __future__ import annotations

import numpy as np
import pytest

moderngl = pytest.importorskip("moderngl")

from maxcine.render.layers.light_events import LightEventsLayer  # noqa: E402
from maxcine.render.layers.light_events.clips import iter_clip  # noqa: E402

SIZE = (320, 180)


@pytest.fixture(scope="module")
def ctx():
    try:
        context = moderngl.create_standalone_context(require=330)
    except Exception as err:  # noqa: BLE001
        pytest.skip(f"no OpenGL 3.3 context: {err}")
    yield context
    context.release()


def read(tex) -> np.ndarray:
    w, h = tex.size
    return np.frombuffer(tex.read(), np.float16).reshape(h, w, 4)[::-1].astype(np.float32)


def test_gl_matches_cpu_twin_and_orientation(ctx):
    gl, cpu = LightEventsLayer({"intensity": 1.0}), LightEventsLayer({"intensity": 1.0})
    gl.setup(ctx, SIZE)
    cpu.setup(None, SIZE)
    worst, peak = 0.0, 0.0
    for t, dt, inp in iter_clip("explosion", seconds=3.5, size=SIZE):
        inp["tv_quad_wall"] = [[100, 30], [220, 30], [220, 97.5], [100, 97.5]]  # off-centre: a flip shows
        a = read(gl.render(ctx, inp, t, dt))
        b = cpu.render_cpu(inp, t, dt)
        worst = max(worst, float(np.abs(a - b).max()))
        peak = max(peak, float(b.max()))
    assert peak > 0.3
    assert worst < 0.01
    gl.release()


def test_gpu_cost_1080p(ctx):
    size = (1920, 1080)
    layer = LightEventsLayer({"intensity": 1.0})
    layer.setup(ctx, size)
    q = ctx.query(time=True)
    ms = []
    for i, (t, dt, inp) in enumerate(iter_clip("explosion", seconds=6.0, size=size)):
        ctx.finish()
        with q:
            layer.render(ctx, inp, t, dt)
        ctx.finish()
        if i >= 60:
            ms.append(q.elapsed / 1e6)
    layer.release()
    assert np.percentile(ms, 95) < 2.0
