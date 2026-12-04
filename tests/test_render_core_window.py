"""MC-1.5: the Renderer's window and render thread, on a real monitor.

Opt-in, because each test opens a full-screen window for about a second:
    MAXCINE_WINDOW_TESTS=DISPLAY2 uv run pytest tests/test_render_core_window.py
The value is the monitor selector. Without it, or without a GL 3.3 window, the tests skip.
"""

import os
import threading

import pytest

SELECTOR = os.environ.get("MAXCINE_WINDOW_TESTS")
pytestmark = pytest.mark.skipif(not SELECTOR, reason="set MAXCINE_WINDOW_TESTS=<monitor> to run")


@pytest.fixture
def renderer():
    from maxcine.render.core import Renderer, default_room_profile

    try:
        r = Renderer(SELECTOR, default_room_profile(), warmup_s=0.0)
    except Exception as err:
        pytest.skip(f"no window: {err}")
    yield r
    r.close()


def test_on_frame_false_stops_after_that_frame(renderer):
    calls = []

    def on_frame(t, dt):
        calls.append(threading.get_ident())
        return False if len(calls) == 5 else None

    stats = renderer.run(seconds=10, on_frame=on_frame)
    assert len(calls) == 5
    assert stats["frames_total"] == 5  # the fifth frame was still presented
    assert threading.get_ident() not in calls  # on_frame runs on the render thread
    # The context came back to this thread: GL work and a second run both work.
    renderer.ctx.finish()
    assert renderer.run(seconds=0.3)["frames_total"] > 5


def test_stop_from_another_thread(renderer):
    threading.Timer(0.4, renderer.stop).start()
    stats = renderer.run(seconds=10)
    assert 0 < stats["frames_total"] < 120


def test_an_error_on_the_render_thread_is_raised_by_run(renderer):
    def on_frame(t, dt):
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        renderer.run(seconds=5, on_frame=on_frame)


def test_gl_calls_from_another_thread_are_queued_to_the_render_thread(renderer):
    from maxcine.render.core import TestPatternLayer

    seen = {}

    class Probe(TestPatternLayer):
        def setup(self, ctx, size):
            seen["setup_thread"] = threading.get_ident()
            super().setup(ctx, size)

        def render(self, ctx, inputs, t, dt):
            seen["render_thread"] = threading.get_ident()
            seen["inputs"] = sorted(inputs)
            renderer.stop()
            return super().render(ctx, inputs, t, dt)

    threading.Timer(0.2, lambda: renderer.add_layer(Probe())).start()
    renderer.run(seconds=5)
    assert seen["setup_thread"] == seen["render_thread"] != threading.get_ident()
    assert {"tv_quad_out", "tv_quad_wall", "render_size", "room_profile"} <= set(seen["inputs"])


def test_input_callbacks_run_on_the_render_thread(renderer):
    import glfw

    got = []
    renderer.on_key(lambda key, action, mods: got.append((key, action, threading.get_ident())))
    renderer.on_cursor(lambda x, y: got.append(("cursor", x, y)))
    # Simulate what glfw would deliver on the window thread.
    renderer._glfw_key(renderer._window, glfw.KEY_A, 0, glfw.PRESS, 0)
    renderer._glfw_cursor(renderer._window, renderer.framebuffer_size[0] / 2, 0)
    renderer.run(seconds=0.2)
    assert got[0][:2] == (glfw.KEY_A, glfw.PRESS) and got[0][2] != threading.get_ident()
    assert got[1] == ("cursor", renderer.output_size[0] / 2, 0)


def test_escape_closes_the_window_and_still_reaches_on_key(renderer):
    import glfw

    got = []
    renderer.on_key(lambda key, action, mods: got.append((key, threading.get_ident())))
    threading.Timer(
        0.3, lambda: renderer._glfw_key(renderer._window, glfw.KEY_ESCAPE, 0, glfw.PRESS, 0)
    ).start()
    stats = renderer.run(seconds=10)
    assert stats["frames_total"] < 120  # ended by Escape, not by the 10 s limit
    assert got and got[-1][0] == glfw.KEY_ESCAPE and got[-1][1] != threading.get_ident()


def test_spout_sender_sends_the_final_frame(renderer):
    pytest.importorskip("SpoutGL")
    renderer.enable_spout("maxcine-test")
    sender, results = renderer._spout, []
    send = sender.send
    sender.send = lambda ctx, tex: results.append((send(ctx, tex), tex.size)) or results[-1][0]
    stats = renderer.run(seconds=0.5)
    assert stats["frames_total"] > 0
    assert results and all(ok for ok, _ in results)
    assert results[0][1] == renderer.output_size
    renderer.disable_spout()
