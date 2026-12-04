import time

import numpy as np
import pytest

from maxcine.perception.motion import GRID_COLS, GRID_ROWS, MotionAnalyzer
from tests.synth_motion import clip

DT_NS = 33_333_333  # 30 Hz


def run(frames, an=None):
    an = an or MotionAnalyzer()
    st = None
    for i, f in enumerate(frames):
        st = an.update(f, 1_000_000_000 + i * DT_NS)
    return st


# 16 labelled pan clips: (vx, vy px/frame at 256 wide, seed). Label = dominant axis direction.
PAN_CLIPS = [
    (v * dx, v * dy, seed)
    for seed, (dx, dy, v) in enumerate(
        [(1, 0, 2), (-1, 0, 2), (1, 0, 5), (-1, 0, 5), (0, 1, 2), (0, -1, 2), (0, 1, 5), (0, -1, 5),
         (1, 0, 1), (-1, 0, 1), (1, 1, 3), (-1, -1, 3), (1, -1, 3), (-1, 1, 3), (1, 0, 8), (-1, 0, 8)]
    )
]


def label(vx, vy):
    # Camera convention: pan right > 0; tilt up > 0 (so a camera moving down, vy > 0, is tilt < 0).
    return ("x", np.sign(vx)) if abs(vx) >= abs(vy) else ("y", -np.sign(vy))


def test_pan_direction_score():
    ok = 0
    for vx, vy, seed in PAN_CLIPS:
        st = run(clip("pan", vx, vy, seed=seed))
        axis, sign = label(vx, vy)
        got = st.pan_w_s if axis == "x" else st.tilt_w_s
        ok += int(np.sign(got) == sign)
    print(f"pan direction score: {ok}/{len(PAN_CLIPS)}")
    assert ok >= int(0.9 * len(PAN_CLIPS))


def test_pan_magnitude_and_units():
    st = run(clip("pan", 3.0, 0.0, seed=3))
    expected = 3.0 / 256 * 30  # frame widths per second
    assert st.pan_w_s == pytest.approx(expected, rel=0.15)
    assert abs(st.tilt_w_s) < 0.1 * expected
    assert st.confidence > 0.5


def test_zoom_in_and_out():
    zin = run(clip("zoom", rate=0.01, seed=5))
    zout = run(clip("zoom", rate=-0.01, seed=5))
    assert zin.zoom_rate == pytest.approx(0.3, rel=0.25)
    assert zout.zoom_rate == pytest.approx(-0.3, rel=0.25)
    assert abs(zin.pan_w_s) < 0.05 and abs(zin.roll_rad_s) < 0.1


def test_roll_sign():
    cw = run(clip("roll", rate=0.01, seed=6))
    ccw = run(clip("roll", rate=-0.01, seed=6))
    assert cw.roll_rad_s == pytest.approx(0.3, rel=0.25)
    assert ccw.roll_rad_s == pytest.approx(-0.3, rel=0.25)


def test_distractor_shows_in_periphery_not_camera():
    st = run(clip("pan", 3.0, 0.0, seed=7))
    assert st.periphery.shape == (GRID_ROWS, GRID_COLS, 2)
    mag = np.hypot(st.periphery[..., 0], st.periphery[..., 1])
    assert mag[:2, :3].max() > 3 * np.median(mag)  # distractor sits top-left


def test_callbacks_first_frame_and_reset():
    an = MotionAnalyzer()
    seen = []
    an.on_update.append(seen.append)
    frames = list(clip("pan", 3.0, 0.0, n=3))
    first = an.update(frames[0], 0)
    assert first.confidence == 0.0 and first.pan_w_s == 0.0
    an.update(frames[1], DT_NS)
    an.reset()
    assert an.update(frames[2], 2 * DT_NS).confidence == 0.0
    assert len(seen) == 3


def test_no_texture_gives_low_or_no_motion():
    flat = np.full((144, 256, 3), 128, np.uint8)
    an = MotionAnalyzer()
    an.update(flat, 0)
    st = an.update(flat, DT_NS)
    assert abs(st.pan_w_s) < 1e-3 and abs(st.zoom_rate) < 1e-3


def test_cpu_budget_small():
    frames = list(clip("pan", 3.0, 0.0, n=40))
    an = MotionAnalyzer()
    for i, f in enumerate(frames[:5]):
        an.update(f, i * DT_NS)
    t = time.perf_counter()
    for i, f in enumerate(frames[5:], 5):
        an.update(f, i * DT_NS)
    ms = (time.perf_counter() - t) / 35 * 1000
    print(f"small: {ms:.2f} ms/frame")
    assert ms < 15  # loose CI guard; the 5 ms target is measured by tools/motion_bench.py
