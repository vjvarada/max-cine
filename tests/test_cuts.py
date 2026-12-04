"""Shot-cut detector tests (MC-2.4). Done-when 1 and 2 on the synthetic set; see tools/synth_cuts.py."""

import numpy as np

from maxcine.perception.cuts import CutDetector, CutState, TransNetV2Detector
from tools.synth_cuts import Shot, ShotRenderer, evaluate

NS = 33_333_333


def _shot(seed, pan=1.0, blob=False):
    return ShotRenderer(Shot(seed, 300, pan, None, blob, np.array([0.9, 0.7, 0.5])))


def test_hard_cut_flags_on_first_frame_of_new_shot_with_no_lookahead():
    """Done-when 2 (hard cuts): the call that receives the first frame of the new shot returns is_cut."""
    a, b = _shot(1), _shot(2)
    d = CutDetector()
    ts = 10**9
    for i in range(40):
        assert not d.update(a.frame(i), ts + i * NS).is_cut
    first = ts + 40 * NS
    st = d.update(b.frame(0), first)
    assert st.is_cut
    assert st.shot_start_ns == first
    assert st.shot_id == 1
    # the next frames of the new shot are not cuts
    for i in range(1, 30):
        st = d.update(b.frame(i), first + i * NS)
        assert not st.is_cut and st.shot_id == 1


def test_cut_is_independent_of_frame_rate():
    a, b = _shot(3), _shot(4)
    d = CutDetector()
    step = 1_000_000_000 // 15
    for i in range(20):
        d.update(a.frame(i), i * step)
    assert d.update(b.frame(0), 20 * step).is_cut


def test_flash_is_not_a_cut_and_does_not_break_the_next_cut():
    a, b = _shot(5), _shot(6)
    d = CutDetector()
    for i in range(40):
        d.update(a.frame(i), i * NS)
    flash = np.clip(a.frame(40).astype(np.float32) * 1.9 + 110, 0, 255).astype(np.uint8)
    assert not d.update(flash, 40 * NS).is_cut
    assert not d.update(a.frame(41), 41 * NS).is_cut
    for i in range(42, 60):
        assert not d.update(a.frame(i), i * NS).is_cut
    assert d.update(b.frame(0), 60 * NS).is_cut


def test_fast_pan_and_brightness_ramp_are_not_cuts():
    d = CutDetector()
    pan = _shot(7, pan=6.0)
    for i in range(150):
        assert not d.update(pan.frame(i), i * NS).is_cut
    ramp = Shot(8, 150, 0.5, (0.5, 1.2), False, np.array([0.9, 0.7, 0.5]))
    r = ShotRenderer(ramp)
    d = CutDetector()
    for i in range(150):
        assert not d.update(r.frame(i), i * NS).is_cut


def test_on_cut_callback_and_state_type():
    a, b = _shot(9), _shot(10)
    got: list[CutState] = []
    d = CutDetector()
    d.on_cut.append(got.append)
    for i in range(30):
        d.update(a.frame(i), i * NS)
    d.update(b.frame(0), 30 * NS)
    assert len(got) == 1 and got[0].is_cut


def test_transnet_is_a_stub():
    try:
        TransNetV2Detector()
    except NotImplementedError:
        return
    raise AssertionError("expected NotImplementedError")


def test_f1_on_synthetic_clip_held_out_seed():
    """Done-when 1 on a 2-minute synthetic slice (the CLI runs the full 10 minutes)."""
    res = evaluate(CutDetector(), seed=11, minutes=2, verbose=False)
    assert res["f1"] >= 0.85, res
    assert res["ms_median"] < 1.0
