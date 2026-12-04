"""MC-1.5: the stage order, the final-stage slot, monitor selection and frame stats. No GL needed."""

from dataclasses import dataclass

import numpy as np
import pytest

from maxcine.render.core import FINAL_SLOT, STAGE_ORDER, FrameStats, MonitorError, MonitorInfo, Pipeline
from maxcine.render.core.renderer import select_monitor
from maxcine.render.core.stats import dropped_frames, dropped_strict


class Recorder:
    """A fake stage: logs its call and wraps its input, so the output shows the whole chain."""

    def __init__(self, name, log):
        self.name, self.log = name, log

    def run(self, src, inputs, t, dt):
        self.log.append(self.name)
        return (self.name, src)


def fake_pipeline(order=STAGE_ORDER):
    log = []
    return Pipeline({name: Recorder(name, log) for name in order}), log


def test_stage_order_is_the_contract_order():
    assert STAGE_ORDER == ("layers", "intensity", "warp", "mask", "overlay", "final")
    assert FINAL_SLOT == "final" == STAGE_ORDER[-1]


def test_final_slot_runs_last_and_its_output_is_the_frame():
    pipe, log = fake_pipeline()
    out = pipe.render({}, 0.0, 1 / 60)
    assert log == list(STAGE_ORDER)
    assert log[-1] == "final"
    assert pipe.last_trace == list(STAGE_ORDER)
    # The returned frame is the final stage's output, and the final stage read the overlay's output.
    assert out[0] == "final"
    assert out[1][0] == "overlay"


def test_slot_order_does_not_depend_on_the_order_stages_are_given():
    pipe, log = fake_pipeline(order=tuple(reversed(STAGE_ORDER)))
    pipe.render({}, 0.0, 0.0)
    assert log == list(STAGE_ORDER)


def test_a_replacement_final_stage_still_runs_last():
    pipe, log = fake_pipeline()
    sentinel = object()

    class Limiter:
        def run(self, src, inputs, t, dt):
            log.append("limiter")
            assert src[0] == "overlay"
            return sentinel

    pipe.set_final_stage(Limiter())
    assert pipe.render({}, 0.0, 0.0) is sentinel
    assert log[-1] == "limiter"
    assert log == [*STAGE_ORDER[:-1], "limiter"]


def test_replacing_any_other_slot_keeps_final_last():
    pipe, log = fake_pipeline()
    pipe.set_stage("overlay", Recorder("my_overlay", log))
    pipe.render({}, 0.0, 0.0)
    assert log[-1] == "final"


def test_slots_cannot_be_added_or_missing():
    log = []
    with pytest.raises(ValueError):
        Pipeline({name: Recorder(name, log) for name in STAGE_ORDER[:-1]})
    with pytest.raises(ValueError):
        Pipeline({**{name: Recorder(name, log) for name in STAGE_ORDER}, "after_final": Recorder("x", log)})
    pipe, _ = fake_pipeline()
    with pytest.raises(KeyError):
        pipe.set_stage("after_final", Recorder("x", log))


# --- monitor selection --------------------------------------------------------------------------

MONITORS = [
    MonitorInfo(0, "Generic PnP Monitor", "\\\\.\\DISPLAY1", 0, 0, 3840, 2400, 60.0),
    MonitorInfo(1, "Generic PnP Monitor", "\\\\.\\DISPLAY2", 3840, 0, 1080, 1920, 60.0),
    MonitorInfo(2, "BenQ G2420HD", "\\\\.\\DISPLAY3", -1920, 0, 1920, 1080, 60.0),
]


@dataclass
class FakeOutput:  # the shape of maxcine.displays.Output that the selector uses
    device_name: str
    bounds: tuple


@pytest.mark.parametrize(
    "selector, index",
    [
        (1, 1),
        ("1", 1),
        ("\\\\.\\DISPLAY2", 1),
        ("display2", 1),
        ((3840, 0, 1080, 1920), 1),
        ("3840,0,1080,1920", 1),
        ("-1920, 0, 1920, 1080", 2),
        ("BenQ G2420HD", 2),
        (FakeOutput("\\\\.\\DISPLAY2", (3840, 0, 1080, 1920)), 1),
        (FakeOutput("\\\\.\\DISPLAY9", (3840, 0, 1080, 1920)), 1),  # falls back to the bounds
    ],
)
def test_select_monitor(selector, index):
    assert select_monitor(selector, MONITORS).index == index


@pytest.mark.parametrize("selector", ["Generic PnP Monitor", 7, "DISPLAY9", (1, 2, 3, 4), True, 2.5])
def test_select_monitor_refuses_ambiguous_or_unknown(selector):
    with pytest.raises(MonitorError):
        select_monitor(selector, MONITORS)


def test_select_monitor_accepts_a_real_displays_output():
    displays = pytest.importorskip("maxcine.displays")
    out = displays.Output(
        device_name="\\\\.\\DISPLAY2",
        edid_name="BenQ G2420HD",
        manufacturer="BNQ",
        connector="hdmi",
        adapter_luid="0:1",
        adapter_name="Intel",
        bounds=(3840, 0, 1080, 1920),
        native_resolution=(1920, 1080),
        refresh_hz=60.0,
        rotation=90,
        dpi_scale=1.0,
        scaled_bounds=(3840, 0, 1080, 1920),
    )
    assert select_monitor(out, MONITORS).index == 1


# --- frame stats --------------------------------------------------------------------------------

P = 1 / 60


def run_stats(intervals, warmup_s=0.0, cpu_ms=1.0):
    stats = FrameStats(60.0, warmup_s=warmup_s)
    t = 100.0
    stats.record(t, cpu_ms)
    for iv in intervals:
        t += iv
        stats.record(t, cpu_ms)
    return stats


def test_steady_vsync_has_no_drops():
    s = run_stats([P] * 600).summary()
    assert s["dropped"] == 0 and s["late_intervals"] == 0 and s["vblank_deficit"] == 0
    assert s["measured_hz"] == pytest.approx(60.0, abs=1e-3)
    assert s["frames"] == 601


def test_one_missed_vblank_counts_once_and_two_count_twice():
    s = run_stats([P] * 100 + [2 * P] + [P] * 100 + [3 * P] + [P] * 10).summary()
    assert s["dropped"] == 3
    assert s["dropped_strict"] == 3
    assert s["late_intervals"] == 2
    assert s["vblank_deficit"] == 3


def test_a_hitch_the_swap_queue_absorbs_is_not_a_drop():
    # Measured on the BenQ: a 35 ms stall in poll_events, then the queued swaps return early.
    hitch = [35.4e-3, 4.8e-3, 9.8e-3]
    s = run_stats([P] * 100 + hitch + [P] * 100).summary()
    assert sum(hitch) == pytest.approx(3 * P, abs=1e-3)
    assert s["late_intervals"] == 1
    assert s["dropped_strict"] == 1
    assert s["dropped"] == 0
    assert s["vblank_deficit"] == 0


def test_a_long_stall_drops_what_the_queue_cannot_cover():
    # A 74 ms stall (4.4 periods); the queue refills with 2 early swaps: 2 vblanks show no new frame.
    stall = [74.1e-3, 1e-3, 1e-3]
    s = run_stats([P] * 100 + stall + [P] * 100).summary()
    assert s["dropped"] == 2
    assert s["dropped_strict"] == 3
    assert s["vblank_deficit"] == 2


def test_late_clusters_close_together_are_counted_once_each_miss():
    swaps = np.cumsum([0.0] + [P] * 50 + [2 * P] + [P] * 5 + [2 * P] + [P] * 50)
    assert dropped_frames(swaps, P) == 2


def test_jitter_under_one_and_a_half_periods_is_not_a_drop():
    s = run_stats([P] * 50 + [1.45 * P, 0.55 * P] + [P] * 50).summary()
    assert s["dropped"] == 0
    assert s["vblank_deficit"] == 0


def test_warmup_is_excluded():
    stats = run_stats([5 * P] + [P] * 200, warmup_s=0.5)
    s = stats.summary()
    assert s["dropped"] == 0
    assert s["warmup_frames_excluded"] > 0
    assert stats.live_late == 0


def test_frame_ms_is_the_larger_of_cpu_and_gpu():
    stats = run_stats([P] * 10, cpu_ms=1.0)
    for i in range(stats.count):
        stats.set_gpu_ms(i, 3.0 if i % 2 else 0.5)
    s = stats.summary()
    assert s["frame_ms"]["max"] == pytest.approx(3.0)
    assert s["cpu_ms"]["p50"] == pytest.approx(1.0)


def test_dropped_strict_rounds_long_intervals():
    assert dropped_strict(np.array([P, 2.4 * P, 2.6 * P, P]), P) == 1 + 2
