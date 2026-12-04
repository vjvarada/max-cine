"""Light events (MC-2.6): flash analyser, damping, cut cross-fade, events and the safety measures.

The safety measures (jump, 3-30 Hz oscillation, attack and decay, beat lock) run at the layer
output with intensity 1.0, on synthetic clips. Each meter also gets a positive control: a known
bad signal that it must flag, so a passing result cannot be vacuous.
"""

from __future__ import annotations

import numpy as np
import pytest

from maxcine.render.layers.light_events import (
    CutCrossfade,
    LightEventsConfig,
    LightEventsLayer,
    TvFlashAnalyser,
    wall_damping,
)
from maxcine.render.layers.light_events.clips import SCENARIOS, iter_clip
from maxcine.render.layers.light_events.events import MIN_GAP_S

SIZE = (256, 128)  # tiles into 8 regions of 64 x 64
FPS = 60
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


# -- meters ---------------------------------------------------------------------------------------


def run_clip(name: str, seconds: float = 10.0, intensity: float = 1.0, **kw):
    """Run a clip through the CPU twin. Returns (global mean luma, region means (N, 8), layer)."""
    layer = LightEventsLayer(
        {"intensity": intensity}, **{k: kw.pop(k) for k in ("damping", "dim") if k in kw}
    )
    layer.setup(None, SIZE)
    glob, regions = [], []
    for t, dt, inp in iter_clip(name, seconds=seconds, size=SIZE, **kw):
        img = layer.render_cpu(inp, t, dt)
        lum = img[..., :3] @ LUMA
        glob.append(lum.mean())
        regions.append(lum.reshape(2, 64, 4, 64).mean(axis=(1, 3)).ravel())
    return np.array(glob), np.array(regions), layer


def max_jump(glob: np.ndarray) -> float:
    return float(np.abs(np.diff(glob)).max())


def band_amplitude(x: np.ndarray, lo: float, hi: float, fps: int = FPS) -> float:
    """Largest sinusoid amplitude (of white = 1) in [lo, hi] Hz, Hann window, mean removed."""
    x = np.asarray(x, np.float64) - np.mean(x)
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w)) * 2.0 / w.sum()
    f = np.fft.rfftfreq(len(x), 1.0 / fps)
    sel = (f >= lo) & (f <= hi)
    return float(spec[sel].max())


def worst_region_amplitude(regions: np.ndarray) -> float:
    return max(band_amplitude(regions[:, r], 3.0, 30.0) for r in range(regions.shape[1]))


def beat_amplitude(x: np.ndarray, bpm: float) -> float:
    f0 = bpm / 60.0
    return max(band_amplitude(x, k * f0 - 0.15, k * f0 + 0.15) for k in (1, 2, 3, 4) if k * f0 < 30)


def rise_fall(envelope: np.ndarray, fps: int = FPS) -> tuple[float, float]:
    """10-90% rise time before the peak and 90-10% fall time after it, in seconds."""
    e = np.asarray(envelope, np.float64)
    p = int(e.argmax())
    pk = e[p]
    up, down = e[: p + 1], e[p:]
    t10 = np.nonzero(up >= 0.1 * pk)[0][0]
    t90 = np.nonzero(up >= 0.9 * pk)[0][0]
    d90, d10 = (np.nonzero(down <= f * pk)[0] for f in (0.9, 0.1))
    fall = (d10[0] - d90[0]) / fps if len(d10) else float("inf")  # never falls to 10%: not a cut-off
    return (t90 - t10) / fps, fall


def count_peaks(e: np.ndarray, frac: float = 0.2) -> int:
    e = np.asarray(e)
    thr = frac * e.max()
    inside, n = False, 0
    for v in e:
        if v > thr and not inside:
            inside, n = True, n + 1
        elif v < thr * 0.5:
            inside = False
    return n


# -- positive controls ----------------------------------------------------------------------------


def test_meters_flag_known_bad_signals():
    t = np.arange(600) / FPS
    five_hz = 0.5 + 0.05 * np.sin(2 * np.pi * 5.0 * t)  # 10% of white peak to peak
    assert band_amplitude(five_hz, 3, 30) >= 0.045
    assert band_amplitude(0.5 + 0.02 * np.sin(2 * np.pi * 5.0 * t), 3, 30) < 0.045
    for bpm in (120, 150, 160, 180):
        f0 = bpm / 60.0
        pulses = (((t * f0) % 1.0) < 0.15).astype(float) * 0.2  # a light pulse on every beat
        assert beat_amplitude(pulses, bpm) > 0.05
    assert max_jump(np.array([0.0, 0.0, 0.5, 0.5])) > 0.1
    sharp = np.zeros(300)
    sharp[100:140] = 1.0  # instant on and off: rise and fall are a single frame
    rise, fall = rise_fall(sharp)
    assert rise < 0.08 and fall < 0.25


# -- flash analyser -------------------------------------------------------------------------------


def analyse(name: str, seconds: float = 10.0):
    a = TvFlashAnalyser()
    out = []
    for t, _dt, inp in iter_clip(name, seconds=seconds, size=SIZE):
        out.append(a.update(inp["capture_frame"], t))
    return out


def test_strobe_tv_is_flashing_and_damped():
    res = analyse("strobe", 5.0)
    assert res[-1].flashing and res[-1].flashes_per_s >= 8.0  # 10 Hz strobe: ~10 flashes per second
    assert max(r.damping for r in res[: int(1.5 * FPS)]) > 0.95  # damped within 1.5 s


def test_calm_clips_are_not_damped():
    for name in ("explosion", "lightning", "fire", "cuts"):
        res = analyse(name)
        assert max(r.damping for r in res) < 0.6, name
        assert not any(r.flashing for r in res), name


def test_analyser_dedupes_frames_and_uses_capture_clock():
    a = TvFlashAnalyser()
    frames = [inp["capture_frame"] for _t, _d, inp in iter_clip("strobe", seconds=1.0, size=SIZE)]
    first = a.update(frames[0], 0.0)
    assert a.update(frames[0], 99.0) is first  # same frame_index: not analysed twice
    for f in frames[1:]:
        a.update(f, 1234.0)  # t is ignored when the frame has a timestamp
    assert a.last.flashes_per_s > 3


def test_damping_releases_with_hold_and_never_chatters():
    a = TvFlashAnalyser()
    strobe = [i["capture_frame"] for _t, _d, i in iter_clip("strobe", seconds=2.0, size=SIZE)]
    for f in strobe:
        a.update(f, None)
    held = a.last.damping
    assert held > 0.9
    dark = iter_clip("fire", seconds=6.0, size=SIZE)  # calm steady frames, later in time
    ds = []
    for k, (_t, _d, inp) in enumerate(dark):
        f = inp["capture_frame"]
        f = type(f)(f.small, f.medium, f.timestamp_ns + 2_000_000_000, None, f.source_size, 1000 + k, False)
        ds.append(a.update(f, None).damping)
    assert ds[int(0.5 * FPS)] > 0.8  # held for ~1.5 s
    assert all(x >= y - 1e-9 for x, y in zip(ds, ds[1:], strict=False))  # then only releases
    assert ds[-1] < 0.3


def test_wall_damping_only_reduces():
    assert wall_damping(0.0) == 1.0
    assert wall_damping(1.0) == pytest.approx(0.3)
    assert wall_damping(1.0, dim=0.5) == pytest.approx(0.5)
    assert wall_damping(float("nan")) == pytest.approx(0.3)  # unknown is treated as risky
    for d in np.linspace(-1, 2, 25):
        assert 0.3 - 1e-9 <= wall_damping(d) <= 1.0


# -- cut cross-fade -------------------------------------------------------------------------------


class Cut:
    def __init__(self, shot_id, is_cut=False):
        self.shot_id, self.is_cut = shot_id, is_cut


def test_crossfade_fades_over_300_to_600_ms_and_is_continuous():
    xf = CutCrossfade()
    shown = []
    for i in range(120):
        look = 0.2 if i < 30 else 0.9
        xf.update(Cut(0 if i < 30 else 1, is_cut=i == 30), 1 / FPS)
        shown.append(xf.mix(look))
    assert shown[29] == pytest.approx(0.2)
    assert abs(shown[30] - 0.2) < 0.02  # no hard switch on the cut frame
    assert max(abs(np.diff(shown))) < 0.08
    done = next(i for i, v in enumerate(shown[30:]) if abs(v - 0.9) < 1e-6)
    assert 0.3 <= done / FPS <= 0.6 + 1 / FPS
    assert CutCrossfade(5.0).duration_s == 0.6 and CutCrossfade(0.01).duration_s == 0.3


def test_crossfade_keys_on_shot_id_not_is_cut():
    xf = CutCrossfade()
    xf.update(Cut(0), 1 / FPS)
    xf.mix(0.0)
    w = []
    for _ in range(40):  # is_cut stays true for many render frames of one capture frame
        w.append(xf.update(Cut(1, is_cut=True), 1 / FPS))
        xf.mix(1.0)
    assert w[-1] == 1.0 and w[10] > w[1]  # the weight advances: it is not pinned at 0


def test_crossfade_mid_fade_restarts_from_what_is_shown():
    xf = CutCrossfade()
    xf.update(Cut(0), 1 / FPS)
    xf.mix(0.0)
    for _ in range(12):
        xf.update(Cut(1, True), 1 / FPS)
        shown = xf.mix(1.0)
    assert 0.0 < shown < 1.0
    xf.update(Cut(2, True), 1 / FPS)
    nxt = xf.mix(0.0)
    assert nxt == pytest.approx(shown, abs=0.05)  # starts from the blend on the wall, not from 0 or 1
    assert xf.previous == pytest.approx(shown)


def test_crossfade_works_on_arrays():
    xf = CutCrossfade()
    xf.update(Cut(0), 0.016)
    xf.mix(np.zeros(3))
    xf.update(Cut(1, True), 0.016)
    out = xf.mix(np.ones(3))
    assert out.shape == (3,) and np.all(out < 0.2)


# -- events ---------------------------------------------------------------------------------------


def starts(layer, kind):
    return [t for k, t in layer.events.starts if k == kind]


def test_explosion_fires_once_on_bass_loudness_and_bright_frame():
    _g, _r, layer = run_clip("explosion")
    assert starts(layer, "explosion") == [pytest.approx(2.0, abs=0.05)]
    assert not starts(layer, "lightning")


def test_explosion_needs_all_three_cues():
    # a bright frame and a bass hit but no loudness jump: nothing
    layer = LightEventsLayer({"intensity": 1.0})
    layer.setup(None, SIZE)
    for t, dt, inp in iter_clip("explosion", size=SIZE):
        a = inp["audio_features"]
        inp["audio_features"] = type(a)(a.t, 0.0, 0.0, 0.0, a.onset_strength, -30.0, -30.0, (), a.bass_onset)
        layer.render_cpu(inp, t, dt)
    assert not starts(layer, "explosion")


def test_lightning_is_one_soft_swell_even_with_two_flashes():
    _g, _r, layer = run_clip("lightning")
    assert len(starts(layer, "lightning")) == 1
    glob, _r2, _l = run_clip("lightning")
    assert count_peaks(glob) == 1  # a single-peaked envelope: no multi-flash


def test_strobing_tv_gives_at_most_one_lightning_and_less_light_than_undamped():
    damped_g, damped_r, damped = run_clip("strobe_cool")
    free_g, free_r, free = run_clip("strobe_cool", damping=False)
    assert len(starts(damped, "lightning")) == 1
    assert len(starts(free, "lightning")) > 3  # without damping the strobe retriggers every 1.5 s
    assert damped_g.sum() < 0.25 * free_g.sum()  # damps the wall rather than amplifying it
    assert damped_g.max() <= free_g.max() + 1e-9
    assert damped.gain == pytest.approx(0.3, abs=0.03)


def test_white_strobe_dims_whatever_is_on_the_wall():
    # explosion light on the wall, then the TV starts strobing: the wall gain falls to the dim level
    layer = LightEventsLayer({"intensity": 1.0})
    layer.setup(None, SIZE)
    for (t, dt, inp), (_t2, _d2, strobe) in zip(
        iter_clip("explosion", size=SIZE), iter_clip("strobe", size=SIZE), strict=True
    ):
        if t >= 2.5:
            inp["capture_frame"] = strobe["capture_frame"]
        layer.render_cpu(inp, t, dt)
    assert layer.gain < 0.4


def test_fire_is_warm_slow_and_at_the_lower_wall():
    g, regions, layer = run_clip("fire")
    assert starts(layer, "fire") and not starts(layer, "explosion") and not starts(layer, "lightning")
    img = LightEventsLayer({"intensity": 1.0})
    img.setup(None, SIZE)
    for t, dt, inp in iter_clip("fire", seconds=6.0, size=SIZE):
        frame = img.render_cpu(inp, t, dt)
    h = SIZE[1]
    upper, lower = frame[: h // 4, :, :3].mean(), frame[3 * h // 4 :, :, :3].mean()
    assert lower > 3 * upper
    rgb = frame[3 * h // 4 :, :, :3].mean(axis=(0, 1))
    assert rgb[0] > rgb[1] > rgb[2]  # warm
    assert band_amplitude(g, 2.0, 30.0) < 0.002  # flicker is slower than 2 Hz


def test_rate_limit_one_start_per_type_per_1p5s():
    for name in SCENARIOS:
        _g, _r, layer = run_clip(name)
        for kind in ("explosion", "lightning", "fire"):
            ts = starts(layer, kind)
            assert all(b - a >= MIN_GAP_S - 1e-9 for a, b in zip(ts, ts[1:], strict=False)), (name, kind)


def test_nan_and_silent_loudness_do_not_break_events():
    layer = LightEventsLayer({"intensity": 1.0})
    layer.setup(None, SIZE)
    for t, dt, inp in iter_clip("explosion", seconds=3.0, size=SIZE):
        a = inp["audio_features"]
        inp["audio_features"] = type(a)(
            a.t, 0.0, 0.0, 0.0, 0.0, float("-inf"), float("nan"), (), float("nan")
        )
        img = layer.render_cpu(inp, t, dt)
        assert np.isfinite(img).all()


def test_missing_inputs_are_neutral():
    layer = LightEventsLayer({"intensity": 1.0})
    layer.setup(None, SIZE)
    img = layer.render_cpu({}, 0.0, 1 / FPS)
    assert img.shape == (SIZE[1], SIZE[0], 4) and img.max() == 0.0


def test_intensity_zero_and_disabled_draw_black_but_keep_state():
    for cfg in ({"intensity": 0.0}, {"enabled": False, "intensity": 1.0}):
        layer = LightEventsLayer(cfg)
        layer.setup(None, SIZE)
        peak = 0.0
        for t, dt, inp in iter_clip("explosion", seconds=4.0, size=SIZE):
            peak = max(peak, layer.render_cpu(inp, t, dt).max())
        assert peak == 0.0
        assert starts(layer, "explosion")


def test_config_validation():
    assert LightEventsConfig().intensity == 0.3
    with pytest.raises(ValueError):
        LightEventsConfig.from_dict({"intensity": 2.0})
    with pytest.raises(ValueError):
        LightEventsConfig.from_dict({"dim": 0.3})


# -- done-when 1: every event passes the limiter measures at the layer output -------------------------


@pytest.mark.parametrize("name", ["explosion", "lightning", "fire", "cuts", "strobe", "strobe_cool"])
def test_layer_output_passes_limiter_measures(name):
    glob, regions, _layer = run_clip(name)
    assert max_jump(glob) <= 0.1
    assert worst_region_amplitude(regions) < 0.05  # 10% of white peak to peak, in any 64x64 region


@pytest.mark.parametrize("name", ["explosion", "lightning"])
def test_attack_and_decay_on_layer_output(name):
    glob, _r, _l = run_clip(name)
    rise, fall = rise_fall(glob)
    assert 0.08 <= rise < 1.0 and 0.25 <= fall < 5.0, (name, rise, fall)  # finite: the event does fall


def test_fire_decay_on_layer_output():
    layer = LightEventsLayer({"intensity": 1.0})
    layer.setup(None, SIZE)
    glob = []
    for t, dt, inp in iter_clip("fire", seconds=8.0, size=SIZE):
        if t > 5.0:  # the picture and the sound go cold
            f = inp["capture_frame"]
            cold = np.full_like(f.small, 60)
            inp["capture_frame"] = type(f)(
                cold, cold, f.timestamp_ns, None, f.source_size, f.frame_index, False
            )
        glob.append((layer.render_cpu(inp, t, dt)[..., :3] @ LUMA).mean())
    rise, fall = rise_fall(np.array(glob))
    assert rise >= 0.5 and 0.25 <= fall < 6.0


def test_fire_attack_is_slow():
    glob, _r, _l = run_clip("fire")
    rise, _fall = rise_fall(glob)
    assert rise >= 0.5


# -- done-when 3: no beat-synced strobes --------------------------------------------------------------


@pytest.mark.parametrize("bpm", [120, 150, 160, 180])
def test_no_beat_locked_pulse(bpm):
    glob, regions, layer = run_clip("click", bpm=float(bpm))
    assert beat_amplitude(glob, bpm) < 0.05
    for r in range(regions.shape[1]):
        assert beat_amplitude(regions[:, r], bpm) < 0.05
    assert max_jump(glob) <= 0.1
    # starts are not locked to the kick: the density gate keeps explosions to the odd rare one
    assert len(starts(layer, "explosion")) <= 1
    assert len(starts(layer, "lightning")) == 0


def test_beat_inputs_are_ignored():
    # the same clip with bpm and beat phase wiped gives the same light
    a, _r, _l = run_clip("click", bpm=150.0)
    layer = LightEventsLayer({"intensity": 1.0})
    layer.setup(None, SIZE)
    b = []
    for t, dt, inp in iter_clip("click", size=SIZE, bpm=150.0):
        f = inp["audio_features"]
        inp["audio_features"] = type(f)(
            f.t, 0.0, 0.0, 0.0, f.onset_strength, f.momentary_lufs, f.short_term_lufs, (), f.bass_onset
        )
        b.append((layer.render_cpu(inp, t, dt)[..., :3] @ LUMA).mean())
    assert np.allclose(a, b)
