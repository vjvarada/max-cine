"""MC-3.5 environments B (embers, sparks, stars, underwater): contract, flash-safety restatement, behaviour.

CPU only (the NumPy twins). The GL parity, 1080p and GPU-budget checks are in test_env_b_gl.py.

"Passes the flash limiter" is restated (the limiter is shelved) as measurable rules at intensity 1.0:
- no frame-to-frame jump in the global mean luminance above 1e-3 of white;
- no strobe: no 32x32 px region whose brightness oscillates faster than 3 Hz (an FFT over 4 s), flicker and
  twinkle at most 1 Hz and smooth, sparks and embers fade in over >= 100 ms;
- density and intensity changes ease in over >= 0.5 s with no step.
"""

import math

import numpy as np
import pytest

from maxcine.perception.motion import MotionState
from maxcine.render.environments import EnvParams, registry
from maxcine.render.environments.b import ENVIRONMENTS, common, embers, sparks, stars
from maxcine.render.particles import TvFrame

FPS = 30
DT = 1 / FPS
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)
PAN = MotionState(0, pan_w_s=0.3, tilt_w_s=-0.1, zoom_rate=0.2, roll_rad_s=0.1, confidence=0.9)
PARTICLE_ENVS = ["embers", "sparks", "stars"]
MAX_GLOBAL_JUMP = 1e-3
STROBE_HZ = 3.0
BLOCK = 32


def lum(img: np.ndarray) -> np.ndarray:
    return img[..., :3] @ LUM


def make(name: str, size, **params):
    layer = ENVIRONMENTS[name](EnvParams(**params)) if params else ENVIRONMENTS[name]()
    layer.setup(None, size)
    return layer


def block_series(frames: list[np.ndarray]) -> np.ndarray:
    """(T, rows, cols) mean luminance of each 32x32 px block over time."""
    out = []
    for img in frames:
        y = lum(img)
        h, w = (y.shape[0] // BLOCK) * BLOCK, (y.shape[1] // BLOCK) * BLOCK
        out.append(y[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean(axis=(1, 3)))
    return np.array(out)


def block_spectrum(series: np.ndarray):
    """Hann-windowed power spectrum per block (frequency axis first) and the frequencies in Hz."""
    s = series - series.mean(axis=0)
    s = s * np.hanning(len(s))[:, None, None]
    return np.abs(np.fft.rfft(s, axis=0)) ** 2, np.fft.rfftfreq(len(series), DT)


def strobe_report(series: np.ndarray, min_rms: float = 2e-4):
    """Per block with a visible signal: the dominant AC frequency and the share of AC power above 3 Hz."""
    power, f = block_spectrum(series)
    rms = np.sqrt(((series - series.mean(axis=0)) ** 2).mean(axis=0))
    strong = rms > min_rms
    dominant = f[1 + np.argmax(power[1:], axis=0)]
    hi_share = power[f > STROBE_HZ].sum(axis=0) / (power[1:].sum(axis=0) + 1e-30)
    return dominant[strong], hi_share[strong]


# -- contract -------------------------------------------------------------------------------------


def test_registry_ids_and_protocol():
    assert set(ENVIRONMENTS) == {"embers", "sparks", "stars", "underwater"}
    assert set(ENVIRONMENTS) <= set(registry())
    for name, cls in ENVIRONMENTS.items():
        layer = cls()
        assert layer.name == name
        for attr in ("setup", "render", "release", "set_params"):
            assert callable(getattr(layer, attr))


def test_default_intensity_is_dim():
    for cls in ENVIRONMENTS.values():
        assert cls().params.intensity == 0.2


def test_params_are_clamped_and_seed_makes_it_reproducible():
    layer = ENVIRONMENTS["embers"](EnvParams(density=3.0, intensity=-1.0))
    assert layer.params.density == 1.0 and layer.params.intensity == 0.0
    a = make("embers", (320, 180), seed=4)
    b = make("embers", (320, 180), seed=4)
    for _ in range(20):
        ia, ib = a.render_cpu({}, 0, DT), b.render_cpu({}, 0, DT)
    assert np.array_equal(ia, ib)


def test_release_is_idempotent_and_dt_is_sanitised():
    for name in ENVIRONMENTS:
        layer = make(name, (160, 90))
        img = layer.render_cpu({}, 0.0, float("nan"))
        assert np.all(np.isfinite(img))
        layer.release()
        layer.release()


# -- the flash restatement ------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(ENVIRONMENTS))
@pytest.mark.parametrize("motion", [None, PAN], ids=["still", "pan"])
def test_global_luminance_never_jumps(name, motion):
    size = (320, 180) if name == "underwater" else (960, 540)
    layer = make(name, size, density=1.0, intensity=1.0)
    inputs = {"motion": motion} if motion else {}
    means = [lum(layer.render_cpu(inputs, i * DT, DT)).mean() for i in range(4 * FPS)]
    assert max(means) > 1e-5
    assert np.abs(np.diff(means)).max() <= MAX_GLOBAL_JUMP


@pytest.mark.parametrize("name", ["sparks", "embers"])
def test_no_region_strobes_fft_4s_1080p(name):
    layer = make(name, (1920, 1080), density=1.0, intensity=1.0)
    frames = [layer.render_cpu({}, i * DT, DT) for i in range(4 * FPS)]
    dominant, hi_share = strobe_report(block_series(frames))
    assert len(dominant) > 100  # plenty of regions carry a signal
    assert dominant.max() <= STROBE_HZ, f"a region oscillates at {dominant.max()} Hz"
    assert hi_share.max() <= 0.6, f"{hi_share.max():.2f} of a region's AC power is above {STROBE_HZ} Hz"


def test_the_strobe_detector_catches_a_real_strobe():
    layer = make("stars", (960, 540), density=1.0, intensity=1.0)
    frames = [layer.render_cpu({}, i * DT, DT) for i in range(4 * FPS)]
    dominant, hi_share = strobe_report(block_series(frames))
    assert dominant.max() <= STROBE_HZ and hi_share.max() < 0.05  # the twinkle itself is slow
    strobed = [f * (0.5 + 0.5 * math.sin(2 * math.pi * 8 * i * DT)) for i, f in enumerate(frames)]
    dominant, hi_share = strobe_report(block_series(strobed))
    assert (dominant > STROBE_HZ).mean() > 0.9 and hi_share.min() > 0.6


def test_flicker_and_twinkle_are_slow_smooth_and_capped():
    seeds = np.linspace(0.0, 0.999, 500)
    for _env, (lo, hi), amp in (
        (embers, embers.FLICKER_HZ, embers.FLICKER_AMP),
        (stars, stars.TWINKLE_HZ, stars.TWINKLE_AMP),
    ):
        assert hi <= common.MAX_FLICKER_HZ and amp <= 0.3
        t = np.arange(0, 8, 1 / 240)
        series = np.array([common.sinusoid(seeds, ti, lo, hi, amp) for ti in t])  # (T, N)
        assert series.min() >= 1 - amp - 1e-9 and series.max() <= 1 + amp + 1e-9
        f = np.fft.rfftfreq(len(t), 1 / 240)
        peak = f[np.argmax(np.abs(np.fft.rfft(series - series.mean(axis=0), axis=0)), axis=0)]
        assert peak.max() <= common.MAX_FLICKER_HZ + 0.15  # FFT bin width at 8 s


def test_sparks_fade_in_slowly_and_out():
    system = make("sparks", (960, 540)).system
    assert sparks.MIN_FADE_IN_S >= 0.1
    life = sparks.LIFE_S[0]
    x = np.linspace(0, 1, 1001)
    a = system.alpha_over_life(x)
    t_peak = x[np.argmax(a >= 0.999)] * life
    assert a[0] == 0 and a[-1] == 0 and t_peak >= 0.1  # never pops in at full brightness
    assert (
        np.abs(np.diff(a)).max() * (DT / (x[1] * life)) < 0.35
    )  # per-frame alpha change at the shortest life
    ember = make("embers", (960, 540)).system
    assert ember.alpha_over_life(0.0) == 0 and ember.alpha_over_life(1.0) == 0
    assert embers.LIFE_S[0] * (ember.alpha_over_life.xs[1]) >= 0.1


def test_sparks_are_streaks_that_follow_their_velocity():
    layer = make("sparks", (960, 540), density=1.0, intensity=1.0)
    for _ in range(40):
        layer.advance({}, DT)
    rows = layer.system.render_data(1.0)
    n = layer.system.count
    assert len(rows) == n * sparks.STREAK_STEPS
    r = rows.reshape(n, sparks.STREAK_STEPS, 7)
    assert np.all(r[:, 0, 6] >= r[:, -1, 6])  # head brighter than tail
    speed = np.hypot(*layer.system.particles.vel.T)
    moving = speed > 20
    tail = r[:, -1, :2] - r[:, 0, :2]
    cos = (tail * layer.system.particles.vel).sum(1) / (np.hypot(*tail.T) * speed + 1e-9)
    assert np.all(cos[moving] < -0.99)  # the tail trails behind


# -- params ease ----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(ENVIRONMENTS))
@pytest.mark.parametrize("which", ["density", "intensity"])
def test_set_params_eases_over_half_a_second_without_a_step(name, which):
    """Density and intensity do not change the simulation, so a layer held at the low values and one held at
    the high values are controls: the changed layer's progress between them is the ease itself."""
    size = (320, 180) if name == "underwater" else (1280, 720)
    low = {"density": 0.0 if which == "density" else 1.0, "intensity": 0.0 if which == "intensity" else 0.2}
    high = dict(low, **{which: 1.0})
    lo, hi, test = (make(name, size, **kw) for kw in (low, high, low))
    total = lambda layer: float(layer.render_cpu({}, 0, DT)[..., 3].sum())  # noqa: E731
    for _ in range(10):
        total(lo), total(hi), total(test)
    test.set_params(EnvParams(**high))
    series = np.array([[total(lo), total(hi), total(test)] for _ in range(2 * FPS)])
    assert np.all(series[:, 1] > series[:, 0])
    p = np.concatenate([[0.0], (series[:, 2] - series[:, 0]) / (series[:, 1] - series[:, 0])])
    steps = np.abs(np.diff(p))
    assert steps.max() <= 0.15, f"a one-frame step of {steps.max():.2f} of the change"
    assert p[-1] > 0.99
    t90 = np.argmax(p >= 0.9) * DT
    assert t90 >= 0.5, f"90 % of the change after only {t90:.2f} s"


def test_the_first_set_params_before_any_frame_applies_at_once():
    layer = ENVIRONMENTS["stars"]()
    layer.set_params(EnvParams(density=0.9, intensity=0.7))
    layer.setup(None, (160, 90))
    layer.advance({}, DT)
    assert layer.density == pytest.approx(0.9) and layer.intensity == pytest.approx(0.7)


# -- camera, TV, palette --------------------------------------------------------------------------


def mean_dx(layer, frames: int) -> tuple[float, float]:
    """Mean x displacement of the far (depth < 0.3) and near (depth > 0.7) particles."""
    p = layer.system.particles
    key = p.seed.copy()
    before = {k: (x, d) for k, x, d in zip(key, p.pos[:, 0].copy(), p.depth.copy(), strict=True)}
    for _ in range(frames):
        layer.advance({"motion": MotionState(0, pan_w_s=0.3, confidence=0.9)}, DT)
    far, near = [], []
    for k, x, d in zip(p.seed, p.pos[:, 0], p.depth, strict=True):
        if k in before:
            dx = x - before[k][0]
            if abs(dx) < 400:  # not wrapped
                (far if d < 0.3 else near if d > 0.7 else []).append(dx)
    return float(np.mean(far)), float(np.mean(near))


@pytest.mark.parametrize("name", PARTICLE_ENVS)
def test_pan_right_slides_the_wall_left_and_near_moves_faster(name):
    layer = make(name, (960, 540), density=1.0)
    layer.advance({}, DT)
    far, near = mean_dx(layer, 15)
    assert near < far < 0.0 or (name != "stars" and near < 0.0)  # left; near slides more than far
    assert abs(near) > abs(far)


@pytest.mark.parametrize("name", PARTICLE_ENVS)
def test_camera_coupling_zero_ignores_the_camera(name):
    layer = make(name, (960, 540), camera_coupling=0.0)
    layer.advance({}, DT)
    far, near = mean_dx(layer, 15)
    assert abs(far) < 6 and abs(near) < 6  # only slow turbulence and rise, no pan of ~100 px


def test_stars_zoom_warps_out_from_the_tv_centre_gently():
    layer = make("stars", (960, 540), density=1.0)
    layer.advance({}, DT)
    p = layer.system.particles
    c = layer.tv.centre
    r0 = np.hypot(*(p.pos - c).T).copy()
    for _ in range(15):
        layer.advance({"motion": MotionState(0, zoom_rate=0.4, confidence=0.9)}, DT)
    r1 = np.hypot(*(p.pos - c).T)
    grown = (r1 - r0)[(r0 > 150) & (r0 < 400)]
    assert grown.mean() > 0.5 and grown.mean() < 40  # expands, not a hyperspace jump


@pytest.mark.parametrize("name", list(ENVIRONMENTS))
def test_elements_fade_out_inside_the_tv_and_at_the_border(name):
    size = (480, 270) if name == "underwater" else (960, 540)
    w, h = size
    quad = [(300, 120), (700, 120), (700, 420), (300, 420)]
    if name == "underwater":
        quad = [(150, 60), (350, 60), (350, 210), (150, 210)]
    layer = make(name, size, density=1.0, intensity=1.0)
    for i in range(60):
        img = layer.render_cpu({"tv_quad_wall": quad}, i * DT, DT)
    (x0, y0), (x1, y1) = quad[0], quad[2]
    inside = img[int(y0) + 60 : int(y1) - 60, int(x0) + 60 : int(x1) - 60]
    assert inside.size and inside[..., 3].max() == 0.0
    assert img[..., 3].max() > 0.01  # and the rest of the wall is lit
    if name == "underwater":
        assert img[:, :1, 3].mean() < 0.05 * img[..., 3].mean() + 1e-9
    assert np.all(img[..., 3] <= 1.0) and np.all(img[..., :3] <= img[..., 3:4] + 1e-6)  # premultiplied


def test_palette_input_recolours_new_embers():
    layer = make("embers", (480, 270), density=1.0, intensity=1.0)
    blue = [(0.0, 0.2, 1.0)]
    for _ in range(int(14 * FPS)):  # longer than the longest life, so every ember is born blue
        layer.advance({"palette": blue}, DT)
    rgb = layer.system.render_data(1.0)[:, 3:6]
    assert rgb[:, 2].mean() > 3 * rgb[:, 0].mean()


def test_params_palette_is_used_when_changed_and_ignored_at_the_default():
    base = make("embers", (160, 90))
    assert np.allclose(base._colors, embers.EmbersLayer.default_colors)
    tinted = make("embers", (160, 90), palette=((0.1, 0.2, 0.9),))
    assert np.allclose(tinted._colors, [[0.1, 0.2, 0.9]])


def test_stars_and_sparks_density_scales_the_visible_count():
    for name in ("stars", "sparks", "embers"):
        counts = []
        for d in (0.0, 0.5, 1.0):
            layer = make(name, (1920, 1080), density=d, intensity=1.0)
            layer.advance({}, DT)
            counts.append(float(layer.weights().sum()))
        assert counts[0] == 0 and counts[1] < counts[2] and counts[2] > 0
        assert counts[1] == pytest.approx(0.5 * counts[2], rel=0.3)


def test_tv_frame_default_is_centred():
    assert TvFrame.default((960, 540)).centre == pytest.approx([480, 270])
