"""Tests of the MC-3.4 environments A (rain, snow, fog, dust, leaves) on their CPU twins. No GL needed.

"Passes the flash limiter" is the coordinator's measurable restatement (the limiter is shelved), at
intensity 1.0: no frame-to-frame jump in global mean luminance above 1e-3 of white; no element whose
brightness oscillates faster than 3 Hz; `set_params` changes ease in over at least 0.5 s with no step.
"""

import numpy as np
import pytest

from maxcine.perception.motion import MotionState
from maxcine.render.environments import EnvParams, registry
from maxcine.render.environments.a import ENVIRONMENTS
from maxcine.render.environments.a.fog import SCALE, X_STRETCH
from maxcine.render.environments.a.particle_env import ParticleEnv
from maxcine.render.particles import TvFrame

SIZE = (320, 180)
DT = 1 / 30
NAMES = list(ENVIRONMENTS)
MAX_ABS_JUMP = 1e-3  # of white
MAX_HZ = 3.0
FOG_PX_PER_CELL = SIZE[1] / (X_STRETCH * SCALE)  # fog drift is kept in lattice cells
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def luminance(img: np.ndarray) -> float:
    return float((img[..., :3] @ LUMA).mean())


def make(name: str, size=SIZE, **params) -> ParticleEnv:
    layer = ENVIRONMENTS[name]()
    layer.set_params(EnvParams(**params))
    layer.setup(None, size)
    return layer


def moving(i: int) -> dict:
    """A steady camera move with a zoom that reverses, as a film shot would."""
    st = MotionState(0, pan_w_s=0.4, tilt_w_s=0.1, zoom_rate=0.3 if (i // 60) % 2 else -0.3, confidence=0.9)
    return {"motion": st}


def run(layer, frames: int, inputs=lambda i: {}):
    return [layer.render_cpu(inputs(i), i * DT, DT) for i in range(frames)]


def reversals(series: np.ndarray, eps: float) -> int:
    """How often a series turns round, ignoring changes smaller than eps."""
    d = np.diff(series)
    d = d[np.abs(d) > eps]
    return int(np.sum(np.sign(d[1:]) != np.sign(d[:-1])))


# -- contract ---------------------------------------------------------------------------------------


def test_registry_exports_the_five_ids():
    assert set(ENVIRONMENTS) == {"rain", "snow", "fog", "dust", "leaves"}
    assert set(ENVIRONMENTS) <= set(registry())
    for name, cls in ENVIRONMENTS.items():
        layer = cls()  # constructible with no arguments
        assert layer.name == name
        for attr in ("setup", "render", "release", "set_params"):
            assert callable(getattr(layer, attr))


@pytest.mark.parametrize("name", NAMES)
def test_output_is_premultiplied_dim_and_not_empty(name):
    layer = make(name)
    img = run(layer, 60)[-1]
    assert img.shape == (SIZE[1], SIZE[0], 4) and img.dtype == np.float32
    assert img[..., 3].max() > 0
    assert (img[..., :3] <= img[..., 3:4] + 1e-6).all()  # premultiplied: colour never exceeds alpha
    assert img[..., 3].max() <= 0.3  # dim at the default intensity 0.2


@pytest.mark.parametrize("name", NAMES)
def test_seed_is_deterministic(name):
    a, b, c = (make(name, seed=s) for s in (3, 3, 4))
    ia, ib, ic = (run(x, 20)[-1] for x in (a, b, c))
    assert np.array_equal(ia, ib)
    assert not np.array_equal(ia, ic)


# -- the TV area ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_tv_area_is_clear(name):
    layer = make(name, intensity=1.0, density=1.0)
    quad = [(100, 60), (220, 60), (220, 120), (100, 120)]
    img = run(layer, 90, lambda i: {"tv_quad_wall": quad})[-1]
    inner = img[70:110, 115:205, 3]
    assert inner.max() < 1e-3
    assert img[..., 3].max() > 0.05  # and the wall around it is not


@pytest.mark.parametrize("name", NAMES)
def test_wall_border_fades_out(name):
    layer = make(name, intensity=1.0, density=1.0)
    img = run(layer, 90)[-1]
    edge = np.concatenate([img[0, :, 3], img[-1, :, 3], img[:, 0, 3], img[:, -1, 3]])
    outer = np.concatenate(
        [img[:2, :, 3].ravel(), img[-2:, :, 3].ravel(), img[:, :2, 3].ravel(), img[:, -2:, 3].ravel()]
    )
    assert edge.max() <= 0.35 * img[..., 3].max() + 1e-6  # sprites reach past their centre, but it is dim
    assert outer.mean() <= 0.5 * img[..., 3].mean()


# -- parameters -------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_density_and_intensity_dials(name):
    lums = {}
    for d in (0.0, 0.5, 1.0):
        lums[d] = np.mean([luminance(f) for f in run(make(name, density=d, intensity=0.5), 150)[30:]])
    assert lums[0.0] == 0.0
    assert 0 < lums[0.5] < lums[1.0]
    assert luminance(run(make(name, intensity=0.0), 40)[-1]) == 0.0


@pytest.mark.parametrize("name", NAMES)
def test_palette_param_and_input_set_the_colour(name):
    red, blue = ((1.0, 0.05, 0.05),), ((0.05, 0.05, 1.0),)

    def r_share(img):
        s = img[..., :3].sum((0, 1))
        return s[0] / (s.sum() + 1e-12)

    a = run(make(name, palette=red, intensity=0.5, density=1.0), 60)[-1]
    b = run(make(name, palette=blue, intensity=0.5, density=1.0), 60)[-1]
    assert r_share(a) > r_share(b) + 0.1
    # the picture's palette overrides the parameter
    layer = make(name, palette=blue, intensity=0.5, density=1.0)
    c = run(layer, 90, lambda i: {"palette": [(1.0, 0.05, 0.05)]})[-1]
    assert r_share(c) > r_share(b) + 0.1


@pytest.mark.parametrize("name", NAMES)
def test_wind_slants_and_moves_the_scene(name):
    # A steady wind to the right: particles drift right on average, relative to no wind.
    def drift(wind):
        layer = make(name, wind=wind, density=1.0, camera_coupling=0.0)
        run(layer, 30)
        if name == "fog":
            x0 = layer.off[0].copy()
            run(layer, 30)
            return float(-(layer.off[0][0] - x0[0])) * FOG_PX_PER_CELL  # content moves opposite the offset
        p = layer.system.particles
        before = dict(zip(p.seed.tolist(), p.pos[:, 0].tolist(), strict=True))
        run(layer, 30)
        p = layer.system.particles
        dx = [
            x - before[s] for s, x in zip(p.seed.tolist(), p.pos[:, 0].tolist(), strict=True) if s in before
        ]
        dx = [d for d in dx if abs(d) < SIZE[0] / 2]  # drop the ones that wrapped
        return float(np.mean(dx))

    assert drift((0.15, 0.0)) > drift((0.0, 0.0)) + 2.0


def test_rain_streaks_slant_with_the_wind():
    def mean_slant(wind):
        layer = make("rain", wind=wind, density=1.0, camera_coupling=0.0)
        run(layer, 45)
        rows = layer.rows()
        return float(np.mean(rows[:, 4] * np.sign(rows[:, 5])))  # x component of the unit direction

    assert abs(mean_slant((0.0, 0.0))) < 0.05
    assert mean_slant((0.2, 0.0)) > 0.1
    assert mean_slant((-0.2, 0.0)) < -0.1


@pytest.mark.parametrize("name", NAMES)
def test_camera_pan_carries_the_scene_and_coupling_scales_it(name):
    # Camera pans right: the wall slides left (CameraFlow's convention). camera_coupling 0 ignores it.
    pan = {"motion": MotionState(0, pan_w_s=0.4, confidence=0.9)}

    def shift(cc):
        layer = make(name, camera_coupling=cc, density=1.0, intensity=0.5)
        run(layer, 30, lambda i: pan)
        if name == "fog":
            x0 = layer.off[0][0]
            run(layer, 30, lambda i: pan)
            return -(layer.off[0][0] - x0) * FOG_PX_PER_CELL
        p = layer.system.particles
        before = dict(zip(p.seed.tolist(), p.pos[:, 0].tolist(), strict=True))
        run(layer, 30, lambda i: pan)
        p = layer.system.particles
        dx = [
            x - before[s] for s, x in zip(p.seed.tolist(), p.pos[:, 0].tolist(), strict=True) if s in before
        ]
        return float(np.mean([d for d in dx if abs(d) < SIZE[0] / 2]))

    full, half, none = shift(1.0), shift(0.5), shift(0.0)
    assert full < none - 3.0  # slides left
    assert full < half < none


@pytest.mark.parametrize("name", NAMES)
def test_bad_inputs_do_not_break_a_frame(name):
    layer = make(name)
    bad = MotionState(0, pan_w_s=float("nan"), confidence=0.9)
    for inputs in ({}, {"motion": bad}, {"tv_quad_wall": "junk"}, {"palette": "junk"}, {"palette": []}):
        img = layer.render_cpu(inputs, 0.0, DT)
        assert np.isfinite(img).all()
    for dt in (0.0, float("nan"), 5.0, -1.0):
        assert np.isfinite(layer.render_cpu({}, 0.0, dt)).all()
    layer.setup(None, (160, 90))  # a second setup is fine
    assert layer.render_cpu({}, 0.0, DT).shape == (90, 160, 4)
    layer.release()
    layer.release()


# -- flash safety (coordinator's restatement) -----------------------------------------------------


@pytest.mark.parametrize("density", [0.5, 1.0])
@pytest.mark.parametrize("name", NAMES)
def test_luminance_steady_at_full_intensity(name, density):
    layer = make(name, intensity=1.0, density=density)
    frames = run(layer, 200, moving)
    lums = np.array([luminance(f) for f in frames[10:]])
    assert lums.mean() > 0
    assert np.abs(np.diff(lums)).max() <= MAX_ABS_JUMP


@pytest.mark.parametrize("name", [n for n in NAMES if n != "fog"])
def test_no_element_oscillates_faster_than_3hz(name):
    layer = make(name, intensity=1.0, density=1.0)
    tracks: dict[float, list[float]] = {}
    for i in range(300):
        layer.render_cpu(moving(i), i * DT, DT)
        p = layer.system.particles
        for sid, a in zip(p.seed.tolist(), layer.element_alpha().tolist(), strict=True):
            tracks.setdefault(sid, []).append(a)
    worst = 0.0
    for series in tracks.values():
        if len(series) >= 15:
            hz = reversals(np.asarray(series), 1e-6) / 2.0 / (len(series) * DT)
            worst = max(worst, hz)
    assert worst <= MAX_HZ


def test_no_fog_pixel_oscillates_faster_than_3hz():
    layer = make("fog", intensity=1.0, density=1.0)
    frames = run(layer, 240, moving)
    stack = np.stack([f[::12, ::12, 3] for f in frames[10:]])  # (T, h, w)
    series = stack.reshape(len(stack), -1)
    worst = max(reversals(series[:, k], 1e-5) / 2.0 / (len(series) * DT) for k in range(series.shape[1]))
    assert worst <= MAX_HZ


@pytest.mark.parametrize("name", NAMES)
def test_parameter_changes_ease_in(name):
    layer = make(name, density=0.0, intensity=0.0)
    quiet = run(layer, 30)
    assert max(f[..., 3].max() for f in quiet) == 0.0
    layer.set_params(EnvParams(density=1.0, intensity=1.0))
    dens, lums = [], []
    for i in range(60):
        lums.append(luminance(layer.render_cpu(moving(i), i * DT, DT)))
        dens.append(layer.current.density)
    dens = np.asarray(dens)
    assert np.abs(np.diff(dens)).max() <= 0.1  # no step
    assert dens[0] < 0.05  # starts at the old value
    first_90 = int(np.argmax(dens >= 0.9)) + 1
    assert first_90 * DT >= 0.5  # at least half a second to ease in
    assert dens[-1] > 0.99
    assert np.abs(np.diff(lums)).max() <= max(MAX_ABS_JUMP, 0.1 * lums[-1])  # the picture follows, no step
    layer.set_params(EnvParams(density=0.0, intensity=0.0))  # and out again
    dens = []
    for i in range(60):
        layer.render_cpu(moving(i), i * DT, DT)
        dens.append(layer.current.intensity)
    assert np.abs(np.diff(dens)).max() <= 0.1
    assert dens[-1] < 0.01


def test_palette_input_changes_ease():
    layer = make("snow", palette=((1.0, 0.0, 0.0),))
    run(layer, 10)
    track = []
    for i in range(30):
        layer.render_cpu({"palette": [(0.0, 0.0, 1.0)]}, i * DT, DT)
        track.append(layer.current_palette[0, 2])
    assert np.abs(np.diff(track)).max() <= 0.1 and track[-1] > 0.6


def test_params_set_before_the_first_frame_apply_at_once():
    layer = make("rain", density=0.0)
    assert layer.render_cpu({}, 0.0, DT)[..., 3].max() == 0.0


def test_tv_frame_default_is_used_without_a_quad():
    layer = make("snow")
    run(layer, 3)
    assert np.allclose(layer.tv.corners, TvFrame.default(SIZE).corners)


@pytest.mark.parametrize("env_id", sorted(ENVIRONMENTS))
def test_non_finite_params_never_stick(env_id):
    """NaN or inf in EnvParams falls back to defaults, so a later valid set_params still shows the scene."""
    nan, inf = float("nan"), float("inf")
    bad = EnvParams(
        density=nan, intensity=inf, palette=((nan, 0.5, inf),), wind=(nan, inf), camera_coupling=nan
    )
    p = bad.clamped()
    assert all(np.isfinite(v) for v in (p.density, p.intensity, p.camera_coupling, *p.wind, *p.palette[0]))
