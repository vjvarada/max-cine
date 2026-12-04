"""CPU tests of the shared particle engine (maxcine.render.particles). No GL needed."""

import math

import numpy as np
import pytest

from maxcine.perception.motion import MotionState
from maxcine.render.particles import (
    BoxEmitter,
    CameraFlow,
    CameraWind,
    Curve,
    Drag,
    Gravity,
    LineEmitter,
    Palette,
    Particles,
    ParticleSystem,
    PointEmitter,
    Turbulence,
    TvFrame,
    Wind,
    confidence_gate,
)

SIZE = (320, 180)


def _flow(**motion) -> CameraFlow:
    """A CameraFlow already at the given motion (no easing)."""
    f = CameraFlow(response_s=0.0)
    f.update(MotionState(0, confidence=1.0, **motion), 1 / 30, TvFrame.default(SIZE))
    return f


def _particles(pos, depth=None) -> Particles:
    p = Particles(len(pos))
    n = len(pos)
    p.append(
        {
            "pos": np.asarray(pos, np.float32),
            "vel": np.zeros((n, 2), np.float32),
            "age": np.zeros(n, np.float32),
            "life": np.full(n, 10.0, np.float32),
            "size": np.full(n, 2.0, np.float32),
            "depth": np.asarray(depth if depth is not None else np.full(n, 0.5), np.float32),
            "color": np.ones((n, 3), np.float32),
            "seed": np.linspace(0, 1, n, dtype=np.float32),
        }
    )
    return p


# -- TV geometry ----------------------------------------------------------------------------------


def test_tv_frame_default_and_inputs():
    tv = TvFrame.default((1000, 500))
    assert tv.centre == pytest.approx([500, 250])
    assert tv.width == pytest.approx(400)
    assert tv.ex == pytest.approx([1, 0]) and tv.ey == pytest.approx([0, 1])
    assert tv.handedness == 1.0
    quad = [(100, 50), (300, 50), (300, 150), (100, 150)]
    assert TvFrame.from_inputs({"tv_quad_wall": quad}, (1000, 500)).width == pytest.approx(200)
    # bad quads fall back to the default
    assert TvFrame.from_inputs({"tv_quad_wall": [(0, 0)] * 4}, (1000, 500)).width == pytest.approx(400)
    assert TvFrame.from_inputs({"tv_quad_wall": "junk"}, (1000, 500)).width == pytest.approx(400)


def test_tv_outside_distance_and_fade():
    tv = TvFrame.from_quad([(100, 50), (300, 50), (300, 150), (100, 150)])
    d = tv.outside_distance(np.array([[200, 100], [310, 100], [200, 40], [100, 100]]))
    assert d == pytest.approx([-50, 10, 10, 0])
    fade = tv.edge_fade(np.array([[200, 100], [320, 100], [400, 100]]), 40.0)
    assert fade[0] == 0 and 0 < fade[1] < 1 and fade[2] == 1


# -- camera flow: sign conventions ------------------------------------------------------------------


def test_flow_pan_right_slides_world_left():
    f = _flow(pan_w_s=0.5)
    v = f.translation_velocity
    assert v[0] == pytest.approx(-0.5 * f.tv.width) and v[1] == pytest.approx(0)


def test_flow_tilt_up_slides_world_down():
    v = _flow(tilt_w_s=0.5).translation_velocity
    assert v[1] > 0 and abs(v[0]) < 1e-9


def test_flow_tilt_uses_frame_widths():
    f = _flow(tilt_w_s=0.25)
    assert f.translation_velocity[1] == pytest.approx(0.25 * f.tv.width)


def test_flow_zoom_in_expands_from_tv_centre():
    f = _flow(zoom_rate=0.5)
    c = f.tv.centre
    v = f.velocity(np.array([c + [100, 0], c - [100, 0], c + [0, 50], c]))
    assert v[0, 0] > 0 and v[1, 0] < 0 and v[2, 1] > 0
    assert v[3] == pytest.approx([0, 0])


def test_flow_roll_clockwise_turns_world_counter_clockwise():
    f = _flow(roll_rad_s=0.5)
    c = f.tv.centre
    v = f.velocity(np.array([c + [100, 0], c + [0, -100]]))
    # counter-clockwise on a y-down screen: the right point moves up, the top point moves left
    assert v[0, 1] < 0 and abs(v[0, 0]) < 1e-9
    assert v[1, 0] < 0 and abs(v[1, 1]) < 1e-9


def test_flow_follows_a_rotated_tv():
    # TV turned 90 degrees clockwise on the wall: its x axis points down the wall.
    tv = TvFrame.from_quad([(200, 0), (200, 100), (100, 100), (100, 0)])
    assert tv.ex == pytest.approx([0, 1])
    f = CameraFlow(response_s=0.0)
    f.update(MotionState(0, pan_w_s=0.5, confidence=1.0), 1 / 30, tv)
    v = f.translation_velocity
    assert v[1] < 0 and abs(v[0]) < 1e-9  # world slides along -ex


def test_increment_matches_velocity_for_small_dt():
    f = _flow(pan_w_s=0.2, tilt_w_s=-0.1, zoom_rate=0.3, roll_rad_s=0.4)
    p = f.tv.centre + np.array([[80.0, -30.0]])
    dt = 1e-4
    s, a, t = f.increment(dt)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    moved = f.tv.centre + s * (rot @ (p[0] - f.tv.centre)) + t
    assert (moved - p[0]) / dt == pytest.approx(f.velocity(p)[0], rel=1e-3)


# -- camera flow: gating and easing ----------------------------------------------------------------


def test_confidence_gate():
    assert confidence_gate(0.9, 0.3, 0.1) == 1.0
    assert confidence_gate(0.1, 0.3, 0.1) == 0.0
    assert confidence_gate(0.25, 0.3, 0.1) == pytest.approx(0.5)
    assert confidence_gate(float("nan"), 0.3, 0.1) == 0.0


def test_low_confidence_eases_motion_to_zero():
    f = CameraFlow(response_s=0.1)
    tv = TvFrame.default(SIZE)
    for _ in range(30):
        f.update(MotionState(0, pan_w_s=0.5, confidence=0.9), 1 / 30, tv)
    assert f.pan == pytest.approx(0.5, rel=1e-3)
    pans = []
    for _ in range(30):
        f.update(MotionState(0, pan_w_s=0.5, confidence=0.1), 1 / 30, tv)
        pans.append(f.pan)
    assert np.all(np.diff(pans) < 0)  # eases, never jumps
    assert pans[0] > 0.3 and pans[-1] < 0.01


def test_missing_bad_or_wild_motion():
    f = CameraFlow(response_s=0.0)
    tv = TvFrame.default(SIZE)
    f.update(None, 1 / 30, tv)
    assert np.all(f.state == 0)
    f.update(MotionState(0, pan_w_s=float("nan"), confidence=1.0), 1 / 30, tv)
    assert np.all(f.state == 0)
    f.update(object(), 1 / 30, tv)
    assert np.all(f.state == 0)
    f.update(MotionState(0, pan_w_s=100.0, confidence=1.0), 1 / 30, tv)
    assert f.pan == f.max_pan_w_s
    # A textureless frame: confidence 1.0 with zero motion is simply "no motion".
    f.update(MotionState(0, confidence=1.0), 1 / 30, tv)
    assert np.all(f.state == 0)


# -- curves, palette, emitters ---------------------------------------------------------------------


def test_curves_and_palette():
    fade = Curve.fade(0.2, 0.25)
    assert fade(np.array([0, 0.1, 0.5, 1.0])) == pytest.approx([0, 0.5, 1, 0])
    assert Curve.constant(2.0)(0.3) == pytest.approx(2.0)
    pal = Palette([(1, 0, 0), (0, 0, 1)], weights=[3, 1])
    cols = pal.sample(np.random.default_rng(0), 4000)
    assert set(map(tuple, cols.tolist())) <= {(1, 0, 0), (0, 0, 1)}
    assert (cols[:, 0] == 1).mean() == pytest.approx(0.75, abs=0.03)
    with pytest.raises(ValueError):
        Palette([])


def test_emitter_rate_burst_and_keep_alive():
    e = BoxEmitter(rect=(0, 0, 10, 10), rate=45.0)
    total = sum(e.count(1 / 30, 0) for _ in range(30))
    assert total == 45  # the fractional carry is kept
    e.burst(7)
    assert e.count(0.0, 0) == 7
    k = BoxEmitter(rect=(0, 0, 10, 10), keep_alive=50)
    assert k.count(1 / 30, 20) == 30 and k.count(1 / 30, 60) == 0


def test_emitter_shapes_and_attributes():
    rng = np.random.default_rng(1)
    box = BoxEmitter(rect=(10, 20, 30, 40), size=(1, 5), depth=(0, 1), size_follows_depth=True)
    b = box.spawn(rng, 500, Palette.white())
    assert np.all((b["pos"][:, 0] >= 10) & (b["pos"][:, 0] <= 30) & (b["pos"][:, 1] >= 20))
    assert np.corrcoef(b["size"], b["depth"])[0, 1] > 0.99  # near particles are bigger
    pt = PointEmitter(centre=(50, 50), radius=5).spawn(rng, 300, Palette.white())
    assert np.all(np.hypot(*(pt["pos"] - 50).T) <= 5 + 1e-4)
    ln = LineEmitter(p0=(0, 0), p1=(100, 0)).spawn(rng, 300, Palette.white())
    assert np.all(ln["pos"][:, 1] == 0) and ln["pos"][:, 0].max() <= 100
    assert np.all(b["age"] == 0) and np.all(b["life"] > 0)


# -- forces -----------------------------------------------------------------------------------------


def test_gravity_drag_wind():
    p = _particles([[0, 0], [10, 10]])
    Gravity((0, 100)).apply(p, 0.5, 0)
    assert p.vel[:, 1] == pytest.approx([50, 50])
    Drag(2.0).apply(p, 0.5, 0)
    assert p.vel[:, 1] == pytest.approx(50 * math.exp(-1))
    q = _particles([[0, 0]])
    for _ in range(300):
        Wind((30, 0), coupling=5.0).apply(q, 1 / 30, 0)
    assert q.vel[0] == pytest.approx([30, 0], abs=1e-3)


def test_turbulence_is_coherent_and_divergence_free():
    tb = Turbulence(strength=10, scale=100, seed=3)
    pts = np.random.default_rng(0).uniform(0, 500, (400, 2))
    v = tb.field(pts, 1.0)
    speed = np.hypot(v[:, 0], v[:, 1])
    assert 2 < speed.mean() < 20
    h = 1e-3
    div = (tb.field(pts + [h, 0], 1.0)[:, 0] - tb.field(pts - [h, 0], 1.0)[:, 0]) / (2 * h)
    div += (tb.field(pts + [0, h], 1.0)[:, 1] - tb.field(pts - [0, h], 1.0)[:, 1]) / (2 * h)
    assert np.abs(div).max() < 1e-6


def test_camera_wind_carries_with_parallax():
    f = _flow(pan_w_s=0.5)
    p = _particles([[50, 50], [60, 60]], depth=[0.0, 1.0])
    before = p.pos.copy()
    CameraWind(f, parallax=(0.5, 1.5)).apply(p, 0.1, 0)
    dx = p.pos[:, 0] - before[:, 0]
    assert np.all(dx < 0)  # camera pans right, particles slide left
    assert dx[1] / dx[0] == pytest.approx(3.0, rel=1e-3)  # near moves 3x as fast as far


def test_camera_wind_coupled_mode_lags():
    f = _flow(pan_w_s=0.5)
    p = _particles([[50, 50]], depth=[1.0])
    CameraWind(f, parallax=(1, 1), coupling=2.0).apply(p, 1 / 30, 0)
    target = f.translation_velocity[0]
    assert target < p.vel[0, 0] < 0  # moving toward the flow, not there yet


# -- the system -------------------------------------------------------------------------------------


def test_system_lifetimes_bounds_and_capacity():
    sys_ = ParticleSystem(
        50,
        [BoxEmitter(rect=(0, 0, 100, 100), rate=600, lifetime=(0.5, 0.5))],
        bounds=(0, 0, 100, 100),
        seed=1,
    )
    sys_.update(1 / 30)
    assert sys_.count == 20
    for _ in range(30):
        sys_.update(1 / 30)
    assert sys_.count <= 50  # capacity
    assert np.all(sys_.particles.age < sys_.particles.life)
    sys_.forces.append(Wind((10_000, 0), coupling=1000))
    for _ in range(3):
        sys_.update(1 / 30)
    assert np.all(sys_.particles.pos[:, 0] <= 100)  # killed past the bound


def test_system_wrap_boundary():
    sys_ = ParticleSystem(
        10,
        [BoxEmitter(rect=(0, 0, 100, 100), keep_alive=10, lifetime=(99, 99))],
        bounds=(0, 0, 100, 100),
        boundary="wrap",
    )
    sys_.update(1 / 30)
    sys_.particles.vel[:] = (900.0, 0.0)
    for _ in range(10):
        sys_.update(1 / 30)
    assert sys_.count == 10 and np.all((sys_.particles.pos[:, 0] >= 0) & (sys_.particles.pos[:, 0] <= 100))


def test_render_data_curves_weights_and_min_radius():
    sys_ = ParticleSystem(
        4, size_over_life=Curve([(0, 1), (1, 3)]), alpha_over_life=Curve.constant(0.8), min_radius=1.0
    )
    p = sys_.particles
    p.append(
        {
            "pos": np.array([[10, 10], [20, 20]], np.float32),
            "vel": np.zeros((2, 2), np.float32),
            "age": np.array([0.5, 0.0], np.float32),
            "life": np.array([1.0, 1.0], np.float32),
            "size": np.array([2.0, 0.5], np.float32),
            "depth": np.zeros(2, np.float32),
            "color": np.array([[1, 0, 0], [0, 1, 0]], np.float32),
            "seed": np.zeros(2, np.float32),
        }
    )
    d = sys_.render_data(alpha=0.5, weights=np.array([1.0, 0.5]))
    assert d[0, 2] == pytest.approx(4.0)  # 2 * size curve at mid-life (2)
    assert d[0, 6] == pytest.approx(0.4)
    assert d[1, 2] == pytest.approx(1.0)  # 0.5 px raised to min_radius ...
    assert d[1, 6] == pytest.approx(0.8 * 0.5 * 0.5 * 0.25)  # ... with alpha cut by the area ratio
    assert d[:, 3:6] == pytest.approx(np.array([[1, 0, 0], [0, 1, 0]]))


def test_rasterize_is_premultiplied_and_conserves_energy():
    sys_ = ParticleSystem(1, alpha_over_life=Curve.constant(0.5), softness=0.5)
    sys_.particles.append(
        {
            "pos": np.array([[50.3, 40.7]], np.float32),
            "vel": np.zeros((1, 2), np.float32),
            "age": np.zeros(1, np.float32),
            "life": np.ones(1, np.float32),
            "size": np.array([6.0], np.float32),
            "depth": np.zeros(1, np.float32),
            "color": np.array([[1.0, 0.5, 0.25]], np.float32),
            "seed": np.zeros(1, np.float32),
        }
    )
    img = sys_.rasterize((100, 80))
    a = img[..., 3]
    assert a.max() == pytest.approx(0.5)
    assert img[..., 1] == pytest.approx(0.5 * a, abs=1e-6)  # premultiplied green
    ys, xs = np.mgrid[0:80, 0:100] + 0.5
    centroid = ((a * xs).sum() / a.sum(), (a * ys).sum() / a.sum())
    assert centroid == pytest.approx((50.3, 40.7), abs=0.05)  # pixel centres at +0.5, row 0 is the top
    # moving the particle by sub-pixel amounts keeps its total energy steady (no twinkle)
    sums = []
    for dx in np.linspace(0, 1, 6):
        sys_.particles.pos[0] = (50.0 + dx, 40.0)
        sums.append(sys_.rasterize((100, 80))[..., 3].sum())
    assert np.ptp(sums) / np.mean(sums) < 0.03


def test_deterministic_with_seed():
    def run():
        s = ParticleSystem(
            100, [BoxEmitter(rect=(0, 0, 50, 50), keep_alive=100)], [Turbulence(5, 30)], seed=4
        )
        for _ in range(20):
            s.update(1 / 30)
        return s.particles.pos.copy()

    assert np.array_equal(run(), run())


def test_prewarm_reaches_steady_age_spread():
    s = ParticleSystem(200, [BoxEmitter(rect=(0, 0, 50, 50), keep_alive=200, lifetime=(1, 2))], seed=2)
    s.prewarm(5.0)
    frac = s.particles.age / s.particles.life
    assert s.count == 200 and frac.std() > 0.2
