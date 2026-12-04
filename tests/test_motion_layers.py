"""CPU tests of the motion-grid and particles layers (MC-2.5). No GL needed.

The end-to-end tests run the real chain: a synthetic camera move (tests/synth_motion.py) goes
through MotionAnalyzer (MC-2.3), and the layer's rendered image is measured. A hand-built
MotionState would only show that the layer agrees with itself.
"""

import dataclasses
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from jsonschema import Draft202012Validator

from maxcine.perception.motion import MotionAnalyzer, MotionState
from maxcine.profile import load_config
from maxcine.render.layers.motion_grid import MotionGridConfig, MotionGridLayer, grid_rgba
from maxcine.render.layers.particles import ParticlesConfig, ParticlesLayer
from tests.synth_motion import W as CLIP_W
from tests.synth_motion import clip

SIZE = (320, 180)
DT = 1 / 30
DT_NS = 33_333_333
ROOT = Path(__file__).resolve().parents[1]

# Done-when 2 (coordinator's restatement): no frame-to-frame jump in global luminance under
# steady motion. Measured at intensity 1.0, the worst case. 1e-3 of full white is 100x below the
# WCAG 2.3.1 general-flash threshold (a 10% change). The relative bound catches pops.
MAX_ABS_JUMP = 1e-3
MAX_REL_JUMP = 0.10


def luminance(img: np.ndarray) -> float:
    """Mean Rec. 709 luminance of a premultiplied image over a black wall."""
    return float((img[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)).mean())


def ecc_shift(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Translation (dx, dy) in px that moves image a onto image b (ECC, sub-pixel)."""
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.0)
    b = cv2.GaussianBlur(b.astype(np.float32), (0, 0), 1.0)
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    _, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_TRANSLATION, crit, None, 1)
    return warp[:, 2].astype(np.float64)


def analyzer_states(kind: str, n: int = 40, **kw) -> list[MotionState]:
    an = MotionAnalyzer()
    return [an.update(f, 1_000_000_000 + i * DT_NS) for i, f in enumerate(clip(kind, n=n, **kw))]


def grid_layer(size=SIZE, **cfg) -> MotionGridLayer:
    layer = MotionGridLayer(cfg)
    layer.setup(None, size)
    return layer


def particles_layer(size=SIZE, seed=0, **cfg) -> ParticlesLayer:
    layer = ParticlesLayer(cfg, seed=seed)
    layer.setup(None, size)
    return layer


def test_ecc_shift_sign():
    layer = grid_layer()
    layer.advance({}, 0.0)
    a = layer.draw_cpu()[..., 3]
    layer.grid.offset = layer.grid.offset + np.array([1.0, -0.5])
    b = layer.draw_cpu()[..., 3]
    assert ecc_shift(a, b) == pytest.approx([1.0, -0.5], abs=0.05)


# -- done-when 3, automated: the grid moves with the camera -------------------------------------

# (vx, vy) px per frame of the synthetic camera on a 256-px-wide frame. vx > 0 pans right,
# vy > 0 tilts down. The content, and so the wall, moves the opposite way.
PANS = {"pan_right": (3.0, 0.0), "pan_left": (-3.0, 0.0), "tilt_up": (0.0, -3.0), "tilt_down": (0.0, 3.0)}


@pytest.mark.parametrize("name", list(PANS))
def test_grid_image_moves_with_the_camera(name):
    vx, vy = PANS[name]
    layer = grid_layer()
    imgs = [layer.render_cpu({"motion": st}, 0.0, DT)[..., 3] for st in analyzer_states("pan", vx=vx, vy=vy)]
    shifts = np.array([ecc_shift(imgs[i], imgs[i + 1]) for i in range(20, len(imgs) - 1)])
    measured = shifts.mean(axis=0)
    expected = -np.array([vx, vy]) / CLIP_W * layer.tv.width  # content px/frame, scaled to the TV on the wall
    assert np.sign(measured[np.argmax(np.abs(expected))]) == np.sign(expected[np.argmax(np.abs(expected))])
    assert measured == pytest.approx(expected, abs=0.2 * np.abs(expected).max())


def test_grid_zoom_in_expands_and_roll_turns_counter_clockwise():
    layer = grid_layer()
    log2_scale = 0.0
    for st in analyzer_states("zoom", rate=0.01):
        before = layer.grid.frac
        layer.render_cpu({"motion": st}, 0.0, DT)
        log2_scale += (layer.grid.frac - before + 0.5) % 1.0 - 0.5  # unwrap the octave
    assert log2_scale > 0.2  # zoom in grows the lattice

    layer = grid_layer()
    for st in analyzer_states("roll", rate=0.01):
        layer.render_cpu({"motion": st}, 0.0, DT)
    assert layer.grid.angle < -0.1  # y-down matrix sense: negative is counter-clockwise on screen


def test_grid_holds_still_at_low_confidence():
    layer = grid_layer()
    for _ in range(60):
        layer.render_cpu({"motion": MotionState(0, pan_w_s=0.5, zoom_rate=0.3, confidence=0.1)}, 0.0, DT)
    assert np.allclose(layer.grid.offset, 0) and layer.grid.frac == 0 and layer.grid.angle == 0


def test_grid_without_motion_or_tv_quad_is_static():
    layer = grid_layer()
    a = layer.render_cpu({}, 0.0, DT)
    b = layer.render_cpu({"motion": None}, 0.0, DT)
    c = layer.render_cpu({"motion": MotionState(0, confidence=1.0)}, 0.0, DT)  # textureless frame
    assert np.array_equal(a, b) and np.array_equal(a, c) and a[..., 3].max() > 0


# -- the lattice maths --------------------------------------------------------------------------


def test_offset_wrap_is_invisible():
    layer = grid_layer()
    layer.advance({}, 0.0)
    layer.grid.frac, layer.grid.angle, layer.grid.offset = 0.37, 0.61, np.array([413.7, -298.2])
    before = layer.draw_cpu()
    layer.grid.wrap(layer.period)
    assert np.linalg.norm(layer.grid.offset) < layer.period * 2**0.37  # really wrapped
    assert np.abs(layer.draw_cpu() - before).max() < 1e-5


@pytest.mark.parametrize("style", ["lines", "dots"])
def test_octave_wrap_is_invisible(style):
    layer = grid_layer(style=style)
    layer.advance({}, 0.0)
    layer.grid.angle, layer.grid.offset = 0.3, np.array([5.0, -3.0])
    p = layer.params()
    just_before = grid_rgba(dataclasses.replace(p, frac=1.0 - 1e-9))
    just_after = grid_rgba(dataclasses.replace(p, frac=0.0))
    assert np.abs(just_after - just_before).max() < 1e-5


def test_grid_fades_near_the_tv_edge():
    layer = grid_layer()
    quad = [(100, 50), (220, 50), (220, 117.5), (100, 117.5)]
    img = layer.render_cpu({"tv_quad_wall": quad}, 0.0, DT)[..., 3]
    assert img[55:112, 105:215].max() == 0  # nothing on the TV
    near = img[30:140, 221:224].mean()  # just outside the right edge
    far = img[30:140, 250:290].mean()
    assert near < 0.25 * far


def test_dt_is_clamped_and_nan_safe():
    a, b = grid_layer(), grid_layer()
    m = {"motion": MotionState(0, pan_w_s=0.5, confidence=1.0)}
    a.render_cpu(m, 0.0, 5.0)  # a 5 s stall
    b.render_cpu(m, 0.0, 0.1)
    assert np.allclose(a.grid.offset, b.grid.offset)
    a.render_cpu(m, 0.0, float("nan"))
    assert np.all(np.isfinite(a.grid.offset))


# -- layer contract: premultiplied, dim by default, intensity and enabled -----------------------


@pytest.mark.parametrize("make", [grid_layer, particles_layer])
def test_output_contract_intensity_and_enabled(make):
    layer = make()
    m = {"motion": MotionState(0, pan_w_s=0.2, confidence=1.0)}
    for _ in range(60):
        img = layer.render_cpu(m, 0.0, DT)
    assert img.shape == (SIZE[1], SIZE[0], 4) and img.dtype == np.float32
    assert np.all(img[..., :3] <= img[..., 3:4] + 1e-6)  # premultiplied
    assert 0 < img[..., 3].max() <= layer.intensity + 1e-6 <= 0.2 + 1e-6  # dim by default
    full = layer.draw_cpu()
    layer.intensity = layer.intensity / 2
    half = layer.draw_cpu()
    # Linear, except where particles overlap ("over" is not linear in alpha there).
    assert half.sum() == pytest.approx(full.sum() / 2, rel=1e-2)
    assert half == pytest.approx(full / 2, abs=1e-3)
    layer.intensity = 0.0
    assert not layer.draw_cpu().any()
    layer.intensity, layer.enabled = 0.2, False
    assert not layer.draw_cpu().any()


# -- done-when 2 (restated): no luminance jump under steady motion -------------------------------


def _assert_no_jump(lums: list[float]) -> None:
    lums = np.asarray(lums)
    jumps = np.abs(np.diff(lums))
    assert lums.mean() > 0
    assert jumps.max() <= MAX_ABS_JUMP, f"abs jump {jumps.max():.2e}"
    assert jumps.max() <= MAX_REL_JUMP * lums.mean(), f"rel jump {jumps.max() / lums.mean():.3f}"


STEADY = {
    "pan": MotionState(0, pan_w_s=0.5, confidence=0.9),
    "tilt": MotionState(0, tilt_w_s=-0.4, confidence=0.9),
    "zoom_in": MotionState(0, zoom_rate=0.6, confidence=0.9),
    "zoom_out": MotionState(0, zoom_rate=-0.6, confidence=0.9),
    "roll": MotionState(0, roll_rad_s=0.5, confidence=0.9),
    "mixed": MotionState(0, pan_w_s=0.3, tilt_w_s=0.2, zoom_rate=-0.4, roll_rad_s=0.3, confidence=0.9),
}


@pytest.mark.parametrize("style", ["lines", "dots"])
@pytest.mark.parametrize("case", list(STEADY))
def test_grid_luminance_is_steady(case, style):
    layer = grid_layer(style=style, intensity=1.0)
    m = {"motion": STEADY[case]}
    layer.render_cpu(m, 0.0, DT)  # the first frame turns the layer on; steady state is after it
    lums, wraps, travel, prev = [], 0, 0.0, layer.grid.frac
    for _ in range(100):
        lums.append(luminance(layer.render_cpu(m, 0.0, DT)))
        wraps += abs(layer.grid.frac - prev) > 0.5
        prev = layer.grid.frac
        travel += np.linalg.norm(layer.flow.translation_velocity) * DT
    if case.startswith("zoom"):
        assert wraps >= 2  # crossed at least two octave wraps
    if case in ("pan", "tilt"):
        assert travel > 3 * layer.period  # crossed several lattice wraps
    _assert_no_jump(lums)


def test_grid_luminance_steady_across_confidence_steps():
    layer = grid_layer(intensity=1.0)
    lums = []
    for i in range(180):
        conf = 0.9 if (i // 30) % 2 == 0 else 0.1  # steps across the 0.3 gate every second
        st = MotionState(0, pan_w_s=0.6, zoom_rate=0.4, confidence=conf)
        lums.append(luminance(layer.render_cpu({"motion": st}, 0.0, DT)))
    _assert_no_jump(lums[1:])


def test_particles_luminance_steady_through_full_turnover():
    layer = particles_layer(intensity=1.0)
    lums = []
    for i in range(420):  # 14 s: longer than the longest lifetime (10 s), so every particle is replaced
        st = MotionState(0, pan_w_s=0.3, zoom_rate=0.2 if i % 120 < 60 else -0.2, confidence=0.9)
        lums.append(luminance(layer.render_cpu({"motion": st}, 0.0, DT)))
        if i == 0:
            first_seeds = set(layer.system.particles.seed.tolist())
    assert not first_seeds & set(layer.system.particles.seed.tolist())  # full turnover happened
    _assert_no_jump(lums[90:])  # after the 1-3 s fade-in from an empty wall


# -- particles: carried by the camera, with parallax --------------------------------------------


def _track(layer: ParticlesLayer, states: list[MotionState], start: int) -> tuple[np.ndarray, np.ndarray]:
    """Displacement (n, 2) and depth (n,) of the particles alive from frame `start` to the end."""
    before = None
    for i, st in enumerate(states):
        layer.render_cpu({"motion": st}, 0.0, DT)
        if i == start:
            p = layer.system.particles
            before = dict(zip(p.seed.tolist(), zip(p.pos.copy(), p.depth.copy(), strict=True), strict=True))
    p = layer.system.particles
    moves, depths = [], []
    for s, pos in zip(p.seed.tolist(), p.pos, strict=True):
        if s in before:
            moves.append(pos - before[s][0])
            depths.append(before[s][1])
    return np.asarray(moves), np.asarray(depths)


@pytest.mark.parametrize("name", ["pan_right", "pan_left", "tilt_up"])
def test_particles_move_with_the_camera_and_parallax(name):
    vx, vy = PANS[name]
    layer = particles_layer(drift_px_s=0.0, lifetime_s=[30.0, 30.0])
    moves, depths = _track(layer, analyzer_states("pan", n=40, vx=vx, vy=vy), start=10)
    assert len(moves) > 50
    axis = 0 if vx else 1
    expected_sign = -np.sign(vx or vy)
    assert np.mean(np.sign(moves[:, axis]) == expected_sign) > 0.95
    speed = np.abs(moves[:, axis])
    assert np.corrcoef(speed, depths)[0, 1] > 0.9  # near particles move faster
    lo, hi = layer.config.parallax
    near, far = speed[depths > 0.8].mean(), speed[depths < 0.2].mean()
    assert near / far > 0.6 * (lo + 0.9 * (hi - lo)) / (lo + 0.1 * (hi - lo))


def test_particles_fade_at_the_tv_and_are_sparse():
    layer = particles_layer()
    quad = [(100, 50), (220, 50), (220, 117.5), (100, 117.5)]
    for _ in range(90):
        img = layer.render_cpu({"tv_quad_wall": quad}, 0.0, DT)
    p = layer.system.particles
    inside = layer.tv.outside_distance(p.pos) < 0
    assert inside.any() and np.all(layer.weights()[inside] == 0)
    assert (img[..., 3] > 1e-3).mean() < 0.1  # sparse
    assert layer.system.count == layer.config.count


# -- config ------------------------------------------------------------------------------------


def _schema() -> dict:
    return json.loads((ROOT / "schemas" / "config.schema.json").read_text(encoding="utf-8"))


def _as_json(v):
    if isinstance(v, tuple):
        return [_as_json(x) for x in v]
    return v


@pytest.mark.parametrize(
    "cls,key", [(MotionGridConfig, "motion_grid_layer"), (ParticlesConfig, "particles_layer")]
)
def test_schema_defaults_match_the_dataclass(cls, key):
    props = _schema()["$defs"][key]["properties"]
    fields = {f.name: f.default for f in dataclasses.fields(cls)}
    assert set(props) == set(fields)
    for name, default in fields.items():
        assert props[name]["default"] == _as_json(default), name


def test_config_with_layers_validates(tmp_path):
    cfg = json.loads((ROOT / "schemas" / "examples" / "config.example.json").read_text(encoding="utf-8"))
    cfg["layers"] = {
        "motion_grid": {"enabled": True, "intensity": 0.1, "style": "dots"},
        "particles": {"enabled": False, "count": 80, "size_px": [1, 3]},
    }
    path = tmp_path / "c.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    loaded = load_config(path)
    grid = MotionGridLayer(loaded["layers"]["motion_grid"])
    parts = ParticlesLayer(loaded["layers"]["particles"])
    assert grid.config.style == "dots" and grid.intensity == 0.1 and grid.enabled
    assert parts.config.count == 80 and not parts.enabled and parts.config.size_px == (1.0, 3.0)
    bad = dict(cfg, layers={"motion_grid": {"intensty": 0.1}})
    assert list(Draft202012Validator(_schema()).iter_errors(bad))
    with pytest.raises(ValueError, match="intensty"):
        MotionGridConfig.from_dict({"intensty": 0.1})
    with pytest.raises(ValueError):
        ParticlesConfig.from_dict({"size_px": [5, 1]})
