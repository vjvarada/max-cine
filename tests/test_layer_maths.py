"""CPU tests for the glow and edge-extension maths: smoothing, zones, intensity 0 and the hard cut."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from maxcine.profile import ProfileError, load_config
from maxcine.render.layers.glow.zones import (
    RING,
    ROWS,
    edge_ring,
    edge_zones,
    glow_image,
    perimeter_fraction,
    ring_levels,
    ring_uv,
    sample_bilinear,
    tv_aspect,
    zones_to_levels,
)
from maxcine.render.layers.shared.colour import SRGB8_TO_LINEAR, linear_to_srgb, srgb_to_linear
from maxcine.render.layers.shared.geometry import apply_h, distance_outside, tv_height, wall_to_tv_uv
from maxcine.render.layers.shared.letterbox import Bars
from maxcine.render.layers.shared.settings import EdgeExtendSettings, GlowSettings
from maxcine.render.layers.shared.smoothing import Ema, ema_alpha

ROOT = Path(__file__).resolve().parents[1]
SIZE = (320, 180)
QUAD = np.array([[100.0, 50.0], [220.0, 50.0], [220.0, 117.5], [100.0, 117.5]])  # 16:9, off-centre in y
# Sample pixels (x, y down): just outside the left and top edges, the bottom-right corner, and
# halfway out to the left, where the falloff is about 0.3.
PIXELS = np.array([[97, 80], [160, 47], [223, 120], [60, 80]])


# --- smoothing ---------------------------------------------------------------------------------


def test_alpha_is_one_without_smoothing_and_zero_without_time():
    assert ema_alpha(1 / 60, 0) == 1.0
    assert ema_alpha(0.0, 100) == 0.0
    assert ema_alpha(-0.01, 100) == 0.0


def test_alpha_reaches_63_percent_after_one_time_constant():
    assert ema_alpha(0.1, 100) == pytest.approx(1 - math.exp(-1))


def test_alpha_is_frame_rate_independent():
    # Two frames of dt/2 leave the same remainder as one frame of dt.
    a_half = ema_alpha(1 / 120, 80)
    a_full = ema_alpha(1 / 60, 80)
    assert (1 - a_half) ** 2 == pytest.approx(1 - a_full)


def test_ema_starts_black_not_at_the_first_input():
    ema = Ema((2,))
    out = ema.update(np.array([1.0, 1.0]), 1 / 60, 100)
    assert np.all(out < 0.2)


# --- settings and schema -----------------------------------------------------------------------


def _schema_defaults(block):
    schema = json.loads((ROOT / "schemas" / "config.schema.json").read_text(encoding="utf-8"))
    props = schema["properties"]["layers"]["properties"][block]["properties"]
    return {k: v["default"] for k, v in props.items()}


def test_code_defaults_equal_schema_defaults():
    assert vars(GlowSettings()) == _schema_defaults("glow")
    assert vars(EdgeExtendSettings()) == _schema_defaults("edge_extend")


def test_settings_from_config_read_the_layers_block():
    cfg = load_config(ROOT / "schemas" / "examples" / "config.example.json")
    assert GlowSettings.from_config(cfg) == GlowSettings(**cfg["layers"]["glow"])
    assert EdgeExtendSettings.from_config({"layers": {"edge_extend": {"blur": 1}}}).blur == 1.0
    assert GlowSettings.from_config({}) == GlowSettings()
    assert GlowSettings.from_config({"layers": {"glow": {"smoothing_ms": 900}}}).smoothing_ms == 150.0


def test_top_level_intensity_is_not_applied_by_the_layers():
    assert GlowSettings.from_config({"intensity": 0.1}).intensity == GlowSettings().intensity


def test_standin_config_still_validates():
    assert load_config(ROOT / "config" / "standin.json")["intensity"] == 0.5


@pytest.mark.parametrize(
    "layers",
    [
        {"glow": {"smoothing_ms": 151}},
        {"edge_extend": {"intensity": 1.1}},
        {"glow": {"reach": 0}},
        {"edge_extend": {"blur": -0.1}},
        {"glow": {"colour": 1}},
        {"sparkle": {}},
    ],
)
def test_schema_rejects_bad_layer_settings(tmp_path, layers):
    cfg = json.loads((ROOT / "schemas" / "examples" / "config.example.json").read_text(encoding="utf-8"))
    cfg["layers"] = layers
    path = tmp_path / "c.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ProfileError):
        load_config(path)


# --- colour and geometry -----------------------------------------------------------------------


def test_srgb_round_trip_and_lut():
    v = np.linspace(0, 1, 11)
    assert np.allclose(linear_to_srgb(srgb_to_linear(v)), v)
    assert SRGB8_TO_LINEAR[0] == 0 and SRGB8_TO_LINEAR[255] == pytest.approx(1.0)


def test_homography_maps_the_corners_to_the_unit_square():
    uv = apply_h(wall_to_tv_uv(QUAD), QUAD)
    assert np.allclose(uv, [[0, 0], [1, 0], [1, 1], [0, 1]])


def test_distance_outside_is_zero_inside_and_rounded_at_corners():
    assert distance_outside(QUAD, np.array([160.0, 80.0])) == 0
    assert distance_outside(QUAD, np.array([90.0, 80.0])) == pytest.approx(10)
    assert distance_outside(QUAD, np.array([223.0, 121.5])) == pytest.approx(5)
    assert tv_height(QUAD) == pytest.approx(67.5)


# --- zones -------------------------------------------------------------------------------------


def test_uniform_frame_gives_uniform_zones_in_linear_light():
    z = edge_zones(np.full((144, 256, 3), 128, np.uint8), (0, 0, 1, 1))
    assert z.shape == (9, 16, 3)
    border = np.ones((9, 16), bool)
    border[1:-1, 1:-1] = False
    assert np.allclose(z[border], SRGB8_TO_LINEAR[128])
    assert np.all(z[~border] == 0)  # only the outer ring is computed: nothing samples the inside


def test_cached_zone_to_level_matrix_equals_the_step_by_step_maths():
    z = np.random.default_rng(1).random((9, 16, 3)).astype(np.float32)
    for aspect in (16 / 9, 4 / 3, 2.0):
        assert np.allclose(zones_to_levels(z, aspect), ring_levels(edge_ring(z, aspect)), atol=1e-5)


def test_zones_skip_the_letterbox_bars():
    f = np.zeros((144, 256, 3), np.uint8)
    f[18:126] = (200, 40, 40)
    full = edge_zones(f, (0, 0, 1, 1))
    inside = edge_zones(f, Bars(18, 18, 0, 0).active_area(256, 144))
    assert full[0, :, 0].max() < 0.1  # the top zones would be black
    assert np.allclose(inside[0, :, 0], SRGB8_TO_LINEAR[200])


def test_zones_keep_left_right_and_top_bottom_apart():
    f = np.zeros((144, 256, 3), np.uint8)
    f[:72, :, 0] = 255  # top half red
    f[72:, :, 2] = 255  # bottom half blue
    z = edge_zones(f, (0, 0, 1, 1))
    assert z[0, :, 0].min() > 0.99 and z[0, :, 2].max() == 0
    assert z[-1, :, 2].min() > 0.99 and z[-1, :, 0].max() == 0


def test_ring_walks_the_perimeter_clockwise_from_the_top_left():
    uv = ring_uv(16 / 9)
    assert uv.shape == (RING, 2)
    assert uv[0, 1] == 0 and uv[0, 0] < 0.05  # starts on the top edge, near TL
    assert uv[RING // 4, 0] > 0.5 and uv[RING // 4, 1] == 0  # still the top edge (it is the longest)
    assert uv[-1, 0] == 0 and uv[-1, 1] < 0.1  # ends on the left edge, near TL
    s = perimeter_fraction(uv, 16 / 9)
    assert np.allclose(s, (np.arange(RING) + 0.5) / RING)


def test_perimeter_fraction_is_continuous_round_each_corner():
    a = 16 / 9
    eps = 1e-6
    for corner, (x, y) in {"tl": (0, 0), "tr": (1, 0), "br": (1, 1), "bl": (0, 1)}.items():
        out = [x + (x - 0.5) * 0.6, y + (y - 0.5) * 0.6]  # diagonally out from the corner
        near = [[x - eps, y], [x, y - eps], [x + eps, y], [x, y + eps], out]
        f = perimeter_fraction(np.array(near, dtype=float), a)
        gap = np.abs((f - f[-1] + 0.5) % 1.0 - 0.5)  # distance on the loop
        assert np.all(gap < 1e-5), corner


def test_ring_levels_keep_a_uniform_ring_and_level_0_is_the_ring():
    ring = np.random.default_rng(3).random((RING, 3)).astype(np.float32)
    levels = ring_levels(ring)
    assert levels.shape == (ROWS, RING, 3)
    assert np.allclose(levels[0], ring, atol=1e-6)
    assert np.allclose(ring_levels(np.full((RING, 3), 0.3, np.float32)), 0.3, atol=1e-6)
    # The widest level is close to the mean colour.
    assert np.allclose(levels[-1], ring.mean(axis=0), atol=0.02)


def test_tv_aspect_of_the_test_quad():
    assert tv_aspect(QUAD) == pytest.approx(16 / 9)


def test_bilinear_sample_matches_texel_centres():
    grid = np.arange(4, dtype=np.float32).reshape(1, 4, 1)
    assert sample_bilinear(grid, np.array([0.125, 0.5]))[0] == pytest.approx(0)
    assert sample_bilinear(grid, np.array([0.25, 0.5]))[0] == pytest.approx(0.5)
    assert sample_bilinear(grid, np.array([0.0, 0.5]))[0] == pytest.approx(0)


# --- the glow image ----------------------------------------------------------------------------


def _levels(zones):
    return ring_levels(edge_ring(zones, tv_aspect(QUAD)))


def _flat(value):
    return _levels(np.full((9, 16, 3), value, np.float32))


def test_intensity_zero_gives_black():
    img = glow_image(_flat(1.0), QUAD, SIZE, GlowSettings(intensity=0.0))
    assert img.shape == (180, 320, 4)
    assert np.count_nonzero(img) == 0


def test_glow_is_full_at_the_edge_and_falls_off():
    s = GlowSettings(intensity=1.0, reach=0.9)
    near, far = glow_image(_flat(1.0), QUAD, SIZE, s, pixels=np.array([[99, 80], [5, 80]]))
    assert near[3] == pytest.approx(1.0, abs=0.01)
    d_far = (100 - 5.5) / 67.5
    # The light (linear) is the falloff; alpha is its display encoding.
    assert srgb_to_linear(far[:3]) == pytest.approx([math.exp(-3 * (d_far / 0.9) ** 2)] * 3, rel=1e-6)
    assert np.all(far[:3] <= far[3] + 1e-6)


def test_glow_colour_comes_from_the_nearest_edge():
    f = np.zeros((144, 256, 3), np.uint8)
    f[:, :128, 0] = 255  # left half red
    f[:, 128:, 2] = 255  # right half blue
    levels = _levels(edge_zones(f, (0, 0, 1, 1)))
    left, right = glow_image(levels, QUAD, SIZE, GlowSettings(), pixels=np.array([[97, 80], [223, 80]]))
    assert left[0] > 0.5 and left[2] < 0.01
    assert right[2] > 0.5 and right[0] < 0.01


# --- done-when 2 on the CPU reference: a hard cut makes no hard flash on the wall -----------------


def _wall_luminance(frames, dt, settings):
    """Run frames through zones -> smoothing -> glow; return linear luminance at PIXELS per frame."""
    ema = Ema((9, 16, 3))
    out = []
    for frame in frames:
        zones = ema.update(edge_zones(frame, (0, 0, 1, 1)), dt, settings.smoothing_ms)
        rgba = glow_image(_levels(zones), QUAD, SIZE, settings, pixels=PIXELS)
        out.append(srgb_to_linear(rgba[:, :3]) @ np.array([0.2126, 0.7152, 0.0722]))
    return np.array(out)  # frames x pixels


def _cut(first, second, n_before, n_after):
    a = np.full((144, 256, 3), first, np.uint8)
    b = np.full((144, 256, 3), second, np.uint8)
    return [a] * n_before + [b] * n_after


def _steady(level, settings):
    """The wall luminance that a flat frame settles to (smoothing off)."""
    instant = GlowSettings(intensity=settings.intensity, smoothing_ms=0, reach=settings.reach)
    return _wall_luminance(_cut(level, level, 0, 1), 1 / 60, instant)[0]


@pytest.mark.parametrize("fps", [30, 60, 144])
@pytest.mark.parametrize("smoothing_ms", [40, 100, 150])
@pytest.mark.parametrize("direction", ["black_to_white", "white_to_black"])
def test_hard_cut_is_spread_over_the_smoothing_window(fps, smoothing_ms, direction):
    dt = 1 / fps
    settings = GlowSettings(intensity=1.0, smoothing_ms=smoothing_ms)
    lo, hi = (0, 255) if direction == "black_to_white" else (255, 0)
    settle = int(6 * smoothing_ms / 1000 * fps) + 2
    lum = _wall_luminance(_cut(lo, hi, settle, settle), dt, settings)
    before = lum[settle - 1]
    step = _steady(hi, settings) - _steady(lo, settings)
    assert np.allclose(before, _steady(lo, settings), atol=0.01 * np.abs(step))
    assert np.all(np.abs(step) > 0.05), "the cut must move the wall"
    # No single frame jumps more than the smoothing allows: alpha of the step.
    alpha = ema_alpha(dt, smoothing_ms)
    jumps = np.abs(np.diff(lum[settle - 1 :], axis=0))
    assert np.all(jumps <= alpha * np.abs(step) * (1 + 1e-6) + 1e-9)
    # It takes at least the smoothing window (to within a frame) to cover 63% of the step.
    progress = (lum[settle:] - before) / step
    first_63 = np.argmax(progress >= 1 - math.exp(-1) - 1e-9, axis=0)
    assert np.all((first_63 + 1) * dt >= smoothing_ms / 1000 - dt)
    # And it does arrive: 99% within 5 time constants.
    assert np.all(progress[int(5 * smoothing_ms / 1000 * fps) + 1] >= 0.99)


def test_no_smoothing_follows_the_cut_in_one_frame():
    lum = _wall_luminance(_cut(0, 255, 3, 3), 1 / 60, GlowSettings(intensity=1.0, smoothing_ms=0))
    assert np.all(lum[2] == 0) and np.allclose(lum[3], lum[-1])


def test_start_up_fades_in_rather_than_flashing():
    settings = GlowSettings(intensity=1.0, smoothing_ms=100)
    lum = _wall_luminance(_cut(255, 255, 0, 30), 1 / 60, settings)
    assert np.all(lum[0] <= ema_alpha(1 / 60, 100) * _steady(255, settings) * (1 + 1e-6))


def test_a_clip_of_cuts_never_jumps_more_than_alpha():
    rng = np.random.default_rng(7)
    frames = []
    for _ in range(8):  # a cut every 0.25 s to a random flat colour
        frames += [np.full((144, 256, 3), rng.integers(0, 256, 3), np.uint8)] * 15
    settings = GlowSettings(intensity=1.0, smoothing_ms=100)
    lum = _wall_luminance(frames, 1 / 60, settings)
    alpha = ema_alpha(1 / 60, 100)
    assert np.all(np.abs(np.diff(lum, axis=0)) <= alpha * _steady(255, settings) * (1 + 1e-6))
