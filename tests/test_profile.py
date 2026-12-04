import copy
import json
import math
from pathlib import Path

import pytest

from maxcine.profile import ProfileError, load_config, load_room_profile, tv_rect_to_quad

EXAMPLES = Path(__file__).resolve().parents[1] / "schemas" / "examples"


def _write(tmp_path, data, name="f.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _example(name):
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


def test_example_config_validates():
    cfg = load_config(EXAMPLES / "config.example.json")
    assert cfg["display_roles"]["tv"]["edid_name"]
    assert 0 <= cfg["intensity"] <= 1


def test_example_room_profile_validates():
    profile = load_room_profile(EXAMPLES / "room-profile.example.json")
    assert len(profile["tv_quad"]) == 4


@pytest.mark.parametrize("intensity", [-0.1, 1.1])
def test_config_rejects_intensity_out_of_range(tmp_path, intensity):
    cfg = _example("config.example.json")
    cfg["intensity"] = intensity
    with pytest.raises(ProfileError, match="intensity"):
        load_config(_write(tmp_path, cfg))


def test_config_rejects_empty_display_match(tmp_path):
    cfg = _example("config.example.json")
    cfg["display_roles"]["tv"] = {}
    with pytest.raises(ProfileError):
        load_config(_write(tmp_path, cfg))


def test_config_rejects_missing_projector_role(tmp_path):
    cfg = _example("config.example.json")
    del cfg["display_roles"]["projector"]
    with pytest.raises(ProfileError):
        load_config(_write(tmp_path, cfg))


def test_config_rejects_flash_ceiling_above_three(tmp_path):
    cfg = _example("config.example.json")
    cfg["safety"]["max_flashes_per_second"] = 4
    with pytest.raises(ProfileError):
        load_config(_write(tmp_path, cfg))


def test_config_rejects_negative_delay(tmp_path):
    cfg = _example("config.example.json")
    cfg["delay_frames"] = -1
    with pytest.raises(ProfileError):
        load_config(_write(tmp_path, cfg))


def test_rect_to_quad_unrotated():
    quad = tv_rect_to_quad({"cx": 100, "cy": 50, "width": 40, "height": 20, "rotation_deg": 0})
    assert quad == [(80, 40), (120, 40), (120, 60), (80, 60)]


def test_rect_to_quad_rotated_90_is_clockwise_on_screen():
    quad = tv_rect_to_quad({"cx": 0, "cy": 0, "width": 40, "height": 20, "rotation_deg": 90})
    # The top-left corner (-20, -10) turns clockwise to the top-right (10, -20).
    expected = [(10, -20), (10, 20), (-10, 20), (-10, -20)]
    for got, want in zip(quad, expected, strict=True):
        assert math.dist(got, want) < 1e-9


def test_rect_only_profile_gets_a_derived_quad(tmp_path):
    data = _example("room-profile.example.json")
    del data["tv_quad"]
    profile = load_room_profile(_write(tmp_path, data))
    assert profile["tv_quad"] == [[560, 315], [1360, 315], [1360, 765], [560, 765]]


def test_quad_only_profile_is_accepted(tmp_path):
    data = _example("room-profile.example.json")
    del data["tv_rect"]
    assert load_room_profile(_write(tmp_path, data))["tv_quad"] == data["tv_quad"]


def test_profile_needs_one_tv_form(tmp_path):
    data = _example("room-profile.example.json")
    del data["tv_rect"], data["tv_quad"]
    with pytest.raises(ProfileError):
        load_room_profile(_write(tmp_path, data))


def test_disagreeing_tv_forms_are_rejected(tmp_path):
    data = _example("room-profile.example.json")
    data["tv_quad"] = copy.deepcopy(data["tv_quad"])
    data["tv_quad"][0][0] += 10
    with pytest.raises(ProfileError, match="disagree"):
        load_room_profile(_write(tmp_path, data))


def test_profile_rejects_three_point_warp(tmp_path):
    data = _example("room-profile.example.json")
    data["wall_warp_quad"] = data["wall_warp_quad"][:3]
    with pytest.raises(ProfileError):
        load_room_profile(_write(tmp_path, data))


def test_profile_rejects_negative_feather(tmp_path):
    data = _example("room-profile.example.json")
    data["mask"]["feather_px"] = -1
    with pytest.raises(ProfileError):
        load_room_profile(_write(tmp_path, data))
