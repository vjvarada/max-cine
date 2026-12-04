from pathlib import Path

import pytest

from maxcine.displays import DisplayError, Output, resolve_role, role_matches
from maxcine.profile import load_config
from tools.display_audit import format_table, roles_snippet

STANDIN = Path(__file__).resolve().parents[1] / "config" / "standin.json"


def _out(device, edid, connector, bounds, scale=1.0, rotation=0):
    return Output(
        device_name=device,
        edid_name=edid,
        manufacturer="X",
        connector=connector,
        adapter_luid="0:183d6",
        adapter_name="Intel(R) UHD Graphics",
        bounds=bounds,
        native_resolution=bounds[2:],
        refresh_hz=60.0,
        rotation=rotation,
        dpi_scale=scale,
        scaled_bounds=bounds,
    )


FAKE = [
    _out("\\\\.\\DISPLAY1", "", "internal", (0, 0, 3840, 2400), 2.5),
    _out("\\\\.\\DISPLAY2", "BenQ G2420HD", "displayport", (3840, 0, 1080, 1920), 1.0, 90),
]


def test_standin_config_validates():
    assert load_config(STANDIN)["display_roles"]["projector"]["edid_name"] == "BenQ G2420HD"


def test_resolve_both_roles_from_standin():
    cfg = load_config(STANDIN)
    assert resolve_role(cfg, "tv", FAKE).device_name == "\\\\.\\DISPLAY1"
    projector = resolve_role(cfg, "projector", FAKE)
    assert projector.edid_name == "BenQ G2420HD"
    assert projector.adapter_name.startswith("Intel")


def test_match_by_connector_and_case_insensitive():
    assert role_matches({"connector": "DisplayPort"}, FAKE[1])
    assert not role_matches({"connector": "hdmi"}, FAKE[1])


def test_all_keys_must_match():
    assert not role_matches({"edid_name": "BenQ G2420HD", "connector": "hdmi"}, FAKE[1])


def test_no_match_and_ambiguous():
    cfg = {"display_roles": {"tv": {"connector": "hdmi"}, "projector": {"connector": "internal"}}}
    with pytest.raises(DisplayError):
        resolve_role(cfg, "tv", FAKE)
    two = [FAKE[0], _out("\\\\.\\DISPLAY3", "", "internal", (0, 0, 10, 10))]
    with pytest.raises(DisplayError):
        resolve_role(cfg, "projector", two)


def test_unknown_role():
    with pytest.raises(ValueError):
        resolve_role(load_config(STANDIN), "tv2", FAKE)


def test_snippet_and_table_round_trip():
    snippet = roles_snippet(FAKE)
    assert snippet["display_roles"]["tv"] == {"device_name": "\\\\.\\DISPLAY1"}
    assert snippet["display_roles"]["projector"] == {"edid_name": "BenQ G2420HD"}
    table = format_table(FAKE)
    assert "3840x2400" in table and "likely the projector" in table
