import json
import math
from pathlib import Path

import numpy as np
import pytest

from maxcine.calib.manual import PlacementEditor, PlacementOverlay, default_profile
from maxcine.calib.manual import editor as ed
from maxcine.calib.manual import geometry as geo
from maxcine.calib.manual.profile_io import load_profile, save_profile
from maxcine.profile import load_room_profile, tv_rect_to_quad
from tools import tv_placement

ROOT = Path(__file__).resolve().parents[1]
SIZE = (1280, 720)


class FakeRenderer:
    output_size = SIZE

    def __init__(self):
        self.profiles = []
        self.overlay = None
        self.key_cb = self.button_cb = self.cursor_cb = None

    def on_key(self, cb):
        self.key_cb = cb

    def on_mouse_button(self, cb):
        self.button_cb = cb

    def on_cursor(self, cb):
        self.cursor_cb = cb

    def set_overlay(self, layer):
        self.overlay = layer

    def set_room_profile(self, profile):
        self.profiles.append(profile)


def make(tmp_path=None, profile=None):
    r = FakeRenderer()
    e = PlacementEditor(r, profile or default_profile(*SIZE), (tmp_path / "room.json") if tmp_path else None)
    e.attach()
    return r, e


def press(r, key, mods=0):
    r.key_cb(key, ed.ACTION_PRESS, mods)


# ---- geometry --------------------------------------------------------------------------------


@pytest.mark.parametrize("rot", [0, 17.5, 90, -33, 180])
def test_rect_quad_round_trip_and_matches_profile_module(rot):
    rect = {"cx": 600.0, "cy": 300.0, "width": 400.0, "height": 200.0, "rotation_deg": rot}
    quad = geo.rect_to_quad(rect)
    assert np.allclose(quad, tv_rect_to_quad(rect))
    back = geo.quad_to_rect(quad)
    for k in ("cx", "cy", "width", "height"):
        assert back[k] == pytest.approx(rect[k])
    assert math.cos(math.radians(back["rotation_deg"] - rot)) == pytest.approx(1.0)


def test_percent_pixel_conversion():
    rect = {"cx": 640.0, "cy": 360.0, "width": 320.0, "height": 180.0, "rotation_deg": 5.0}
    pct = geo.rect_to_percent(rect, SIZE)
    assert pct == {"cx": 50.0, "cy": 50.0, "width": 25.0, "height": 25.0, "rotation_deg": 5.0}
    assert geo.percent_to_rect(pct, SIZE) == rect


def test_clamp_rect_and_points():
    r = geo.clamp_rect({"cx": 5, "cy": 9999, "width": 200, "height": 100, "rotation_deg": 0}, SIZE)
    assert (r["cx"], r["cy"]) == (100.0, 670.0)
    big = geo.clamp_rect({"cx": 0, "cy": 0, "width": 5000, "height": 100, "rotation_deg": 0}, SIZE)
    assert big["width"] == pytest.approx(1280) and big["cx"] == pytest.approx(640)
    q = geo.rect_to_quad(
        geo.clamp_rect({"cx": 0, "cy": 0, "width": 900, "height": 500, "rotation_deg": 40}, SIZE)
    )
    assert q.min() >= -1e-6 and q[:, 0].max() <= 1280 + 1e-6 and q[:, 1].max() <= 720 + 1e-6
    p = geo.clamp_points([[-5, 10], [2000, 800]], SIZE)
    assert p.tolist() == [[0, 10], [1280, 720]]


def test_corner_pin_maps_render_corners_to_wall():
    wall = [[40, 30], [1200, 10], [1250, 700], [20, 690]]
    h = geo.corner_pin_matrix((1920, 1080), wall)
    got = geo.apply_homography(h, [[0, 0], [1920, 0], [1920, 1080], [0, 1080]])
    assert np.allclose(got, wall)


def test_mask_is_dark_on_tv_and_open_far_away():
    quad = geo.rect_to_quad({"cx": 640, "cy": 360, "width": 400, "height": 200, "rotation_deg": 10})
    ys, xs = np.mgrid[0:720:4, 0:1280:4]
    pts = np.column_stack([xs.ravel(), ys.ravel()]).astype(float)
    m = geo.tv_mask(pts, quad, dilation_px=10, feather_px=30)
    inside = geo.signed_distance_to_quad(pts, quad) <= 0
    assert (m[inside] == 0).all()  # no light on the TV
    near = (geo.signed_distance_to_quad(pts, quad) > 0) & (geo.signed_distance_to_quad(pts, quad) <= 10)
    assert (m[near] == 0).all()  # dilation margin is dark too
    assert m[geo.signed_distance_to_quad(pts, quad) > 40].min() == 1.0
    ramp = geo.tv_mask(pts, quad, dilation_px=10, feather_px=30, ramp_px=100)
    assert (ramp[inside] == 0).all() and ramp.max() == 1.0
    d = geo.signed_distance_to_quad(pts, quad)
    assert ramp[(d > 50) & (d < 60)].max() < 1.0  # still dimmed just past the feather


# ---- profile I/O -----------------------------------------------------------------------------


def test_save_reload_identical(tmp_path):
    r, e = make(tmp_path)
    e.set_rect(33.3, 41.7, 55.5, 30.25, 3.5, percent=True)
    e.adjust_mask("dilation_px", 7)
    path = tmp_path / "room.json"
    e.save()
    assert load_profile(path) == e.profile
    # a second save of the reloaded profile writes the same file
    first = path.read_text(encoding="utf-8")
    save_profile(path, load_profile(path))
    assert path.read_text(encoding="utf-8") == first
    assert not list(tmp_path.glob("*.tmp"))


def test_save_keeps_rect_when_numeric_and_drops_it_after_corner_edit(tmp_path):
    r, e = make(tmp_path)
    e.save()
    saved = json.loads((tmp_path / "room.json").read_text(encoding="utf-8"))
    assert "tv_rect" in saved and len(saved["tv_quad"]) == 4 and "wall_warp_quad" in saved and "mask" in saved
    press(r, ed.KEY_TAB)  # TV corners
    press(r, ed.KEY_RIGHT)
    e.save()
    saved = json.loads((tmp_path / "room.json").read_text(encoding="utf-8"))
    assert "tv_rect" not in saved
    assert load_profile(tmp_path / "room.json")["tv_quad"][0][0] == pytest.approx(e.tv[0][0])


def test_numbers_persist_across_restart(tmp_path):
    r, e = make(tmp_path)
    e.set_rect(700, 300, 500, 280, 4.0)
    e.save()
    r2, e2 = make(tmp_path, load_profile(tmp_path / "room.json"))
    assert e2.rect_now() == e.rect_now()
    assert r2.profiles[-1]["tv_rect"]["cx"] == 700


def test_failed_save_leaves_old_file(tmp_path):
    r, e = make(tmp_path)
    e.save()
    before = (tmp_path / "room.json").read_text(encoding="utf-8")
    e.mask["dilation_px"] = -1  # invalid
    with pytest.raises(Exception, match="dilation_px"):
        e.save()
    assert (tmp_path / "room.json").read_text(encoding="utf-8") == before
    assert not list(tmp_path.glob("*.tmp"))


def test_shipped_standin_profile_validates():
    p = load_room_profile(ROOT / "config" / "room-standin.json")
    assert p["projector_resolution"] == {"width": 1280, "height": 720}
    assert p["tv_rect"]["cx"] == 640 and p["tv_rect"]["cy"] == 360


# ---- editor ----------------------------------------------------------------------------------


def test_attach_hooks_renderer_and_pushes_profile():
    r, e = make()
    assert r.key_cb and r.button_cb and r.cursor_cb and isinstance(r.overlay, PlacementOverlay)
    assert len(r.profiles) == 1


def test_arrow_nudge_coarse_and_fine_rect_mode():
    r, e = make()
    x0, y0 = e.rect_now()["cx"], e.rect_now()["cy"]
    press(r, ed.KEY_RIGHT)
    press(r, ed.KEY_DOWN, ed.MOD_SHIFT)
    assert e.rect_now()["cx"] == x0 + 10 and e.rect_now()["cy"] == y0 + 1
    assert r.profiles[-1]["tv_rect"]["cx"] == x0 + 10


def test_scale_and_rotate_keys():
    r, e = make()
    w0 = e.rect_now()["width"]
    press(r, ed.KEY_EQUAL)
    assert e.rect_now()["width"] == pytest.approx(w0 * 1.05)
    press(r, ed.KEY_MINUS, ed.MOD_SHIFT)
    assert e.rect_now()["width"] == pytest.approx(w0 * 1.05 / 1.01)
    press(r, ed.KEY_RIGHT_BRACKET)
    press(r, ed.KEY_RIGHT_BRACKET, ed.MOD_SHIFT)
    assert e.rect_now()["rotation_deg"] == pytest.approx(1.1)
    press(r, ed.KEY_LEFT_BRACKET)
    assert e.rect_now()["rotation_deg"] == pytest.approx(0.1)
    assert np.allclose(e.tv, geo.rect_to_quad(e.rect_now()))


def test_width_height_mask_keys():
    r, e = make()
    w0, h0 = e.rect_now()["width"], e.rect_now()["height"]
    press(r, ed.KEY_PERIOD)
    press(r, ed.KEY_SEMICOLON, ed.MOD_SHIFT)
    assert (e.rect_now()["width"], e.rect_now()["height"]) == (w0 + 10, h0 - 1)
    d0, f0 = e.mask["dilation_px"], e.mask["feather_px"]
    press(r, ed.KEY_E)
    press(r, ed.KEY_Z, ed.MOD_SHIFT)
    assert e.mask == {"dilation_px": d0 + 5, "feather_px": f0 - 1}


def test_tab_cycles_modes_and_corner_nudge_and_select():
    r, e = make()
    press(r, ed.KEY_TAB)
    assert e.mode == "tv_corners"
    before = e.tv.copy()
    press(r, ed.KEY_LEFT)
    assert e.tv[0][0] == before[0][0] - 10 and (e.tv[1:] == before[1:]).all()
    assert "tv_rect" not in r.profiles[-1]
    press(r, ed.KEY_1 + 2)
    press(r, ed.KEY_UP, ed.MOD_SHIFT)
    assert e.tv[2][1] == before[2][1] - 1
    press(r, ed.KEY_TAB)
    assert e.mode == "wall_corners"
    wall0 = e.wall.copy()
    press(r, ed.KEY_RIGHT)  # moves corner 0 of the wall (selection reset on mode change)
    assert e.wall[0][0] == wall0[0][0] + 10
    press(r, ed.KEY_TAB)
    assert e.mode == "tv_rect"


def test_corner_mode_scale_and_rotate_about_centroid():
    r, e = make()
    press(r, ed.KEY_TAB)
    c0 = e.tv.mean(axis=0)
    press(r, ed.KEY_EQUAL)
    assert np.allclose(e.tv.mean(axis=0), c0)
    assert e.rect_now()["width"] == pytest.approx(640 * 1.05)
    press(r, ed.KEY_RIGHT_BRACKET)
    assert e.rect_now()["rotation_deg"] == pytest.approx(1.0)


def test_mouse_drag_nearest_handle():
    r, e = make()
    press(r, ed.KEY_TAB)
    corner = e.tv[2].copy()  # bottom-right
    r.button_cb(0, ed.ACTION_PRESS, corner[0] + 5, corner[1] - 4)
    r.cursor_cb(corner[0] + 50, corner[1] + 40)
    assert tuple(e.tv[2]) == (corner[0] + 50, corner[1] + 40)
    assert e.selected == 2
    r.button_cb(0, ed.ACTION_RELEASE, 0, 0)
    r.cursor_cb(10, 10)  # no drag after release
    assert tuple(e.tv[2]) == (corner[0] + 50, corner[1] + 40)


def test_mouse_press_far_from_handles_does_nothing():
    r, e = make()
    press(r, ed.KEY_TAB)
    n = len(r.profiles)
    r.button_cb(0, ed.ACTION_PRESS, 5, 5)
    r.cursor_cb(100, 100)
    assert len(r.profiles) == n


def test_mouse_drag_moves_rect_and_clamps():
    r, e = make()
    r.button_cb(0, ed.ACTION_PRESS, 640, 360)
    r.cursor_cb(-500, 5000)
    q = e.tv
    assert q.min() >= 0 and q[:, 0].max() <= 1280 and q[:, 1].max() <= 720


def test_clamping_inside_output_bounds_for_keys():
    r, e = make()
    for _ in range(200):
        press(r, ed.KEY_LEFT)
        press(r, ed.KEY_UP)
    assert e.tv.min() >= -1e-9
    press(r, ed.KEY_TAB)
    for _ in range(300):
        press(r, ed.KEY_RIGHT)
        press(r, ed.KEY_DOWN)
    assert e.tv[0][0] == 1280 and e.tv[0][1] == 720
    for _ in range(100):
        press(r, ed.KEY_EQUAL)
    assert e.tv.min() >= 0 and e.tv[:, 0].max() <= 1280 and e.tv[:, 1].max() <= 720


def test_set_room_profile_called_on_every_change():
    r, e = make()
    n = len(r.profiles)
    keys = [ed.KEY_LEFT, ed.KEY_EQUAL, ed.KEY_RIGHT_BRACKET, ed.KEY_PERIOD, ed.KEY_E, ed.KEY_X]
    for i, k in enumerate(keys, 1):
        press(r, k)
        assert len(r.profiles) == n + i
    r.button_cb(0, ed.ACTION_PRESS, 600, 300)
    r.cursor_cb(610, 310)
    assert len(r.profiles) == n + len(keys) + 1
    e.set_rect(50, 50, 20, 20, percent=True)
    assert len(r.profiles) == n + len(keys) + 2
    # mode change, grid, release do not change the profile
    press(r, ed.KEY_TAB)
    press(r, ed.KEY_G)
    assert len(r.profiles) == n + len(keys) + 2


def test_numeric_change_moves_mask_at_once():
    r, e = make()
    pt = np.array([[640.0, 360.0], [100.0, 100.0]])
    p0 = r.profiles[-1]
    assert geo.tv_mask(pt, p0["tv_quad"], **{k: p0["mask"][k] for k in ("dilation_px", "feather_px")})[1] == 1
    e.set_rect(10, 14, 12, 12, 0, percent=True)  # moves TV onto the second point
    p1 = r.profiles[-1]
    m = geo.tv_mask(
        pt, p1["tv_quad"], dilation_px=p1["mask"]["dilation_px"], feather_px=p1["mask"]["feather_px"]
    )
    assert m[1] == 0 and m[0] == 1


def test_revert_and_esc_and_grid(tmp_path):
    exits = []
    r = FakeRenderer()
    e = PlacementEditor(r, default_profile(*SIZE), tmp_path / "r.json", on_exit=lambda: exits.append(1))
    e.attach()
    start = e.profile
    press(r, ed.KEY_RIGHT)
    assert e.dirty
    press(r, ed.KEY_R)
    assert e.profile == start and r.profiles[-1] == start and not e.dirty
    press(r, ed.KEY_G)
    assert e.show_grid
    assert e.on_frame()
    press(r, ed.KEY_ESCAPE)
    assert e.done and exits == [1] and not e.on_frame()


def test_save_key_writes_file_and_revert_goes_to_saved(tmp_path):
    r, e = make(tmp_path)
    press(r, ed.KEY_RIGHT)
    press(r, ed.KEY_S)
    assert (tmp_path / "room.json").exists() and not e.dirty
    press(r, ed.KEY_RIGHT)
    press(r, ed.KEY_R)
    assert e.rect_now()["cx"] == 650


# ---- overlay ---------------------------------------------------------------------------------


def test_overlay_draws_outline_handles_hud_and_grid():
    r, e = make()
    img = r.overlay.render_rgba()
    assert img.shape == (720, 1280, 4)
    x, y = (int(v) for v in e.tv[0])
    assert tuple(img[y, x]) == (255, 255, 0, 255)  # handle at the corner
    assert (img[360, int(e.tv[0][0])] != 0).any()  # left TV edge midpoint
    assert (img[:60, :200] != 0).any()  # HUD
    off = int((img[:, :, 3] > 0).sum())
    e.show_grid = True
    assert int((r.overlay.render_rgba()[:, :, 3] > 0).sum()) > off
    # premultiplied and opaque-or-clear
    assert set(np.unique(img[:, :, 3])) <= {0, 255}


def test_overlay_layer_uploads_only_when_changed():
    class Tex:
        writes = 0

        def write(self, data):
            Tex.writes += 1

        def release(self):
            pass

    class Ctx:
        made = 0

        def texture(self, size, comps, data):
            Ctx.made += 1
            return Tex()

    r, e = make()
    ctx = Ctx()
    r.overlay.setup(ctx, SIZE)
    r.overlay.render(ctx, {}, 0.0, 0.016)
    r.overlay.render(ctx, {}, 0.1, 0.016)
    assert Ctx.made == 1 and Tex.writes == 0
    press(r, ed.KEY_RIGHT)
    r.overlay.render(ctx, {}, 0.2, 0.016)
    assert Tex.writes == 1


# ---- CLI -------------------------------------------------------------------------------------


def test_cli_set_show_and_percent(tmp_path, capsys):
    path = tmp_path / "p.json"
    assert (
        tv_placement.main(
            [
                "set",
                "--profile",
                str(path),
                "--cx",
                "500",
                "--cy",
                "300",
                "--w",
                "400",
                "--h",
                "200",
                "--rot",
                "10",
            ]
        )
        == 0
    )
    p = load_room_profile(path)
    assert p["tv_rect"]["rotation_deg"] == 10 and len(p["tv_quad"]) == 4
    tv_placement.main(
        ["set", "--profile", str(path), "--cx", "50", "--cy", "50", "--w", "50", "--h", "50", "--percent"]
    )
    p = load_profile(path)
    assert p["tv_rect"] == {"cx": 640.0, "cy": 360.0, "width": 640.0, "height": 360.0, "rotation_deg": 0.0}
    capsys.readouterr()
    assert tv_placement.main(["show", "--profile", str(path)]) == 0
    assert "cx=640.0" in capsys.readouterr().out


def test_cli_edit_without_renderer_exits_zero(capsys):
    try:
        import maxcine.render.core.renderer  # noqa: F401

        pytest.skip("renderer present")
    except ImportError:
        pass
    assert tv_placement.main(["edit", "--profile", "x.json"]) == 0
    assert "needs MC-1.5 merged" in capsys.readouterr().out
