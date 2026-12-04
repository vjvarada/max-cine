"""Headless browser smoke test of the control panel (MC-6.2) against the in-memory mock of MC-6.1.

Playwright is not a project dependency, so this file skips under `uv run pytest`. Run it with any
Python that has Playwright and a Chromium:

    python -m pip install playwright pytest && python -m playwright install chromium
    python -m pytest tests/test_panel_smoke.py

Set MAXCINE_PANEL_SHOTS=<folder> to keep the screenshots (1280 px and 390 px wide).
"""

import os
import re
import threading
import time
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from tools.panel_mock_server import make_server  # noqa: E402

PAGES = ["status", "displays", "placement", "mask", "effects", "sync", "presets"]
WIDE = {"width": 1280, "height": 860}
PHONE = {"width": 390, "height": 844}


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch(headless=True)
        except Exception as e:  # noqa: BLE001 - no browser installed is a skip, not a failure
            pytest.skip(f"no Chromium for Playwright: {e}")
        yield b
        b.close()


@pytest.fixture
def mock():
    servers = []

    def start(**kw):
        srv = make_server(port=0, quiet=True, **kw)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return srv, f"http://127.0.0.1:{srv.server_port}/"

    yield start
    for srv in servers:
        srv.close()


@pytest.fixture
def shots(tmp_path):
    folder = Path(os.environ.get("MAXCINE_PANEL_SHOTS") or tmp_path)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def open_page(browser, url, viewport):
    page = browser.new_page(viewport=viewport)
    problems = []
    page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))

    def on_console(msg):
        # A 422 or 503 the panel handles still logs "Failed to load resource" in Chromium.
        if msg.type == "error" and "Failed to load resource" not in msg.text:
            problems.append(f"console: {msg.text}")

    page.on("console", on_console)
    page.goto(url)
    page.wait_for_selector("#connection[data-state=open]")
    return page, problems


def goto(page, name):
    page.evaluate(f"location.hash = '#/{name}'")
    page.wait_for_selector(f"#page-{name}:not([hidden])")
    page.wait_for_timeout(150)


def writes(srv, method=None, path=None):
    return [
        e for e in list(srv.api.log) if (method is None or e[0] == method) and (path is None or e[1] == path)
    ]


def wait_for(fn, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        v = fn()
        if v:
            return v
        time.sleep(0.05)
    return fn()


def center(locator):
    b = locator.bounding_box()
    return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2


def drag(page, locator, dx, dy, steps=12):
    x, y = center(locator)
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + dx, y + dy, steps=steps)
    page.mouse.up()


# ── done-when 2: dragging a corner sends PATCH /api/room-profile ──────────────────────────────


def test_dragging_a_tv_corner_patches_the_room_profile(browser, mock):
    srv, url = mock()
    page, problems = open_page(browser, url + "#/placement", WIDE)
    before = [list(p) for p in srv.api.profile["tv_quad"]]
    srv.api.log.clear()
    drag(page, page.locator(".handle-tv").nth(2), 40, 30)  # bottom-right corner
    patches = wait_for(lambda: writes(srv, "PATCH", "/api/room-profile"))
    assert patches, "no PATCH /api/room-profile was sent"
    assert all(set(body) == {"tv_quad"} for _, _, body in patches)
    final = wait_for(lambda: srv.api.profile["tv_quad"] != before and srv.api.profile["tv_quad"])
    assert final[2][0] > before[2][0] and final[2][1] > before[2][1], "the corner did not move right and down"
    assert final[0] == before[0], "the other corners must stay put"
    assert patches[-1][2]["tv_quad"] == final, "the last PATCH must carry the final position"
    assert "tv_rect" not in srv.api.profile
    page.close()
    assert not problems, problems


def test_whole_tv_drag_moves_rigidly_and_snaps_to_the_centre_lines(browser, mock):
    srv, url = mock()
    page, problems = open_page(browser, url + "#/placement", WIDE)
    r0 = dict(srv.api.profile["tv_rect"])  # cx 640 (on the centre line), cy 372 (12 px below it)
    W, H = 1280, 720

    # With Alt held there is no snapping: the TV keeps its height and only cx moves.
    srv.api.log.clear()
    page.keyboard.down("Alt")
    drag(page, page.locator(".handle-move"), 60, 0)
    page.keyboard.up("Alt")
    assert wait_for(lambda: srv.api.profile["tv_rect"]["cx"] != r0["cx"]), "the move handle sent nothing"
    page.wait_for_timeout(500)  # let the release value land
    r1 = dict(srv.api.profile["tv_rect"])
    patches = writes(srv, "PATCH", "/api/room-profile")
    assert patches and all(set(b) == {"tv_rect"} for _, _, b in patches), "a rect-form TV moves as tv_rect"
    assert r1["cx"] > r0["cx"] + 50 and r1["cy"] == r0["cy"]
    assert (r1["width"], r1["height"], r1["rotation_deg"]) == (r0["width"], r0["height"], r0["rotation_deg"])
    dx = r1["cx"] - r0["cx"]
    for (x0, y0), (x1, y1) in zip(
        [[x, y] for x, y in rect_quad(r0)], srv.api.profile["tv_quad"], strict=True
    ):
        assert x1 == pytest.approx(x0 + dx, abs=0.01) and y1 == pytest.approx(y0, abs=0.01)
    assert float(page.input_value("#tv-cx")) == pytest.approx(r1["cx"], abs=0.05), "fields follow the canvas"

    # Dragging the TV body back near the middle snaps the centre onto both centre lines.
    tv = page.locator(".handle-tv")
    (lx, ly), (rx, _) = center(tv.nth(0)), center(tv.nth(1))
    start = (lx + (rx - lx) * 0.2, ly + 40)  # inside the TV, away from the move handle
    target_dx = -(r1["cx"] - W / 2) * (rx - lx) / r1["width"] + 2
    page.mouse.move(*start)
    page.mouse.down()
    page.mouse.move(start[0] + target_dx, start[1] - 3, steps=10)
    page.wait_for_timeout(150)
    count_lamp = """() => { const c = document.querySelector('.stage canvas');
          const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
          let n = 0; for (let i = 0; i < d.length; i += 4)
            if (d[i] > 230 && d[i + 1] > 165 && d[i + 1] < 200 && d[i + 2] < 120) n++;
          return n; }"""
    while_snapped = page.evaluate(count_lamp)
    page.mouse.up()
    r2 = wait_for(lambda: srv.api.profile["tv_rect"]["cy"] == H / 2 and dict(srv.api.profile["tv_rect"]))
    assert r2, f"did not snap: {srv.api.profile['tv_rect']}"
    assert r2["cx"] == W / 2 and r2["cy"] == H / 2
    page.wait_for_timeout(300)
    after_release = page.evaluate(count_lamp)  # same TV position, guides cleared
    assert while_snapped - after_release > 300, (while_snapped, after_release)
    page.close()
    assert not problems, problems


def rect_quad(r):
    from tools.panel_mock_server import rect_to_quad

    return rect_to_quad(r)


def test_drag_is_throttled_and_the_release_value_is_sent(browser, mock):
    srv, url = mock()
    page, problems = open_page(browser, url + "#/placement", WIDE)
    x0, y0 = center(page.locator(".handle-tv").nth(1))
    srv.api.log.clear()
    elapsed = page.evaluate(
        """async ([x0, y0]) => {
          const h = document.querySelectorAll('.handle-tv')[1];
          const stage = document.querySelector('.stage');
          const ev = (type, x, y) => new PointerEvent(type, {bubbles: true, pointerId: 7, isPrimary: true,
            pointerType: 'mouse', button: 0, buttons: 1, clientX: x, clientY: y});
          h.dispatchEvent(ev('pointerdown', x0, y0));
          const t0 = performance.now();
          for (let i = 1; i <= 80; i++) {
            stage.dispatchEvent(ev('pointermove', x0 + i, y0 + i / 2));
            await new Promise((r) => setTimeout(r, 6));
          }
          stage.dispatchEvent(ev('pointerup', x0 + 80, y0 + 40));
          return performance.now() - t0;
        }""",
        [x0, y0],
    )
    page.wait_for_timeout(400)
    patches = writes(srv, "PATCH", "/api/room-profile")
    rate = len(patches) / (elapsed / 1000)
    assert 2 <= len(patches) <= elapsed / 50 + 3, f"{len(patches)} PATCHes in {elapsed:.0f} ms ({rate:.1f}/s)"
    x1, y1 = center(page.locator(".handle-tv").nth(1))
    assert abs(x1 - (x0 + 80)) < 1.5 and abs(y1 - (y0 + 40)) < 1.5, (
        "the handle did not end at the release point"
    )
    assert patches[-1][2]["tv_quad"] == srv.api.profile["tv_quad"]
    page.close()
    assert not problems, problems


# ── done-when 1: every page works against the mock ────────────────────────────────────────────


def test_every_page_works_wide(browser, mock, shots):
    srv, url = mock(without_glow=True)  # keeps the "not available yet" path covered
    page, problems = open_page(browser, url, WIDE)

    # Status: now playing, then live stats over the WebSocket after "Start live".
    goto(page, "status")
    assert "Lighthouse" in page.inner_text(".now-title")
    page.click("#btn-live")
    assert wait_for(lambda: srv.api.mode == "live")
    page.wait_for_function("parseFloat(document.querySelector('#strip-fps b').textContent) > 50")
    assert page.inner_text("#strip-mode") == "Live"
    page.wait_for_timeout(1200)  # a few stats ticks for the sparklines
    page.screenshot(path=str(shots / "wide-status.png"), full_page=True)

    # Displays: make the built-in screen the TV (it has no EDID name, so it is matched by device).
    goto(page, "displays")
    srv.api.log.clear()
    page.locator(".output").nth(0).get_by_role("button", name="Use as TV").click()
    put = wait_for(lambda: writes(srv, "PUT", "/api/config/display_roles"))
    assert put[-1][2] == {"tv": {"device_name": "\\\\.\\DISPLAY1"}, "projector": {"edid_name": "BenQ W2700"}}
    page.wait_for_selector(".output.is-tv >> text=Built-in screen")
    page.screenshot(path=str(shots / "wide-displays.png"), full_page=True)

    # Placement: numeric field (tv_rect), px / % toggle, keyboard nudge, wall corner, calibrate.
    goto(page, "placement")
    srv.api.log.clear()
    page.fill("#tv-w", "600")
    page.locator("#tv-w").press("Tab")
    rect = wait_for(
        lambda: srv.api.profile.get("tv_rect", {}).get("width") == 600 and srv.api.profile["tv_rect"]
    )
    assert rect, writes(srv)
    assert all(set(b) == {"tv_rect"} for _, _, b in writes(srv, "PATCH"))
    page.get_by_role("button", name="%", exact=True).click()
    assert abs(float(page.input_value("#tv-w")) - 600 / 1280 * 100) < 0.01
    page.get_by_role("button", name="px", exact=True).click()
    cx = rect["cx"]
    page.locator(".handle-move").focus()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("Shift+ArrowRight")
    assert wait_for(lambda: srv.api.profile["tv_rect"]["cx"] == cx + 11), srv.api.profile["tv_rect"]
    page.get_by_role("button", name="Wall corners").click()
    wall0 = [list(p) for p in srv.api.profile["wall_warp_quad"]]
    drag(page, page.locator(".handle-wall").nth(0), 30, 20)
    assert wait_for(lambda: srv.api.profile["wall_warp_quad"] != wall0)
    assert srv.api.profile["wall_warp_quad"][1:] == wall0[1:]
    page.get_by_role("switch", name="Show the grid and TV outline on the wall").click()
    assert wait_for(lambda: srv.api.mode == "calibrate")
    page.get_by_role("button", name="TV", exact=True).click()
    page.screenshot(path=str(shots / "wide-placement.png"), full_page=True)
    page.get_by_role("switch", name="Show the grid and TV outline on the wall").click()
    assert wait_for(lambda: srv.api.mode == "live"), "leaving calibrate returns to the mode before it"

    # Mask: dilation and feather go out together (the server replaces the whole mask).
    goto(page, "mask")
    srv.api.log.clear()
    page.get_by_role("spinbutton", name="Dark margin", exact=True).fill("12")
    page.get_by_role("spinbutton", name="Dark margin", exact=True).press("Tab")
    assert wait_for(lambda: srv.api.profile["mask"] == {"dilation_px": 12.0, "feather_px": 8.0})
    page.screenshot(path=str(shots / "wide-mask.png"), full_page=True)

    # Effects: overall strength and the motion grid save; edge extension is not in main's schema
    # yet, so only its panel shows the calm note.
    goto(page, "effects")
    page.get_by_role("spinbutton", name="Overall strength", exact=True).fill("35")
    page.get_by_role("spinbutton", name="Overall strength", exact=True).press("Tab")
    assert wait_for(lambda: srv.api.config["intensity"] == 0.35)
    page.get_by_role("switch", name="Edge extension").click()
    page.wait_for_selector("[data-layer=edge_extend] .note")
    assert "isn't available on this Max Cine service yet" in page.inner_text("[data-layer=edge_extend] .note")
    # on by default (the MC-1.9 schema default), so the click turned it off; the refused value stays shown
    assert page.get_by_role("switch", name="Edge extension").get_attribute("aria-checked") == "false"
    page.get_by_role("spinbutton", name="Motion grid intensity", exact=True).fill("30")
    page.get_by_role("spinbutton", name="Motion grid intensity", exact=True).press("Tab")
    assert wait_for(lambda: srv.api.config.get("layers", {}).get("motion_grid", {}).get("intensity") == 0.3)
    assert page.locator("[data-layer=motion_grid] .note").count() == 0
    page.screenshot(path=str(shots / "wide-effects.png"), full_page=True)

    # Sync: delay frames is an integer; the audio delay keeps the rest of the audio object.
    goto(page, "sync")
    page.get_by_role("spinbutton", name="Wall delay", exact=True).fill("5")
    page.get_by_role("spinbutton", name="Wall delay", exact=True).press("Tab")
    assert wait_for(lambda: srv.api.config["delay_frames"] == 5)
    assert "83 ms at 60 Hz" in page.inner_text("#page-sync")
    page.get_by_role("spinbutton", name="Sound delay", exact=True).fill("120")
    page.get_by_role("spinbutton", name="Sound delay", exact=True).press("Tab")
    assert wait_for(lambda: srv.api.config.get("audio", {}).get("delay_ms") == 120)
    assert page.locator("#page-sync .note").count() == 0
    page.screenshot(path=str(shots / "wide-sync.png"), full_page=True)

    # Presets: save, apply, delete (two clicks).
    goto(page, "presets")
    page.fill("#preset-name", "Movie night")
    page.click("button:has-text('Save preset')")
    assert wait_for(lambda: "Movie night" in srv.api.presets)
    page.wait_for_selector(".preset-list >> text=Movie night")
    page.screenshot(path=str(shots / "wide-presets.png"), full_page=True)
    srv.api.log.clear()
    page.get_by_role("button", name="Apply Movie night").click()
    assert wait_for(lambda: writes(srv, "POST", "/api/presets/Movie night/apply"))
    page.get_by_role("button", name="Delete Movie night").click()
    page.get_by_role("button", name="Confirm deleting Movie night").click()
    assert wait_for(lambda: "Movie night" not in srv.api.presets)
    page.wait_for_selector(".preset-list >> text=No presets yet")
    page.fill("#preset-name", "-oops")
    page.click("button:has-text('Save preset')")
    assert "Use up to 64" in page.inner_text("#preset-error")

    page.close()
    assert not problems, problems


def test_display_roles_keep_the_match_of_an_unchanged_role(browser, mock, shots):
    srv, url = mock()
    lg_tv = {"device_name": "\\\\.\\DISPLAY2"}
    srv.api.config["display_roles"] = {"tv": lg_tv, "projector": {"edid_name": "Gone"}}
    page, problems = open_page(browser, url + "#/displays", WIDE)
    assert "isn't connected" in page.inner_text("#page-displays .note")
    page.screenshot(path=str(shots / "wide-displays-missing-projector.png"), full_page=True)
    page.locator(".output").nth(2).get_by_role("button", name="Use as projector").click()
    put = wait_for(lambda: writes(srv, "PUT", "/api/config/display_roles"))
    assert put[-1][2] == {"tv": lg_tv, "projector": {"edid_name": "BenQ W2700"}}
    page.wait_for_selector("#page-displays .note", state="detached")
    page.close()
    assert not problems, problems


def test_each_layer_saves_alone_and_an_unknown_one_fails_alone(browser, mock, shots):
    srv, url = mock(without_glow=True)  # a service without glow or edge_extend: those fail alone
    page, problems = open_page(browser, url + "#/effects", WIDE)
    srv.api.log.clear()

    # Glow and the motion grid change at the same moment: glow is refused, the grid saves.
    page.get_by_role("switch", name="Glow").click()
    page.get_by_role("switch", name="Motion grid").click()
    assert wait_for(lambda: srv.api.config.get("layers", {}).get("motion_grid") == {"enabled": False})
    page.wait_for_selector("[data-layer=glow] .note")
    assert page.get_by_role("switch", name="Glow").get_attribute("aria-checked") == "false", "kept on screen"
    assert page.locator("[data-layer=motion_grid] .note").count() == 0
    assert page.locator("[data-layer=particles] .note").count() == 0

    # The grid's other controls, and particles: count, a size pair and a colour.
    page.get_by_role("switch", name="Motion grid").click()
    page.get_by_role("button", name="Dots").click()
    assert page.get_by_role("spinbutton", name="Motion grid dot size", exact=True).is_visible()
    assert not page.get_by_role("spinbutton", name="Motion grid line width", exact=True).is_visible()
    page.get_by_role("spinbutton", name="Particles how many", exact=True).fill("200")
    page.get_by_role("spinbutton", name="Particles how many", exact=True).press("Tab")
    page.get_by_role("spinbutton", name="Particles size, near", exact=True).fill("8")
    page.get_by_role("spinbutton", name="Particles size, near", exact=True).press("Tab")
    page.get_by_label("Motion grid colour", exact=True).evaluate(
        "(el) => { el.value = '#ff8000'; el.dispatchEvent(new Event('input', {bubbles: true}));"
        " el.dispatchEvent(new Event('change', {bubbles: true})); }"
    )
    want = {
        "motion_grid": {"enabled": True, "style": "dots", "color": [1.0, 0.502, 0.0]},
        "particles": {"count": 200, "size_px": [1.5, 8]},
    }
    assert wait_for(lambda: srv.api.config.get("layers") == want), srv.api.config.get("layers")

    # Every layer PATCH carries exactly one layer, and only the keys that changed.
    bodies = [b for _, _, b in writes(srv, "PATCH", "/api/config")]
    assert bodies and all(set(b) == {"layers"} and len(b["layers"]) == 1 for b in bodies), bodies
    assert {"layers": {"glow": {"enabled": False}}} in bodies

    # A size pair out of order is not sent.
    srv.api.log.clear()
    page.get_by_role("spinbutton", name="Particles size, far", exact=True).fill("9")
    page.get_by_role("spinbutton", name="Particles size, far", exact=True).press("Tab")
    page.wait_for_timeout(300)
    assert not writes(srv, "PATCH", "/api/config")
    assert "can't be more than" in page.locator("[data-layer=particles] .field-error").first.inner_text()
    page.screenshot(path=str(shots / "wide-effects-layers.png"), full_page=True)
    page.close()
    assert not problems, problems


def test_layers_save_when_the_service_has_them(browser, mock):
    srv, url = mock(with_glow=True)
    page, problems = open_page(browser, url + "#/effects", WIDE)
    page.get_by_role("switch", name="Edge extension").click()
    assert wait_for(lambda: srv.api.config["layers"]["edge_extend"]["enabled"] is True)
    assert srv.api.config["layers"]["glow"]["intensity"] == 0.7, (
        "sending layers must not reset the other layer"
    )
    page.get_by_role("spinbutton", name="Glow intensity", exact=True).fill("40")
    page.get_by_role("spinbutton", name="Glow intensity", exact=True).press("Tab")
    assert wait_for(lambda: srv.api.config["layers"]["glow"]["intensity"] == 0.4)
    assert page.locator("#page-effects .note").count() == 0
    bodies = [b for _, _, b in writes(srv, "PATCH", "/api/config")]
    assert all(len(b["layers"]) == 1 for b in bodies), bodies
    page.close()
    assert not problems, problems


def test_mode_unavailable_is_shown_calmly(browser, mock, shots):
    srv, url = mock(mode_unavailable=True)
    page, problems = open_page(browser, url, WIDE)
    page.click("#btn-live")
    page.wait_for_selector("#mode-note:not([hidden])")
    assert "isn't available in this build yet" in page.inner_text("#mode-note")
    assert srv.api.mode == "idle" and page.inner_text("#strip-mode") == "Idle"
    page.screenshot(path=str(shots / "wide-mode-unavailable.png"))
    page.close()
    assert not problems, problems


def test_reconnects_after_the_socket_drops(browser, mock):
    srv, url = mock()
    page, problems = open_page(browser, url, WIDE)
    page.evaluate(
        """() => { window.__sawClosed = false;
          new MutationObserver(() => {
            if (document.querySelector('#connection').dataset.state === 'closed') window.__sawClosed = true;
          }).observe(document.querySelector('#connection'), {attributes: true}); }"""
    )
    for c in list(srv.api.clients):
        c.close()
    page.wait_for_function("window.__sawClosed === true", timeout=3000)
    page.wait_for_selector("#connection[data-state=open]", timeout=6000)
    srv.api.mode = "live"
    srv.api._changed()
    page.wait_for_function("document.querySelector('#strip-mode').textContent.trim() === 'Live'")
    page.close()
    assert not problems, problems


def test_panel_geometry_matches_the_repo_maths(browser, mock):
    from maxcine.profile import tv_rect_to_quad

    srv, url = mock()
    page, _ = open_page(browser, url, WIDE)
    rects = [
        {"cx": 640, "cy": 360, "width": 640, "height": 360, "rotation_deg": 0},
        {"cx": 700.5, "cy": 300, "width": 500, "height": 281, "rotation_deg": 12.5},
        {"cx": 100, "cy": 600, "width": 80, "height": 45, "rotation_deg": -90},
    ]
    got = page.evaluate(
        """async (rects) => {
          const g = await import('/js/geometry.js');
          return rects.map((r) =>
            g.rectToQuad({cx: r.cx, cy: r.cy, w: r.width, h: r.height, rot: r.rotation_deg}));
        }""",
        rects,
    )
    for quad, rect in zip(got, rects, strict=True):
        for p, want in zip(quad, tv_rect_to_quad(rect), strict=True):
            assert p == pytest.approx(list(want), abs=1e-9)
    page.close()


# ── done-when 3: a 1280 px window and a phone-sized one ───────────────────────────────────────


def test_every_page_fits_a_phone(browser, mock, shots):
    srv, url = mock()
    page, problems = open_page(browser, url, PHONE)
    for name in PAGES:
        goto(page, name)
        page.wait_for_timeout(250)
        overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
        assert overflow <= 0, f"{name} scrolls sideways by {overflow} px at 390 px"
        page.screenshot(path=str(shots / f"phone-{name}.png"), full_page=True)
    goto(page, "placement")
    srv.api.log.clear()
    drag(page, page.locator(".handle-tv").nth(0), -15, -10)
    assert wait_for(lambda: writes(srv, "PATCH", "/api/room-profile")), "corner drag at 390 px sent nothing"
    assert page.locator(".mode-control #btn-live").is_visible()
    page.close()
    assert not problems, problems


def test_every_page_fits_1280(browser, mock, shots):
    srv, url = mock()
    page, problems = open_page(browser, url, WIDE)
    for name in PAGES:
        goto(page, name)
        overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
        assert overflow <= 0, f"{name} scrolls sideways by {overflow} px at 1280 px"
        assert re.search(name, page.title(), re.I)
    page.close()
    assert not problems, problems
