"""maxcine CLI pieces that need no window: the Edge command line and the tray menu wiring."""

from __future__ import annotations

from pathlib import Path

from maxcine.app import cli


def test_panel_command_is_an_edge_app_window_on_its_own_profile():
    w = cli.PanelWindow("http://127.0.0.1:8770/", Path("prof"), edge="msedge.exe")
    cmd = w.command()
    assert cmd[0] == "msedge.exe" and "--app=http://127.0.0.1:8770/" in cmd
    assert any(c.startswith("--user-data-dir=") for c in cmd)


def test_no_edge_means_no_command_and_close_is_safe():
    w = cli.PanelWindow("http://x/", None, edge="")
    w.edge = None
    assert w.command() is None
    w.close()  # nothing open


def test_tray_menu_items_and_actions():
    calls, state = [], {"mode": "idle"}
    tray = cli.build_tray(lambda: state["mode"], lambda: calls.append("open"),
                          lambda m: calls.append(m), lambda: calls.append("quit"))  # fmt: skip
    items = [i for i in tray.menu.items if not i.text.startswith("-")]
    texts = [i.text for i in items]
    assert texts == ["Open panel", "Start live", "Calibrate", "Quit"]
    for item in items:
        if item.text in ("Open panel", "Start live", "Calibrate", "Quit"):
            item(tray)
    state["mode"] = "live"
    assert items[1].text == "Stop live"
    items[1](tray)
    assert calls == ["open", "live", "calibrate", "quit", "idle"]
