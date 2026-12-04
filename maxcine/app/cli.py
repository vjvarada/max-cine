"""The `maxcine` command: `maxcine run` (service + live app + panel window + tray) and `maxcine panel`.

The panel opens as an Edge `--app` window on its own browser profile, so the window is a process we own
and can close on quit (a shared profile would hand the window to an already running Edge). Without
Edge, the default browser opens the panel and cannot be closed from here.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .server import DEFAULT_PORT

LOOPBACK = "127.0.0.1"
START_TIMEOUT_S = 40.0


def panel_url(port: int = DEFAULT_PORT) -> str:
    return f"http://{LOOPBACK}:{port}/"


def find_edge() -> str | None:
    found = shutil.which("msedge")
    if found:
        return found
    for var in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
        base = os.environ.get(var)
        if base:
            candidate = Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            if candidate.exists():
                return str(candidate)
    return None


class PanelWindow:
    """The panel as an app window. `open()` is idempotent while the window process lives."""

    def __init__(self, url: str, profile_dir: Path | None = None, edge: str | None = None) -> None:
        self.url, self.profile_dir = url, profile_dir
        self.edge = edge if edge is not None else find_edge()
        self.proc: subprocess.Popen | None = None

    def command(self) -> list[str] | None:
        if not self.edge:
            return None
        cmd = [self.edge, f"--app={self.url}", "--no-first-run", "--no-default-browser-check"]
        if self.profile_dir is not None:
            cmd.append(f"--user-data-dir={self.profile_dir}")
        return cmd

    def open(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return  # already open
        cmd = self.command()
        if cmd is None:
            webbrowser.open(self.url)
            return
        self.proc = subprocess.Popen(cmd)

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None or proc.poll() is not None:
            return
        if sys.platform == "win32":  # the whole tree: Edge spawns renderer and GPU children
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False)
        else:
            proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def post_mode(port: int, mode: str, timeout: float = 60.0) -> tuple[bool, str]:
    """POST /api/mode on the running service. Returns (ok, detail)."""
    req = urllib.request.Request(
        f"{panel_url(port)}api/mode",
        data=json.dumps({"mode": mode}).encode(),
        headers={"Content-Type": "application/json", "Origin": f"http://{LOOPBACK}:{port}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310  loopback only
            return True, r.read().decode()
    except urllib.error.HTTPError as exc:
        try:
            return False, json.loads(exc.read().decode()).get("detail", str(exc))
        except (ValueError, AttributeError):
            return False, str(exc)
    except OSError as exc:
        return False, str(exc)


class Service:
    """uvicorn on a thread, around `create_app(LiveBackend)`."""

    def __init__(self, app: Any, port: int) -> None:
        import uvicorn

        self.app, self.port = app, port
        self.server = uvicorn.Server(uvicorn.Config(app, host=LOOPBACK, port=port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, name="maxcine-server", daemon=True)

    def start(self, timeout: float = START_TIMEOUT_S) -> bool:
        self.thread.start()
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.server.started:
                return True
            if not self.thread.is_alive():
                return False
            time.sleep(0.05)
        return False

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=15)  # the app's lifespan closes the backend on the way out

    @property
    def mode(self) -> str:
        return self.app.state.service.mode


def tray_image():
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((2, 2, 61, 61), radius=12, fill=(24, 24, 28, 255))
    d.rectangle((20, 22, 43, 41), fill=(240, 240, 240, 255))  # the TV
    d.rectangle((12, 14, 51, 49), outline=(255, 176, 64, 255), width=3)  # the glow around it
    return img


def build_tray(
    mode: Callable[[], str],
    open_panel: Callable[[], None],
    set_mode: Callable[[str], None],
    quit_app: Callable[[], None],
):
    """The tray icon (pystray, LGPL-3.0, used as a library). Not started."""
    import pystray

    def toggle(_icon, _item) -> None:
        set_mode("idle" if mode() == "live" else "live")

    menu = pystray.Menu(
        pystray.MenuItem("Open panel", lambda *_: open_panel(), default=True),
        pystray.MenuItem(lambda _item: "Stop live" if mode() == "live" else "Start live", toggle),
        pystray.MenuItem(
            "Calibrate", lambda *_: set_mode("calibrate"), checked=lambda _i: mode() == "calibrate"
        ),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit", lambda *_: quit_app()),
    )
    return pystray.Icon("maxcine", tray_image(), "Max Cine", menu)


def cmd_panel(args: argparse.Namespace) -> int:
    PanelWindow(panel_url(args.port)).open()
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .backend import LiveBackend
    from .server import create_app
    from .store import StateStore

    store = StateStore()
    if args.config:
        from maxcine.profile import load_config

        store.set_config(load_config(args.config))
    if args.profile:
        from maxcine.profile import load_room_profile

        store.set_room_profile(load_room_profile(args.profile))
    backend = LiveBackend()
    service = Service(create_app(backend, store, port=args.port), args.port)
    window = PanelWindow(panel_url(args.port), profile_dir=store.home / "panel-window")
    quitting = threading.Event()
    tray: Any = None

    def set_mode(mode: str) -> None:
        def work() -> None:
            ok, detail = post_mode(args.port, mode)
            if not ok:
                print(f"maxcine: mode {mode}: {detail}", file=sys.stderr)
            if tray is not None:
                tray.update_menu()

        threading.Thread(target=work, name="maxcine-mode", daemon=True).start()

    def quit_app() -> None:
        quitting.set()
        if tray is not None:
            tray.stop()

    print(f"maxcine: starting the control service on {panel_url(args.port)}")
    if not service.start():
        print(f"maxcine: the service did not start (is port {args.port} in use?)", file=sys.stderr)
        return 1
    try:
        ok, detail = post_mode(args.port, "live")
        if not ok:
            print(f"maxcine: live did not start: {detail}", file=sys.stderr)
        if not args.no_window:
            window.open()
        if args.no_tray:
            while not quitting.wait(0.25):
                pass
        else:
            tray = build_tray(lambda: service.mode, window.open, set_mode, quit_app)
            tray.run()  # blocks until Quit
    except KeyboardInterrupt:
        pass
    finally:
        window.close()
        service.stop()
        backend.close()
    print("maxcine: stopped")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="maxcine", description="Max Cine: ambient projector")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="start the service, the live wall, the tray and the panel window")
    run.add_argument("--config", type=Path, help="load this config file into the state store first")
    run.add_argument("--profile", type=Path, help="load this room profile into the state store first")
    run.add_argument("--port", type=int, default=DEFAULT_PORT)
    run.add_argument("--no-window", action="store_true", help="do not open the panel window")
    run.add_argument("--no-tray", action="store_true", help="no tray icon (Ctrl+C quits)")
    run.set_defaults(func=cmd_run)
    panel = sub.add_parser("panel", help="open the panel of a running service")
    panel.add_argument("--port", type=int, default=DEFAULT_PORT)
    panel.set_defaults(func=cmd_panel)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
