"""The control server: REST and WebSocket API over the state store and an AppBackend."""

from __future__ import annotations

import asyncio
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Body, FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .backend import (
    AppBackend,
    BackendUnavailable,
    LiveBackend,
    now_playing_to_json,
    output_to_json,
)
from .store import NotFound, StateStore, ValidationFailure

DEFAULT_PORT = 8770
STATS_PERIOD_S = 0.5
PANEL_DIR = Path(__file__).resolve().parent / "panel"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


class ApiError(Exception):
    def __init__(self, status: int, code: str, detail: str) -> None:
        self.status, self.code, self.detail = status, code, detail


class ModeBody(BaseModel):
    mode: Literal["idle", "live", "calibrate"]


class Service:
    """State, version and change fan-out. Request handlers are sync, so they run in a thread pool."""

    def __init__(self, store: StateStore, backend: AppBackend) -> None:
        self.store, self.backend = store, backend
        self.lock = threading.RLock()
        self.version = 0
        self.mode = "idle"
        self._subs: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[None]]] = []

    def snapshot(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "stats": self.backend.stats(),
            "now_playing": now_playing_to_json(self.backend.now_playing()),
            "displays": [output_to_json(o) for o in self.backend.displays()],
            "config": self.store.config,
            "room_profile": self.store.room_profile,
            "presets": self.store.preset_names(),
            "version": self.version,
        }

    def subscribe(self) -> asyncio.Queue[None]:
        q: asyncio.Queue[None] = asyncio.Queue(maxsize=1)  # a pending token means "state is dirty"
        self._subs.append((asyncio.get_running_loop(), q))
        return q

    def unsubscribe(self, q: asyncio.Queue[None]) -> None:
        self._subs = [s for s in self._subs if s[1] is not q]

    def changed(self) -> None:
        self.version += 1
        for loop, q in list(self._subs):
            loop.call_soon_threadsafe(_poke, q)

    def check_match(self, request: Request) -> None:
        want = request.headers.get("if-match")
        if want is not None and want.strip('"') != str(self.version):
            raise ApiError(409, "version_conflict", f"state is at version {self.version}, not {want}")


def _poke(q: asyncio.Queue[None]) -> None:
    if q.empty():
        q.put_nowait(None)


def create_app(backend: AppBackend, store: StateStore | None = None, *, port: int = DEFAULT_PORT) -> FastAPI:
    store = store or StateStore()
    if isinstance(backend, LiveBackend):
        backend.bind(lambda: store.config, lambda: store.room_profile)
    svc = Service(store, backend)
    origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        backend.close()

    app = FastAPI(
        title="Max Cine control", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan
    )
    app.state.service = svc

    @app.exception_handler(ApiError)
    async def _api_error(_r: Request, exc: ApiError):
        return JSONResponse({"error": exc.code, "detail": exc.detail}, status_code=exc.status)

    @app.exception_handler(ValidationFailure)
    async def _invalid(_r: Request, exc: ValidationFailure):
        return JSONResponse({"error": "validation", "detail": str(exc)}, status_code=422)

    @app.exception_handler(RequestValidationError)
    async def _bad_request(_r: Request, exc: RequestValidationError):
        detail = "; ".join(f"{'/'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        return JSONResponse({"error": "validation", "detail": detail}, status_code=422)

    @app.exception_handler(NotFound)
    async def _not_found(_r: Request, exc: NotFound):
        return JSONResponse({"error": "not_found", "detail": str(exc)}, status_code=404)

    @app.exception_handler(BackendUnavailable)
    async def _unavailable(_r: Request, exc: BackendUnavailable):
        return JSONResponse({"error": "unavailable", "detail": str(exc)}, status_code=503)

    @app.middleware("http")
    async def _origin_guard(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method not in SAFE_METHODS and origin is not None and origin not in origins:
            return JSONResponse(
                {"error": "forbidden_origin", "detail": f"origin {origin!r} is not the panel's"},
                status_code=403,
            )
        return await call_next(request)

    # --- reads --------------------------------------------------------------------------------

    @app.get("/api/state")
    def get_state():
        return svc.snapshot()

    @app.get("/api/displays")
    def get_displays():
        return [output_to_json(o) for o in backend.displays()]

    @app.get("/api/room-profile")
    def get_room_profile():
        return store.room_profile

    @app.get("/api/presets")
    def get_presets():
        return store.preset_names()

    # --- writes -------------------------------------------------------------------------------

    def _write(request: Request, action):
        with svc.lock:
            svc.check_match(request)
            result = action()
            svc.changed()
            return result

    @app.put("/api/config/display_roles")
    def put_display_roles(request: Request, body: Annotated[dict[str, Any], Body()]):
        def act():
            config = store.set_display_roles(body)
            backend.submit("set_config", config)
            return config

        return _write(request, act)

    @app.patch("/api/config")
    def patch_config(request: Request, body: Annotated[dict[str, Any], Body()]):
        def act():
            config = store.patch_config(body)
            backend.submit("set_config", config)
            return config

        return _write(request, act)

    @app.put("/api/room-profile")
    def put_room_profile(request: Request, body: Annotated[dict[str, Any], Body()]):
        def act():
            profile = store.set_room_profile(body)
            backend.submit("set_room_profile", profile)
            return profile

        return _write(request, act)

    @app.patch("/api/room-profile")
    def patch_room_profile(request: Request, body: Annotated[dict[str, Any], Body()]):
        def act():
            profile = store.patch_room_profile(body)
            backend.submit("set_room_profile", profile)
            return profile

        return _write(request, act)

    @app.post("/api/mode")
    def post_mode(request: Request, body: ModeBody):
        def act():
            backend.set_mode(body.mode)  # may raise BackendUnavailable: nothing changes then
            svc.mode = body.mode
            return {"mode": svc.mode}

        return _write(request, act)

    @app.post("/api/presets", status_code=201)
    def post_preset(request: Request, body: Annotated[dict[str, Any], Body()]):
        name = body.get("name")
        if not isinstance(name, str):
            raise ValidationFailure("name: a string is required")
        if set(body) - {"name", "config"}:
            raise ValidationFailure("body takes only name and optionally config")
        return _write(request, lambda: {"name": name, "config": store.save_preset(name, body.get("config"))})

    @app.post("/api/presets/{name}/apply")
    def apply_preset(name: str, request: Request):
        def act():
            config = store.set_config(store.get_preset(name))
            backend.submit("set_config", config)
            return config

        return _write(request, act)

    @app.delete("/api/presets/{name}")
    def delete_preset(name: str, request: Request):
        return _write(request, lambda: (store.delete_preset(name), {"deleted": name})[1])

    # --- events -------------------------------------------------------------------------------

    @app.websocket("/api/events")
    async def events(ws: WebSocket):
        origin = ws.headers.get("origin")
        if origin is not None and origin not in origins:
            await ws.close(code=1008)
            return
        await ws.accept()
        q = svc.subscribe()
        try:
            await ws.send_json({"type": "state", **svc.snapshot()})
            loop = asyncio.get_running_loop()
            next_stats = loop.time() + STATS_PERIOD_S
            while True:
                try:
                    await asyncio.wait_for(q.get(), timeout=max(0.0, next_stats - loop.time()))
                    await ws.send_json({"type": "state", **svc.snapshot()})
                except TimeoutError:
                    await ws.send_json({"type": "stats", **backend.stats()})
                    next_stats = loop.time() + STATS_PERIOD_S
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            svc.unsubscribe(q)

    if PANEL_DIR.is_dir():  # MC-6.2 builds this folder; mount last so /api wins
        app.mount("/", StaticFiles(directory=PANEL_DIR, html=True), name="panel")
    return app
