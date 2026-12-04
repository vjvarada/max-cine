"""PlacementEditor: set where the TV and the wall are in the projector image, live on the projector.

Attach it to a Renderer (the pinned MC-1.5 API: on_key, on_mouse_button, on_cursor, set_overlay,
set_room_profile). It never draws itself; the overlay layer (overlay.py) reads its state.

Keys (glfw codes; the Shift modifier makes a step fine):
  Tab        cycle mode: TV rect (numeric) -> TV corners -> wall corners
  arrows     move (rect: centre; corner modes: the selected corner)   coarse 10 px, fine 1 px
  1..4       select a corner (corner modes)
  + / -      scale (rect: both sides; corner modes: about the centroid)   coarse 5 %, fine 1 %
  [ / ]      rotate counter-clockwise / clockwise                       coarse 1 deg, fine 0.1 deg
  , / .      TV rect width - / +        ; / '   TV rect height - / +      (rect mode)
  Q / E      mask dilation - / +        Z / X   mask feather - / +        coarse 5 px, fine 1 px
  G grid     S save     R revert to the last saved/loaded state     Esc exit
Mouse: in rect mode drag moves the TV; in corner modes drag moves the nearest handle.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from . import geometry as geo
from .profile_io import save_profile

# glfw key and action codes (constants, so this module needs no glfw import).
KEY_ESCAPE, KEY_TAB = 256, 258
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 262, 263, 264, 265
KEY_EQUAL, KEY_MINUS, KEY_KP_ADD, KEY_KP_SUBTRACT = 61, 45, 334, 333
KEY_LEFT_BRACKET, KEY_RIGHT_BRACKET = 91, 93
KEY_COMMA, KEY_PERIOD, KEY_SEMICOLON, KEY_APOSTROPHE = 44, 46, 59, 39
KEY_1, KEY_4 = 49, 52
KEY_G, KEY_R, KEY_S, KEY_Q, KEY_E, KEY_Z, KEY_X = 71, 82, 83, 81, 69, 90, 88
ACTION_RELEASE, ACTION_PRESS, ACTION_REPEAT = 0, 1, 2
MOD_SHIFT = 1
MOUSE_LEFT = 0

MODES = ("tv_rect", "tv_corners", "wall_corners")
MODE_LABELS = {"tv_rect": "TV RECT", "tv_corners": "TV CORNERS", "wall_corners": "WALL CORNERS"}
PICK_RADIUS_PX = 80.0

MOVE_COARSE, MOVE_FINE = 10.0, 1.0
SCALE_COARSE, SCALE_FINE = 0.05, 0.01
ROT_COARSE, ROT_FINE = 1.0, 0.1
SIZE_COARSE, SIZE_FINE = 10.0, 1.0
MASK_COARSE, MASK_FINE = 5.0, 1.0


class PlacementEditor:
    def __init__(
        self,
        renderer,
        profile: dict[str, Any],
        path: str | Path | None = None,
        *,
        on_exit: Callable[[], None] | None = None,
    ):
        self.renderer = renderer
        self.path = Path(path) if path else None
        self.on_exit = on_exit
        self.size: tuple[int, int] = tuple(int(v) for v in renderer.output_size)  # type: ignore[assignment]
        self._load(profile)
        self.mode = MODES[0]
        self.selected = 0
        self.show_grid = False
        self.done = False
        self.status = ""
        self.dirty = False
        self.version = 0  # bumps on every change, so the overlay knows to redraw
        self._drag: dict[str, Any] | None = None
        self._cursor = (0.0, 0.0)
        self.overlay = None

    # ---- profile state -----------------------------------------------------------------------

    def _load(self, profile: dict[str, Any]) -> None:
        prof = copy.deepcopy(profile)
        self.resolution = dict(prof["projector_resolution"])
        self.mask = dict(prof["mask"])
        self.wall = geo.clamp_points(prof["wall_warp_quad"], self.size)
        if prof.get("tv_rect"):
            self.rect: dict[str, float] | None = geo.clamp_rect(prof["tv_rect"], self.size)
            self.tv = geo.rect_to_quad(self.rect)
        else:
            self.rect = None
            self.tv = geo.clamp_points(prof["tv_quad"], self.size)
        self._saved = self.profile

    @property
    def profile(self) -> dict[str, Any]:
        """The working room profile. `tv_rect` is present only while the TV is still a pure rect."""
        out: dict[str, Any] = {
            "projector_resolution": dict(self.resolution),
            "tv_quad": self.tv.tolist(),
            "wall_warp_quad": self.wall.tolist(),
            "mask": dict(self.mask),
        }
        if self.rect is not None:
            out["tv_rect"] = dict(self.rect)
        return out

    def rect_now(self) -> dict[str, float]:
        """The TV as a rect (exact in rect mode, the best fit after corner edits)."""
        return dict(self.rect) if self.rect is not None else geo.quad_to_rect(self.tv)

    def attach(self) -> None:
        """Hook the editor and its overlay layer into the renderer, and push the profile."""
        from .overlay import PlacementOverlay

        self.overlay = PlacementOverlay(self)
        self.renderer.on_key(self.handle_key)
        self.renderer.on_mouse_button(self.handle_mouse_button)
        self.renderer.on_cursor(self.handle_cursor)
        self.renderer.set_overlay(self.overlay)
        self.renderer.set_room_profile(self.profile)

    def on_frame(self, *_args, **_kwargs) -> bool:
        """Pass to Renderer.run(on_frame=...): returns False once the user has pressed Esc."""
        return not self.done

    def _changed(self, status: str = "") -> None:
        self.dirty = True
        self.version += 1
        self.status = status
        self.renderer.set_room_profile(self.profile)

    # ---- editing -----------------------------------------------------------------------------

    def _set_rect(self, rect: dict[str, float]) -> None:
        self.rect = geo.clamp_rect(rect, self.size)
        self.tv = geo.rect_to_quad(self.rect)

    def _set_tv_corners(self, quad) -> None:
        self.rect = None  # no longer a pure rect: save writes tv_quad only
        self.tv = geo.clamp_points(quad, self.size)

    def set_rect(self, cx, cy, width, height, rotation_deg=0.0, *, percent: bool = False) -> None:
        """Numeric entry (pixels, or percent of the output). Moves the mask at once."""
        rect = {"cx": cx, "cy": cy, "width": width, "height": height, "rotation_deg": rotation_deg}
        self._set_rect(geo.percent_to_rect(rect, self.size) if percent else rect)
        self._changed("TV SET")

    def _quad_target(self) -> np.ndarray:
        return self.wall if self.mode == "wall_corners" else self.tv

    def _store_quad(self, quad) -> None:
        if self.mode == "wall_corners":
            self.wall = geo.clamp_points(quad, self.size)
        else:
            self._set_tv_corners(quad)

    def move(self, dx: float, dy: float) -> None:
        if self.mode == "tv_rect":
            r = self.rect_now()
            r["cx"] += dx
            r["cy"] += dy
            self._set_rect(r)
        else:
            q = self._quad_target().copy()
            q[self.selected] += (dx, dy)
            self._store_quad(q)
        self._changed()

    def scale(self, factor: float) -> None:
        if self.mode == "tv_rect":
            r = self.rect_now()
            r["width"] *= factor
            r["height"] *= factor
            self._set_rect(r)
        else:
            self._store_quad(geo.transform_about_centroid(self._quad_target(), scale=factor))
        self._changed()

    def rotate(self, degrees: float) -> None:
        if self.mode == "tv_rect":
            r = self.rect_now()
            r["rotation_deg"] = (r["rotation_deg"] + degrees + 180.0) % 360.0 - 180.0
            self._set_rect(r)
        else:
            self._store_quad(geo.transform_about_centroid(self._quad_target(), rotate_deg=degrees))
        self._changed()

    def resize(self, dw: float = 0.0, dh: float = 0.0) -> None:
        r = self.rect_now()
        r["width"] = max(r["width"] + dw, geo.MIN_SIZE_PX)
        r["height"] = max(r["height"] + dh, geo.MIN_SIZE_PX)
        self._set_rect(r)
        self._changed()

    def adjust_mask(self, key: str, delta: float) -> None:
        self.mask[key] = max(float(self.mask[key]) + delta, 0.0)
        self._changed()

    def cycle_mode(self) -> None:
        self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
        self.selected = 0
        self.version += 1

    def save(self) -> None:
        if self.path is None:
            self.status = "NO PATH"
        else:
            save_profile(self.path, self.profile)
            self._saved = self.profile
            self.dirty = False
            self.status = "SAVED"
        self.version += 1

    def revert(self) -> None:
        self._load(self._saved)
        self.dirty = False
        self._changed("REVERTED")
        self.dirty = False

    # ---- input -------------------------------------------------------------------------------

    def handle_key(self, key: int, action: int, mods: int = 0) -> None:
        if action == ACTION_RELEASE:
            return
        fine = bool(mods & MOD_SHIFT)
        step = MOVE_FINE if fine else MOVE_COARSE
        scale = SCALE_FINE if fine else SCALE_COARSE
        rot = ROT_FINE if fine else ROT_COARSE
        size = SIZE_FINE if fine else SIZE_COARSE
        mask = MASK_FINE if fine else MASK_COARSE
        moves = {KEY_LEFT: (-step, 0.0), KEY_RIGHT: (step, 0.0), KEY_UP: (0.0, -step), KEY_DOWN: (0.0, step)}
        if key in moves:
            self.move(*moves[key])
        elif key in (KEY_EQUAL, KEY_KP_ADD):
            self.scale(1 + scale)
        elif key in (KEY_MINUS, KEY_KP_SUBTRACT):
            self.scale(1 / (1 + scale))
        elif key == KEY_RIGHT_BRACKET:
            self.rotate(rot)
        elif key == KEY_LEFT_BRACKET:
            self.rotate(-rot)
        elif key in (KEY_COMMA, KEY_PERIOD) and self.mode == "tv_rect":
            self.resize(dw=size if key == KEY_PERIOD else -size)
        elif key in (KEY_SEMICOLON, KEY_APOSTROPHE) and self.mode == "tv_rect":
            self.resize(dh=size if key == KEY_APOSTROPHE else -size)
        elif key in (KEY_Q, KEY_E):
            self.adjust_mask("dilation_px", mask if key == KEY_E else -mask)
        elif key in (KEY_Z, KEY_X):
            self.adjust_mask("feather_px", mask if key == KEY_X else -mask)
        elif KEY_1 <= key <= KEY_4 and self.mode != "tv_rect":
            self.selected = key - KEY_1
            self.version += 1
        elif action == ACTION_PRESS:  # one-shot keys ignore auto-repeat
            if key == KEY_TAB:
                self.cycle_mode()
            elif key == KEY_G:
                self.show_grid = not self.show_grid
                self.version += 1
            elif key == KEY_S:
                self.save()
            elif key == KEY_R:
                self.revert()
            elif key == KEY_ESCAPE:
                self.done = True
                if self.on_exit:
                    self.on_exit()

    def handles(self) -> np.ndarray:
        """The 4 handle positions of the current mode (the TV corners in rect mode)."""
        return self.wall if self.mode == "wall_corners" else self.tv

    def nearest_handle(self, x: float, y: float, radius: float = PICK_RADIUS_PX) -> int | None:
        d = np.hypot(*(self.handles() - (x, y)).T)
        i = int(d.argmin())
        return i if d[i] <= radius else None

    def handle_mouse_button(self, button: int, action: int, x: float, y: float) -> None:
        if button != MOUSE_LEFT:
            return
        if action == ACTION_RELEASE:
            self._drag = None
            return
        if action != ACTION_PRESS:
            return
        if self.mode == "tv_rect":
            r = self.rect_now()
            self._drag = {"dx": r["cx"] - x, "dy": r["cy"] - y}
        else:
            i = self.nearest_handle(x, y)
            if i is not None:
                self.selected = i
                self._drag = {"index": i}
                self.version += 1

    def handle_cursor(self, x: float, y: float) -> None:
        self._cursor = (x, y)
        if not self._drag:
            return
        if "index" in self._drag:
            q = self._quad_target().copy()
            q[self._drag["index"]] = (x, y)
            self._store_quad(q)
        else:
            r = self.rect_now()
            r["cx"], r["cy"] = x + self._drag["dx"], y + self._drag["dy"]
            self._set_rect(r)
        self._changed()

    # ---- display text ------------------------------------------------------------------------

    def hud_lines(self) -> list[str]:
        r = self.rect_now()
        lines = [
            f"MODE: {MODE_LABELS[self.mode]}"
            + (f" CORNER {self.selected + 1}" if self.mode != "tv_rect" else ""),
            f"CX {r['cx']:.1f} CY {r['cy']:.1f}",
            f"W {r['width']:.1f} H {r['height']:.1f} ROT {r['rotation_deg']:.1f}",
            f"MASK DIL {self.mask['dilation_px']:.0f} FEA {self.mask['feather_px']:.0f}",
        ]
        flags = ("* UNSAVED " if self.dirty else "") + self.status
        if flags:
            lines.append(flags.strip())
        return lines
