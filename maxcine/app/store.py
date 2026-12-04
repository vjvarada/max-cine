"""Persisted config, room profile and presets. Every write is schema-validated and atomic."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import threading
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from maxcine.profile import QUAD_TOLERANCE_PX, SCHEMA_DIR, tv_rect_to_quad

REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,63}$")


class ValidationFailure(ValueError):
    """Data does not match its schema (HTTP 422)."""


class NotFound(LookupError):
    """A named thing does not exist (HTTP 404)."""


def app_home() -> Path:
    env = os.environ.get("MAXCINE_HOME")
    if env:
        return Path(env)
    return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "MaxCine"


def _validator(schema_name: str) -> Draft202012Validator:
    return Draft202012Validator(json.loads((SCHEMA_DIR / schema_name).read_text(encoding="utf-8")))


def _check(schema_name: str, data: Any) -> None:
    errors = sorted(_validator(schema_name).iter_errors(data), key=lambda e: list(e.path))
    if errors:
        raise ValidationFailure(
            "; ".join(f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors)
        )


def validate_config(data: Any) -> dict[str, Any]:
    _check("config.schema.json", data)
    return data


def normalize_room_profile(data: Any, *, recompute_quad: bool = False) -> dict[str, Any]:
    """Validate a room profile and return it with `tv_quad` set (derived from `tv_rect` if present)."""
    _check("room-profile.schema.json", data)
    out = copy.deepcopy(data)
    if "tv_rect" in out:
        derived = [list(p) for p in tv_rect_to_quad(out["tv_rect"])]
        if recompute_quad or "tv_quad" not in out:
            out["tv_quad"] = derived
        else:
            for given, want in zip(out["tv_quad"], derived, strict=True):
                if math.dist(given, want) > QUAD_TOLERANCE_PX:
                    raise ValidationFailure(f"tv_quad and tv_rect disagree: {given} vs {want}")
    return out


def deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def default_room_profile() -> dict[str, Any]:
    w, h = 1280, 720
    return normalize_room_profile(
        {
            "projector_resolution": {"width": w, "height": h},
            "tv_rect": {"cx": w / 2, "cy": h / 2, "width": w / 2, "height": h / 2, "rotation_deg": 0},
            "wall_warp_quad": [[0, 0], [w, 0], [w, h], [0, h]],
            "mask": {"dilation_px": 4, "feather_px": 8},
        }
    )


def _atomic_write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class StateStore:
    """Config, room profile and presets on disk. Thread-safe."""

    def __init__(self, home: Path | None = None) -> None:
        self.home = Path(home) if home else app_home()
        self._lock = threading.RLock()
        self._config_path = self.home / "config.json"
        self._profile_path = self.home / "room-profile.json"
        self._preset_dir = self.home / "presets"
        self._config = self._load_or_seed(self._config_path, self._seed_config, validate_config)
        self._profile = self._load_or_seed(self._profile_path, self._seed_profile, normalize_room_profile)

    @staticmethod
    def _seed_config() -> dict[str, Any]:
        return validate_config(json.loads((REPO_CONFIG / "standin.json").read_text(encoding="utf-8")))

    @staticmethod
    def _seed_profile() -> dict[str, Any]:
        path = REPO_CONFIG / "room-standin.json"
        if path.exists():
            return normalize_room_profile(json.loads(path.read_text(encoding="utf-8")))
        return default_room_profile()

    @staticmethod
    def _load_or_seed(path: Path, seed, check) -> dict[str, Any]:
        if path.exists():
            return check(json.loads(path.read_text(encoding="utf-8")))
        data = seed()
        _atomic_write(path, data)
        return data

    # --- config -------------------------------------------------------------------------------

    @property
    def config(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._config)

    def set_config(self, data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._config = validate_config(copy.deepcopy(data))
            _atomic_write(self._config_path, self._config)
            return copy.deepcopy(self._config)

    def patch_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            return self.set_config(deep_merge(self._config, patch))

    def set_display_roles(self, roles: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            return self.set_config({**self._config, "display_roles": roles})

    # --- room profile -------------------------------------------------------------------------

    @property
    def room_profile(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._profile)

    def set_room_profile(self, data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._profile = normalize_room_profile(data)
            _atomic_write(self._profile_path, self._profile)
            return copy.deepcopy(self._profile)

    def patch_room_profile(self, patch: dict[str, Any]) -> dict[str, Any]:
        allowed = {"tv_rect", "tv_quad", "wall_warp_quad", "mask", "output_rotation_deg"}
        unknown = set(patch) - allowed
        if unknown or not patch:
            raise ValidationFailure(
                f"PATCH accepts one or more of {sorted(allowed)}; got {sorted(unknown) or 'nothing'}"
            )
        with self._lock:
            merged = dict(self._profile)
            merged.update(copy.deepcopy(patch))
            if "tv_rect" in patch:
                merged.pop("tv_quad", None)  # recomputed from the new tv_rect
            elif "tv_quad" in patch:
                merged.pop("tv_rect", None)  # a free quad is no longer a rect
            self._profile = normalize_room_profile(merged)
            _atomic_write(self._profile_path, self._profile)
            return copy.deepcopy(self._profile)

    # --- presets (a snapshot of the config; never the room profile) ----------------------------

    def _preset_path(self, name: str) -> Path:
        if not NAME_RE.match(name):
            raise ValidationFailure("preset name must be 1-64 letters, digits, space, _ or -")
        return self._preset_dir / f"{name}.json"

    def preset_names(self) -> list[str]:
        with self._lock:
            if not self._preset_dir.exists():
                return []
            return sorted(p.stem for p in self._preset_dir.glob("*.json"))

    def save_preset(self, name: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            snap = validate_config(copy.deepcopy(config if config is not None else self._config))
            _atomic_write(self._preset_path(name), snap)
            return snap

    def get_preset(self, name: str) -> dict[str, Any]:
        with self._lock:
            path = self._preset_path(name)
            if not path.exists():
                raise NotFound(f"no preset named {name!r}")
            return validate_config(json.loads(path.read_text(encoding="utf-8")))

    def delete_preset(self, name: str) -> None:
        with self._lock:
            path = self._preset_path(name)
            if not path.exists():
                raise NotFound(f"no preset named {name!r}")
            path.unlink()
