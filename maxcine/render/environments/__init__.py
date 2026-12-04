"""Wall environments: weather (a, MC-3.4) and fire, space and water (b, MC-3.5). See base.py."""

from __future__ import annotations

import importlib

from .base import RGB, EnvParams

__all__ = ["RGB", "EnvParams", "registry"]


def registry() -> dict[str, type]:
    """Every environment id -> layer class, from the packages that are present."""
    out: dict[str, type] = {}
    for sub in ("a", "b"):
        name = f"{__name__}.{sub}"
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name == name:  # that package is not built yet; any other missing module is a real error
                continue
            raise
        out.update(mod.ENVIRONMENTS)
    return out
