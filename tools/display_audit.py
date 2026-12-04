"""Print the display table, the GPU behind each output, and a display_roles config snippet.

Read-only. Run: uv run python tools/display_audit.py [--json]
"""

from __future__ import annotations

import json
import sys

from maxcine.displays import Output, enumerate_outputs


def _match_for(output: Output) -> dict[str, str]:
    if output.edid_name:
        return {"edid_name": output.edid_name}
    return {"device_name": output.device_name}


def roles_snippet(outputs: list[Output]) -> dict:
    internal = [o for o in outputs if o.is_internal]
    external = [o for o in outputs if not o.is_internal]
    snippet: dict = {}
    if internal:
        snippet["tv"] = _match_for(internal[0])
    if external:
        snippet["projector"] = _match_for(external[0])
    return {"display_roles": snippet}


def format_table(outputs: list[Output]) -> str:
    lines = []
    for o in outputs:
        left, top, w, h = o.bounds
        sl, st, sw, sh = o.scaled_bounds
        lines.append(
            f"{o.device_name}  {o.edid_name or '(no EDID name)'} [{o.manufacturer or '?'}]\n"
            f"    connector : {o.connector}\n"
            f"    GPU       : {o.adapter_name} (LUID {o.adapter_luid})\n"
            f"    bounds    : {w}x{h} at ({left},{top}) physical; {sw}x{sh} at ({sl},{st}) scaled\n"
            f"    native    : {o.native_resolution[0]}x{o.native_resolution[1]} @ {o.refresh_hz} Hz\n"
            f"    rotation  : {o.rotation} deg, DPI scale {o.dpi_scale * 100:.0f}%\n"
            f"    role_hint : {o.role_hint}"
        )
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    outputs = enumerate_outputs()
    if "--json" in argv:
        print(json.dumps([o.to_dict() for o in outputs], indent=2))
        return 0
    print(format_table(outputs) if outputs else "No active outputs found.")
    print("\nSuggested config snippet:")
    print(json.dumps(roles_snippet(outputs), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
