"""The Effects page's layer controls (maxcine/app/panel/js/layers.js) agree with the config schema.

For every layer the schema has, each control's key must be a property of that layer, its bounds
must sit inside the schema's, and its default must equal the schema's default. Layers the panel
shows ahead of the schema (glow and edge_extend, until MC-1.9) must be listed in PENDING.
A schema layer with no panel controls is a warning, not a failure, so another slice can add a
layer to the schema without editing the panel.
"""

import json
import shutil
import subprocess
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAYERS_JS = ROOT / "maxcine" / "app" / "panel" / "js" / "layers.js"
SCHEMA = json.loads((ROOT / "schemas" / "config.schema.json").read_text(encoding="utf-8"))
PENDING = {"glow", "edge_extend"}  # shown by the panel; the service refuses them until MC-1.9

# Load the module from a data: URL, which Node always treats as an ES module.
NODE_SCRIPT = """
const fs = await import('node:fs');
const src = fs.readFileSync(process.argv[1], 'utf8');
const m = await import('data:text/javascript;base64,' + Buffer.from(src).toString('base64'));
process.stdout.write(JSON.stringify(m.LAYERS));
"""


@pytest.fixture(scope="module")
def panel_layers():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is not installed")
    out = subprocess.run(
        [node, "--input-type=module", "-e", NODE_SCRIPT, str(LAYERS_JS)],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    return {layer["key"]: layer for layer in json.loads(out.stdout)}


def _resolve(prop):
    ref = prop.get("$ref")
    if ref:
        target = SCHEMA["$defs"][ref.rsplit("/", 1)[-1]]
        return {**target, **{k: v for k, v in prop.items() if k != "$ref"}}, ref.rsplit("/", 1)[-1]
    return prop, None


def _schema_layers():
    props = SCHEMA["properties"].get("layers", {}).get("properties", {})
    return {name: _resolve(p)[0] for name, p in props.items()}


def test_every_panel_layer_is_in_the_schema_or_pending(panel_layers):
    extra = set(panel_layers) - set(_schema_layers()) - PENDING
    assert not extra, f"panel layers the schema lacks and PENDING does not list: {sorted(extra)}"


def test_schema_layers_without_panel_controls_warn(panel_layers):
    missing = sorted(set(_schema_layers()) - set(panel_layers))
    if missing:
        warnings.warn(f"schema layers with no panel controls yet: {missing}", stacklevel=1)


def test_every_layer_has_a_switch_and_an_intensity(panel_layers):
    for key, layer in panel_layers.items():
        kinds = {c["key"]: c["kind"] for c in layer["controls"]}
        assert kinds.get("enabled") == "switch", key
        assert kinds.get("intensity") == "number", key


def test_controls_match_the_schema(panel_layers):
    schema_layers = _schema_layers()
    checked = 0
    for key, layer in panel_layers.items():
        if key not in schema_layers:
            continue
        props = schema_layers[key]["properties"]
        for c in layer["controls"]:
            where = f"layers.{key}.{c['key']}"
            assert c["key"] in props, f"{where} is not in the schema"
            prop, ref = _resolve(props[c["key"]])
            assert c["default"] == prop.get("default"), (
                f"{where}: default {c['default']} != {prop.get('default')}"
            )
            kind = c["kind"]
            if kind == "switch":
                assert prop["type"] == "boolean", where
            elif kind == "choice":
                assert [o[0] for o in c["options"]] == prop["enum"], where
            elif kind == "number":
                assert prop["type"] == ("integer" if c.get("integer") else "number"), where
                lo = c.get("inputMin", c["min"])
                hi = c.get("inputMax", c["max"])
                assert c["min"] <= c["max"] and lo <= c["min"] and hi >= c["max"], (
                    f"{where}: slider outside box"
                )
                if "minimum" in prop:
                    assert lo >= prop["minimum"], f"{where}: {lo} < minimum {prop['minimum']}"
                if "exclusiveMinimum" in prop:
                    assert lo > prop["exclusiveMinimum"], f"{where}: {lo} <= {prop['exclusiveMinimum']}"
                if "maximum" in prop:
                    assert hi <= prop["maximum"], f"{where}: {hi} > maximum {prop['maximum']}"
            elif kind == "color":
                assert ref == "rgb", where
            elif kind == "pair":
                assert ref == "range", where
                assert c["min"] >= prop["items"]["minimum"], where
            elif kind == "palette":
                assert prop["type"] == "array" and prop["items"]["$ref"].endswith("/rgb"), where
            else:
                pytest.fail(f"{where}: unknown control kind {kind}")
            checked += 1
    assert checked >= 10, "expected the schema's layers (motion_grid, particles) to be checked"
