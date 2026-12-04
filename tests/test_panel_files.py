"""The control panel (MC-6.2) is static: every file exists, index.html references each one, and
nothing reaches the network (no CDN, no external font, no absolute URL)."""

import re
from pathlib import Path

PANEL = Path(__file__).resolve().parents[1] / "maxcine" / "app" / "panel"

PAGES = ["status", "displays", "placement", "mask", "effects", "sync", "presets"]
EXPECTED = [
    "index.html",
    "styles.css",
    "favicon.svg",
    "js/main.js",
    "js/api.js",
    "js/wire.js",
    "js/layers.js",
    "js/geometry.js",
    "js/sender.js",
    "js/store.js",
    "js/ui.js",
    "js/mode.js",
    "js/shell.js",
    *[f"js/pages/{p}.js" for p in PAGES],
]
SVG_NS = "http://www.w3.org/2000/svg"


def _index() -> str:
    return (PANEL / "index.html").read_text(encoding="utf-8")


def _referenced(html: str) -> set[str]:
    return set(re.findall(r'(?:href|src)="([^"#:]+)"', html))


def test_every_panel_file_exists():
    missing = [f for f in EXPECTED if not (PANEL / f).is_file()]
    assert not missing, f"missing panel files: {missing}"


def test_index_references_every_panel_file():
    refs = _referenced(_index())
    on_disk = {p.relative_to(PANEL).as_posix() for p in PANEL.rglob("*") if p.is_file()} - {"index.html"}
    unreferenced = sorted(f for f in on_disk if not f.endswith(".md") and f not in refs)
    assert not unreferenced, f"index.html does not reference: {unreferenced}"
    dangling = sorted(r for r in refs if not (PANEL / r).is_file())
    assert not dangling, f"index.html references files that do not exist: {dangling}"


def test_index_loads_main_as_a_module():
    assert re.search(r'<script type="module" src="js/main.js"></script>', _index())


def test_every_js_import_resolves():
    for js in PANEL.rglob("*.js"):
        for spec in re.findall(
            r'^\s*import\s.*?from\s+"([^"]+)";', js.read_text(encoding="utf-8"), re.M | re.S
        ):
            assert spec.startswith("."), f"{js.name}: bare import {spec!r} needs a bundler"
            assert (js.parent / spec).resolve().is_file(), f"{js.name}: import {spec!r} does not resolve"


def test_no_network_references():
    for f in PANEL.rglob("*"):
        if not f.is_file() or f.suffix not in {".html", ".css", ".js", ".svg"}:
            continue
        text = f.read_text(encoding="utf-8").replace(SVG_NS, "")
        assert not re.search(r"https?://", text), f"{f.name} references an absolute URL"
        assert not re.search(r"@import|url\(\s*['\"]?//", text), f"{f.name} imports remote CSS"
        assert "fonts.googleapis" not in text and "cdn" not in text.lower(), f"{f.name} uses a CDN"


def test_every_page_has_a_section_and_a_nav_link():
    html = _index()
    for page in PAGES:
        assert f'id="page-{page}"' in html, f"no section for {page}"
        assert f'href="#/{page}" data-page="{page}"' in html, f"no nav link for {page}"
        assert f'id="h-{page}"' in html, f"no heading for {page}"


def test_api_paths_are_relative():
    api = (PANEL / "js" / "api.js").read_text(encoding="utf-8")
    store = (PANEL / "js" / "store.js").read_text(encoding="utf-8")
    assert "8770" not in api + store, "the panel must not hard-code the service port"
    assert "location.host" in store, "the WebSocket must use the page's own host"
