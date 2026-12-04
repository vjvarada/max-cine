"""Licence guard. Fails on AGPL, plain GPL, non-commercial, research-only and unknown licences.

Reads three inputs: `pip-licenses --format=json` output (run here, or a fixture file), the model
registry `models.yaml`, and the exceptions file `licenses-exceptions.yaml`.
See LICENSES-POLICY.md. Exit code 0 means clean, 1 means a violation, 2 means a bad input.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

OK, DENIED, UNKNOWN = "ok", "denied", "unknown"

_UNKNOWN_WORDS = {"", "UNKNOWN", "NONE", "N/A", "NA", "NULL"}
# Order matters only for the reason text. Any hit means denied.
_DENY_PATTERNS = [
    ("AGPL", re.compile(r"AGPL|AFFERO")),
    # GPL that is not LGPL. "GNU Lesser" and "GNU Library" are LGPL.
    ("GPL", re.compile(r"(?<!L)GPL|GNU GENERAL PUBLIC")),
    (
        "non-commercial",
        re.compile(r"NON[\s_-]?COMMERCIAL|(?:^|[\s_/(-])NC(?:[\s_/)-]|$)"),
    ),
    ("research only", re.compile(r"RESEARCH[\s_-]?(ONLY|USE ONLY)|ACADEMIC USE ONLY")),
]
_ALLOWED_MODEL = re.compile(
    r"^(APACHE|MIT|BSD|ISC|CC0|CC[\s_-]BY[\s_-]\d|UNLICENSE|ZLIB|HPND|MPL|LGPL|PSF|PYTHON SOFTWARE)",
)


@dataclass
class Finding:
    kind: str  # package | model
    name: str
    licence: str
    problem: str

    def __str__(self) -> str:
        return f"{self.kind} {self.name!r}: licence {self.licence!r} is {self.problem}"


def classify(licence: str | None) -> tuple[str, str]:
    """Return (OK | DENIED | UNKNOWN, reason). A licence with several parts is denied if any is."""
    text = (licence or "").strip()
    if text.upper() in _UNKNOWN_WORDS:
        return UNKNOWN, "unknown or missing"
    upper = text.upper()
    for reason, pattern in _DENY_PATTERNS:
        if pattern.search(upper):
            return DENIED, f"denied ({reason})"
    return OK, "ok"


def _excepted(exceptions: list[dict], kind: str, name: str) -> bool:
    return any(
        e.get("kind") == kind and str(e.get("name", "")).lower() == name.lower() and e.get("reason")
        for e in exceptions
    )


def check_packages(packages: list[dict], exceptions: list[dict]) -> list[Finding]:
    findings = []
    for pkg in packages:
        name = pkg.get("Name") or pkg.get("name") or "<unnamed>"
        licence = pkg.get("License") or pkg.get("license") or ""
        verdict, reason = classify(licence)
        if verdict != OK and not _excepted(exceptions, "package", name):
            findings.append(Finding("package", name, licence, reason))
    return findings


def check_models(models: list[dict], exceptions: list[dict]) -> list[Finding]:
    findings = []
    for model in models:
        name = model.get("id") or "<unnamed>"
        status = model.get("status")
        if status == "rejected":
            continue
        licence = model.get("licence") or ""
        verdict, reason = classify(licence)
        if verdict == OK and not _ALLOWED_MODEL.match(licence.strip().upper()):
            verdict, reason = UNKNOWN, "not on the allowed list"
        if verdict == OK or _excepted(exceptions, "model", name):
            continue
        if verdict == UNKNOWN and model.get("needs_review") is True and status == "candidate":
            print(f"warning: model {name!r} ({licence}) needs licence review", file=sys.stderr)
            continue
        if status not in {"candidate", "adopted"}:
            findings.append(Finding("model", name, licence, f"in an entry with status {status!r}"))
            continue
        findings.append(Finding("model", name, licence, reason))
    return findings


def _load_yaml(path: Path, key: str) -> list[dict]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    items = data.get(key) or []
    if not isinstance(items, list):
        raise ValueError(f"{path}: {key!r} must be a list")
    return items


def _pip_licenses(fixture: Path | None) -> list[dict]:
    if fixture is not None:
        return json.loads(fixture.read_text(encoding="utf-8"))
    out = subprocess.run(
        [sys.executable, "-m", "piplicenses", "--format=json", "--from=mixed"],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(out.stdout)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pip-licenses-json", type=Path, help="fixture file instead of running pip-licenses")
    ap.add_argument("--models", type=Path, default=ROOT / "models.yaml")
    ap.add_argument("--exceptions", type=Path, default=ROOT / "licenses-exceptions.yaml")
    args = ap.parse_args(argv)
    try:
        exceptions = _load_yaml(args.exceptions, "exceptions")
        models = _load_yaml(args.models, "models")
        packages = _pip_licenses(args.pip_licenses_json)
    except (OSError, ValueError, subprocess.CalledProcessError, yaml.YAMLError) as err:
        print(f"check_licenses: cannot read inputs: {err}", file=sys.stderr)
        return 2
    findings = check_packages(packages, exceptions) + check_models(models, exceptions)
    for finding in findings:
        print(f"FAIL {finding}")
    if findings:
        print(f"\n{len(findings)} licence violation(s). See LICENSES-POLICY.md.")
        return 1
    print(f"licence check passed: {len(packages)} packages, {len(models)} models")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
