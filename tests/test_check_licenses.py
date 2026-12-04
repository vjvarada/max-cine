import json

import pytest
import yaml

from tools.check_licenses import DENIED, OK, UNKNOWN, classify, main

GOOD_PKGS = [
    {"Name": "jsonschema", "Version": "4.0", "License": "MIT"},
    {"Name": "pyyaml", "Version": "6.0", "License": "MIT License"},
    {"Name": "somelib", "Version": "1.0", "License": "GNU Lesser General Public License v3 (LGPLv3)"},
]
GOOD_MODELS = [{"id": "m", "licence": "Apache-2.0", "status": "candidate"}]


def _run(tmp_path, packages=None, models=None, exceptions=None):
    pkgs = tmp_path / "pip.json"
    pkgs.write_text(json.dumps(GOOD_PKGS if packages is None else packages))
    reg = tmp_path / "models.yaml"
    reg.write_text(yaml.safe_dump({"models": GOOD_MODELS if models is None else models}))
    exc = tmp_path / "exc.yaml"
    exc.write_text(yaml.safe_dump({"exceptions": exceptions or []}))
    return main(["--pip-licenses-json", str(pkgs), "--models", str(reg), "--exceptions", str(exc)])


def test_clean_inputs_pass(tmp_path):
    assert _run(tmp_path) == 0


def test_agpl_package_fails(tmp_path, capsys):
    bad = GOOD_PKGS + [{"Name": "ultralytics", "Version": "8", "License": "AGPL-3.0"}]
    assert _run(tmp_path, packages=bad) == 1
    assert "ultralytics" in capsys.readouterr().out


def test_cc_by_nc_registry_entry_fails(tmp_path, capsys):
    bad = GOOD_MODELS + [{"id": "depth-anything-v2-base", "licence": "CC-BY-NC-4.0", "status": "candidate"}]
    assert _run(tmp_path, models=bad) == 1
    assert "depth-anything-v2-base" in capsys.readouterr().out


def test_gpl_package_fails_but_lgpl_passes(tmp_path):
    gpl = [{"Name": "gplthing", "Version": "1", "License": "GNU General Public License v3 (GPLv3)"}]
    assert _run(tmp_path, packages=gpl) == 1
    assert _run(tmp_path, packages=GOOD_PKGS) == 0


def test_unknown_package_licence_fails(tmp_path):
    assert _run(tmp_path, packages=[{"Name": "x", "Version": "1", "License": "UNKNOWN"}]) == 1
    assert _run(tmp_path, packages=[{"Name": "x", "Version": "1"}]) == 1


def test_missing_model_licence_fails(tmp_path):
    assert _run(tmp_path, models=[{"id": "m", "status": "candidate"}]) == 1


def test_exception_with_reason_allows_a_package(tmp_path):
    bad = [{"Name": "ultralytics", "Version": "8", "License": "AGPL-3.0"}]
    exc = [{"kind": "package", "name": "Ultralytics", "reason": "owner reviewed"}]
    assert _run(tmp_path, packages=bad, exceptions=exc) == 0


def test_exception_without_reason_does_not_count(tmp_path):
    bad = [{"Name": "ultralytics", "Version": "8", "License": "AGPL-3.0"}]
    assert _run(tmp_path, packages=bad, exceptions=[{"kind": "package", "name": "ultralytics"}]) == 1


def test_custom_licence_passes_only_as_reviewed_candidate(tmp_path):
    custom = {"id": "sd-turbo", "licence": "Stability AI custom licence", "needs_review": True}
    assert _run(tmp_path, models=[{**custom, "status": "candidate"}]) == 0
    assert _run(tmp_path, models=[{**custom, "status": "adopted"}]) == 1
    assert _run(tmp_path, models=[{**custom, "status": "candidate", "needs_review": False}]) == 1


def test_rejected_entry_is_skipped(tmp_path):
    entry = {"id": "flux2-9b", "licence": "FLUX non-commercial", "status": "rejected"}
    assert _run(tmp_path, models=[entry]) == 0


@pytest.mark.parametrize(
    ("licence", "verdict"),
    [
        ("MIT", OK),
        ("Apache Software License", OK),
        ("BSD-3-Clause", OK),
        ("CC-BY-4.0", OK),
        ("ISC License (ISCL)", OK),
        ("LGPL-3.0-or-later", OK),
        ("GNU Library or Lesser General Public License (LGPL)", OK),
        ("AGPL-3.0-only", DENIED),
        ("GNU Affero General Public License v3", DENIED),
        ("GPL-3.0", DENIED),
        ("GNU General Public License v2 or later (GPLv2+)", DENIED),
        ("MIT; GPL-2.0", DENIED),
        ("CC-BY-NC-4.0", DENIED),
        ("CC BY-NC-SA 4.0", DENIED),
        ("Creative Commons Attribution-NonCommercial", DENIED),
        ("Research use only", DENIED),
        ("UNKNOWN", UNKNOWN),
        ("", UNKNOWN),
        (None, UNKNOWN),
    ],
)
def test_classify(licence, verdict):
    assert classify(licence)[0] == verdict


def test_the_real_registry_and_policy_pass():
    # models.yaml and the exceptions file in the repo, with a clean package list.
    assert main(["--pip-licenses-json", _empty_fixture()]) == 0


def _empty_fixture():
    import tempfile
    from pathlib import Path

    path = Path(tempfile.mkdtemp()) / "empty.json"
    path.write_text("[]")
    return str(path)
