"""Shared fixtures for published validation source checks."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_V03_TAG = "refs/tags/v0.3-final-2"
_V03_TAG_OBJECT = "09cccf724e825f875c45e84e6809cca0db40997c"
_V03_REVISION = "7b4b6803902057d5a3c37e9959d3cbe519167c1f"
_R1_REVISION = "73015f9b8e880a2b840b457620cbfeb80d9ac875"
_R1_MANIFEST = "docs/results/analysis/v0.3-r1-gb10-freeze/manifest.json"
_R1_MANIFEST_SHA256 = "502fd34ec2e5090522ed744d3eaa034cc427c568c64af9fc92452c51c234c5fa"


def _git(repo, *args):
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_NO_REPLACE_OBJECTS": "1",
    }
    return subprocess.check_output(["git", "-C", str(repo), *args], env=env)


def _snapshot(root, ref, revision):
    _git(root, "init", "-q")
    _git(root, "fetch", "-q", "--no-tags", "--depth=1", str(_REPO), ref)
    _git(root, "checkout", "-q", "--detach", revision)
    assert _git(root, "rev-parse", "HEAD").decode().strip() == revision
    return root


@pytest.fixture(scope="session")
def v03_final_checkout(tmp_path_factory):
    """Use a detached local snapshot of the exact published annotated tag."""
    if _git(_REPO, "rev-parse", "--verify", _V03_TAG).decode().strip() != _V03_TAG_OBJECT:
        pytest.fail("The v0.3-final-2 ref differs from the published tag object")
    if (
        _git(_REPO, "rev-parse", "--verify", f"{_V03_TAG}^{{commit}}").decode().strip()
        != _V03_REVISION
    ):
        pytest.fail("The v0.3-final-2 tag does not identify the published commit")

    root = _snapshot(tmp_path_factory.mktemp("v03-final"), f"{_V03_TAG}:{_V03_TAG}", _V03_REVISION)
    if _git(root, "rev-parse", _V03_TAG).decode().strip() != _V03_TAG_OBJECT:
        pytest.fail("The detached v0.3 fixture does not match the published tag")
    return root


@pytest.fixture
def v03_final_dependency_checks(v03_final_checkout, monkeypatch):
    """Run the registered dependency checks against tag sources and its Git index."""
    from validation import v03_plan, v03_predict, v03_score

    for module in (v03_plan, v03_predict, v03_score):
        monkeypatch.setattr(module, "REPO_ROOT", v03_final_checkout)
    return v03_final_checkout


@pytest.fixture(scope="session")
def r1_frozen_sources(tmp_path_factory):
    """Pair the public R1 manifest with the exact commit that built its formal core."""
    raw = _git(_REPO, "show", f"HEAD:{_R1_MANIFEST}")
    assert hashlib.sha256(raw).hexdigest() == _R1_MANIFEST_SHA256
    manifest = json.loads(raw)
    assert manifest["core"]["build"]["commit"] == _R1_REVISION
    root = _snapshot(tmp_path_factory.mktemp("r1-sources"), _R1_REVISION, _R1_REVISION)
    return root, manifest["sources"]
