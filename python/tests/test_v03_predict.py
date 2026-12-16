"""Exercise the registered frontend dispatch with synthetic compiler boundaries."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from validation.v03_predict import extract_config

GEMM_CASE = {"shape": [80, 96, 128]}
GEMM_CONFIG = {"tile": [32, 64, 16], "group_m": 2, "num_warps": 4, "num_stages": 3}


def unexpected(*args, **kwargs):
    pytest.fail("Unexpected batch, dynamic import, or cache path")


def test_single_config_uses_uncached_compile(v03_final_checkout):
    # Run the registered compiler boundary checks with the matching frontend modules.
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import os, sys; sys.path[:0] = [os.getcwd(), os.path.abspath('python')]; "
            "import pytest; raise SystemExit(pytest.main(sys.argv[1:]))",
            "-q",
            "-p",
            "no:cacheprovider",
            "python/tests/test_v03_predict.py::test_single_config_uses_uncached_compile",
        ],
        cwd=v03_final_checkout,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("family", "module", "target", "config"),
    [
        ("unknown", "validation.runner", "sm_89", GEMM_CONFIG),
        ("gemm", "validation.attention", "sm_89", GEMM_CONFIG),
        ("gemm", "validation.runner", "ascend", GEMM_CONFIG),
        ("gemm", "validation.runner", "sm_89", [GEMM_CONFIG]),
    ],
)
def test_reject_unregistered_or_batch_request(monkeypatch, family, module, target, config):
    from validation import v03_predict

    monkeypatch.setattr(v03_predict, "_extract_gemm", unexpected)
    monkeypatch.setattr(v03_predict, "_extract_attention", unexpected)
    with pytest.raises(ValueError, match="single-configuration"):
        extract_config(family, module, target, GEMM_CASE, config)


def test_prediction_checkout_uses_public_approval_and_clean_tag(monkeypatch):
    from validation import v03_predict

    revision = "1" * 40
    code = "2" * 40
    sha = "3" * 64
    release = {"code_commit": "4" * 40, "inputs": {"gemm": sha}}
    profiles = {"fixture": {}}
    approval = {"score_code_commit": code, "profiles": profiles}
    build = {"commit": revision, "dirty": False, "result_class": "formal"}
    core = SimpleNamespace(build_info=lambda: build)

    def verify_approval(main, identity, actual_release, release_sha, tag_revision):
        assert main == "main"
        assert identity == {**approval, "score_approval_sha256": sha}
        assert actual_release == release
        assert release_sha == "release-digest"
        assert tag_revision == revision
        return code

    def reviewed_checkout(commit, *, capture):
        assert (commit, capture) == (code, False)
        return revision

    monkeypatch.setattr(v03_predict, "published_tag_revision", lambda: revision)
    monkeypatch.setattr(v03_predict, "git", lambda *args: revision.encode())
    monkeypatch.setattr(v03_predict, "read_published", lambda *args: (approval, sha))
    monkeypatch.setattr(v03_predict, "verify_score_approval", verify_approval)
    monkeypatch.setattr(v03_predict, "require_reviewed_code", reviewed_checkout)
    monkeypatch.setattr(v03_predict, "verify_prediction_profiles", lambda *args: None)
    monkeypatch.setattr(v03_predict, "verify_prediction_dependencies", lambda: None)
    assert v03_predict.verify_prediction_checkout("main", release, "release-digest", core) == {
        **approval,
        "revision": revision,
        "tag_object": revision,
        "build": build,
        "release_sha256": "release-digest",
        "inputs": release["inputs"],
        "score_approval_sha256": sha,
    }
    monkeypatch.setattr(v03_predict, "require_reviewed_code", lambda *a, **k: "unrelated")
    monkeypatch.setattr(core, "build_info", unexpected)
    with pytest.raises(ValueError, match="clean published"):
        v03_predict.verify_prediction_checkout("main", release, "release-digest", core)
