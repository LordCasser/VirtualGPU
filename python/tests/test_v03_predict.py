"""Exercise the registered frontend dispatch with synthetic compiler boundaries."""

import sys
from types import SimpleNamespace

import pytest
from virtualgpu.frontend import compiler, triton_attention, triton_gemm

from validation.v03_predict import extract_config

GEMM_CASE = {"shape": [80, 96, 128]}
GEMM_CONFIG = {"tile": [32, 64, 16], "group_m": 2, "num_warps": 4, "num_stages": 3}
ATTENTION_CASE = {"batch": 1}
ATTENTION_CONFIG = {"num_warps": 4, "num_stages": 2}
CONSTANTS = (8, 2, 96, 64, True, 0.1803, 32, 64)


def unexpected(*args, **kwargs):
    pytest.fail("Unexpected batch, dynamic import, or cache path")


@pytest.fixture
def frontends(monkeypatch):
    kernel = SimpleNamespace(
        __name__="fixture",
        params=[SimpleNamespace(name=name) for name in ("BM", "BN", "CAUSAL")],
    )

    def launch_spec(case, config):
        assert (case, config) == (ATTENTION_CASE, ATTENTION_CONFIG)
        return (3, 8, 1), CONSTANTS, ATTENTION_CONFIG

    for name, attributes in (
        ("validation.runner", {"dense_gemm": kernel}),
        ("validation.attention", {"fused_attention": kernel, "launch_spec": launch_spec}),
        (
            "validation.attention_runner",
            {"_AOT_POINTERS": tuple(compiler.MockTensor("f16") for _ in range(5))},
        ),
        ("triton", {}),
    ):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attributes))
    for name in (
        "_can_import_kernel",
        "_aot_worker",
        "compile_triton_aot_batch",
        "_compute_aot_cache_key",
    ):
        monkeypatch.setattr(compiler, name, unexpected)
    monkeypatch.setattr(triton_gemm, "compile_triton_aot_batch", unexpected)
    monkeypatch.setattr(triton_gemm, "_compute_ir_cache_key", unexpected)
    return kernel


@pytest.mark.parametrize(
    ("family", "module", "target", "case", "config"),
    [
        ("gemm", "validation.runner", "sm_89", GEMM_CASE, GEMM_CONFIG),
        ("attention", "validation.attention", "sm_121", ATTENTION_CASE, ATTENTION_CONFIG),
    ],
)
def test_single_config_uses_uncached_compile(
    monkeypatch, frontends, family, module, target, case, config
):
    frontend = triton_gemm if family == "gemm" else triton_attention
    calls = []

    def specialize(**kwargs):
        assert kwargs["fn"] is frontends
        assert kwargs["target_arch"] == target
        calls.append(kwargs)
        return {}, {}, {}, {}

    assembled = object()

    def compile_config(source, *, target: tuple, options):
        assert source.fn is frontends
        assert target == ("cuda", int(expected_target.removeprefix("sm_")), 32)
        assert options["num_warps"] == config["num_warps"]
        assert options["num_stages"] == config["num_stages"]
        calls.append("compiled")
        return SimpleNamespace(
            asm={"ptx": ".version 8.0", "ttgir": "module {}"}, metadata=SimpleNamespace()
        )

    expected_target = target
    monkeypatch.setitem(
        sys.modules, "triton", SimpleNamespace(__version__="3.9.0", compile=compile_config)
    )
    monkeypatch.setitem(
        sys.modules, "triton.backends.compiler", SimpleNamespace(GPUTarget=lambda *a: a)
    )
    monkeypatch.setitem(sys.modules, "triton.compiler", SimpleNamespace(ASTSource=SimpleNamespace))
    monkeypatch.setattr(compiler, "run_ptxas_verbose", lambda *a, **k: assembled)
    monkeypatch.setattr(frontend, "specialize_triton_call", specialize)

    def assemble(*args, **kwargs):
        artifacts = args[1] if args else kwargs["artifacts"]
        assert artifacts.ptxas is assembled
        return {"fixture": True}

    monkeypatch.setattr(frontend, f"_assemble_{family}_kernel_ir", assemble)
    assert extract_config(family, module, target, case, config) == {"fixture": True}
    assert len(calls) == 2
    assert calls[1] == "compiled"
    args = calls[0]["args"]
    if family == "gemm":
        assert args[3:] == tuple(case["shape"])
        assert [ptr.data_ptr() for ptr in args[:3]] == [0x10000] * 3
    else:
        assert args[5:] == CONSTANTS[:4]
        assert calls[0]["kwargs"]["CAUSAL"] is True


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
