"""Test historical feature inputs without fitting or using timing reports."""

import pytest

from validation import v03_historical_features as features
from validation.score import ARTIFACT_HASH_VERSION


@pytest.fixture
def artifact():
    tools = {
        "artifact_hash_version": ARTIFACT_HASH_VERSION,
        "ptx_sha256": "1" * 64,
        "ttgir_sha256": "2" * 64,
        "compiler": "triton",
        "compiler_version": "3.9.0",
        "assembler": "ptxas",
        "assembler_version": "13.0",
        "target_sm_compiled": "sm_89",
    }
    ir = {
        "metadata": {"toolchain": tools, "config": {}},
        "launch": {"grid": [1, 1, 1], "dynamic_smem_bytes": 16},
        "resources": {"registers_per_thread": 32, "static_smem_bytes": 48},
        "body": {"pipeline_loop": {"ops": [{"kind": "mma", "inst_mnk": [16, 8, 16]}]}},
    }
    jit = {
        "status": "ok",
        "toolchain": tools,
        "grid": [1, 1, 1],
        "registers_per_thread": 32,
        "shared_bytes": 64,
        "enable_fp_fusion": True,
        "ptx_options": None,
        "disable_ptxas_opt": False,
        "mma_shapes": ["16x8x16"],
        "ttgir_sha256": tools["ttgir_sha256"],
    }
    return jit, ir


def test_gemm_features_use_matched_fields_and_explicit_profile(artifact, monkeypatch):
    jit, ir = artifact
    config = {
        "config_id": "m32n32k16-w4-s2-g1",
        "tile": [32, 32, 16],
        "num_warps": 4,
        "num_stages": 2,
        "group_m": 1,
    }
    jit.update(num_warps=4, tile=config["tile"])
    profile = object()
    workload = object()

    def build(shape, fields, selected, cache):
        assert shape is workload
        assert selected is profile
        assert cache == "cold"
        assert fields == {
            **config,
            "registers_per_thread": 32,
            "shared_bytes": 64,
            "mma_shapes": ["16x8x16"],
        }
        return "tile"

    monkeypatch.setattr(features.neusight, "tile_features", build)
    assert features.historical_gemm_tile(workload, config, jit, ir, profile, "cold") == "tile"


@pytest.fixture
def attention_fixture(artifact, monkeypatch):
    import hashlib
    import json

    jit, ir = artifact
    workload = dict(zip(features.ATTENTION_FIELDS, [1, 8, 2, 512, 64, False], strict=True))
    cfg = {
        "config_id": "m32n64-w4-s2",
        "block_m": 32,
        "block_n": 64,
        "num_warps": 4,
        "num_stages": 2,
    }
    case = {"case_id": "fixture", "split": "holdout", "config_ids": [cfg["config_id"]], **workload}
    suite = json.dumps({"cases": [case], "configs": [cfg]}).encode()
    suite_sha = hashlib.sha256(suite).hexdigest()
    manifest = json.dumps(
        {
            "configs": [cfg],
            "devices": {
                "gb10": {"cases": [case], "target": "sm_121"},
                "rtx4070": {
                    "manifest": "validation/attention-suite.json",
                    "manifest_sha256": suite_sha,
                    "case_ids": ["fixture"],
                    "target": "sm_89",
                },
            },
        }
    ).encode()
    manifest_sha = hashlib.sha256(manifest).hexdigest()
    monkeypatch.setattr(features, "ATTENTION_SUITE_SHA256", suite_sha)
    monkeypatch.setattr(features, "ATTENTION_MANIFEST_SHA256", manifest_sha)
    jit.update(num_warps=4, num_stages=2)
    ir["metadata"]["config"].update(
        {
            key: value
            for key, value in zip(
                features.ATTENTION_FIELDS.values(), workload.values(), strict=True
            )
        }
    )
    ir["metadata"]["config"].update(BM=32, BN=64, num_warps=4, num_stages=2)
    report = {
        "case_id": "fixture",
        "split": "holdout",
        "manifest_sha256": manifest_sha,
        "gpu": {"arch": "sm_121"},
        "shape": list(workload.values()),
        "configs": {cfg["config_id"]: jit},
    }
    ir["metadata"]["target_arch"] = "sm_121"
    return report, ir, manifest, suite, workload


def test_gb10_uses_shape_without_workload(attention_fixture, monkeypatch):
    report, ir, manifest, _, workload = attention_fixture
    profile = object()

    def build(shape, fields, selected, cache):
        assert shape == workload
        assert fields["mma_shapes"] == ["16x8x16"]
        assert selected is profile
        assert cache == "cold"
        return "tile"

    monkeypatch.setattr(features.attention_baseline, "tile_features", build)
    assert (
        features.historical_attention_tile(
            "gb10", "m32n64-w4-s2", report, ir, manifest, profile, "cold"
        )
        == "tile"
    )


@pytest.mark.parametrize("mutation", ["report_shape", "ir_shape", "invalid_causal", "ir_geometry"])
def test_gb10_attention_rejects_inconsistent_shape(attention_fixture, mutation):
    report, ir, manifest, _, _ = attention_fixture
    if mutation == "report_shape":
        report["shape"][2] = 3
    elif mutation == "ir_shape":
        ir["metadata"]["config"]["N_CTX"] = 256
    elif mutation == "invalid_causal":
        report["shape"][-1] = 0
    else:
        ir["metadata"]["config"]["BM"] = 16
    with pytest.raises(ValueError, match="workload|geometry"):
        features.matched_attention_inputs("gb10", "m32n64-w4-s2", report, ir, manifest)


def test_rtx4070_attention_requires_bound_suite(attention_fixture):
    report, ir, manifest, suite, workload = attention_fixture
    report.update(
        manifest_sha256=features.ATTENTION_SUITE_SHA256, workload=workload, gpu={"arch": "sm_89"}
    )
    ir["metadata"]["target_arch"] = "sm_89"
    assert (
        features.matched_attention_inputs(
            "rtx4070", "m32n64-w4-s2", report, ir, manifest, suite_bytes=suite
        )[0]
        == workload
    )
    for missing_or_changed in (None, suite + b" "):
        with pytest.raises(ValueError, match="bound suite"):
            features.matched_attention_inputs(
                "rtx4070", "m32n64-w4-s2", report, ir, manifest, suite_bytes=missing_or_changed
            )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ptx_sha256", "3" * 64),
        ("ttgir_sha256", "3" * 64),
        ("grid", [2, 1, 1]),
        ("shared_bytes", 48),
        ("registers_per_thread", 64),
        ("status", "launch_failed"),
        ("mma_shapes", ["16x8x8"]),
    ],
)
def test_unmatched_or_ineligible_artifact_is_rejected(artifact, field, value):
    jit, ir = artifact
    jit[field] = value
    with pytest.raises(ValueError, match="Historical"):
        features.artifact_feature_inputs(jit, ir)


def test_missing_mma_is_rejected(artifact):
    jit, ir = artifact
    ir["body"]["pipeline_loop"]["ops"].clear()
    with pytest.raises(ValueError, match="MMA instruction"):
        features.artifact_feature_inputs(jit, ir)


def test_legacy_gemm_key_requires_report_geometry_and_positive_sizes():
    jit = {"tile": [32, 64, 16], "num_warps": 4}
    assert features.gemm_config_from_report("m32n64k16-w4-s2-g8", jit) == {
        **jit,
        "num_stages": 2,
        "group_m": 8,
    }
    with pytest.raises(ValueError, match="geometry"):
        features.gemm_config_from_report("m32n64k16-w8-s2-g8", jit)
    with pytest.raises(ValueError, match="configuration key"):
        features.gemm_config_from_report("m32n64k16-w4-s0-g8", jit)


def test_attention_replay_rejects_unpinned_profile_and_mutated_index(monkeypatch):
    import hashlib
    import json

    old_profile = {
        "measured": {
            "compute": {"mma_tflops_per_sm_by_warps": {"mma.sync:f16:f16:f32:16x8x16": [1]}}
        }
    }
    raw = json.dumps(old_profile).encode()
    monkeypatch.setitem(features.LEGACY_PROFILES, "rtx4070", hashlib.sha256(raw).hexdigest())
    expected = {"values": [2.0], "wave_floor_ns": 3.0, "waves": 4, "launch_ns": 5.0}

    def build(workload, fields, profile, cache):
        assert fields["mma_shapes"] == ["16x8x16"]
        return features.neusight.TileFeatures((2.0,), 3.0, 4, 5.0)

    monkeypatch.setattr(features.attention_baseline, "tile_features", build)
    config = {"block_m": 32, "block_n": 64, "num_warps": 4, "num_stages": 2}
    jit = {**config, "status": "ok", "registers_per_thread": 32, "shared_bytes": 64}
    args = ("attention", "rtx4070", {}, "m32n64-w4-s2", config, jit, "warm")
    assert features.verified_legacy_features(*args, raw, expected)["mma_shapes"] == ["16x8x16"]
    with pytest.raises(ValueError, match="exact v0.2 profile"):
        features.verified_legacy_features(*args, b"{}", expected)
    with pytest.raises(ValueError, match="differs from the indexed tile"):
        features.verified_legacy_features(*args, raw, {**expected, "launch_ns": 5.000000001})
