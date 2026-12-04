"""Exercise AOT comparison without compilation or holdout artifacts."""

from copy import deepcopy

from validation.score import ARTIFACT_HASH_VERSION
from validation.v03_aot_identity import compare_artifacts


def test_aot_comparison_keeps_ptx_and_ttgir_diagnostics_distinct():
    artifact = {
        "metadata": {
            "config": {"ptx_options": None},
            "toolchain": {
                "artifact_hash_version": ARTIFACT_HASH_VERSION,
                "ptx_sha256": "1" * 64,
                "ttgir_sha256": "2" * 64,
                "compiler": "triton",
                "compiler_version": "3.9.0",
                "assembler": "ptxas",
                "assembler_version": "13.0",
                "target_sm_compiled": "sm_89",
                "enable_fp_fusion": True,
            },
        },
        "resources": {"registers_per_thread": 32, "static_smem_bytes": 64},
        "launch": {"grid": [3, 2, 1], "dynamic_smem_bytes": 192},
    }
    other = deepcopy(artifact)
    assert compare_artifacts(artifact, other) == {
        "status": "matched",
        "differences": [],
        "ttgir_match": True,
    }
    other["metadata"]["toolchain"]["ttgir_sha256"] = "3" * 64
    assert compare_artifacts(artifact, other)["status"] == "matched"
    assert not compare_artifacts(artifact, other)["ttgir_match"]
    other["metadata"]["toolchain"]["ptx_sha256"] = "4" * 64
    other["launch"]["dynamic_smem_bytes"] = 128
    assert compare_artifacts(artifact, other) == {
        "status": "mismatch",
        "differences": ["ptx_sha256", "shared_bytes"],
        "ttgir_match": False,
    }
