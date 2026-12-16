"""Test the G4 near-L2 geometry reader and artifact builder with synthetic inputs."""

import ast
import base64
import hashlib
import json
import os
import stat
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo

import pytest

from validation import v03_approvals, v03_plan, v03_predict, v03_score
from validation import v03_near_l2_diagnostic as diag
from validation.holdout import sha256
from validation.v02_inputs import DRAWS, SEED
from validation.v03_artifacts import ReleaseFailed, canonical_json
from validation.v03_dependencies import APPROVED_SITES, import_closure
from validation.v03_geometry import (
    DIAGNOSTIC_SOURCES,
    GEOMETRY_ARTIFACT_NAME,
    HIGH_BYTES,
    LOW_BYTES,
    NEAR_L2_29,
    OFFICIAL_PREDICTIONS_NAME,
    RESIDENT_WAVE,
    UNCOMPUTABLE_REASON,
    official_ir_unavailable,
    publish_geometry_index,
    read_geometry_artifact,
    read_geometry_run,
    reserve_geometry_marker,
    verify_geometry,
    verify_geometry_before_release,
)
from validation.v03_ldmatrix import canonical_ir

REVISION = "b" * 40
TAG_OBJECT = "c" * 40
SCORE_COMMIT = "d" * 40
RELEASE_SHA = "e" * 40
APPROVAL_SHA = "f" * 40
PROFILE_TEXT = canonical_ir({"identity": {"name": "gb10-fixture"}}).decode()
PROFILE_SHA = sha256(PROFILE_TEXT.encode())
RTX_PROFILE_SHA = "2" * 64


def _write_ir(root: Path, payload: dict) -> tuple[str, Path]:
    raw = canonical_ir(payload)
    digest = sha256(raw)
    ir_dir = root / "ir"
    ir_dir.mkdir(exist_ok=True)
    path = ir_dir / f"{digest}.json"
    path.write_bytes(raw)
    return digest, path


def _build_fixture(tmp_path: Path):
    """Build a synthetic multi-case GB10 + RTX 4070 archive layout."""
    root = tmp_path / "run"
    root.mkdir()

    # Synthetic IR files: distinct configs plus two configs intentionally sharing duplicate IR.
    ir_digests = {}
    for name in ("low_m1", "low_exact", "low_p1", "high_m1", "high_exact", "high_p1"):
        ir_digests[name], _ = _write_ir(root, {"kind": "gemm", "tag": name})
    ir_digests["shared_dup"], _ = _write_ir(root, {"kind": "attention", "tag": "shared"})
    ir_digests["uncomputable"], _ = _write_ir(root, {"kind": "attention", "tag": "explicit"})
    ir_digests["core_unsupported"], _ = _write_ir(root, {"kind": "attention", "tag": "smem"})

    gemm_configs = ["low_m1", "low_exact", "low_p1", "high_m1", "high_exact", "high_p1"]
    attn_configs = [
        "dup_a",
        "dup_b",
        "uncomputable",
        "core_unsupported",
        "aot_unsupported",
        "aot_failed",
        "artifact_mismatch",
    ]
    rtx_gemm_ir, _ = _write_ir(root, {"kind": "gemm", "tag": "rtx"})
    rtx_attn_ir, _ = _write_ir(root, {"kind": "attention", "tag": "rtx"})

    wave = {
        key: {
            "config_id": f"wave-cfg-{count}",
            "ctas": count,
            "full_wave_capacity": 96,
            "resident_ctas_per_sm": 2,
            "resources": {
                "registers_per_thread": 64,
                "static_smem_bytes": 49152,
            },
        }
        for key, count in RESIDENT_WAVE.items()
    }
    inputs = {
        "gemm": {
            "devices": {
                "gb10": {"cases": [{"case_id": "gemm-case-1", "config_ids": list(gemm_configs)}]},
                "rtx4070": {"cases": [{"case_id": "rtx-gemm-1", "config_ids": ["rtx_g0"]}]},
            }
        },
        "attention": {
            "devices": {
                "gb10": {"cases": [{"case_id": "attn-case-1", "config_ids": list(attn_configs)}]},
                "rtx4070": {"cases": [{"case_id": "rtx-attn-1", "config_ids": ["rtx_a0"]}]},
            }
        },
        "aot": {
            "cohorts": {
                "gb10-gemm": {
                    "cases": {key: {"wave_reference": row} for key, row in wave.items()},
                }
            }
        },
    }
    release_inputs = {
        "history": "1" * 64,
        "aot": "3" * 64,
        "gemm": "4" * 64,
        "attention": "5" * 64,
    }
    build = {"commit": REVISION, "dirty": False, "result_class": "formal"}
    profiles = {
        "gb10": {"path": "profiles/gb10-0.23.0.json", "sha256": PROFILE_SHA},
        "rtx4070": {
            "path": "validation/v03-prediction-profiles/rtx4070-carry-over.json",
            "sha256": RTX_PROFILE_SHA,
        },
    }
    sources = {path: sha256(path.encode()) for path in DIAGNOSTIC_SOURCES}
    fits_ref = {"path": "v03-fit-bundle.json", "sha256": "8" * 64}
    checkout = {
        "revision": REVISION,
        "tag_object": TAG_OBJECT,
        "build": build,
        "score_approval_sha256": APPROVAL_SHA,
        "score_code_commit": SCORE_COMMIT,
        "profiles": profiles,
        "fits": fits_ref,
        "gb10_profile_text": PROFILE_TEXT,
        "gb10_profile_sha256": PROFILE_SHA,
        "diagnostic_sources_sha256": sources,
    }
    official = {
        "role": "official",
        "id": "official",
        "revision": REVISION,
        "tag_object": TAG_OBJECT,
        "build": build,
        "prediction_code_commit": SCORE_COMMIT,
        "profiles": profiles,
        "fits": fits_ref,
        "inputs": release_inputs,
        "draws": DRAWS,
        "seed": SEED,
        "forecasts": {},
        "ir": {
            "gb10-gemm": {
                "gemm-case-1": {
                    cfg: {"status": "ok", "sha256": ir_digests[cfg]} for cfg in gemm_configs
                }
            },
            "gb10-attention": {
                "attn-case-1": {
                    "dup_a": {"status": "ok", "sha256": ir_digests["shared_dup"]},
                    "dup_b": {"status": "ok", "sha256": ir_digests["shared_dup"]},
                    "uncomputable": {"status": "ok", "sha256": ir_digests["uncomputable"]},
                    "core_unsupported": {"status": "ok", "sha256": ir_digests["core_unsupported"]},
                    "aot_unsupported": {"status": "unsupported", "reason": ["smem_limit"]},
                    "aot_failed": {
                        "status": "failed",
                        "stage": "capture_aot",
                        "reason": "ptxas error",
                    },
                    # Failed artifact_match carries a sha256 field, but non-ok rows never read ir/.
                    "artifact_mismatch": {
                        "status": "failed",
                        "stage": "artifact_match",
                        "sha256": "9" * 64,
                        "reason": "Frozen artifact differs from capture AOT",
                    },
                }
            },
            "rtx4070-gemm": {
                "rtx-gemm-1": {"rtx_g0": {"status": "ok", "sha256": rtx_gemm_ir}},
            },
            "rtx4070-attention": {
                "rtx-attn-1": {"rtx_a0": {"status": "ok", "sha256": rtx_attn_ir}},
            },
        },
    }
    official_raw = canonical_ir(official)
    official_path = root / "official.json"
    official_path.write_bytes(official_raw)
    official_sha = sha256(official_raw)

    edge_bytes = {
        "low_m1": (LOW_BYTES - 1, LOW_BYTES - 1),
        "low_exact": (LOW_BYTES, LOW_BYTES - 1),
        "low_p1": (LOW_BYTES + 1, LOW_BYTES + 1),
        "high_m1": (HIGH_BYTES - 1, HIGH_BYTES + 1),
        "high_exact": (HIGH_BYTES, HIGH_BYTES),
        "high_p1": (HIGH_BYTES + 1, HIGH_BYTES + 1),
    }

    def fake_diagnose(ir_text: str, profile_text: str, l2_state: str = "cold"):
        assert profile_text == PROFILE_TEXT
        parsed = json.loads(ir_text)
        tag = parsed["tag"]
        if tag == "explicit":
            return {
                "l2_state": l2_state,
                "status": "unsupported",
                "reason": diag.UNCOMPUTABLE_REASON,
            }
        if tag == "smem":
            return {
                "l2_state": l2_state,
                "status": "unsupported",
                "reason": "Occupancy(TooMuchSharedMemory { bytes: 163840, max: 101376 })",
            }
        if tag == "shared":
            if l2_state == "warm":
                return {
                    "l2_state": "warm",
                    "status": "ok",
                    "w1_peak_bytes": LOW_BYTES,
                    "w2_total_read_bytes": HIGH_BYTES + 10,
                }
            return {
                "l2_state": "cold",
                "status": "ok",
                "w1_peak_bytes": LOW_BYTES - 10,
                "w2_total_read_bytes": HIGH_BYTES,
            }
        w1, w2 = edge_bytes[tag]
        if l2_state == "cold" and tag == "low_exact":
            return {
                "l2_state": "cold",
                "status": "ok",
                "w1_peak_bytes": LOW_BYTES - 1,
                "w2_total_read_bytes": LOW_BYTES,
            }
        return {
            "l2_state": l2_state,
            "status": "ok",
            "w1_peak_bytes": w1,
            "w2_total_read_bytes": w2,
        }

    return {
        "root": root,
        "inputs": inputs,
        "release_inputs": release_inputs,
        "checkout": checkout,
        "official": official,
        "official_sha": official_sha,
        "ir_digests": ir_digests,
        "wave": wave,
        "diagnose": fake_diagnose,
    }


def _snapshot_tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256(path.read_bytes())
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_real_generator_output_passes_verify_geometry_and_boundary_semantics(tmp_path):
    fx = _build_fixture(tmp_path)
    before_inputs = _snapshot_tree(fx["root"])

    official = diag.read_official_archive(fx["root"], "official.json", fx["official_sha"])
    artifact = diag.build_geometry_artifact(
        fx["root"],
        official,
        fx["official_sha"],
        fx["inputs"],
        fx["release_inputs"],
        fx["checkout"],
        fx["diagnose"],
    )

    # Publish once and verify end-to-end with verify_geometry_before_release.
    out_path = fx["root"] / "geometry.json"
    diag.write_geometry_artifact(out_path, artifact)

    # Upstream official archive and ir/ files remain strictly unmodified (one-way publication).
    after_tree = _snapshot_tree(fx["root"])
    assert set(after_tree) - set(before_inputs) == {"geometry.json"}
    for rel, digest in before_inputs.items():
        assert after_tree[rel] == digest

    freeze = {
        "revision": REVISION,
        "profiles": fx["checkout"]["profiles"],
        "predictions": {"path": "official.json", "sha256": fx["official_sha"]},
        "near_l2": {"path": "geometry.json", "sha256": sha256(out_path.read_bytes())},
    }
    verified = verify_geometry_before_release(
        fx["root"],
        freeze,
        fx["inputs"],
        fx["release_inputs"],
        official,
        fx["checkout"]["diagnostic_sources_sha256"],
    )
    assert verified == artifact

    # Exact closed-interval [18 MiB, 30 MiB] hit set (18 MiB - 1 and 30 MiB + 1 excluded).
    hit_tuples = {
        (h["family"], h["case_id"], h["config_id"], h["cache"], h["metric"])
        for h in artifact["w1_w2_hits"]
    }
    expected_hits = {
        ("gemm", "gemm-case-1", "low_exact", "warm", "w1"),
        ("gemm", "gemm-case-1", "low_exact", "cold", "w2"),
        ("gemm", "gemm-case-1", "low_p1", "warm", "w1"),
        ("gemm", "gemm-case-1", "low_p1", "warm", "w2"),
        ("gemm", "gemm-case-1", "low_p1", "cold", "w1"),
        ("gemm", "gemm-case-1", "low_p1", "cold", "w2"),
        ("gemm", "gemm-case-1", "high_m1", "warm", "w1"),
        ("gemm", "gemm-case-1", "high_m1", "cold", "w1"),
        ("gemm", "gemm-case-1", "high_exact", "warm", "w1"),
        ("gemm", "gemm-case-1", "high_exact", "warm", "w2"),
        ("gemm", "gemm-case-1", "high_exact", "cold", "w1"),
        ("gemm", "gemm-case-1", "high_exact", "cold", "w2"),
        ("attention", "attn-case-1", "dup_a", "warm", "w1"),
        ("attention", "attn-case-1", "dup_a", "cold", "w2"),
        ("attention", "attn-case-1", "dup_b", "warm", "w1"),
        ("attention", "attn-case-1", "dup_b", "cold", "w2"),
    }
    assert hit_tuples == expected_hits
    assert len(artifact["w1_w2_hits"]) == len(expected_hits)

    # Boundary-outside configs are ok with exact byte counts and not in hits.
    gemm_rows = artifact["rows"]["gemm"]["gemm-case-1"]
    assert gemm_rows["low_m1"]["warm"]["w1"] == {"status": "ok", "bytes": LOW_BYTES - 1}
    assert gemm_rows["high_p1"]["cold"]["w2"] == {"status": "ok", "bytes": HIGH_BYTES + 1}

    # Missing, unsupported, and uncomputable preserve status and reason; never treated as ok.
    attn_rows = artifact["rows"]["attention"]["attn-case-1"]
    assert attn_rows["uncomputable"]["warm"]["w1"] == {
        "status": "uncomputable",
        "reason": diag.UNCOMPUTABLE_REASON,
    }
    assert attn_rows["core_unsupported"]["cold"]["w2"] == {
        "status": "unsupported",
        "reason": "Occupancy(TooMuchSharedMemory { bytes: 163840, max: 101376 })",
    }
    assert attn_rows["aot_unsupported"]["warm"]["w1"] == {
        "status": "unsupported",
        "reason": '["smem_limit"]',
    }
    assert attn_rows["aot_failed"]["cold"]["w1"] == {
        "status": "missing",
        "reason": "official IR missing (capture_aot): ptxas error",
    }
    assert attn_rows["artifact_mismatch"]["warm"]["w2"] == {
        "status": "missing",
        "reason": "official IR missing (artifact_match): Frozen artifact differs from capture AOT",
    }

    # Resident-wave triplet and #29 list are kept separate and exact.
    assert artifact["resident_wave"] == fx["wave"]
    assert artifact["near_l2_issue_29"] == NEAR_L2_29
    assert artifact["configuration_counts"] == {"gemm": 6, "attention": 7}


def test_write_geometry_artifact_refuses_existing_output_without_overwrite(tmp_path):
    fx = _build_fixture(tmp_path)
    artifact = diag.build_geometry_artifact(
        fx["root"],
        fx["official"],
        fx["official_sha"],
        fx["inputs"],
        fx["release_inputs"],
        fx["checkout"],
        fx["diagnose"],
    )
    out_path = fx["root"] / "geometry.json"
    diag.write_geometry_artifact(out_path, artifact)
    original_bytes = out_path.read_bytes()

    with pytest.raises(FileExistsError):
        diag.write_geometry_artifact(out_path, artifact)
    assert out_path.read_bytes() == original_bytes


def test_rejects_missing_or_replaced_ir_file(tmp_path):
    fx = _build_fixture(tmp_path)
    target = fx["root"] / "ir" / f"{fx['ir_digests']['low_m1']}.json"

    target.unlink()
    with pytest.raises(ValueError, match="missing or is a link"):
        diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )

    target.write_bytes(canonical_ir({"kind": "gemm", "tag": "tampered"}))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )


def test_rejects_noncanonical_ir_even_when_sha_matches(tmp_path):
    fx = _build_fixture(tmp_path)
    noncanonical = (json.dumps({"tag": "low_m1", "kind": "gemm"}, indent=2) + "\n").encode()
    digest = sha256(noncanonical)
    (fx["root"] / "ir" / f"{digest}.json").write_bytes(noncanonical)

    official = deepcopy(fx["official"])
    official["ir"]["gb10-gemm"]["gemm-case-1"]["low_m1"] = {"status": "ok", "sha256": digest}
    official_sha = sha256(canonical_ir(official))

    with pytest.raises(ValueError, match="not canonical"):
        diag.build_geometry_artifact(
            fx["root"],
            official,
            official_sha,
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )


def test_rejects_symlink_ir_file_directory_and_official_archive(tmp_path):
    fx = _build_fixture(tmp_path)
    digest = fx["ir_digests"]["low_m1"]
    ir_file = fx["root"] / "ir" / f"{digest}.json"
    outside = tmp_path / "outside.json"
    outside.write_bytes(ir_file.read_bytes())
    ir_file.unlink()
    os.symlink(outside, ir_file)

    with pytest.raises(ValueError, match="missing or is a link"):
        diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )

    real_ir_dir = tmp_path / "real_ir"
    ir_file.unlink()
    ir_file.write_bytes(outside.read_bytes())
    (fx["root"] / "ir").rename(real_ir_dir)
    os.symlink(real_ir_dir, fx["root"] / "ir")

    with pytest.raises(ValueError, match="missing or reached through a link"):
        diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )

    real_official = tmp_path / "outside-official.json"
    real_official.write_bytes((fx["root"] / "official.json").read_bytes())
    (fx["root"] / "official.json").unlink()
    os.symlink(real_official, fx["root"] / "official.json")

    with pytest.raises(ValueError, match="missing or is a link"):
        diag.read_official_archive(fx["root"], "official.json", fx["official_sha"])


@pytest.mark.parametrize(
    ("raw", "pattern"),
    [
        (b'{"kind":"gemm","kind":"gemm"}', "Duplicate JSON field"),
        (b'{"val":NaN}', "Non-finite JSON number"),
        (b'{"val":Infinity}', "Non-finite JSON number"),
        (b'{"val":-Infinity}', "Non-finite JSON number"),
        (b'{"val":1e999}', "Non-finite JSON number"),
        (b'{"val":-1e999}', "Non-finite JSON number"),
        (b'{"predictions":{"latency":1e999},"ir":{}}', "Non-finite JSON number"),
        (b'{"predictions":{"latency":-1e999},"ir":{}}', "Non-finite JSON number"),
    ],
)
def test_rejects_duplicate_fields_and_non_finite_numbers_in_ir_and_official_archive(
    tmp_path, raw, pattern
):
    fx = _build_fixture(tmp_path)
    digest = sha256(raw)

    # Reject in ir/<sha256>.json even with matching digest.
    (fx["root"] / "ir" / f"{digest}.json").write_bytes(raw)
    with pytest.raises(ValueError, match=pattern):
        diag.read_canonical_ir_file(fx["root"], digest)

    # Reject in official archive even with matching digest.
    (fx["root"] / "bad-official.json").write_bytes(raw)
    with pytest.raises(ValueError, match=pattern):
        diag.read_official_archive(fx["root"], "bad-official.json", digest)


def test_detects_cold_warm_swap_from_diagnostic_or_artifact(tmp_path):
    fx = _build_fixture(tmp_path)

    def swapped_diagnose(ir_text: str, profile_text: str, l2_state: str = "cold"):
        other = "warm" if l2_state == "cold" else "cold"
        return fx["diagnose"](ir_text, profile_text, other)

    with pytest.raises(ValueError, match="cache state mismatch"):
        diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            swapped_diagnose,
        )

    artifact = diag.build_geometry_artifact(
        fx["root"],
        fx["official"],
        fx["official_sha"],
        fx["inputs"],
        fx["release_inputs"],
        fx["checkout"],
        fx["diagnose"],
    )
    swapped = deepcopy(artifact)
    row = swapped["rows"]["attention"]["attn-case-1"]["dup_a"]
    row["warm"], row["cold"] = row["cold"], row["warm"]
    swapped["result_sha256"] = sha256(canonical_ir(swapped["rows"]))
    freeze_view = {
        "revision": REVISION,
        "profiles": fx["checkout"]["profiles"],
        "predictions": {"sha256": fx["official_sha"]},
    }
    with pytest.raises(ValueError, match="closed band"):
        verify_geometry(
            swapped,
            freeze_view,
            fx["inputs"],
            fx["release_inputs"],
            fx["official"],
            fx["checkout"]["diagnostic_sources_sha256"],
        )


def test_rejects_missing_case_or_missing_config(tmp_path):
    fx = _build_fixture(tmp_path)

    missing_case = deepcopy(fx["official"])
    del missing_case["ir"]["gb10-attention"]["attn-case-1"]
    with pytest.raises(ValueError, match="case coverage"):
        diag.build_geometry_artifact(
            fx["root"],
            missing_case,
            sha256(canonical_ir(missing_case)),
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )

    missing_config = deepcopy(fx["official"])
    del missing_config["ir"]["gb10-gemm"]["gemm-case-1"]["low_m1"]
    with pytest.raises(ValueError, match="candidate coverage"):
        diag.build_geometry_artifact(
            fx["root"],
            missing_config,
            sha256(canonical_ir(missing_config)),
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )


def test_rejects_wrong_diagnostic_source_sha(tmp_path):
    repo_root = tmp_path / "repo"
    tagged_bytes = {}
    for rel in DIAGNOSTIC_SOURCES:
        path = repo_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        content = f"tagged:{rel}\n".encode()
        path.write_bytes(content)
        tagged_bytes[rel] = content

    digests = diag.verify_diagnostic_sources(
        REVISION,
        lambda commit, rel: tagged_bytes[rel],
        repo_root=repo_root,
    )
    assert digests == {rel: sha256(raw) for rel, raw in tagged_bytes.items()}

    mutated = repo_root / DIAGNOSTIC_SOURCES[-1]
    mutated.write_bytes(b"tampered\n")
    with pytest.raises(ValueError, match="differs from tagged"):
        diag.verify_diagnostic_sources(
            REVISION,
            lambda commit, rel: tagged_bytes[rel],
            repo_root=repo_root,
        )

    fx = _build_fixture(tmp_path)
    artifact = diag.build_geometry_artifact(
        fx["root"],
        fx["official"],
        fx["official_sha"],
        fx["inputs"],
        fx["release_inputs"],
        fx["checkout"],
        fx["diagnose"],
    )
    bad_sources = dict(fx["checkout"]["diagnostic_sources_sha256"])
    bad_sources[DIAGNOSTIC_SOURCES[0]] = "9" * 64
    freeze_view = {
        "revision": REVISION,
        "profiles": fx["checkout"]["profiles"],
        "predictions": {"sha256": fx["official_sha"]},
    }
    with pytest.raises(ValueError, match="frozen official inputs"):
        verify_geometry(
            artifact,
            freeze_view,
            fx["inputs"],
            fx["release_inputs"],
            fx["official"],
            bad_sources,
        )


def test_other_model_unsupported_keeps_original_reason_without_reclassification(tmp_path):
    fx = _build_fixture(tmp_path)

    def custom_unsupported(ir_text: str, profile_text: str, l2_state: str = "cold"):
        parsed = json.loads(ir_text)
        if parsed["tag"] == "smem":
            # Even if reason mentions "explicit", only the exact UNCOMPUTABLE_REASON maps to uncomputable.
            return {
                "l2_state": l2_state,
                "status": "unsupported",
                "reason": 'Unsupported("explicit custom error")',
            }
        return fx["diagnose"](ir_text, profile_text, l2_state)

    artifact = diag.build_geometry_artifact(
        fx["root"],
        fx["official"],
        fx["official_sha"],
        fx["inputs"],
        fx["release_inputs"],
        fx["checkout"],
        custom_unsupported,
    )
    row = artifact["rows"]["attention"]["attn-case-1"]["core_unsupported"]["warm"]
    assert row["w1"] == {"status": "unsupported", "reason": 'Unsupported("explicit custom error")'}
    assert row["w2"] == {"status": "unsupported", "reason": 'Unsupported("explicit custom error")'}


def test_rejects_bad_official_identity_and_bad_resident_wave(tmp_path):
    fx = _build_fixture(tmp_path)

    bad_official = deepcopy(fx["official"])
    bad_official["prediction_code_commit"] = "0" * 40
    with pytest.raises(ValueError, match="archive identity differs from the approved freeze"):
        diag.build_geometry_artifact(
            fx["root"],
            bad_official,
            sha256(canonical_ir(bad_official)),
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )

    bad_inputs = deepcopy(fx["inputs"])
    bad_inputs["aot"]["cohorts"]["gb10-gemm"]["cases"]["v03-gb10-wave-exact"]["wave_reference"][
        "ctas"
    ] = 94
    with pytest.raises(ValueError, match="resident-wave triplet"):
        diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            bad_inputs,
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )


def _build_synthetic_core_wheel(
    base_dir: Path,
    *,
    distribution: str = "virtualgpu",
    version: str = "0.24.0",
    files: dict[str, bytes] | None = None,
    core_member: str = "virtualgpu/_core.cpython-312-x86_64-linux-gnu.so",
    modules: list[list[str]] | None = None,
    tamper_record: dict[str, tuple[str, str]] | None = None,
    wheel_tag: str | None = None,
):
    """Create a real synthetic wheel zip with valid METADATA/RECORD and identical unpacked root."""
    if files is None:
        files = {
            "virtualgpu/__init__.py": b"__version__ = '0.24.0'\n",
            "virtualgpu/api.py": b"API = 1\n",
            core_member: b"\x7fELFsynthetic-core-binary",
        }
    if wheel_tag is None:
        wheel_tag = f"cp{sys.version_info.major}{sys.version_info.minor}-cp{sys.version_info.major}{sys.version_info.minor}-linux_{os.uname().machine}"
    dist_info = f"{distribution}-{version}.dist-info"
    metadata_name = f"{dist_info}/METADATA"
    wheel_meta_name = f"{dist_info}/WHEEL"
    record_name = f"{dist_info}/RECORD"

    all_files = dict(files)
    all_files[metadata_name] = (
        f"Metadata-Version: 2.1\nName: {distribution}\nVersion: {version}\n".encode()
    )
    all_files[wheel_meta_name] = (
        f"Wheel-Version: 1.0\nGenerator: synthetic\nRoot-Is-Purelib: false\nTag: {wheel_tag}\n".encode()
    )

    record_lines = []
    for name in sorted(all_files):
        raw = all_files[name]
        if tamper_record and name in tamper_record:
            digest_text, size_text = tamper_record[name]
        else:
            b64 = (
                base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
            )
            digest_text = f"sha256={b64}"
            size_text = str(len(raw))
        record_lines.append(f"{name},{digest_text},{size_text}")
    record_lines.append(f"{record_name},,")
    all_files[record_name] = ("\n".join(record_lines) + "\n").encode()

    base_dir.mkdir(parents=True, exist_ok=True)
    archive = base_dir / f"{distribution}-{version}-cp312-cp312-linux_x86_64.whl"
    root = base_dir / "unpacked"
    root.mkdir(parents=True, exist_ok=True)

    with ZipFile(archive, "w") as zf:
        for name in sorted(all_files):
            raw = all_files[name]
            info = ZipInfo(name)
            mode = 0o755 if name.endswith(".so") else 0o644
            info.external_attr = (stat.S_IFREG | mode) << 16
            zf.writestr(info, raw)
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            os.chmod(dest, mode)

    wheel_sha = sha256(archive.read_bytes())
    if modules is None:
        modules = [
            ["virtualgpu", "virtualgpu/__init__.py"],
            ["virtualgpu._core", core_member],
        ]
    core_wheel = {
        "distribution": distribution,
        "version": version,
        "archive": str(archive),
        "root": str(root),
        "modules": modules,
    }
    tagged_py = {
        f"python/{name}": raw
        for name, raw in files.items()
        if name.startswith("virtualgpu/") and name.endswith(".py")
    }
    formal_core = SimpleNamespace(
        __file__=str(root / core_member),
        build_info=lambda: {"commit": REVISION, "dirty": False, "result_class": "formal"},
    )
    return core_wheel, wheel_sha, formal_core, tagged_py


def test_verify_diagnostic_checkout_checks_tag_build_profile_and_sources(tmp_path, monkeypatch):
    repo_root = tmp_path / "repo"
    profile_path, _ = v03_score.PREDICTION_PROFILES["gb10"]
    profile_bytes = canonical_ir({"identity": {"name": "gb10-tagged"}})
    profile_sha = sha256(profile_bytes)
    rtx_path, rtx_sha = v03_score.PREDICTION_PROFILES["rtx4070"]
    core_wheel, wheel_sha, formal_core, tagged_py = _build_synthetic_core_wheel(tmp_path / "wheel")
    tagged_files = {profile_path: profile_bytes, **tagged_py}
    for rel in DIAGNOSTIC_SOURCES:
        path = repo_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = f"source:{rel}\n".encode()
        path.write_bytes(raw)
        tagged_files[rel] = raw

    profiles = {
        "gb10": {"path": profile_path, "sha256": profile_sha},
        "rtx4070": {"path": rtx_path, "sha256": rtx_sha},
    }
    monkeypatch.setattr(
        diag,
        "PREDICTION_PROFILES",
        {"gb10": (profile_path, profile_sha), "rtx4070": (rtx_path, rtx_sha)},
    )
    monkeypatch.setattr(diag, "published_tag_revision", lambda: REVISION)
    monkeypatch.setattr(
        diag,
        "read_published",
        lambda main, path, status: (
            {"score_code_commit": SCORE_COMMIT, "profiles": profiles},
            APPROVAL_SHA,
        ),
    )
    monkeypatch.setattr(diag, "verify_score_approval", lambda *args: SCORE_COMMIT)
    monkeypatch.setattr(diag, "require_reviewed_code", lambda code, capture: REVISION)
    monkeypatch.setattr(diag, "verify_prediction_profiles", lambda rev, profs: None)

    def fake_git(*args):
        if args == ("rev-parse", f"refs/tags/{v03_score.TAG}"):
            return f"{TAG_OBJECT}\n".encode()
        if args[0] == "show":
            _, spec = args
            _, rel = spec.split(":", 1)
            return tagged_files[rel]
        raise AssertionError(f"unexpected git call: {args}")

    monkeypatch.setattr(diag, "git", fake_git)

    checked = diag.verify_diagnostic_checkout(
        "main",
        {"inputs": {}},
        RELEASE_SHA,
        formal_core,
        core_wheel,
        wheel_sha,
        repo_root=repo_root,
    )
    assert checked["revision"] == REVISION
    assert checked["tag_object"] == TAG_OBJECT
    assert checked["wheel_sha256"] == wheel_sha
    assert checked["gb10_profile_sha256"] == profile_sha
    assert checked["diagnostic_sources_sha256"] == {
        rel: sha256(tagged_files[rel]) for rel in DIAGNOSTIC_SOURCES
    }

    dirty_core = SimpleNamespace(
        __file__=formal_core.__file__,
        build_info=lambda: {"commit": REVISION, "dirty": True, "result_class": "diagnostic"},
    )
    with pytest.raises(ValueError, match="expected the formal build"):
        diag.verify_diagnostic_checkout(
            "main",
            {"inputs": {}},
            RELEASE_SHA,
            dirty_core,
            core_wheel,
            wheel_sha,
            repo_root=repo_root,
        )

    tagged_files[profile_path] = canonical_ir({"identity": {"name": "drifted"}})
    with pytest.raises(ValueError, match="profile digest mismatch"):
        diag.verify_diagnostic_checkout(
            "main",
            {"inputs": {}},
            RELEASE_SHA,
            formal_core,
            core_wheel,
            wheel_sha,
            repo_root=repo_root,
        )


def test_diagnostic_module_closure_and_scoring_prediction_closures(v03_final_dependency_checks):
    root = v03_final_dependency_checks
    tracked = sorted(
        set(v03_plan.git("ls-files", "-z", "--", "*.py").decode().rstrip("\0").split("\0"))
        | {"validation/v03_near_l2_diagnostic.py"}
    )
    diag_closure = import_closure(
        root,
        ("validation.v03_near_l2_diagnostic",),
        tracked,
        APPROVED_SITES,
    )
    # Every imported local module outside the new diagnostic file itself is already in SCORE_CODE.
    assert diag_closure - {"validation/v03_near_l2_diagnostic.py"} <= set(v03_plan.SCORE_CODE)
    # Existing scoring and prediction closures remain bound and pass unchanged.
    v03_score.verify_scoring_dependencies()
    v03_predict.verify_prediction_dependencies()


@pytest.mark.parametrize(
    "bad_stage",
    [None, "", "   ", 123, ["capture_aot"], " capture_aot ", "unknown_stage", "capture_aot): x"],
)
def test_failed_official_ir_requires_valid_registered_stage(tmp_path, bad_stage):
    fx = _build_fixture(tmp_path)
    official = deepcopy(fx["official"])
    record = {"status": "failed", "reason": "ptxas error"}
    if bad_stage is not None:
        record["stage"] = bad_stage
    official["ir"]["gb10-attention"]["attn-case-1"]["aot_failed"] = record
    with pytest.raises(ValueError, match="registered failure stage"):
        diag.build_geometry_artifact(
            fx["root"],
            official,
            sha256(canonical_ir(official)),
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )


def test_failed_stage_and_reason_encoding_is_injective():
    stages = ("capture_aot", "frozen_frontend", "artifact_match")
    reasons = (
        "error",
        " error ",
        "a): b",
        "frozen_frontend): error",
        "official IR missing (capture_aot): nested",
    )
    encoded = [
        official_ir_unavailable({"status": "failed", "stage": stage, "reason": reason})["reason"]
        for stage in stages
        for reason in reasons
    ]
    assert len(encoded) == len(set(encoded))


@pytest.mark.parametrize(
    "mutation",
    [
        "ok_whole_case_missing",
        "failed_to_uncomputable",
        "failed_to_unsupported",
        "failed_reason_tampered",
        "unsupported_to_missing",
        "unsupported_reason_tampered",
        "ok_w1_w2_split",
        "uncomputable_to_unsupported",
        "unsupported_to_uncomputable",
    ],
)
def test_verify_geometry_rejects_status_relabeling_even_after_rehash(tmp_path, mutation):
    fx = _build_fixture(tmp_path)
    artifact = diag.build_geometry_artifact(
        fx["root"],
        fx["official"],
        fx["official_sha"],
        fx["inputs"],
        fx["release_inputs"],
        fx["checkout"],
        fx["diagnose"],
    )
    tampered = deepcopy(artifact)
    gemm_rows = tampered["rows"]["gemm"]["gemm-case-1"]
    attn_rows = tampered["rows"]["attention"]["attn-case-1"]

    if mutation == "ok_whole_case_missing":
        for cfg in gemm_rows:
            gemm_rows[cfg] = {
                cache: {
                    metric: {"status": "missing", "reason": "forged"} for metric in ("w1", "w2")
                }
                for cache in ("warm", "cold")
            }
        tampered["w1_w2_hits"] = [h for h in tampered["w1_w2_hits"] if h["family"] != "gemm"]
    elif mutation == "failed_to_uncomputable":
        attn_rows["aot_failed"]["warm"] = {
            metric: {"status": "uncomputable", "reason": UNCOMPUTABLE_REASON}
            for metric in ("w1", "w2")
        }
    elif mutation == "failed_to_unsupported":
        attn_rows["aot_failed"]["warm"] = {
            metric: {"status": "unsupported", "reason": "ptxas error"} for metric in ("w1", "w2")
        }
    elif mutation == "failed_reason_tampered":
        attn_rows["aot_failed"]["cold"] = {
            metric: {
                "status": "missing",
                "reason": "official IR missing (frozen_frontend): ptxas error",
            }
            for metric in ("w1", "w2")
        }
    elif mutation == "unsupported_to_missing":
        attn_rows["aot_unsupported"]["warm"] = {
            metric: {"status": "missing", "reason": '["smem_limit"]'} for metric in ("w1", "w2")
        }
    elif mutation == "unsupported_reason_tampered":
        attn_rows["aot_unsupported"]["warm"] = {
            metric: {"status": "unsupported", "reason": '["other_limit"]'}
            for metric in ("w1", "w2")
        }
    elif mutation == "ok_w1_w2_split":
        gemm_rows["low_m1"]["warm"]["w1"] = {
            "status": "unsupported",
            "reason": "Occupancy(TooMuchSharedMemory { bytes: 1, max: 0 })",
        }
    elif mutation == "uncomputable_to_unsupported":
        attn_rows["uncomputable"]["warm"] = {
            metric: {"status": "unsupported", "reason": UNCOMPUTABLE_REASON}
            for metric in ("w1", "w2")
        }
    elif mutation == "unsupported_to_uncomputable":
        attn_rows["core_unsupported"]["warm"] = {
            metric: {
                "status": "uncomputable",
                "reason": "Occupancy(TooMuchSharedMemory { bytes: 163840, max: 101376 })",
            }
            for metric in ("w1", "w2")
        }

    tampered["result_sha256"] = sha256(canonical_ir(tampered["rows"]))
    freeze_view = {
        "revision": REVISION,
        "profiles": fx["checkout"]["profiles"],
        "predictions": {"sha256": fx["official_sha"]},
    }
    with pytest.raises(ValueError):
        verify_geometry(
            tampered,
            freeze_view,
            fx["inputs"],
            fx["release_inputs"],
            fx["official"],
            fx["checkout"]["diagnostic_sources_sha256"],
        )


def test_uncomputable_reason_matches_rust_python_rs_source_and_guard():
    python_rs = (v03_plan.REPO_ROOT / "crates/vgpu-core/src/python.rs").read_text(encoding="utf-8")
    quoted = f'"{UNCOMPUTABLE_REASON}"'
    # Exact wording must appear once in python.rs.
    assert python_rs.count(quoted) == 1

    start = python_rs.index("fn diagnose_l2_geometry")
    end = python_rs.index("#[pyfunction]", start)
    fn_body = python_rs[start:end]
    normalized_lines = [line.strip() for line in fn_body.splitlines() if line.strip()]
    expected_guard = [
        "if !IrL2::geometry_supported(&ir) {",
        'd.set_item("status", "unsupported")?;',
        f'd.set_item("reason", {quoted})?;',
        "return Ok(d);",
        "}",
    ]
    matches = [
        i
        for i in range(len(normalized_lines) - len(expected_guard) + 1)
        if normalized_lines[i : i + len(expected_guard)] == expected_guard
    ]
    assert len(matches) == 1
    assert 'd.set_item("reason", format!("{error:?}"))?;' in normalized_lines


@pytest.mark.parametrize("exc_type", [ValueError, RuntimeError, KeyError])
def test_mid_run_diagnostic_exception_aborts_without_artifact(tmp_path, exc_type):
    fx = _build_fixture(tmp_path)
    calls = 0

    def failing_mid_run(ir_text: str, profile_text: str, l2_state: str = "cold"):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise exc_type("injected failure")
        return fx["diagnose"](ir_text, profile_text, l2_state)

    out_path = fx["root"] / "never-written.json"
    with pytest.raises(exc_type):
        artifact = diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            failing_mid_run,
        )
        diag.write_geometry_artifact(out_path, artifact)
    assert calls == 3
    assert not out_path.exists()


def test_all_ok_rows_unsupported_still_builds_descriptive_artifact(tmp_path):
    fx = _build_fixture(tmp_path)

    def all_unsupported(ir_text: str, profile_text: str, l2_state: str = "cold"):
        return {
            "l2_state": l2_state,
            "status": "unsupported",
            "reason": "Occupancy(TooMuchSharedMemory { bytes: 200000, max: 101376 })",
        }

    artifact = diag.build_geometry_artifact(
        fx["root"],
        fx["official"],
        fx["official_sha"],
        fx["inputs"],
        fx["release_inputs"],
        fx["checkout"],
        all_unsupported,
    )
    assert artifact["w1_w2_hits"] == []
    assert artifact["rows"]["gemm"]["gemm-case-1"]["low_exact"]["warm"]["w1"] == {
        "status": "unsupported",
        "reason": "Occupancy(TooMuchSharedMemory { bytes: 200000, max: 101376 })",
    }


def _patch_checkout_for_profile_bytes(tmp_path, monkeypatch, profile_bytes: bytes):
    repo_root = tmp_path / "repo"
    profile_path, _ = v03_score.PREDICTION_PROFILES["gb10"]
    profile_sha = sha256(profile_bytes)
    rtx_path, rtx_sha = v03_score.PREDICTION_PROFILES["rtx4070"]
    core_wheel, wheel_sha, formal_core, tagged_py = _build_synthetic_core_wheel(tmp_path / "wheel")
    tagged_files = {profile_path: profile_bytes, **tagged_py}
    for rel in DIAGNOSTIC_SOURCES:
        path = repo_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = f"source:{rel}\n".encode()
        path.write_bytes(raw)
        tagged_files[rel] = raw

    profiles = {
        "gb10": {"path": profile_path, "sha256": profile_sha},
        "rtx4070": {"path": rtx_path, "sha256": rtx_sha},
    }
    monkeypatch.setattr(
        diag,
        "PREDICTION_PROFILES",
        {"gb10": (profile_path, profile_sha), "rtx4070": (rtx_path, rtx_sha)},
    )
    monkeypatch.setattr(diag, "published_tag_revision", lambda: REVISION)
    monkeypatch.setattr(
        diag,
        "read_published",
        lambda main, path, status: (
            {"score_code_commit": SCORE_COMMIT, "profiles": profiles},
            APPROVAL_SHA,
        ),
    )
    monkeypatch.setattr(diag, "verify_score_approval", lambda *args: SCORE_COMMIT)
    monkeypatch.setattr(diag, "require_reviewed_code", lambda code, capture: REVISION)
    monkeypatch.setattr(diag, "verify_prediction_profiles", lambda rev, profs: None)

    def fake_git(*args):
        if args == ("rev-parse", f"refs/tags/{v03_score.TAG}"):
            return f"{TAG_OBJECT}\n".encode()
        if args[0] == "show":
            _, spec = args
            _, rel = spec.split(":", 1)
            return tagged_files[rel]
        raise AssertionError(f"unexpected git call: {args}")

    monkeypatch.setattr(diag, "git", fake_git)
    return repo_root, formal_core, core_wheel, wheel_sha, profile_sha


@pytest.mark.parametrize(
    "raw",
    [
        b'\xef\xbb\xbf{"secret_token":"do_not_leak"}',
        '{"secret_token":"do_not_leak"}'.encode("utf-16"),
        '{"secret_token":"do_not_leak"}'.encode("utf-16-be"),
        '{"secret_token":"do_not_leak"}'.encode("utf-32"),
        '{"secret_token":"do_not_leak"}'.encode("utf-32-be"),
        b'{"secret_token":"\xed\xa0\x80"}',
        b'{"secret_token":"\xe4\xb8"}',
        b'{"secret_token":"\xff"}',
    ],
    ids=[
        "utf8-bom",
        "utf16-bom",
        "utf16-be",
        "utf32-bom",
        "utf32-be",
        "utf8-surrogate",
        "utf8-truncated",
        "utf8-invalid-byte",
    ],
)
def test_rejects_bom_utf16_utf32_and_invalid_utf8_across_official_ir_and_profile(
    tmp_path, monkeypatch, raw
):
    fx = _build_fixture(tmp_path)
    digest = sha256(raw)

    # 1. Official archive reading path (matching SHA, error must not leak content or path).
    official_rel = "secret-dir/official-bad.json"
    official_file = fx["root"] / official_rel
    official_file.parent.mkdir(parents=True, exist_ok=True)
    official_file.write_bytes(raw)
    with pytest.raises(ValueError) as official_exc:
        diag.read_official_archive(fx["root"], official_rel, digest)
    assert str(official_exc.value) == "Invalid JSON"
    assert "secret_token" not in str(official_exc.value)
    assert "secret-dir" not in str(official_exc.value)

    # 2. Archived IR file reading path (matching SHA, error must not leak content or path).
    (fx["root"] / "ir" / f"{digest}.json").write_bytes(raw)
    with pytest.raises(ValueError) as ir_exc:
        diag.read_canonical_ir_file(fx["root"], digest)
    assert str(ir_exc.value) == "Invalid JSON"
    assert "secret_token" not in str(ir_exc.value)
    assert digest not in str(ir_exc.value)

    # 3. Tagged GB10 profile reading path in verify_diagnostic_checkout (matching SHA).
    repo_root, formal_core, core_wheel, wheel_sha, _ = _patch_checkout_for_profile_bytes(
        tmp_path, monkeypatch, raw
    )
    with pytest.raises(ValueError) as profile_exc:
        diag.verify_diagnostic_checkout(
            "main",
            {"inputs": {}},
            RELEASE_SHA,
            formal_core,
            core_wheel,
            wheel_sha,
            repo_root=repo_root,
        )
    assert str(profile_exc.value) == "Invalid JSON"
    assert "secret_token" not in str(profile_exc.value)
    assert "gb10" not in str(profile_exc.value)


def test_accepts_valid_utf8_across_official_ir_and_profile(tmp_path, monkeypatch):
    fx = _build_fixture(tmp_path)

    # 1. Official archive accepts valid UTF-8 (including multi-byte UTF-8 text).
    utf8_official = b'{"ir":{},"note":"caf\xc3\xa9"}'
    utf8_official_sha = sha256(utf8_official)
    (fx["root"] / "utf8-official.json").write_bytes(utf8_official)
    parsed_official = diag.read_official_archive(
        fx["root"], "utf8-official.json", utf8_official_sha
    )
    assert parsed_official == {"ir": {}, "note": "caf\u00e9"}

    # 2. IR reader accepts canonical UTF-8 bytes (canonical_ir escapes non-ASCII).
    canonical_payload = canonical_ir({"kind": "gemm", "note": "caf\u00e9"})
    canonical_sha = sha256(canonical_payload)
    (fx["root"] / "ir" / f"{canonical_sha}.json").write_bytes(canonical_payload)
    assert diag.read_canonical_ir_file(fx["root"], canonical_sha) == canonical_payload.decode()

    # 3. Profile checkout reader accepts valid UTF-8 bytes (including multi-byte UTF-8 text).
    utf8_profile = b'{"identity":{"name":"gb10-caf\xc3\xa9"}}'
    repo_root, formal_core, core_wheel, wheel_sha, profile_sha = _patch_checkout_for_profile_bytes(
        tmp_path, monkeypatch, utf8_profile
    )
    checked = diag.verify_diagnostic_checkout(
        "main",
        {"inputs": {}},
        RELEASE_SHA,
        formal_core,
        core_wheel,
        wheel_sha,
        repo_root=repo_root,
    )
    assert checked["gb10_profile_sha256"] == profile_sha
    assert checked["gb10_profile_text"] == '{"identity":{"name":"gb10-caf\u00e9"}}'


# --- Phase 1 tests: core wheel, 7-key & WaveReference, canonical bytes, DECISIONS-19 #4 ---


def test_geometry_never_depends_on_require_tagged_core_while_scorer_keeps_it():
    for rel in ("validation/v03_geometry.py", "validation/v03_near_l2_diagnostic.py"):
        source = (v03_plan.REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(source)
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.alias):
                names.add(node.name)
                if node.asname:
                    names.add(node.asname)
        assert "require_tagged_core" not in names

    scorer_source = (v03_plan.REPO_ROOT / "validation/v03_score.py").read_text(encoding="utf-8")
    scorer_tree = ast.parse(scorer_source)
    scorer_defs = {node.name for node in ast.walk(scorer_tree) if isinstance(node, ast.FunctionDef)}
    scorer_calls = {
        node.func.id
        for node in ast.walk(scorer_tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "require_tagged_core" in scorer_defs
    assert "require_tagged_core" in scorer_calls


def test_verify_geometry_core_wheel_accepts_valid_wheel_and_imports():
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-wheel-") as temp:
        base = Path(temp) / "wheel"
        core_wheel, wheel_sha, formal_core, tagged_py = _build_synthetic_core_wheel(base)
        pkg_mod = SimpleNamespace(
            __file__=str(Path(core_wheel["root"]) / "virtualgpu/__init__.py"),
            __path__=[str(Path(core_wheel["root"]) / "virtualgpu")],
        )
        api_mod = SimpleNamespace(__file__=str(Path(core_wheel["root"]) / "virtualgpu/api.py"))
        loaded = {
            "virtualgpu": pkg_mod,
            "virtualgpu._core": formal_core,
            "virtualgpu.api": api_mod,
        }
        import_paths = [core_wheel["root"], str(Path(temp) / "checkout")]

        verified = diag.verify_geometry_core_wheel(
            core_wheel,
            wheel_sha,
            formal_core,
            REVISION,
            lambda commit, path: tagged_py[path],
            modules=loaded,
            import_paths=import_paths,
            expected_import_paths=list(import_paths),
        )
        assert verified["distribution"] == "virtualgpu"
        assert verified["version"] == "0.24.0"
        assert verified["wheel_sha256"] == wheel_sha
        assert verified["core_file"] == formal_core.__file__
        assert verified["build"] == {"commit": REVISION, "dirty": False, "result_class": "formal"}


@pytest.mark.parametrize(
    ("case", "expected_error"),
    [
        ("archive_sha_mismatch", "Wheel archive SHA-256 mismatch"),
        ("archive_symlink", "A required file is missing or is a link"),
        ("root_symlink", "A private directory is missing or reached through a link"),
        ("record_digest_mismatch", "Wheel RECORD digest or size mismatch"),
        ("unpacked_tampered", "Unpacked wheel file tree, mode or bytes differ"),
        ("extra_unpacked_file", "Unpacked wheel file tree, mode or bytes differ"),
        ("validation_package", "must not contain a validation package or module"),
        ("validation_module", "must not contain a validation package or module"),
        ("virtualgpu_py_mismatch", "Wheel Python source differs from tagged"),
        ("missing_virtualgpu_init", "must include virtualgpu/__init__.py"),
        (
            "loaded_core_wrong_file",
            "Loaded virtualgpu._core file differs from the verified core wheel",
        ),
        ("loaded_core_missing_build_info", "lacks callable build_info"),
        ("dirty_build", "expected the formal build"),
        ("diagnostic_build", "expected the formal build"),
        ("wrong_commit_build", "expected the formal build"),
        ("extra_build_key", "expected the formal build"),
        ("missing_core_binding", "must bind virtualgpu._core"),
        ("sys_modules_mismatch", "sys.modules binding"),
        ("wrong_import_paths", "Unreviewed Python import path"),
    ],
)
def test_verify_geometry_core_wheel_rejects_invalid_wheel_or_core(case, expected_error):
    import tempfile

    core_member = "virtualgpu/_core.cpython-312-x86_64-linux-gnu.so"
    with tempfile.TemporaryDirectory(prefix="v03-geom-wheel-") as temp:
        base = Path(temp) / "wheel"
        files = {
            "virtualgpu/__init__.py": b"__version__ = '0.24.0'\n",
            "virtualgpu/api.py": b"API = 1\n",
            core_member: b"\x7fELFsynthetic-core-binary",
        }
        tamper_record = None
        modules_binding = None

        if case == "record_digest_mismatch":
            tamper_record = {core_member: ("sha256=" + "A" * 43, str(len(files[core_member])))}
        elif case == "validation_package":
            files["validation/__init__.py"] = b"# shadow package\n"
        elif case == "validation_module":
            files["validation.py"] = b"# shadow module\n"
        elif case == "missing_virtualgpu_init":
            del files["virtualgpu/__init__.py"]
            modules_binding = [["virtualgpu._core", core_member]]
        elif case == "missing_core_binding":
            modules_binding = [["virtualgpu", "virtualgpu/__init__.py"]]

        core_wheel, wheel_sha, formal_core, tagged_py = _build_synthetic_core_wheel(
            base,
            files=files,
            core_member=core_member,
            modules=modules_binding,
            tamper_record=tamper_record,
        )
        root = Path(core_wheel["root"])
        pkg_mod = SimpleNamespace(
            __file__=str(root / "virtualgpu/__init__.py"),
            __path__=[str(root / "virtualgpu")],
        )
        loaded_modules = None
        import_paths = None
        expected_import_paths = None

        if case == "archive_sha_mismatch":
            wheel_sha = "0" * 64
        elif case == "archive_symlink":
            link = base / "alias.whl"
            os.symlink(core_wheel["archive"], link)
            core_wheel["archive"] = str(link)
        elif case == "root_symlink":
            link = base / "alias_root"
            os.symlink(core_wheel["root"], link)
            core_wheel["root"] = str(link)
        elif case == "unpacked_tampered":
            (root / core_member).write_bytes(b"\x7fELFtampered-core-binary")
        elif case == "extra_unpacked_file":
            (root / "virtualgpu/injected.py").write_bytes(b"EVIL = 1\n")
        elif case == "virtualgpu_py_mismatch":
            tagged_py["python/virtualgpu/api.py"] = b"API = 2\n"
        elif case == "loaded_core_wrong_file":
            checkout_so = Path(temp) / "checkout" / "virtualgpu" / "_core.so"
            checkout_so.parent.mkdir(parents=True, exist_ok=True)
            checkout_so.write_bytes(files[core_member])
            formal_core = SimpleNamespace(
                __file__=str(checkout_so),
                build_info=formal_core.build_info,
            )
        elif case == "loaded_core_missing_build_info":
            formal_core = SimpleNamespace(__file__=formal_core.__file__)
        elif case == "dirty_build":
            formal_core = SimpleNamespace(
                __file__=formal_core.__file__,
                build_info=lambda: {"commit": REVISION, "dirty": True, "result_class": "formal"},
            )
        elif case == "diagnostic_build":
            formal_core = SimpleNamespace(
                __file__=formal_core.__file__,
                build_info=lambda: {
                    "commit": REVISION,
                    "dirty": False,
                    "result_class": "diagnostic",
                },
            )
        elif case == "wrong_commit_build":
            formal_core = SimpleNamespace(
                __file__=formal_core.__file__,
                build_info=lambda: {"commit": "a" * 40, "dirty": False, "result_class": "formal"},
            )
        elif case == "extra_build_key":
            formal_core = SimpleNamespace(
                __file__=formal_core.__file__,
                build_info=lambda: {
                    "commit": REVISION,
                    "dirty": False,
                    "result_class": "formal",
                    "extra": 1,
                },
            )
        elif case == "sys_modules_mismatch":
            other_core = SimpleNamespace(
                __file__=formal_core.__file__,
                build_info=formal_core.build_info,
            )
            loaded_modules = {"virtualgpu": pkg_mod, "virtualgpu._core": other_core}
            import_paths = [core_wheel["root"]]
            expected_import_paths = [core_wheel["root"]]
        elif case == "wrong_import_paths":
            loaded_modules = {"virtualgpu": pkg_mod, "virtualgpu._core": formal_core}
            import_paths = [core_wheel["root"], "/unapproved/path"]
            expected_import_paths = [core_wheel["root"]]

        with pytest.raises(ValueError, match=expected_error):
            diag.verify_geometry_core_wheel(
                core_wheel,
                wheel_sha,
                formal_core,
                REVISION,
                lambda commit, path: tagged_py[path],
                modules=loaded_modules,
                import_paths=import_paths,
                expected_import_paths=expected_import_paths,
            )


def test_verify_geometry_requires_exact_seven_top_level_keys(tmp_path):
    fx = _build_fixture(tmp_path)
    artifact = diag.build_geometry_artifact(
        fx["root"],
        fx["official"],
        fx["official_sha"],
        fx["inputs"],
        fx["release_inputs"],
        fx["checkout"],
        fx["diagnose"],
    )
    freeze_view = {
        "revision": REVISION,
        "profiles": fx["checkout"]["profiles"],
        "predictions": {"sha256": fx["official_sha"]},
    }
    sources = fx["checkout"]["diagnostic_sources_sha256"]

    extra = deepcopy(artifact)
    extra["unexpected"] = True
    with pytest.raises(ValueError, match="exact seven registered keys"):
        verify_geometry(
            extra, freeze_view, fx["inputs"], fx["release_inputs"], fx["official"], sources
        )

    for key in list(artifact):
        missing = deepcopy(artifact)
        del missing[key]
        with pytest.raises(ValueError, match="exact seven registered keys"):
            verify_geometry(
                missing, freeze_view, fx["inputs"], fx["release_inputs"], fx["official"], sources
            )

    with pytest.raises(ValueError, match="exact seven registered keys"):
        verify_geometry(
            [], freeze_view, fx["inputs"], fx["release_inputs"], fx["official"], sources
        )


def test_verify_geometry_wave_reference_whole_object_and_no_hardcoded_resources(tmp_path):
    fx = _build_fixture(tmp_path)
    # Non-hardcoded arbitrary resource values matching public AOT must be accepted.
    custom_inputs = deepcopy(fx["inputs"])
    for idx, (key, count) in enumerate(RESIDENT_WAVE.items()):
        custom_inputs["aot"]["cohorts"]["gb10-gemm"]["cases"][key]["wave_reference"] = {
            "config_id": f"custom-wave-{idx}",
            "ctas": count,
            "full_wave_capacity": 96,
            "resident_ctas_per_sm": 3 + idx,
            "resources": {
                "registers_per_thread": 111 + idx,
                "static_smem_bytes": 12345 + idx * 100,
            },
        }
    artifact = diag.build_geometry_artifact(
        fx["root"],
        fx["official"],
        fx["official_sha"],
        custom_inputs,
        fx["release_inputs"],
        fx["checkout"],
        fx["diagnose"],
    )
    assert artifact["resident_wave"]["v03-gb10-wave-exact"]["resources"] == {
        "registers_per_thread": 112,
        "static_smem_bytes": 12445,
    }

    freeze_view = {
        "revision": REVISION,
        "profiles": fx["checkout"]["profiles"],
        "predictions": {"sha256": fx["official_sha"]},
    }
    sources = fx["checkout"]["diagnostic_sources_sha256"]

    # Mutating any single WaveReference field in artifact must be rejected.
    for mutate in (
        lambda w: w.__setitem__("config_id", "wrong-cfg"),
        lambda w: w.__setitem__("resident_ctas_per_sm", 99),
        lambda w: w["resources"].__setitem__("registers_per_thread", 1),
        lambda w: w["resources"].__setitem__("static_smem_bytes", 1),
        lambda w: w.__setitem__("extra", 0),
        lambda w: w["resources"].__setitem__("extra", 0),
        lambda w: w.__setitem__("resident_ctas_per_sm", True),
        lambda w: w.__setitem__("full_wave_capacity", 96.0),
    ):
        tampered = deepcopy(artifact)
        mutate(tampered["resident_wave"]["v03-gb10-wave-exact"])
        with pytest.raises(ValueError):
            verify_geometry(
                tampered,
                freeze_view,
                custom_inputs,
                fx["release_inputs"],
                fx["official"],
                sources,
            )

    # Legacy 2-key stub and flat 6-key WaveReference must both be rejected.
    for bad_wave in (
        {"ctas": 96, "full_wave_capacity": 96},
        {
            "config_id": "flat",
            "ctas": 96,
            "full_wave_capacity": 96,
            "resident_ctas_per_sm": 2,
            "registers_per_thread": 64,
            "static_smem_bytes": 49152,
        },
    ):
        bad_inputs = deepcopy(custom_inputs)
        bad_inputs["aot"]["cohorts"]["gb10-gemm"]["cases"]["v03-gb10-wave-exact"][
            "wave_reference"
        ] = bad_wave
        bad_artifact = deepcopy(artifact)
        bad_artifact["resident_wave"]["v03-gb10-wave-exact"] = bad_wave
        with pytest.raises(ValueError, match="exact five registered keys"):
            verify_geometry(
                bad_artifact,
                freeze_view,
                bad_inputs,
                fx["release_inputs"],
                fx["official"],
                sources,
            )


@pytest.mark.parametrize("bad_reason", ["", "   ", "\t\n", None, 123, ["err"]])
def test_official_failed_rejects_blank_or_non_string_reason(bad_reason):
    with pytest.raises(ValueError, match="non-empty string reason"):
        official_ir_unavailable({"status": "failed", "stage": "capture_aot", "reason": bad_reason})


def test_official_ok_rejects_whitespace_unsupported_reason_and_uncomputable_misclassification(
    tmp_path,
):
    fx = _build_fixture(tmp_path)

    def blank_unsupported(ir_text: str, profile_text: str, l2_state: str = "cold"):
        parsed = json.loads(ir_text)
        if parsed["tag"] == "smem":
            return {"l2_state": l2_state, "status": "unsupported", "reason": "   \t"}
        return fx["diagnose"](ir_text, profile_text, l2_state)

    with pytest.raises(ValueError, match="non-empty reason"):
        diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            blank_unsupported,
        )

    artifact = diag.build_geometry_artifact(
        fx["root"],
        fx["official"],
        fx["official_sha"],
        fx["inputs"],
        fx["release_inputs"],
        fx["checkout"],
        fx["diagnose"],
    )
    freeze_view = {
        "revision": REVISION,
        "profiles": fx["checkout"]["profiles"],
        "predictions": {"sha256": fx["official_sha"]},
    }
    sources = fx["checkout"]["diagnostic_sources_sha256"]

    # Whitespace-only unsupported reason rejected even after rehash.
    blank_row = deepcopy(artifact)
    blank_row["rows"]["attention"]["attn-case-1"]["core_unsupported"]["warm"] = {
        "w1": {"status": "unsupported", "reason": "   "},
        "w2": {"status": "unsupported", "reason": "   "},
    }
    blank_row["result_sha256"] = sha256(canonical_ir(blank_row["rows"]))
    with pytest.raises(ValueError, match="unavailable geometry reason"):
        verify_geometry(
            blank_row, freeze_view, fx["inputs"], fx["release_inputs"], fx["official"], sources
        )

    # Official ok with unsupported using fixed UNCOMPUTABLE_REASON rejected even after rehash.
    misclassified = deepcopy(artifact)
    misclassified["rows"]["attention"]["attn-case-1"]["core_unsupported"]["warm"] = {
        "w1": {"status": "unsupported", "reason": UNCOMPUTABLE_REASON},
        "w2": {"status": "unsupported", "reason": UNCOMPUTABLE_REASON},
    }
    misclassified["result_sha256"] = sha256(canonical_ir(misclassified["rows"]))
    with pytest.raises(ValueError, match="must be classified as uncomputable"):
        verify_geometry(
            misclassified,
            freeze_view,
            fx["inputs"],
            fx["release_inputs"],
            fx["official"],
            sources,
        )


def test_geometry_canonical_bytes_roundtrip_and_strict_rejection():
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-canon-") as temp:
        base = Path(temp)
        fx = _build_fixture(base)
        artifact = diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )
        out_path = fx["root"] / GEOMETRY_ARTIFACT_NAME
        diag.write_geometry_artifact(out_path, artifact)

        raw = out_path.read_bytes()
        expected_canonical = (
            json.dumps(artifact, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
                "ascii"
            )
            + b"\n"
        )
        assert raw == expected_canonical
        assert raw.endswith(b"\n") and not raw.endswith(b"\n\n")
        assert out_path.stat().st_mode & 0o777 == 0o444

        # Canonical reader accepts exact bytes.
        assert read_geometry_artifact(fx["root"], GEOMETRY_ARTIFACT_NAME, sha256(raw)) == artifact

        # Official archive reader enforces canonical bytes when canonical=True.
        canon_official = canonical_json(fx["official"])
        (fx["root"] / "v03-predictions.json").write_bytes(canon_official)
        assert (
            diag.read_official_archive(
                fx["root"], "v03-predictions.json", sha256(canon_official), canonical=True
            )
            == fx["official"]
        )
        with pytest.raises(ValueError, match="not canonical"):
            diag.read_official_archive(
                fx["root"], "official.json", fx["official_sha"], canonical=True
            )

        # Parent symlink is rejected by write_geometry_artifact.
        symlink_dir = base / "symlink_dir"
        os.symlink(fx["root"], symlink_dir)
        with pytest.raises(ValueError, match="missing or reached through a link"):
            diag.write_geometry_artifact(symlink_dir / "other.json", artifact)

        # Dangling symlink destination is refused without overwrite.
        dangling = fx["root"] / "dangling.json"
        os.symlink(base / "nonexistent", dangling)
        with pytest.raises(FileExistsError):
            diag.write_geometry_artifact(dangling, artifact)

        # Non-canonical encodings must be rejected by both read_geometry_artifact and
        # verify_geometry_before_release even when SHA-256 matches.
        non_canonical_variants = [
            ("missing_lf", expected_canonical[:-1]),
            ("double_lf", expected_canonical + b"\n"),
            ("indented", (json.dumps(artifact, indent=2, sort_keys=True) + "\n").encode("ascii")),
            ("spaces", (json.dumps(artifact, sort_keys=True) + "\n").encode("ascii")),
            ("utf8_bom", b"\xef\xbb\xbf" + expected_canonical),
            ("utf16", expected_canonical.decode("ascii").encode("utf-16")),
            ("duplicate_key", b'{"a":1,"a":1}\n'),
            ("non_finite", b'{"a":NaN}\n'),
        ]
        for label, bad_raw in non_canonical_variants:
            name = f"bad-{label}.json"
            (fx["root"] / name).write_bytes(bad_raw)
            digest = sha256(bad_raw)
            with pytest.raises(ValueError):
                read_geometry_artifact(fx["root"], name, digest)
            freeze = {
                "revision": REVISION,
                "profiles": fx["checkout"]["profiles"],
                "predictions": {"path": "official.json", "sha256": fx["official_sha"]},
                "near_l2": {"path": name, "sha256": digest},
            }
            with pytest.raises(ValueError):
                verify_geometry_before_release(
                    fx["root"],
                    freeze,
                    fx["inputs"],
                    fx["release_inputs"],
                    fx["official"],
                    fx["checkout"]["diagnostic_sources_sha256"],
                )


def _sample_identity(wheel_sha="7" * 64):
    return {
        "revision": REVISION,
        "tag_object": TAG_OBJECT,
        "build": {
            "commit": REVISION,
            "dirty": False,
            "result_class": "formal",
            "wheel_sha256": wheel_sha,
        },
        "profiles": deepcopy(v03_approvals.PROFILES),
        "registrations": {
            name: {"commit": "a" * 40, "path": path, "sha256": "6" * 64}
            for name, path in v03_approvals.REGISTRATION_PATHS.items()
        },
    }


def _seed_forecast_run(
    root, out_dir, identity, auth_ref, forecast_deployment_sha, official_payload
):
    """Create a complete valid forecast run inside a provisioned VerifiedRoot."""
    forecast_marker = v03_approvals.reserve_marker(
        root, "forecast", identity, forecast_deployment_sha, auth_ref
    )
    official_raw = canonical_json(official_payload)
    expected_forecast = {}
    for name, raw in (
        (OFFICIAL_PREDICTIONS_NAME, official_raw),
        ("v03-sensitivity.json", canonical_json({"role": "sensitivity"})),
        ("v03-ldmatrix-control.json", canonical_json({"role": "control"})),
        ("v03-prediction-toolchain-receipt.json", canonical_json({"status": "observed"})),
    ):
        (out_dir / name).write_bytes(raw)
        expected_forecast[name] = sha256(raw)
    v03_approvals.publish_index(root, "forecast", forecast_marker, expected_forecast)
    return v03_approvals.read_run(root, "forecast"), sha256(official_raw)


def _minimal_geometry_payload(identity, official_sha):
    return {
        "inputs": {
            "revision": identity["revision"],
            "profile_sha256": identity["profiles"]["gb10"]["sha256"],
            "official_predictions_sha256": official_sha,
        }
    }


def test_geometry_rejects_retired_prediction_reference_with_the_same_digest():
    from validation.v03_geometry import _verify_prediction_auth_ref

    current = {
        "commit": "1" * 40,
        "path": "validation/v03-approvals/attempt-2/prediction.json",
        "sha256": "2" * 64,
    }
    retired_ref = {**current, "path": "validation/v03-approvals/prediction.json"}
    assert _verify_prediction_auth_ref(current, "Fixture") == current
    with pytest.raises(v03_approvals.AuthorityError, match="invalid prediction authorization"):
        _verify_prediction_auth_ref(retired_ref, "Fixture")


def test_geometry_forecast_authorization_and_identity_binding_lifecycle():
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-bind-") as temp:
        out_dir = Path(temp) / "output"
        out_dir.mkdir()
        root_id_sha = v03_approvals.provision_root(str(out_dir), "public_output")
        root = v03_approvals.open_root(
            {"path": str(out_dir), "root_id_sha256": root_id_sha}, "public_output"
        )
        try:
            identity = _sample_identity()
            auth_ref = {
                "commit": "1" * 40,
                "path": "validation/v03-approvals/attempt-2/prediction.json",
                "sha256": "2" * 64,
            }
            forecast_dep = "3" * 64
            geometry_dep = "4" * 64
            prediction_auth = {"deployments": {"forecast": forecast_dep, "geometry": geometry_dep}}

            forecast_run, official_sha = _seed_forecast_run(
                root, out_dir, identity, auth_ref, forecast_dep, {"role": "official"}
            )
            artifact = _minimal_geometry_payload(identity, official_sha)

            # 1. Creation (distinct deployments, shared auth & identity) succeeds.
            marker = reserve_geometry_marker(
                root,
                identity,
                geometry_dep,
                auth_ref,
                forecast_run,
                prediction_authorization=prediction_auth,
            )
            # 2. Canonical artifact publication + completion index publication succeeds.
            artifact_ref = diag.publish_geometry_artifact(root, artifact)
            index_ref = publish_geometry_index(
                root,
                marker,
                prediction_authorization=prediction_auth,
                expected_artifact_sha256=artifact_ref["sha256"],
            )
            # 3. Completed run reading succeeds and returns verified artifact.
            geom_run, read_forecast, read_artifact = read_geometry_run(
                root,
                expected_sha256=index_ref["sha256"],
                authorization=auth_ref,
                identity=identity,
                geometry_deployment_sha256=geometry_dep,
                prediction_authorization=prediction_auth,
            )
            assert (
                geom_run.index["authorization"] == read_forecast.index["authorization"] == auth_ref
            )
            assert geom_run.index["identity"] == read_forecast.index["identity"] == identity
            assert geom_run.index["deployment_sha256"] == geometry_dep
            assert read_forecast.index["deployment_sha256"] == forecast_dep
            assert read_artifact == artifact
        finally:
            root.close()


@pytest.mark.parametrize(
    ("mismatch", "expected_error"),
    [
        ("auth_commit", "Geometry and forecast differ in authorization or identity"),
        ("auth_sha", "Geometry and forecast differ in authorization or identity"),
        ("identity", "Geometry and forecast differ in authorization or identity"),
        ("same_deployment", "distinct deployments"),
        ("swapped_deployments", "differs from the prediction authorization"),
    ],
)
def test_decisions_19_geometry_forecast_mismatch_rejected_at_create_publish_and_read(
    mismatch, expected_error
):
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-d19-") as temp:
        out_dir = Path(temp) / "output"
        out_dir.mkdir()
        root_id_sha = v03_approvals.provision_root(str(out_dir), "public_output")
        root = v03_approvals.open_root(
            {"path": str(out_dir), "root_id_sha256": root_id_sha}, "public_output"
        )
        try:
            forecast_identity = _sample_identity(wheel_sha="7" * 64)
            forecast_auth = {
                "commit": "1" * 40,
                "path": "validation/v03-approvals/attempt-2/prediction.json",
                "sha256": "2" * 64,
            }
            forecast_dep = "3" * 64
            geometry_dep = "4" * 64
            prediction_auth = {"deployments": {"forecast": forecast_dep, "geometry": geometry_dep}}
            forecast_run, official_sha = _seed_forecast_run(
                root,
                out_dir,
                forecast_identity,
                forecast_auth,
                forecast_dep,
                {"role": "official"},
            )

            geom_identity = deepcopy(forecast_identity)
            geom_auth = deepcopy(forecast_auth)
            geom_dep = geometry_dep
            if mismatch == "auth_commit":
                geom_auth["commit"] = "9" * 40
            elif mismatch == "auth_sha":
                geom_auth["sha256"] = "9" * 64
            elif mismatch == "identity":
                geom_identity["build"]["wheel_sha256"] = "8" * 64
            elif mismatch == "same_deployment":
                geom_dep = forecast_dep
            elif mismatch == "swapped_deployments":
                prediction_auth = {
                    "deployments": {"forecast": geometry_dep, "geometry": forecast_dep}
                }

            # A. Rejected at marker creation.
            with pytest.raises(v03_approvals.AuthorityError, match=expected_error):
                reserve_geometry_marker(
                    root,
                    geom_identity,
                    geom_dep,
                    geom_auth,
                    forecast_run,
                    prediction_authorization=prediction_auth,
                )

            # B. Bypass creation by writing hand-crafted valid canonical marker + geometry bytes:
            # publish_geometry_index MUST still reject before publishing v03-geometry-run.json.
            marker_name = v03_approvals.marker_name("geometry", geom_auth["sha256"])
            hand_marker = {
                "status": "started",
                "stage": "geometry",
                "timestamp_utc": "2026-12-03T10:00:00.000000+00:00",
                "identity": geom_identity,
                "deployment_sha256": geom_dep,
                "authorization": geom_auth,
                "forecast_run": forecast_run.reference,
            }
            marker_raw = canonical_json(hand_marker)
            (out_dir / marker_name).write_bytes(marker_raw)
            artifact_raw = canonical_json(_minimal_geometry_payload(geom_identity, official_sha))
            (out_dir / GEOMETRY_ARTIFACT_NAME).write_bytes(artifact_raw)
            marker_ref = {"path": marker_name, "sha256": sha256(marker_raw)}

            with pytest.raises(v03_approvals.AuthorityError, match=expected_error):
                publish_geometry_index(
                    root,
                    marker_ref,
                    prediction_authorization=prediction_auth,
                    expected_artifact_sha256=sha256(artifact_raw),
                )
            assert not (out_dir / "v03-geometry-run.json").exists()

            # C. Bypass publication too by writing a hand-crafted valid canonical completion index:
            # read_geometry_run MUST still reject!
            artifacts = sorted(
                [
                    {"path": marker_name, "sha256": sha256(marker_raw)},
                    {"path": GEOMETRY_ARTIFACT_NAME, "sha256": sha256(artifact_raw)},
                ],
                key=lambda item: item["path"],
            )
            hand_index = {
                "status": "complete",
                "stage": "geometry",
                "timestamp_utc": "2026-12-03T10:05:00.000000+00:00",
                "identity": geom_identity,
                "authorization": geom_auth,
                "deployment_sha256": geom_dep,
                "artifacts": artifacts,
            }
            (out_dir / "v03-geometry-run.json").write_bytes(canonical_json(hand_index))

            with pytest.raises(v03_approvals.AuthorityError, match=expected_error):
                read_geometry_run(root, prediction_authorization=prediction_auth)
        finally:
            root.close()


def test_publish_and_read_geometry_reject_noncanonical_or_mismatched_official_sha():
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-art-") as temp:
        out_dir = Path(temp) / "output"
        out_dir.mkdir()
        root_id_sha = v03_approvals.provision_root(str(out_dir), "public_output")
        root = v03_approvals.open_root(
            {"path": str(out_dir), "root_id_sha256": root_id_sha}, "public_output"
        )
        try:
            identity = _sample_identity()
            auth_ref = {
                "commit": "1" * 40,
                "path": "validation/v03-approvals/attempt-2/prediction.json",
                "sha256": "2" * 64,
            }
            forecast_dep = "3" * 64
            geometry_dep = "4" * 64
            forecast_run, official_sha = _seed_forecast_run(
                root, out_dir, identity, auth_ref, forecast_dep, {"role": "official"}
            )
            marker = reserve_geometry_marker(root, identity, geometry_dep, auth_ref, forecast_run)

            # 1. Non-canonical geometry artifact rejected at publish.
            artifact = _minimal_geometry_payload(identity, official_sha)
            non_canon = (json.dumps(artifact, indent=2, sort_keys=True) + "\n").encode("ascii")
            (out_dir / GEOMETRY_ARTIFACT_NAME).write_bytes(non_canon)
            with pytest.raises(v03_approvals.AuthorityError, match="not canonical"):
                publish_geometry_index(root, marker, expected_artifact_sha256=sha256(non_canon))

            # 2. Mismatched official_predictions_sha256 rejected at publish and read.
            wrong_art = _minimal_geometry_payload(identity, "0" * 64)
            wrong_raw = canonical_json(wrong_art)
            (out_dir / GEOMETRY_ARTIFACT_NAME).write_bytes(wrong_raw)
            with pytest.raises(ValueError, match="official_predictions_sha256 differs"):
                publish_geometry_index(root, marker, expected_artifact_sha256=sha256(wrong_raw))

            # Bypass publish and write valid index pointing to wrong_raw -> read_geometry_run rejects.
            marker_raw = (out_dir / marker["path"]).read_bytes()
            hand_index = {
                "status": "complete",
                "stage": "geometry",
                "timestamp_utc": "2026-12-03T10:05:00.000000+00:00",
                "identity": identity,
                "authorization": auth_ref,
                "deployment_sha256": geometry_dep,
                "artifacts": sorted(
                    [
                        {"path": marker["path"], "sha256": sha256(marker_raw)},
                        {"path": GEOMETRY_ARTIFACT_NAME, "sha256": sha256(wrong_raw)},
                    ],
                    key=lambda item: item["path"],
                ),
            }
            (out_dir / "v03-geometry-run.json").write_bytes(canonical_json(hand_index))
            with pytest.raises(ValueError, match="official_predictions_sha256 differs"):
                read_geometry_run(root)
        finally:
            root.close()


# --- Phase 2 tests: formal -I -S -B entry, strict ordering, real Git & synthetic wheel ---

_FORMAL_INTERPRETER = "/usr/bin/python3.12"
_SYNTHETIC_CORE_PY = """import json
from pathlib import Path

__version__ = "0.24.0"

def build_info():
    return json.loads(Path(__file__).with_name("_core_build.json").read_text(encoding="utf-8"))

def diagnose_l2_geometry(kernel_ir_json, profile_json, l2_state="cold"):
    ir = json.loads(kernel_ir_json)
    tag = ir["tag"]
    if tag == "mutate_wheel":
        marker = Path(__file__).with_name("_tampered_midrun.txt")
        marker.write_text("tampered\\n", encoding="utf-8")
    if tag == "explicit":
        return {
            "l2_state": l2_state,
            "status": "unsupported",
            "reason": "L2 geometry requires inline strided access maps",
        }
    if tag == "inband":
        return {
            "l2_state": l2_state,
            "status": "ok",
            "w1_peak_bytes": 18 * 1024 * 1024,
            "w2_total_read_bytes": 30 * 1024 * 1024,
        }
    return {
        "l2_state": l2_state,
        "status": "ok",
        "w1_peak_bytes": 1024,
        "w2_total_read_bytes": 2048,
    }
"""

_FORMAL_REPO_MODULES = (
    "validation/holdout.py",
    "validation/provenance.py",
    "validation/v02_inputs.py",
    "validation/v03_approvals.py",
    "validation/v03_artifacts.py",
    "validation/v03_geometry.py",
    "validation/v03_fits.py",
    "validation/v03_ldmatrix.py",
    "validation/v03_near_l2_diagnostic.py",
    "validation/v03_ptxas.py",
    "validation/v03_score_code.py",
    "validation/v03_toolchain.py",
)


def _synthetic_difference():
    return {
        "official": "1.0",
        "reference": "1.0",
        "absolute": "0",
        "relative": "0",
        "normalized": "0",
    }


def _synthetic_fit_bundle_fits():
    from validation.v03_geometry import STAGE2_FAMILY_ROWS, STAGE2_FEATURE_WIDTH

    return {
        family: {
            "target": [0.5] * STAGE2_FAMILY_ROWS[family],
            "coefficients": {
                "center": [0.0] * STAGE2_FEATURE_WIDTH[family],
                "scale": [1.0] * STAGE2_FEATURE_WIDTH[family],
                "weights": [0.1] * STAGE2_FEATURE_WIDTH[family],
                "intercept": 0.25,
            },
        }
        for family in ("gemm", "attention")
    }


def _synthetic_stage2_families(stage2_status: str):
    from validation.v03_geometry import STAGE2_FAMILY_ROWS, STAGE2_FEATURE_WIDTH

    passed = stage2_status == "PASS"
    out = {}
    for family in ("gemm", "attention"):
        n_rows = STAGE2_FAMILY_ROWS[family]
        width = STAGE2_FEATURE_WIDTH[family]
        diff = _synthetic_difference()
        out[family] = {
            "class_a": {"pass": passed, "checked_rows": n_rows, "failures": []},
            "class_b": {
                "pass": passed,
                "checked_rows": n_rows,
                "failures": [],
                "maxima": {
                    "a": "0.0000001",
                    "b": "0.0000001",
                    "c": "0.0000001",
                    "d": "0.0000001",
                    "e": "0.0000001",
                },
                "e_worst_row": {
                    "source": "gb10-v02",
                    "case_id": "case-0",
                    "config_id": "cfg-0",
                    "cache": "warm",
                },
                "diagnostics": {
                    "center": [dict(diff) for _ in range(width)],
                    "scale": [dict(diff) for _ in range(width)],
                    "intercept": dict(diff),
                    "weights": [dict(diff) for _ in range(width)],
                    "kappa_inf": "12.5",
                    "residual_l2_approx": "0.00000001",
                },
            },
        }
    return out


def _git_run(cwd: Path, *args: str) -> bytes:
    import subprocess

    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(cwd),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "Synthetic",
        "GIT_AUTHOR_EMAIL": "synthetic@example.invalid",
        "GIT_COMMITTER_NAME": "Synthetic",
        "GIT_COMMITTER_EMAIL": "synthetic@example.invalid",
        "GIT_AUTHOR_DATE": "2026-12-03T10:00:00+00:00",
        "GIT_COMMITTER_DATE": "2026-12-03T10:00:00+00:00",
    }
    return subprocess.check_output(["/usr/bin/git", *args], cwd=cwd, env=env)


def _probe_interpreter_runtime(interpreter: str):
    import subprocess

    code = (
        "import json, platform, sys, sysconfig; "
        "s=sysconfig.get_path('stdlib'); p=sysconfig.get_path('platstdlib'); "
        "r=[]; "
        "[r.append(x) for x in (s, p, p + '/lib-dynload') if x not in r]; "
        "print(json.dumps({"
        "'implementation': platform.python_implementation().lower(), "
        "'version': platform.python_version(), "
        "'default_sys_path': list(sys.path), "
        "'stdlib': r}))"
    )
    out = subprocess.check_output(
        [interpreter, "-I", "-S", "-B", "-c", code],
        env={"PATH": "/usr/bin:/bin"},
    )
    return json.loads(out)


def _write_synthetic_stage_run(
    out_dir: Path,
    stage: str,
    identity: dict,
    dep_sha: str,
    auth_ref: dict,
    outputs: dict[str, bytes],
):
    """Write canonical marker, fixed outputs, and completion index for a synthetic upstream stage."""
    marker_name = v03_approvals.marker_name(stage, auth_ref["sha256"])
    marker_doc = {
        "status": "started",
        "stage": stage,
        "timestamp_utc": "2026-12-03T10:02:30.000000+00:00",
        "identity": identity,
        "deployment_sha256": dep_sha,
        "authorization": auth_ref,
    }
    marker_raw = canonical_json(marker_doc)
    (out_dir / marker_name).write_bytes(marker_raw)
    refs = [{"path": marker_name, "sha256": sha256(marker_raw)}]
    for name, raw in outputs.items():
        (out_dir / name).write_bytes(raw)
        refs.append({"path": name, "sha256": sha256(raw)})
    refs.sort(key=lambda item: item["path"])
    index_name = v03_approvals.index_name(stage)
    index_doc = {
        "status": "complete",
        "stage": stage,
        "timestamp_utc": "2026-12-03T10:02:45.000000+00:00",
        "identity": identity,
        "authorization": auth_ref,
        "deployment_sha256": dep_sha,
        "artifacts": refs,
    }
    index_raw = canonical_json(index_doc)
    (out_dir / index_name).write_bytes(index_raw)
    return {"path": index_name, "sha256": sha256(index_raw)}


def _build_synthetic_dependency_wheel(
    base_dir: Path,
    *,
    distribution: str,
    version: str,
    files: dict[str, bytes],
    wheel_tag: str = "py3-none-any",
):
    """Build a synthetic dependency wheel zip + unpacked root and its fit-environment pin."""
    dist_info = f"{distribution.replace('-', '_')}-{version}.dist-info"
    metadata_name = f"{dist_info}/METADATA"
    wheel_meta_name = f"{dist_info}/WHEEL"
    record_name = f"{dist_info}/RECORD"

    all_files = dict(files)
    all_files[metadata_name] = (
        f"Metadata-Version: 2.1\nName: {distribution}\nVersion: {version}\n".encode()
    )
    all_files[wheel_meta_name] = (
        f"Wheel-Version: 1.0\nGenerator: synthetic\nRoot-Is-Purelib: true\nTag: {wheel_tag}\n".encode()
    )

    record_lines = []
    for name in sorted(all_files):
        raw = all_files[name]
        b64 = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
        record_lines.append(f"{name},sha256={b64},{len(raw)}")
    record_lines.append(f"{record_name},,")
    all_files[record_name] = ("\n".join(record_lines) + "\n").encode()

    base_dir.mkdir(parents=True, exist_ok=True)
    archive = base_dir / f"{distribution.replace('-', '_')}-{version}-{wheel_tag}.whl"
    root = base_dir / "unpacked"
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "w") as zf:
        for name in sorted(all_files):
            raw = all_files[name]
            info = ZipInfo(name)
            mode = 0o755 if name.endswith(".so") else 0o644
            info.external_attr = (stat.S_IFREG | mode) << 16
            zf.writestr(info, raw)
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            os.chmod(dest, mode)

    roles = [
        {"distribution": distribution, "member": name, "sha256": sha256(raw)}
        for name, raw in sorted(files.items())
        if name.endswith(".so") or ".so." in Path(name).name
    ]
    pin = {
        "distribution": distribution,
        "version": version,
        "wheel_sha256": sha256(archive.read_bytes()),
        "roles": roles,
    }
    private = {"distribution": distribution, "wheel": str(archive), "root": str(root)}
    return pin, private


def _real_virtualgpu_sources() -> dict[str, bytes]:
    """Read all real python/virtualgpu/**/*.py sources from the checkout under test."""
    base = v03_plan.REPO_ROOT / "python"
    return {
        path.relative_to(base).as_posix(): path.read_bytes()
        for path in sorted((base / "virtualgpu").rglob("*.py"))
        if path.is_file()
    }


def _synthetic_fit_libraries():
    return {
        "libm": "2" * 64,
        "numpy_core": {
            "distribution": "numpy",
            "member": "numpy/_core/_multiarray_umath.cpython-312-x86_64-linux-gnu.so",
            "sha256": "3" * 64,
        },
        "numpy_linalg": {
            "distribution": "numpy",
            "member": "numpy/linalg/_umath_linalg.cpython-312-x86_64-linux-gnu.so",
            "sha256": "4" * 64,
        },
        "openblas": {
            "distribution": "numpy",
            "member": "numpy.libs/libscipy_openblas64_-synthetic.so",
            "sha256": "5" * 64,
        },
    }


def _build_formal_geometry_env(
    base: Path,
    *,
    stage2_status: str = "PASS",
    wheel_extra_files: dict[str, bytes] | None = None,
    import_paths_mode: str = "valid",
    corrupt_ir: bool = False,
    noncanonical_official: bool = False,
    mutate_wheel_midrun: bool = False,
    wrong_forecast_auth: bool = False,
    deployment_filename: str = "v03-geometry-deployment.json",
    include_jsonschema_dep: bool = True,
    omit_dep_from_private: bool = False,
    dep_wheel_tag: str = "py3-none-any",
    dep_wheel_extra_files: dict[str, bytes] | None = None,
    dep_omit_native_role: bool = False,
    core_wheel_tag: str | None = None,
    drift_score_code_after_approval: bool = False,
    official_drop_fields: tuple[str, ...] = (),
    score_approval_timestamp: str = "2026-12-02T10:00:00Z",
    deployment_env_mutator=None,
    fit_env_mutator=None,
):
    """Create a complete synthetic bare+clone Git repo, provisioned O, wheels, and deployment."""
    interpreter = (
        _FORMAL_INTERPRETER
        if Path(_FORMAL_INTERPRETER).exists()
        else os.path.realpath(sys.executable)
    )
    rt = _probe_interpreter_runtime(interpreter)
    git_sha = sha256(Path("/usr/bin/git").read_bytes())
    interp_sha = sha256(Path(interpreter).read_bytes())

    upstream = base / "upstream.git"
    work = base / "work"
    checkout = base / "checkout"
    out_dir = base / "public_output"
    private_dir = base / "private"
    wheel_dir = base / "wheel"
    deps_dir = base / "deps"
    for d in (upstream, work, out_dir, private_dir, deps_dir):
        d.mkdir(parents=True)

    _git_run(upstream, "init", "--bare", "--initial-branch=main")
    _git_run(work, "init", "--initial-branch=main")
    origin_url = f"file://{upstream}"
    _git_run(work, "remote", "add", "origin", origin_url)

    def write_rel(rel: str, raw: bytes):
        dest = work / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)

    # 1. Pre-tag registration commit (DECISIONS-23 A.2: merged before tag).
    scope_bytes = b"# Synthetic training profile amendment\n"
    exec_bytes = b"# Synthetic training execution amendment\n"
    write_rel("validation/v03-training-profile-amendment.md", scope_bytes)
    write_rel("validation/v03-training-execution-amendment.md", exec_bytes)
    _git_run(work, "add", ".")
    _git_run(work, "commit", "-m", "Add pre-tag registrations")
    reg_commit = _git_run(work, "rev-parse", "HEAD").decode().strip()

    # 1b. Build synthetic dependency wheels (jsonschema pure-Python + rpds-py with native .so).
    dep_pins = []
    dep_private = []
    if include_jsonschema_dep:
        js_files = {"jsonschema/__init__.py": b"class Draft202012Validator:\n    pass\n"}
        if dep_wheel_extra_files:
            js_files.update(dep_wheel_extra_files)
        js_pin, js_priv = _build_synthetic_dependency_wheel(
            deps_dir / "jsonschema",
            distribution="jsonschema",
            version="4.26.0",
            files=js_files,
            wheel_tag=dep_wheel_tag,
        )
        dep_pins.append(js_pin)
        dep_private.append(js_priv)

        py_ver_parts = rt["version"].split(".")
        native_tag = f"cp{py_ver_parts[0]}{py_ver_parts[1]}-cp{py_ver_parts[0]}{py_ver_parts[1]}-linux_{os.uname().machine}"
        rpds_pin, rpds_priv = _build_synthetic_dependency_wheel(
            deps_dir / "rpds_py",
            distribution="rpds-py",
            version="2026.9.1",
            files={
                "rpds/__init__.py": b"VERSION = '2026.9.1'\n",
                "rpds/rpds.cpython-312-x86_64-linux-gnu.so": b"\x7fELFsynthetic-rpds-so",
            },
            wheel_tag=native_tag,
        )
        if dep_omit_native_role:
            rpds_pin["roles"] = []
        dep_pins.append(rpds_pin)
        dep_private.append(rpds_priv)

    dep_pins.sort(key=lambda row: row["distribution"])
    dep_private.sort(key=lambda row: row["root"])

    # 2. Prepare synthetic profiles, manifests, AOT audit, release, score approval, expectations.
    gb10_profile_raw = canonical_ir({"identity": {"name": "gb10-formal-synth"}})
    rtx_profile_raw = canonical_ir({"identity": {"name": "rtx4070-formal-synth"}})
    gb10_profile_sha = sha256(gb10_profile_raw)
    rtx_profile_sha = sha256(rtx_profile_raw)

    wave = {
        key: {
            "config_id": f"formal-wave-{count}",
            "ctas": count,
            "full_wave_capacity": 96,
            "resident_ctas_per_sm": 2,
            "resources": {"registers_per_thread": 72, "static_smem_bytes": 32768},
        }
        for key, count in RESIDENT_WAVE.items()
    }
    gemm_manifest = {
        "devices": {
            "gb10": {"cases": [{"case_id": "g1", "config_ids": ["inband", "small"]}]},
            "rtx4070": {"cases": [{"case_id": "rg1", "config_ids": ["r0"]}]},
        }
    }
    attn_manifest = {
        "devices": {
            "gb10": {"cases": [{"case_id": "a1", "config_ids": ["explicit", "aot_failed"]}]},
            "rtx4070": {"cases": [{"case_id": "ra1", "config_ids": ["r0"]}]},
        }
    }
    history_raw = canonical_ir({"records": []})
    gemm_raw = canonical_ir(gemm_manifest)
    attn_raw = canonical_ir(attn_manifest)
    aot_doc = {
        "history_sha256": sha256(history_raw),
        "manifests": {"gemm": sha256(gemm_raw), "attention": sha256(attn_raw)},
        "cohorts": {
            "gb10-gemm": {"cases": {key: {"wave_reference": row} for key, row in wave.items()}}
        },
    }
    aot_raw = canonical_ir(aot_doc)
    release_doc = {
        "status": "released",
        "timestamp_utc": "2026-12-01T10:00:00+00:00",
        "code_commit": reg_commit,
        "inputs": {
            "history": sha256(history_raw),
            "aot": sha256(aot_raw),
            "gemm": sha256(gemm_raw),
            "attention": sha256(attn_raw),
        },
        "capture_profiles": {"gb10": {}, "rtx4070": {}},
    }
    release_raw = canonical_ir(release_doc)

    # 2a. Plan release commit (adds v03-manifest-release.json + holdout inputs + profiles).
    write_rel("profiles/gb10-0.23.0.json", gb10_profile_raw)
    write_rel("validation/v03-prediction-profiles/rtx4070-carry-over.json", rtx_profile_raw)
    write_rel("validation/v03-holdout-history.json", history_raw)
    write_rel("validation/v03-gemm-holdout.json", gemm_raw)
    write_rel("validation/v03-attention-holdout.json", attn_raw)
    write_rel("validation/v03-holdout-aot-audit.json", aot_raw)
    write_rel("validation/v03-manifest-release.json", release_raw)
    _git_run(work, "add", ".")
    _git_run(work, "commit", "-m", "Publish synthetic manifest release")

    # 2b. Reviewed score-code commit (all SCORE_CODE files frozen BEFORE score approval and tag).
    repo_root = v03_plan.REPO_ROOT
    for rel in _FORMAL_REPO_MODULES:
        raw = (repo_root / rel).read_bytes()
        if rel == "validation/v03_approvals.py":
            text = raw.decode("utf-8")
            text = text.replace(
                'ORIGIN_URL = "https://github.com/VirtualGPU/VirtualGPU.git"',
                f'ORIGIN_URL = "{origin_url}"',
            )
            old_reg_block = text[text.index("REGISTRATIONS = {") : text.index("PROFILES = {")]
            new_reg_block = (
                "REGISTRATIONS = {\n"
                '    "scope": {\n'
                f'        "commit": "{reg_commit}",\n'
                '        "path": "validation/v03-training-profile-amendment.md",\n'
                f'        "sha256": "{sha256(scope_bytes)}",\n'
                "    },\n"
                '    "execution": {\n'
                f'        "commit": "{reg_commit}",\n'
                '        "path": "validation/v03-training-execution-amendment.md",\n'
                f'        "sha256": "{sha256(exec_bytes)}",\n'
                "    },\n"
                "}\n"
            )
            text = text.replace(old_reg_block, new_reg_block, 1)
            old_prof_block = text[text.index("PROFILES = {") : text.index("_INTERNAL = object()")]
            new_prof_block = (
                "PROFILES = {\n"
                '    "gb10": {\n'
                '        "path": "profiles/gb10-0.23.0.json",\n'
                f'        "sha256": "{gb10_profile_sha}",\n'
                "    },\n"
                '    "rtx4070": {\n'
                '        "path": "validation/v03-prediction-profiles/rtx4070-carry-over.json",\n'
                f'        "sha256": "{rtx_profile_sha}",\n'
                "    },\n"
                "}\n"
            )
            text = text.replace(old_prof_block, new_prof_block, 1)
            raw = text.encode("utf-8")
        write_rel(rel, raw)

    # DECISIONS-29B item 2: synthetic wheel and tag tree carry the REAL python/virtualgpu sources;
    # only _core is a stand-in.
    for rs_path in (
        "crates/vgpu-core/src/from_ir.rs",
        "crates/vgpu-core/src/l2/mod.rs",
        "crates/vgpu-core/src/python.rs",
    ):
        write_rel(rs_path, f"// synthetic {rs_path}\n".encode())
    real_vgpu_sources = _real_virtualgpu_sources()
    for rel, raw in real_vgpu_sources.items():
        write_rel(f"python/{rel}", raw)
    vgpu_core_bytes = _SYNTHETIC_CORE_PY.encode("utf-8")
    write_rel("python/virtualgpu/_core.py", vgpu_core_bytes)
    _git_run(work, "add", ".")
    _git_run(work, "commit", "-m", "Freeze reviewed score and geometry code")
    score_code_commit = _git_run(work, "rev-parse", "HEAD").decode().strip()

    # 2c. Score approval commit (follows both manifest release and score_code_commit).
    score_approval_doc = {
        "status": "score_approved",
        "timestamp_utc": score_approval_timestamp,
        "release_sha256": sha256(release_raw),
        "score_code_commit": score_code_commit,
        "control_ids": ["ldmatrix"],
        "profiles": {
            "gb10": {"path": "profiles/gb10-0.23.0.json", "sha256": gb10_profile_sha},
            "rtx4070": {
                "path": "validation/v03-prediction-profiles/rtx4070-carry-over.json",
                "sha256": rtx_profile_sha,
            },
        },
    }
    score_approval_raw = canonical_ir(score_approval_doc)
    write_rel("validation/v03-score-approval-attempt-2.json", score_approval_raw)
    _git_run(work, "add", "validation/v03-score-approval-attempt-2.json")
    _git_run(work, "commit", "-m", "Add score approval")

    # 2d. Tag commit (adds toolchain/fit expectations without changing any SCORE_CODE file).
    toolchain_expectation_doc = {
        "status": "prediction_toolchain_expected",
        "git": {"executable": "/usr/bin/git", "sha256": git_sha},
        "core": {"dirty": False, "result_class": "formal"},
        "python": {"implementation": rt["implementation"], "version": rt["version"]},
        "startup_flags": {"isolated": True, "no_site": True, "dont_write_bytecode": True},
        "wheels": [
            {"distribution": "triton", "version": "3.0.0", "sha256": "a" * 64},
        ],
        "assemblers": [
            {
                "target": "sm_121",
                "basename": "ptxas-blackwell",
                "sha256": "b" * 64,
                "version_output_sha256": "c" * 64,
            },
            {
                "target": "sm_89",
                "basename": "ptxas",
                "sha256": "d" * 64,
                "version_output_sha256": "e" * 64,
            },
        ],
        "native_files": [{"role": "interpreter", "sha256": interp_sha}],
        "environment": dict(diag.PUBLIC_NONPATH_ENV),
    }
    toolchain_expectation_raw = canonical_json(toolchain_expectation_doc)
    fit_environment_doc = {
        "python": {
            "implementation": rt["implementation"],
            "version": rt["version"],
            "executable_sha256": interp_sha,
        },
        "git": {"executable": "/usr/bin/git", "sha256": git_sha},
        "numpy": {"version": "2.5.5", "wheel_sha256": "1" * 64},
        "libraries": _synthetic_fit_libraries(),
        "openblas_version": "0.3.29",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
        "dependency_wheels": dep_pins,
    }
    if fit_env_mutator is not None:
        fit_env_mutator(fit_environment_doc, dep_private, deps_dir)
        dep_private.sort(key=lambda item: item["root"])
    fit_environment_raw = canonical_json(fit_environment_doc)
    write_rel("validation/v03-prediction-toolchain.json", toolchain_expectation_raw)
    write_rel("validation/v03-fit-environment.json", fit_environment_raw)
    if drift_score_code_after_approval:
        geom_path = work / "validation/v03_geometry.py"
        geom_path.write_bytes(geom_path.read_bytes() + b"\n# unreviewed post-approval edit\n")

    _git_run(work, "add", ".")
    _git_run(work, "commit", "-m", "Tag v0.3-final-2 synthetic tree")
    tag_commit = _git_run(work, "rev-parse", "HEAD").decode().strip()
    _git_run(work, "tag", "-a", "v0.3-final-2", "-m", "Synthetic v0.3-final-2 tag")
    tag_object = _git_run(work, "rev-parse", "refs/tags/v0.3-final-2").decode().strip()

    # 3. Build synthetic core wheel with real python/virtualgpu sources + stand-in _core.
    wheel_files = dict(real_vgpu_sources)
    wheel_files["virtualgpu/_core.py"] = vgpu_core_bytes
    wheel_files["virtualgpu/_core_build.json"] = canonical_json(
        {"commit": tag_commit, "dirty": False, "result_class": "formal"}
    )
    if wheel_extra_files:
        wheel_files.update(wheel_extra_files)
    py_ver_parts = rt["version"].split(".")
    default_core_tag = f"cp{py_ver_parts[0]}{py_ver_parts[1]}-cp{py_ver_parts[0]}{py_ver_parts[1]}-linux_{os.uname().machine}"
    core_wheel, wheel_sha, _, _ = _build_synthetic_core_wheel(
        wheel_dir,
        files=wheel_files,
        core_member="virtualgpu/_core.py",
        wheel_tag=default_core_tag if core_wheel_tag is None else core_wheel_tag,
    )

    # 4. Shared Identity and provisioned public output root O.
    identity = {
        "revision": tag_commit,
        "tag_object": tag_object,
        "build": {
            "commit": tag_commit,
            "dirty": False,
            "result_class": "formal",
            "wheel_sha256": wheel_sha,
        },
        "profiles": {
            "gb10": {"path": "profiles/gb10-0.23.0.json", "sha256": gb10_profile_sha},
            "rtx4070": {
                "path": "validation/v03-prediction-profiles/rtx4070-carry-over.json",
                "sha256": rtx_profile_sha,
            },
        },
        "registrations": {
            "scope": {
                "commit": reg_commit,
                "path": "validation/v03-training-profile-amendment.md",
                "sha256": sha256(scope_bytes),
            },
            "execution": {
                "commit": reg_commit,
                "path": "validation/v03-training-execution-amendment.md",
                "sha256": sha256(exec_bytes),
            },
        },
    }
    root_id_sha = v03_approvals.provision_root(str(out_dir), "public_output")
    output_root_ref = {"path": str(out_dir), "root_id_sha256": root_id_sha}

    # 5. Publish matrix & fit authorizations + fit outputs & stage2 receipt.
    fit_code_map = {
        "validation/v03_historical_fit.py": "1" * 64,
        "validation/v03_fit_historical.py": "2" * 64,
        "validation/v03_fit_environment.py": "3" * 64,
    }
    comp_code_map = {
        "validation/v03_fit_checker.py": "4" * 64,
        "validation/v03_check_fit.py": "5" * 64,
    }
    matrix_dep_sha = "a" * 64
    fit_dep_sha = "b" * 64
    forecast_dep_sha = "c" * 64
    matrix_record = {
        "status": "matrix_approved",
        "timestamp_utc": "2026-12-03T10:01:00.000000+00:00",
        **identity,
        "output_names": v03_approvals.output_names("matrix"),
        "historical_inputs_sha256": "6" * 64,
        "fit_code_sha256": fit_code_map,
        "comparison_code_sha256": comp_code_map,
        "environment_expectation": {
            "path": "validation/v03-fit-environment.json",
            "sha256": sha256(fit_environment_raw),
        },
        "build_receipt": {"path": "v03-fit-build-receipt.json", "sha256": "8" * 64},
        "deployment_sha256": matrix_dep_sha,
    }
    matrix_raw = canonical_json(matrix_record)
    write_rel("validation/v03-approvals/attempt-2/matrix.json", matrix_raw)
    _git_run(work, "add", "validation/v03-approvals/attempt-2/matrix.json")
    _git_run(work, "commit", "-m", "Approve matrix")

    fit_record = {
        "status": "fit_approved",
        "timestamp_utc": "2026-12-03T10:02:00.000000+00:00",
        **identity,
        "output_names": v03_approvals.output_names("fit"),
        "matrix_run": {"path": "v03-matrix-run.json", "sha256": "9" * 64},
        "matrix": {"path": "v03-fit-matrix.json", "sha256": "1" * 64},
        "row_inventory": {"path": "v03-fit-row-inventory.json", "sha256": "2" * 64},
        "stage1_receipt": {"path": "v03-fit-stage1-receipt.json", "sha256": "3" * 64},
        "deployment_sha256": fit_dep_sha,
    }
    fit_raw = canonical_json(fit_record)
    write_rel("validation/v03-approvals/attempt-2/fit.json", fit_raw)
    _git_run(work, "add", "validation/v03-approvals/attempt-2/fit.json")
    _git_run(work, "commit", "-m", "Approve fit")
    fit_commit = _git_run(work, "rev-parse", "HEAD").decode().strip()
    fit_auth_ref = {
        "path": "validation/v03-approvals/attempt-2/fit.json",
        "commit": fit_commit,
        "sha256": sha256(fit_raw),
    }

    # Seed fit_run + fit bundle + fit environment receipt + stage2 receipt in O.
    fit_env_raw = canonical_json({"status": "observed"})
    fit_env_ref = {
        "path": "v03-fit-environment-receipt.json",
        "sha256": sha256(fit_env_raw),
    }
    from validation.v03_geometry import FIT_BUNDLE_SETTINGS, FIT_BUNDLE_SOURCES

    fit_bundle_doc = {
        "identity": identity,
        "historical_inputs_sha256": matrix_record["historical_inputs_sha256"],
        "fit_code_sha256": fit_code_map,
        "matrix": fit_record["matrix"],
        "row_inventory": fit_record["row_inventory"],
        "environment_receipt": fit_env_ref,
        "build_receipt": matrix_record["build_receipt"],
        "sources": deepcopy(FIT_BUNDLE_SOURCES),
        "settings": dict(FIT_BUNDLE_SETTINGS),
        "fits": _synthetic_fit_bundle_fits(),
    }
    fit_bundle_raw = canonical_json(fit_bundle_doc)
    fit_run_ref = _write_synthetic_stage_run(
        out_dir,
        "fit",
        identity,
        fit_dep_sha,
        fit_auth_ref,
        {
            "v03-fit-bundle.json": fit_bundle_raw,
            "v03-fit-environment-receipt.json": fit_env_raw,
        },
    )
    fits_ref = {"path": "v03-fit-bundle.json", "sha256": sha256(fit_bundle_raw)}

    stage2_doc = {
        "identity": identity,
        "timestamp_utc": "2026-12-03T10:03:00.000000+00:00",
        "status": stage2_status,
        "authorization": fit_auth_ref,
        "deployment_sha256": fit_dep_sha,
        "comparison_code_sha256": comp_code_map,
        "private_environment_sha256": "d" * 64,
        "stage": 2,
        "matrix_run": fit_record["matrix_run"],
        "fit_run": fit_run_ref,
        "matrix": fit_record["matrix"],
        "row_inventory": fit_record["row_inventory"],
        "fits": fits_ref,
        "stage1_receipt": fit_record["stage1_receipt"],
        "environment_receipt": fit_env_ref,
        "epsilon": "0.000001",
        "penalty": "1.0",
        "families": _synthetic_stage2_families(stage2_status),
    }
    stage2_raw = canonical_json(stage2_doc)
    (out_dir / "v03-fit-stage2-receipt.json").write_bytes(stage2_raw)
    stage2_ref = {"path": "v03-fit-stage2-receipt.json", "sha256": sha256(stage2_raw)}

    # 6. Write private geometry deployment outside checkout and O.
    reviewed_sources = sorted(
        [
            {
                "module": rel.removesuffix(".py").replace("/", "."),
                "path": rel,
                "sha256": sha256((work / rel).read_bytes()),
            }
            for rel in _FORMAL_REPO_MODULES
        ],
        key=lambda row: row["module"],
    )
    default_paths = list(rt["default_sys_path"])
    dep_roots_list = [entry["root"] for entry in dep_private]
    private_deps_for_deployment = [] if omit_dep_from_private else dep_private
    if import_paths_mode == "valid":
        import_paths = [*default_paths, core_wheel["root"], *dep_roots_list, str(checkout)]
    elif import_paths_mode == "checkout_first":
        import_paths = [str(checkout), *default_paths, core_wheel["root"], *dep_roots_list]
    elif import_paths_mode == "wheel_last":
        import_paths = [*default_paths, str(checkout), core_wheel["root"], *dep_roots_list]
    elif import_paths_mode == "missing_dep_root":
        import_paths = [*default_paths, core_wheel["root"], str(checkout)]
    elif import_paths_mode == "dep_before_stdlib":
        import_paths = [*dep_roots_list, *default_paths, core_wheel["root"], str(checkout)]
    elif import_paths_mode == "extra_path":
        extra_dir = base / "extra_import"
        extra_dir.mkdir(exist_ok=True)
        import_paths = [
            *default_paths,
            core_wheel["root"],
            *dep_roots_list,
            str(extra_dir),
            str(checkout),
        ]
    else:
        raise ValueError(import_paths_mode)

    deployment_doc = {
        "stage": "geometry",
        "nonce": "0123456789abcdef0123456789abcdef",
        "output_root": output_root_ref,
        "checkout": str(checkout),
        "input_roots": {},
        "environment": {
            "core": core_wheel,
            "dependency_wheels": private_deps_for_deployment,
            "interpreter": {"path": interpreter},
            "repository": {"root": str(checkout), "revision": tag_commit},
            "standard_library": {"roots": rt["stdlib"]},
            "reviewed_sources": reviewed_sources,
            "import_paths": import_paths,
        },
    }
    if deployment_env_mutator is not None:
        deployment_env_mutator(deployment_doc["environment"], base)
    deployment_raw = canonical_json(deployment_doc)
    deployment_path = private_dir / deployment_filename
    deployment_path.write_bytes(deployment_raw)
    geometry_dep_sha = sha256(deployment_raw)

    # 7. Publish prediction authorization on main and push to bare upstream.
    pred_record = {
        "status": "prediction_approved",
        "timestamp_utc": "2026-12-03T10:04:00.000000+00:00",
        **identity,
        "outputs": {
            "forecast": v03_approvals.output_names("forecast"),
            "geometry": v03_approvals.output_names("geometry"),
        },
        "release_sha256": sha256(release_raw),
        "score_approval_sha256": sha256(score_approval_raw),
        "fit_run": fit_run_ref,
        "fits": fits_ref,
        "stage2_receipt": stage2_ref,
        "toolchain_expectation_sha256": sha256(toolchain_expectation_raw),
        "deployments": {"forecast": forecast_dep_sha, "geometry": geometry_dep_sha},
    }
    pred_raw = canonical_json(pred_record)
    write_rel("validation/v03-approvals/attempt-2/prediction.json", pred_raw)
    _git_run(work, "add", "validation/v03-approvals/attempt-2/prediction.json")
    _git_run(work, "commit", "-m", "Approve prediction")
    pred_commit = _git_run(work, "rev-parse", "HEAD").decode().strip()
    pred_auth_ref = {
        "path": "validation/v03-approvals/attempt-2/prediction.json",
        "commit": pred_commit,
        "sha256": sha256(pred_raw),
    }

    _git_run(work, "push", "origin", "main", "--tags")
    _git_run(base, "clone", origin_url, str(checkout))
    _git_run(checkout, "checkout", "--quiet", "v0.3-final-2")

    # 8. Seed completed forecast run and IR files in O.
    tag_inband = "mutate_wheel" if mutate_wheel_midrun else "inband"
    ir_inband, ir_inband_path = _write_ir(out_dir, {"kind": "gemm", "tag": tag_inband})
    ir_small, _ = _write_ir(out_dir, {"kind": "gemm", "tag": "small"})
    ir_explicit, _ = _write_ir(out_dir, {"kind": "attention", "tag": "explicit"})
    ir_rtx, _ = _write_ir(out_dir, {"kind": "gemm", "tag": "rtx"})
    if corrupt_ir:
        ir_inband_path.write_bytes(b'{"corrupted":true}')

    official_doc = {
        "role": "official",
        "id": "official",
        "revision": tag_commit,
        "tag_object": tag_object,
        "build": {"commit": tag_commit, "dirty": False, "result_class": "formal"},
        "prediction_code_commit": score_code_commit,
        "profiles": identity["profiles"],
        "fits": fits_ref,
        "inputs": release_doc["inputs"],
        "draws": DRAWS,
        "seed": SEED,
        "forecasts": {},
        "ir": {
            "gb10-gemm": {
                "g1": {
                    "inband": {"status": "ok", "sha256": ir_inband},
                    "small": {"status": "ok", "sha256": ir_small},
                }
            },
            "gb10-attention": {
                "a1": {
                    "explicit": {"status": "ok", "sha256": ir_explicit},
                    "aot_failed": {
                        "status": "failed",
                        "stage": "capture_aot",
                        "reason": "synthetic failure",
                    },
                }
            },
            "rtx4070-gemm": {"rg1": {"r0": {"status": "ok", "sha256": ir_rtx}}},
            "rtx4070-attention": {"ra1": {"r0": {"status": "ok", "sha256": ir_rtx}}},
        },
    }
    for dropped in official_drop_fields:
        official_doc.pop(dropped, None)
    official_raw = (
        (json.dumps(official_doc, indent=2, sort_keys=True) + "\n").encode("ascii")
        if noncanonical_official
        else canonical_json(official_doc)
    )
    forecast_auth_used = deepcopy(pred_auth_ref)
    if wrong_forecast_auth:
        forecast_auth_used["sha256"] = "0" * 64
    _write_synthetic_stage_run(
        out_dir,
        "forecast",
        identity,
        forecast_dep_sha,
        forecast_auth_used,
        {
            OFFICIAL_PREDICTIONS_NAME: official_raw,
            "v03-sensitivity.json": canonical_json({"role": "sensitivity"}),
            "v03-ldmatrix-control.json": canonical_json({"role": "control"}),
            "v03-prediction-toolchain-receipt.json": canonical_json({"status": "observed"}),
        },
    )

    return {
        "interpreter": interpreter,
        "checkout": checkout,
        "entry": checkout / "validation" / "v03_near_l2_diagnostic.py",
        "out_dir": out_dir,
        "output_root_ref": output_root_ref,
        "deployment_path": deployment_path,
        "pred_auth_ref": pred_auth_ref,
        "pred_record": pred_record,
        "identity": identity,
        "geometry_dep_sha": geometry_dep_sha,
        "env": {**diag.PUBLIC_NONPATH_ENV, "PATH": "/usr/bin:/bin"},
    }


def _run_formal_cli(fx, *, flags=("-I", "-S", "-B"), env=None, deployment_path=None):
    import subprocess

    cmd = [
        fx["interpreter"],
        *flags,
        str(fx["entry"]),
        "--deployment",
        str(fx["deployment_path"] if deployment_path is None else deployment_path),
    ]
    return subprocess.run(
        cmd,
        env=fx["env"] if env is None else env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_formal_geometry_cli_end_to_end_and_no_retry_under_real_ISB(monkeypatch):
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-e2e-") as temp:
        base = Path(temp)
        fx = _build_formal_geometry_env(base)
        monkeypatch.setattr(v03_approvals, "PROFILES", fx["identity"]["profiles"])
        before_forecast_files = {
            name: sha256((fx["out_dir"] / name).read_bytes())
            for name in (
                OFFICIAL_PREDICTIONS_NAME,
                "v03-sensitivity.json",
                "v03-ldmatrix-control.json",
                "v03-prediction-toolchain-receipt.json",
                "v03-forecast-run.json",
            )
        }

        proc = _run_formal_cli(fx)
        assert proc.returncode == 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}"
        assert proc.stdout == ""
        assert proc.stderr == ""

        marker_name = v03_approvals.marker_name("geometry", fx["pred_auth_ref"]["sha256"])
        assert (fx["out_dir"] / marker_name).is_file()
        assert (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).is_file()
        assert (fx["out_dir"] / "v03-geometry-run.json").is_file()
        assert (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).stat().st_mode & 0o777 == 0o444

        # Verify completed run & canonical geometry output via read_geometry_run.
        root = v03_approvals.open_root(fx["output_root_ref"], "public_output")
        try:
            geom_run, _, artifact = read_geometry_run(
                root,
                authorization=fx["pred_auth_ref"],
                identity=fx["identity"],
                geometry_deployment_sha256=fx["geometry_dep_sha"],
                prediction_authorization=fx["pred_record"],
            )
        finally:
            root.close()

        assert geom_run.stage == "geometry"
        assert artifact["configuration_counts"] == {"gemm": 2, "attention": 2}
        assert len(artifact["w1_w2_hits"]) == 4
        assert artifact["rows"]["attention"]["a1"]["explicit"]["warm"]["w1"] == {
            "status": "uncomputable",
            "reason": UNCOMPUTABLE_REASON,
        }
        assert artifact["rows"]["attention"]["a1"]["aot_failed"]["cold"]["w1"] == {
            "status": "missing",
            "reason": "official IR missing (capture_aot): synthetic failure",
        }

        # Upstream forecast artifacts remain strictly untouched.
        for name, digest in before_forecast_files.items():
            assert sha256((fx["out_dir"] / name).read_bytes()) == digest

        # Re-running must refuse immediately at marker reservation without overwriting or leaking paths.
        second = _run_formal_cli(fx)
        assert second.returncode == 1
        assert second.stdout == ""
        assert second.stderr == "Formal geometry failed: marker\n"
        assert temp not in second.stderr


@pytest.mark.parametrize("bad_flags", [("-S", "-B"), ("-I", "-B"), ("-I", "-S"), ()])
def test_formal_geometry_cli_rejects_missing_ISB_flags_with_fixed_stderr(bad_flags):
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-flags-") as temp:
        base = Path(temp)
        fx = _build_formal_geometry_env(base)
        proc = _run_formal_cli(fx, flags=bad_flags)
        assert proc.returncode == 1
        assert proc.stdout == ""
        assert proc.stderr == "Formal geometry failed: bootstrap\n"
        assert "Traceback" not in proc.stderr
        assert temp not in proc.stderr
        assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))


@pytest.mark.parametrize(
    ("kwargs", "expected_rule"),
    [
        ({"stage2_status": "FAIL"}, "prerequisites"),
        ({"wrong_forecast_auth": True}, "prerequisites"),
        ({"import_paths_mode": "checkout_first"}, "environment_before"),
        ({"import_paths_mode": "wheel_last"}, "environment_before"),
        ({"import_paths_mode": "extra_path"}, "environment_before"),
        ({"wheel_extra_files": {"validation/__init__.py": b"# shadow\n"}}, "environment_before"),
        ({"deployment_filename": "wrong-name.json"}, "deployment"),
    ],
)
def test_formal_geometry_pre_marker_failures_leave_no_marker_and_fixed_stderr(
    kwargs, expected_rule
):
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-pre-") as temp:
        base = Path(temp)
        fx = _build_formal_geometry_env(base, **kwargs)
        proc = _run_formal_cli(fx)
        assert proc.returncode == 1
        assert proc.stdout == ""
        assert proc.stderr == f"Formal geometry failed: {expected_rule}\n"
        assert "Traceback" not in proc.stderr
        assert temp not in proc.stderr
        # Pre-marker failures never create a geometry marker, artifact, or index.
        assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))
        assert not (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).exists()
        assert not (fx["out_dir"] / "v03-geometry-run.json").exists()


def test_formal_geometry_rejects_wrong_nonpath_env_and_checkout_shadow_stdlib():
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-env-") as temp:
        base = Path(temp)
        fx = _build_formal_geometry_env(base)

        # Wrong fixed non-path environment variable fails before marker.
        bad_env = dict(fx["env"], TZ="America/New_York")
        proc = _run_formal_cli(fx, env=bad_env)
        assert proc.returncode == 1
        assert proc.stderr == "Formal geometry failed: environment_before\n"
        assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))

        # DECISIONS-17A: shadowing json.py in checkout must NOT execute during bootstrap;
        # stdlib json loads first, and untracked json.py is caught cleanly at authority (dirty checkout).
        shadow_json = fx["checkout"] / "json.py"
        shadow_json.write_text('raise RuntimeError("SHADOW_EXECUTED")\n', encoding="utf-8")
        proc_shadow = _run_formal_cli(fx)
        assert proc_shadow.returncode == 1
        assert proc_shadow.stderr == "Formal geometry failed: authority\n"
        assert "SHADOW_EXECUTED" not in proc_shadow.stderr
        assert "Traceback" not in proc_shadow.stderr
        assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))


@pytest.mark.parametrize(
    ("kwargs", "expected_rule"),
    [
        ({"corrupt_ir": True}, "diagnostic"),
        ({"noncanonical_official": True}, "official_archive"),
        ({"mutate_wheel_midrun": True}, "environment_after"),
    ],
)
def test_formal_geometry_post_marker_failures_keep_marker_without_index_or_retry(
    kwargs, expected_rule
):
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-post-") as temp:
        base = Path(temp)
        fx = _build_formal_geometry_env(base, **kwargs)
        proc = _run_formal_cli(fx)
        assert proc.returncode == 1
        assert proc.stdout == ""
        assert proc.stderr == f"Formal geometry failed: {expected_rule}\n"
        assert "Traceback" not in proc.stderr
        assert temp not in proc.stderr

        # Marker MUST be preserved; completion index and geometry artifact MUST NOT exist.
        marker_name = v03_approvals.marker_name("geometry", fx["pred_auth_ref"]["sha256"])
        assert (fx["out_dir"] / marker_name).is_file()
        assert not (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).exists()
        assert not (fx["out_dir"] / "v03-geometry-run.json").exists()

        if kwargs.get("mutate_wheel_midrun"):
            # Even before restoring the wheel, environment_before refuses the tampered wheel.
            assert _run_formal_cli(fx).stderr == "Formal geometry failed: environment_before\n"
            # Restoring the unpacked wheel STILL cannot retry because the marker is preserved.
            tampered_file = base / "wheel" / "unpacked" / "virtualgpu" / "_tampered_midrun.txt"
            tampered_file.unlink()

        # Re-running does NOT retry; immediately refused at marker reservation.
        retry = _run_formal_cli(fx)
        assert retry.returncode == 1
        assert retry.stderr == "Formal geometry failed: marker\n"


def test_pre_auth_import_isolation_rejects_forbidden_third_party_and_early_repo_modules():
    checkout = "/tmp/synth-checkout"
    for forbidden in ("numpy", "torch", "triton", "virtualgpu", "virtualgpu._core"):
        with pytest.raises(ValueError, match="Forbidden module loaded before authorization"):
            diag._require_pre_auth_isolation(checkout, {forbidden: SimpleNamespace()})

    with pytest.raises(
        ValueError, match="Unexpected repository module loaded before authorization"
    ):
        diag._require_pre_auth_isolation(
            checkout,
            {"validation.v03_plan": SimpleNamespace(__file__=f"{checkout}/validation/v03_plan.py")},
        )

    # Allowed pre-auth stdlib-only repository modules + entry __main__ pass cleanly.
    diag._require_pre_auth_isolation(
        checkout,
        {
            "__main__": SimpleNamespace(
                __file__=f"{checkout}/validation/v03_near_l2_diagnostic.py"
            ),
            "validation.v03_approvals": SimpleNamespace(
                __file__=f"{checkout}/validation/v03_approvals.py"
            ),
            "validation.v03_artifacts": SimpleNamespace(
                __file__=f"{checkout}/validation/v03_artifacts.py"
            ),
            "validation.holdout": SimpleNamespace(__file__=f"{checkout}/validation/holdout.py"),
        },
    )


def test_import_paths_reject_existing_standard_zip_per_decisions_23():
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-zip-") as temp:
        base = Path(temp)
        lib_parent = base / "lib"
        stdlib_dir = lib_parent / "python3.12"
        dynload_dir = stdlib_dir / "lib-dynload"
        wheel_root = base / "wheel_root"
        checkout = base / "checkout"
        for d in (stdlib_dir, dynload_dir, wheel_root, checkout):
            d.mkdir(parents=True)
        zip_path = lib_parent / f"python{sys.version_info[0]}{sys.version_info[1]}.zip"
        default_paths = [str(zip_path), str(stdlib_dir), str(dynload_dir)]
        approved = [*default_paths, str(wheel_root), str(checkout)]

        # Absent conventional zip passes.
        diag._verify_geometry_import_paths(
            approved,
            default_paths,
            str(wheel_root),
            str(checkout),
            [str(stdlib_dir), str(dynload_dir)],
        )

        # Existing file at conventional zip path must be rejected (DECISIONS-23 A.1).
        zip_path.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
        with pytest.raises(v03_approvals.AuthorityError, match="standard archive entry exists"):
            diag._verify_geometry_import_paths(
                approved,
                default_paths,
                str(wheel_root),
                str(checkout),
                [str(stdlib_dir), str(dynload_dir)],
            )


def test_decisions30_toolchain_stdlib_import_score_code_and_official_parity(tmp_path):
    import subprocess

    from validation import v03_archives, v03_score_code, v03_toolchain

    # DECISIONS-30 item 1 & 3: SCORE_CODE in stdlib module matches v03_plan and includes itself.
    assert v03_score_code.SCORE_CODE == v03_plan.SCORE_CODE
    assert "validation/v03_score_code.py" in v03_score_code.SCORE_CODE
    assert diag._GEOMETRY_REVIEWED_CLOSURE <= set(v03_score_code.SCORE_CODE)

    # DECISIONS-30 item 3: importing validation.v03_toolchain under -I -S -B loads zero NumPy.
    interpreter = (
        _FORMAL_INTERPRETER
        if Path(_FORMAL_INTERPRETER).exists()
        else os.path.realpath(sys.executable)
    )
    proc = subprocess.run(
        [
            interpreter,
            "-I",
            "-S",
            "-B",
            "-c",
            (
                "import sys; sys.path.append(sys.argv[1]); "
                "import validation.v03_toolchain as tc; "
                "assert not any(m == 'numpy' or m.startswith('numpy.') for m in sys.modules); "
                "assert 'validation/v03_score_code.py' in tc.SCORE_CODE"
            ),
            str(v03_plan.REPO_ROOT),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # DECISIONS-30 item 2: geometry directly uses v03_toolchain & provenance primitives (no fork).
    assert diag.WheelPin is v03_toolchain.WheelPin
    assert diag.formal_build is v03_toolchain.formal_build
    assert diag.verify_imports is v03_toolchain.verify_imports
    assert not hasattr(diag, "_formal_build_stdlib")
    assert not hasattr(diag, "_verify_wheel_pin_stdlib")
    assert not hasattr(diag, "_verify_wheel_imports_stdlib")

    # Toolchain expectation A alignment: empty assemblers and unknown native roles are rejected.
    valid_base = {
        "status": v03_toolchain.EXPECTATION_STATUS,
        "git": {"executable": "/usr/bin/git", "sha256": "a" * 64},
        "core": {"dirty": False, "result_class": "formal"},
        "python": {"implementation": "cpython", "version": "3.12.3"},
        "startup_flags": dict.fromkeys(v03_toolchain.STARTUP_FLAGS, True),
        "wheels": [{"distribution": "triton", "version": "3.0.0", "sha256": "b" * 64}],
        "assemblers": [
            {
                "target": "sm_121",
                "basename": "ptxas-blackwell",
                "sha256": "c" * 64,
                "version_output_sha256": "d" * 64,
            },
            {
                "target": "sm_89",
                "basename": "ptxas",
                "sha256": "e" * 64,
                "version_output_sha256": "f" * 64,
            },
        ],
        "native_files": [{"role": "interpreter", "sha256": "1" * 64}],
        "environment": dict(v03_toolchain.PUBLIC_ENVIRONMENT),
    }
    diag._load_geometry_toolchain_expectation(canonical_json(valid_base))
    bad_empty_asm = {**valid_base, "assemblers": []}
    with pytest.raises(ValueError):
        diag._load_geometry_toolchain_expectation(canonical_json(bad_empty_asm))
    bad_role = {
        **valid_base,
        "native_files": [
            {"role": "interpreter", "sha256": "1" * 64},
            {"role": "unregistered_role", "sha256": "2" * 64},
        ],
    }
    with pytest.raises(ValueError):
        diag._load_geometry_toolchain_expectation(canonical_json(bad_role))

    # Positive & negative parity with v03_archives.check_archive_identity("official", ...) and IR.
    fx = _build_fixture(tmp_path)
    v03_archives.check_archive_identity(
        "official", fx["official"], fx["checkout"], fx["release_inputs"]
    )
    diag.verify_official_archive_bindings(
        fx["official"], fx["checkout"], fx["inputs"], fx["release_inputs"]
    )
    for bad_case in (
        {k: v for k, v in fx["official"].items() if k != "fits"},
        {k: v for k, v in fx["official"].items() if k != "draws"},
        {k: v for k, v in fx["official"].items() if k != "seed"},
        {k: v for k, v in fx["official"].items() if k != "forecasts"},
        {**fx["official"], "extra": 1},
        {**fx["official"], "draws": DRAWS + 1},
        {**fx["official"], "seed": SEED + 1},
        {**fx["official"], "fits": {"path": "v03-fit-bundle.json", "sha256": "0" * 64}},
    ):
        with pytest.raises(ValueError):
            v03_archives.check_archive_identity(
                "official", bad_case, fx["checkout"], fx["release_inputs"]
            )
        with pytest.raises(ValueError):
            diag.verify_official_archive_bindings(
                bad_case, fx["checkout"], fx["inputs"], fx["release_inputs"]
            )

    inv = {"gb10-gemm": {"c1": {"case_id": "c1", "config_ids": ["k1"]}}}
    for bindings, ok in (
        ({"gb10-gemm": {"c1": {"k1": {"status": "ok", "sha256": "a" * 64}}}}, True),
        ({"gb10-gemm": {"c1": {}}}, False),
        ({"gb10-gemm": {"c1": {"k1": {"status": "ok", "sha256": "z" * 64}}}}, False),
        ({"gb10-gemm": {"c1": {"k1": {"status": "bogus"}}}}, False),
    ):
        if ok:
            v03_archives.checked_ir_bindings(bindings, inv)
            diag._checked_ir_bindings(bindings, inv)
        else:
            with pytest.raises(ValueError):
                v03_archives.checked_ir_bindings(bindings, inv)
            with pytest.raises(ValueError):
                diag._checked_ir_bindings(bindings, inv)


@pytest.mark.parametrize(
    "mutation",
    [
        "stage2_fail_status",
        "stage2_wrong_stage",
        "stage2_wrong_epsilon",
        "stage2_family_fail",
        "stage2_wrong_matrix_ref",
        "stage2_noncanonical",
        "stage2_wrong_checked_rows",
        "stage2_class_b_missing_maxima",
        "stage2_class_b_missing_e_worst_row",
        "stage2_class_b_missing_diagnostics",
        "stage2_class_b_null_e_on_pass",
        "stage2_class_b_e_over_epsilon",
        "stage2_class_b_zero_e_with_worst_row",
        "stage2_class_b_wrong_diag_width",
        "bundle_wrong_build_receipt",
        "bundle_noncanonical",
        "bundle_empty_fits",
        "bundle_empty_sources",
        "bundle_empty_settings",
        "bundle_wrong_source_rows",
        "bundle_wrong_settings_target",
        "bundle_int_ridge_penalty",
    ],
)
def test_verify_fit_prerequisites_rejects_invalid_metadata_or_binding_graph(monkeypatch, mutation):
    import tempfile

    from validation.v03_geometry import verify_fit_prerequisites

    with tempfile.TemporaryDirectory(prefix="v03-geom-fitreq-") as temp:
        base = Path(temp)
        fx = _build_formal_geometry_env(base)
        monkeypatch.setattr(v03_approvals, "PROFILES", fx["identity"]["profiles"])

        out_dir = fx["out_dir"]
        stage2_path = out_dir / "v03-fit-stage2-receipt.json"
        bundle_path = out_dir / "v03-fit-bundle.json"
        stage2_doc = json.loads(stage2_path.read_bytes())
        bundle_doc = json.loads(bundle_path.read_bytes())

        # Reconstruct synthetic Authority view matching the fixture's authorizations.
        matrix_doc = json.loads(
            _git_run(base / "work", "show", "main:validation/v03-approvals/attempt-2/matrix.json")
        )
        fit_raw = _git_run(
            base / "work", "show", "main:validation/v03-approvals/attempt-2/fit.json"
        )
        fit_doc = json.loads(fit_raw)
        pred_record = deepcopy(fx["pred_record"])
        fit_auth_ref = stage2_doc["authorization"]

        def _rewrite_stage2():
            raw = canonical_json(stage2_doc)
            stage2_path.write_bytes(raw)
            pred_record["stage2_receipt"]["sha256"] = sha256(raw)

        def _rewrite_bundle(raw):
            fit_env_raw = (out_dir / "v03-fit-environment-receipt.json").read_bytes()
            fit_run_ref = _write_synthetic_stage_run(
                out_dir,
                "fit",
                fx["identity"],
                fit_doc["deployment_sha256"],
                fit_auth_ref,
                {
                    "v03-fit-bundle.json": raw,
                    "v03-fit-environment-receipt.json": fit_env_raw,
                },
            )
            pred_record["fit_run"] = fit_run_ref
            pred_record["fits"] = {"path": "v03-fit-bundle.json", "sha256": sha256(raw)}
            stage2_doc["fit_run"] = fit_run_ref
            stage2_doc["fits"] = pred_record["fits"]
            _rewrite_stage2()

        if mutation == "stage2_fail_status":
            stage2_doc["status"] = "FAIL"
            _rewrite_stage2()
        elif mutation == "stage2_wrong_stage":
            stage2_doc["stage"] = 1
            _rewrite_stage2()
        elif mutation == "stage2_wrong_epsilon":
            stage2_doc["epsilon"] = "0.01"
            _rewrite_stage2()
        elif mutation == "stage2_family_fail":
            stage2_doc["families"]["gemm"]["class_b"]["pass"] = False
            _rewrite_stage2()
        elif mutation == "stage2_wrong_matrix_ref":
            stage2_doc["matrix"] = {"path": "v03-fit-matrix.json", "sha256": "0" * 64}
            _rewrite_stage2()
        elif mutation == "stage2_noncanonical":
            raw = (json.dumps(stage2_doc, indent=2, sort_keys=True) + "\n").encode("ascii")
            stage2_path.write_bytes(raw)
            pred_record["stage2_receipt"]["sha256"] = sha256(raw)
        elif mutation == "stage2_wrong_checked_rows":
            stage2_doc["families"]["gemm"]["class_a"]["checked_rows"] = 1
            _rewrite_stage2()
        elif mutation == "stage2_class_b_missing_maxima":
            del stage2_doc["families"]["gemm"]["class_b"]["maxima"]
            _rewrite_stage2()
        elif mutation == "stage2_class_b_missing_e_worst_row":
            del stage2_doc["families"]["gemm"]["class_b"]["e_worst_row"]
            _rewrite_stage2()
        elif mutation == "stage2_class_b_missing_diagnostics":
            del stage2_doc["families"]["gemm"]["class_b"]["diagnostics"]
            _rewrite_stage2()
        elif mutation == "stage2_class_b_null_e_on_pass":
            stage2_doc["families"]["gemm"]["class_b"]["maxima"]["e"] = None
            stage2_doc["families"]["gemm"]["class_b"]["e_worst_row"] = None
            _rewrite_stage2()
        elif mutation == "stage2_class_b_e_over_epsilon":
            stage2_doc["families"]["gemm"]["class_b"]["maxima"]["e"] = "0.000002"
            _rewrite_stage2()
        elif mutation == "stage2_class_b_zero_e_with_worst_row":
            stage2_doc["families"]["gemm"]["class_b"]["maxima"]["e"] = "0"
            _rewrite_stage2()
        elif mutation == "stage2_class_b_wrong_diag_width":
            stage2_doc["families"]["gemm"]["class_b"]["diagnostics"]["center"].pop()
            _rewrite_stage2()
        elif mutation == "bundle_wrong_build_receipt":
            bundle_doc["build_receipt"] = {
                "path": "v03-fit-build-receipt.json",
                "sha256": "0" * 64,
            }
            _rewrite_bundle(canonical_json(bundle_doc))
        elif mutation == "bundle_noncanonical":
            _rewrite_bundle(
                (json.dumps(bundle_doc, indent=2, sort_keys=True) + "\n").encode("ascii")
            )
        elif mutation == "bundle_empty_fits":
            bundle_doc["fits"] = {"gemm": {}, "attention": {}}
            _rewrite_bundle(canonical_json(bundle_doc))
        elif mutation == "bundle_empty_sources":
            bundle_doc["sources"] = {}
            _rewrite_bundle(canonical_json(bundle_doc))
        elif mutation == "bundle_empty_settings":
            bundle_doc["settings"] = {}
            _rewrite_bundle(canonical_json(bundle_doc))
        elif mutation == "bundle_wrong_source_rows":
            bundle_doc["sources"]["gb10-phase2-primary"]["rows"] = 511
            _rewrite_bundle(canonical_json(bundle_doc))
        elif mutation == "bundle_wrong_settings_target":
            bundle_doc["settings"]["target"] = "wrong"
            _rewrite_bundle(canonical_json(bundle_doc))
        elif mutation == "bundle_int_ridge_penalty":
            bundle_doc["settings"]["ridge_penalty"] = 1
            _rewrite_bundle(canonical_json(bundle_doc))

        authority_view = SimpleNamespace(
            record=pred_record,
            identity=fx["identity"],
            authorizations={
                "matrix": (matrix_doc, {}),
                "fit": (fit_doc, fit_auth_ref),
                "prediction": (pred_record, fx["pred_auth_ref"]),
            },
        )
        root = v03_approvals.open_root(fx["output_root_ref"], "public_output")
        try:
            with pytest.raises(v03_approvals.AuthorityError):
                verify_fit_prerequisites(root, authority_view)
        finally:
            root.close()


# --- DECISIONS-29B tests: dependency wheels, real python/virtualgpu sources, ABI/tag & no-NumPy ---


@pytest.mark.parametrize(
    "kwargs",
    [
        {"include_jsonschema_dep": False},
        {"omit_dep_from_private": True},
        {"import_paths_mode": "missing_dep_root"},
    ],
    ids=["missing-at-import", "missing-from-private", "missing-from-import-paths"],
)
def test_formal_geometry_refuses_missing_jsonschema_dependency_root_with_fixed_error(kwargs):
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-nojs-") as temp:
        base = Path(temp)
        fx = _build_formal_geometry_env(base, **kwargs)
        proc = _run_formal_cli(fx)
        assert proc.returncode == 1
        assert proc.stdout == ""
        assert proc.stderr == "Formal geometry failed: environment_before\n"
        assert "Traceback" not in proc.stderr
        assert "jsonschema" not in proc.stderr
        assert temp not in proc.stderr
        assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))
        assert not (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).exists()
        assert not (fx["out_dir"] / "v03-geometry-run.json").exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dep_wheel_tag": "cp311-cp311-linux_x86_64"},
        {"dep_wheel_tag": "py313-none-any"},
        {"dep_wheel_tag": "cp312-cp312-win_amd64"},
        {"dep_wheel_tag": "cp312-cp312-any"},
        {"dep_wheel_tag": "cp3-abi3-linux_x86_64"},
        {"dep_wheel_tag": "cp312-cp312-manylinux_02_017_x86_64"},
        {"dep_wheel_tag": "cp312-cp312-manylinux_2_4_x86_64"},
        {"core_wheel_tag": "cp311-cp311-linux_x86_64"},
        {"dep_wheel_extra_files": {"validation/__init__.py": b"# shadow\n"}},
        {"dep_omit_native_role": True},
        {"import_paths_mode": "dep_before_stdlib"},
    ],
    ids=[
        "dep-wrong-abi",
        "dep-future-py",
        "dep-wrong-platform",
        "dep-cp312-any-disallowed",
        "dep-bare-cp3-abi3-disallowed",
        "dep-manylinux-leading-zero",
        "dep-manylinux-below-2-5",
        "core-wrong-abi",
        "dep-validation-shadow",
        "dep-unpinned-native-so",
        "dep-before-stdlib",
    ],
)
def test_formal_geometry_dependency_wheel_rules_tags_roles_validation_and_order(kwargs):
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-dep-") as temp:
        base = Path(temp)
        fx = _build_formal_geometry_env(base, **kwargs)
        proc = _run_formal_cli(fx)
        assert proc.returncode == 1
        assert proc.stdout == ""
        assert proc.stderr == "Formal geometry failed: environment_before\n"
        assert "Traceback" not in proc.stderr
        assert temp not in proc.stderr
        assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))


def test_wheel_tag_compatibility_and_post_load_forbidden_packages():
    kwargs = {
        "py_major": 3,
        "py_minor": 12,
        "is_cpython": True,
        "plat_system": "linux",
        "machine": "x86_64",
        "glibc_version": (2, 39),
    }
    for ok_tag in (
        "py3-none-any",
        "py312-none-any",
        "cp312-cp312-linux_x86_64",
        "cp312-cp312-manylinux1_x86_64",
        "cp312-cp312-manylinux2010_x86_64",
        "cp312-cp312-manylinux2014_x86_64",
        "cp312-cp312-manylinux_2_5_x86_64",
        "cp312-cp312-manylinux_2_17_x86_64",
        "cp312-cp312-manylinux_2_39_x86_64",
        "cp32-abi3-manylinux_2_17_x86_64",
        "cp38-abi3-manylinux_2_17_x86_64",
        "cp312-abi3-linux_x86_64",
    ):
        assert diag._wheel_tag_compatible(ok_tag, **kwargs), ok_tag

    for bad_tag in (
        "py2-none-any",
        "py310-none-any",
        "py313-none-any",
        "cp312-none-any",
        "cp312-cp312-any",
        "cp312-abi3-any",
        "cp3-abi3-linux_x86_64",
        "cp31-abi3-linux_x86_64",
        "cp30-abi3-linux_x86_64",
        "cp308-abi3-linux_x86_64",
        "py3-none-linux_x86_64",
        "py3-none-manylinux1_x86_64",
        "py3-none-manylinux2010_x86_64",
        "py3-none-manylinux2014_x86_64",
        "py3-none-manylinux_2_17_x86_64",
        "py3-none-manylinux_2_39_x86_64",
        "py312-none-linux_x86_64",
        "py312-none-manylinux_2_17_x86_64",
        "py2-none-linux_x86_64",
        "cp312-none-linux_x86_64",
        "py3-none-manylinux_2_40_x86_64",
        "py3-none-manylinux_2_017_x86_64",
        "py3-none-musllinux_1_1_x86_64",
        "py3-none-manylinux_2_27_aarch64",
        "py3-none-win_amd64",
        "cp311-cp311-linux_x86_64",
        "cp313-cp313-linux_x86_64",
        "cp312-cp312t-linux_x86_64",
        "cp313-abi3-linux_x86_64",
        "cp312-cp312-win_amd64",
        "cp312-cp312-linux_aarch64",
        "cp312-cp312-manylinux_02_017_x86_64",
        "cp312-cp312-manylinux_2_017_x86_64",
        "cp312-cp312-manylinux_2_05_x86_64",
        "cp312-cp312-manylinux_2_4_x86_64",
        "cp312-cp312-manylinux_2_0_x86_64",
        "cp312-cp312-manylinux_1_5_x86_64",
        "cp312-cp312-manylinux_3_0_x86_64",
        "cp312-cp312-manylinux_2_40_x86_64",
        "pp312-pypy312_pp73-linux_x86_64",
        "malformed-tag",
    ):
        assert not diag._wheel_tag_compatible(bad_tag, **kwargs), bad_tag

    # When host glibc version cannot be obtained, all manylinux tags must be rejected.
    no_glibc_kwargs = {**kwargs, "glibc_version": None}
    assert diag._wheel_tag_compatible("py3-none-any", **no_glibc_kwargs)
    assert diag._wheel_tag_compatible("cp312-cp312-linux_x86_64", **no_glibc_kwargs)
    for ml_tag in (
        "cp312-cp312-manylinux1_x86_64",
        "cp312-cp312-manylinux2010_x86_64",
        "cp312-cp312-manylinux2014_x86_64",
        "cp312-cp312-manylinux_2_17_x86_64",
        "py3-none-manylinux_2_17_x86_64",
    ):
        assert not diag._wheel_tag_compatible(ml_tag, **no_glibc_kwargs), ml_tag

    # Post-load verification rejects NumPy, torch, and Triton modules.
    for forbidden in ("numpy", "numpy.linalg", "torch", "triton", "triton.language"):
        with pytest.raises(ValueError, match="Forbidden package loaded in geometry process"):
            diag._verify_geometry_loaded_modules(
                {forbidden: SimpleNamespace(__file__="/usr/lib/python3.12/fake.py")},
                "/tmp/core",
                {},
                "/tmp/checkout",
                {},
                {},
                ["/usr/lib/python3.12"],
            )

    # Module exceptions: pin typing, typing.io, and typing.re before loading wheels;
    # reject isolated alias spoof, coupled parent+alias spoof, AND mutating attributes on typing.
    import typing as _typing
    from unittest.mock import patch

    typing_real = Path(_typing.__file__).resolve()
    orig_refs = (_typing, _typing.io, _typing.re)
    fake_io = SimpleNamespace(__file__=None, __spec__=None)
    fake_re = SimpleNamespace(__file__=None, __spec__=None)
    with patch.object(_typing, "__file__", str(typing_real)):
        diag._verify_geometry_loaded_modules(
            {"typing": _typing, "typing.io": _typing.io, "typing.re": _typing.re},
            "/tmp/core",
            {},
            "/tmp/checkout",
            {},
            {},
            [str(typing_real.parent)],
            expected_typing_refs=orig_refs,
        )
        with pytest.raises(ValueError, match="bootstrap stdlib typing alias"):
            diag._verify_geometry_loaded_modules(
                {"typing": _typing, "typing.io": fake_io},
                "/tmp/core",
                {},
                "/tmp/checkout",
                {},
                {},
                [str(typing_real.parent)],
                expected_typing_refs=orig_refs,
            )
        # Mutating typing.io / typing.re on the original typing module itself must be rejected.
        with patch.object(_typing, "io", fake_io):
            with pytest.raises(ValueError, match="bootstrap stdlib typing"):
                diag._verify_geometry_loaded_modules(
                    {"typing": _typing, "typing.io": fake_io},
                    "/tmp/core",
                    {},
                    "/tmp/checkout",
                    {},
                    {},
                    [str(typing_real.parent)],
                    expected_typing_refs=orig_refs,
                )
            with pytest.raises(ValueError, match="bootstrap stdlib typing"):
                diag._verify_geometry_loaded_modules(
                    {"typing": _typing},
                    "/tmp/core",
                    {},
                    "/tmp/checkout",
                    {},
                    {},
                    [str(typing_real.parent)],
                    expected_typing_refs=orig_refs,
                )
        with patch.object(_typing, "re", fake_re):
            with pytest.raises(ValueError, match="bootstrap stdlib typing"):
                diag._verify_geometry_loaded_modules(
                    {"typing": _typing, "typing.re": fake_re},
                    "/tmp/core",
                    {},
                    "/tmp/checkout",
                    {},
                    {},
                    [str(typing_real.parent)],
                    expected_typing_refs=orig_refs,
                )
    coupled_fake_parent = SimpleNamespace(__file__=str(typing_real), io=fake_io, re=_typing.re)
    with pytest.raises(ValueError, match="bootstrap stdlib typing"):
        diag._verify_geometry_loaded_modules(
            {"typing": coupled_fake_parent, "typing.io": fake_io},
            "/tmp/core",
            {},
            "/tmp/checkout",
            {},
            {},
            [str(typing_real.parent)],
            expected_typing_refs=orig_refs,
        )
    with pytest.raises(ValueError, match="bootstrap stdlib typing alias"):
        diag._verify_geometry_loaded_modules(
            {"typing.io": fake_io},
            "/tmp/core",
            {},
            "/tmp/checkout",
            {},
            {},
            [str(typing_real.parent)],
            expected_typing_refs=orig_refs,
        )

    # __mp_main__ must be identical to __main__ BEFORE any stdlib/built-in/checkout origin branch.
    entry_path = str((v03_plan.REPO_ROOT / "validation/v03_near_l2_diagnostic.py").resolve())
    entry_sha = sha256(Path(entry_path).read_bytes())
    main_mod = SimpleNamespace(__file__=entry_path)
    other_mod = SimpleNamespace(__file__=entry_path)
    stdlib_spoof_mp = SimpleNamespace(__file__=str(typing_real))
    builtin_spoof_mp = SimpleNamespace(__file__=None, __spec__=SimpleNamespace(origin="built-in"))
    checkout_str = str(v03_plan.REPO_ROOT.resolve())
    diag._verify_geometry_loaded_modules(
        {"__main__": main_mod, "__mp_main__": main_mod},
        "/tmp/core",
        {},
        checkout_str,
        {},
        {"validation/v03_near_l2_diagnostic.py": entry_sha},
        [str(typing_real.parent)],
    )
    for bad_mp in (other_mod, stdlib_spoof_mp, builtin_spoof_mp):
        with pytest.raises(ValueError, match="Loaded __mp_main__ must be the exact __main__"):
            diag._verify_geometry_loaded_modules(
                {"__main__": main_mod, "__mp_main__": bad_mp},
                "/tmp/core",
                {},
                checkout_str,
                {"__mp_main__": ("validation/v03_near_l2_diagnostic.py", entry_sha)},
                {"validation/v03_near_l2_diagnostic.py": entry_sha},
                [str(typing_real.parent)],
            )
    # Even if __main__ itself claims stdlib or built-in origin, reject both __main__ and __mp_main__.
    with pytest.raises(ValueError, match="Entry __main__ file"):
        diag._verify_geometry_loaded_modules(
            {"__main__": stdlib_spoof_mp, "__mp_main__": stdlib_spoof_mp},
            "/tmp/core",
            {},
            checkout_str,
            {},
            {"validation/v03_near_l2_diagnostic.py": entry_sha},
            [str(typing_real.parent)],
        )
    with pytest.raises(ValueError, match="Entry __main__ file"):
        diag._verify_geometry_loaded_modules(
            {"__main__": builtin_spoof_mp, "__mp_main__": builtin_spoof_mp},
            "/tmp/core",
            {},
            checkout_str,
            {},
            {"validation/v03_near_l2_diagnostic.py": entry_sha},
            [str(typing_real.parent)],
        )
    for reserved in ("__main__", "__mp_main__"):
        with pytest.raises(ValueError, match="Reserved entry module name"):
            diag._verify_reviewed_sources(
                [
                    {
                        "module": reserved,
                        "path": "validation/v03_near_l2_diagnostic.py",
                        "sha256": entry_sha,
                    }
                ],
                checkout_str,
                {"validation/v03_near_l2_diagnostic.py": Path(entry_path).read_bytes()},
                {"validation/v03_near_l2_diagnostic.py"},
            )


# --- Regression tests for all 11's review findings (items 1, 2, 4, 5, 6, 7, 8) ---


def test_formal_geometry_refuses_score_code_drift_after_score_approval():
    """Review item 1: changing any SCORE_CODE file between score_code_commit and tag fails authority."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-drift-") as temp:
        fx = _build_formal_geometry_env(Path(temp), drift_score_code_after_approval=True)
        proc = _run_formal_cli(fx)
        assert proc.returncode == 1
        assert proc.stdout == ""
        assert proc.stderr == "Formal geometry failed: authority\n"
        assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))
        assert not (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).exists()


def test_formal_geometry_does_not_open_official_predictions_before_marker():
    """Review item 2: official predictions body is opened ONLY after reserving the geometry marker."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-postopen-") as temp:
        fx = _build_formal_geometry_env(Path(temp))
        out_dir = fx["out_dir"]
        official = out_dir / OFFICIAL_PREDICTIONS_NAME
        parked = out_dir / "parked.json"
        official.rename(parked)

        proc = _run_formal_cli(fx)
        assert proc.returncode == 1
        assert proc.stdout == ""
        assert proc.stderr == "Formal geometry failed: official_archive\n"
        marker_name = v03_approvals.marker_name("geometry", fx["pred_auth_ref"]["sha256"])
        assert (out_dir / marker_name).is_file()
        assert not (out_dir / GEOMETRY_ARTIFACT_NAME).exists()
        assert not (out_dir / "v03-geometry-run.json").exists()

        # Restoring official predictions still refuses retry because the marker exists.
        parked.rename(official)
        retry = _run_formal_cli(fx)
        assert retry.returncode == 1
        assert retry.stderr == "Formal geometry failed: marker\n"


@pytest.mark.parametrize("dropped", [("fits",), ("draws",), ("seed",), ("forecasts",)])
def test_formal_geometry_refuses_official_archive_missing_identity_fields(dropped):
    """Review item 5: missing fits/draws/seed/forecasts in official archive fails post-marker."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-offid-") as temp:
        fx = _build_formal_geometry_env(Path(temp), official_drop_fields=dropped)
        proc = _run_formal_cli(fx)
        assert proc.returncode == 1
        assert proc.stdout == ""
        assert proc.stderr == "Formal geometry failed: diagnostic\n"
        marker_name = v03_approvals.marker_name("geometry", fx["pred_auth_ref"]["sha256"])
        assert (fx["out_dir"] / marker_name).is_file()
        assert not (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).exists()
        assert not (fx["out_dir"] / "v03-geometry-run.json").exists()


def test_publish_geometry_index_hashes_only_semantically_verified_bytes(monkeypatch):
    """Review item 6: semantic check and index SHA use the exact single read of artifact bytes."""
    import tempfile
    from unittest.mock import patch

    from validation import v03_geometry as geo
    from validation.v03_artifacts import read_canonical

    with tempfile.TemporaryDirectory(prefix="v03-geom-singlebyte-") as temp:
        fx = _build_formal_geometry_env(Path(temp))
        proc = _run_formal_cli(fx)
        assert proc.returncode == 0, proc.stderr
        out = fx["out_dir"]
        marker_name = v03_approvals.marker_name("geometry", fx["pred_auth_ref"]["sha256"])
        index_path = out / v03_approvals.index_name("geometry")
        artifact_path = out / GEOMETRY_ARTIFACT_NAME
        original_sha = sha256(artifact_path.read_bytes())
        index_path.unlink()
        marker_ref = {"path": marker_name, "sha256": sha256((out / marker_name).read_bytes())}

        read_count = 0
        orig_read_regular = geo.read_regular

        def counting_read_regular(directory, name):
            nonlocal read_count
            if name == GEOMETRY_ARTIFACT_NAME:
                read_count += 1
            return orig_read_regular(directory, name)

        monkeypatch.setattr(v03_approvals, "PROFILES", fx["identity"]["profiles"])
        root = v03_approvals.open_root(fx["output_root_ref"], "public_output")
        try:
            with patch.object(geo, "read_regular", counting_read_regular):
                # Swapping artifact to a mismatched expected SHA is also immediately refused.
                with pytest.raises(v03_approvals.AuthorityError, match="published digest"):
                    publish_geometry_index(
                        root,
                        marker_ref,
                        prediction_authorization=fx["pred_record"],
                        expected_artifact_sha256="0" * 64,
                    )
                read_count = 0
                publish_geometry_index(
                    root,
                    marker_ref,
                    prediction_authorization=fx["pred_record"],
                    expected_artifact_sha256=original_sha,
                )
            assert read_count == 1
            index = read_canonical(index_path.read_bytes())
            assert {"path": GEOMETRY_ARTIFACT_NAME, "sha256": original_sha} in index["artifacts"]
        finally:
            root.close()


def test_formal_geometry_cli_usage_and_interrupt_boundaries():
    """Review item 7: exact single-line usage error; interrupts never print traceback/payload at CLI."""
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-cli-") as temp:
        fx = _build_formal_geometry_env(Path(temp))
        missing_arg = subprocess.run(
            [fx["interpreter"], "-I", "-S", "-B", str(fx["entry"])],
            capture_output=True,
            text=True,
            env=fx["env"],
            check=False,
        )
        assert missing_arg.returncode == 2
        assert missing_arg.stdout == ""
        assert missing_arg.stderr == "Formal geometry failed: usage\n"

    for exc_name, exc_arg, expected_code, expected_stderr, secret in (
        (
            "KeyboardInterrupt",
            "'secret-interrupt-payload'",
            130,
            "Formal geometry failed: interrupted\n",
            "secret-interrupt-payload",
        ),
        (
            "SystemExit",
            "'secret-exit-payload'",
            1,
            "Formal geometry failed: unexpected\n",
            "secret-exit-payload",
        ),
        ("SystemExit", "0", 1, "Formal geometry failed: unexpected\n", None),
        ("SystemExit", "256", 1, "Formal geometry failed: unexpected\n", None),
        ("SystemExit", "-1", 1, "Formal geometry failed: unexpected\n", None),
        ("SystemExit", "23", 1, "Formal geometry failed: unexpected\n", None),
        ("SystemExit", "255", 1, "Formal geometry failed: unexpected\n", None),
    ):
        program = (
            "from validation import v03_near_l2_diagnostic as entry\n"
            f"def failing(*a, **k): raise {exc_name}({exc_arg})\n"
            "entry.run_formal_geometry = failing\n"
            "raise SystemExit(entry.main(['--deployment', 'fixture']))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", program],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(v03_plan.REPO_ROOT)},
            check=False,
        )
        assert proc.returncode == expected_code, (exc_name, exc_arg, proc.returncode)
        assert proc.stdout == ""
        assert proc.stderr == expected_stderr
        if secret is not None:
            assert secret not in proc.stderr
        assert "Traceback" not in proc.stderr

    # DECISIONS-33 item 3: _step converts SystemExit to fixed failure while preserving KeyboardInterrupt.
    cause = ValueError("internal cause")
    with pytest.raises(KeyboardInterrupt) as ki_info:

        def _raise_ki():
            raise KeyboardInterrupt("inner") from cause

        diag._step("authority", _raise_ki)
    assert ki_info.value.__cause__ is cause

    with pytest.raises(diag.GeometryRuleError, match="Formal geometry failed: authority"):
        diag._step("authority", lambda: (_ for _ in ()).throw(SystemExit(0)))


def test_read_canonical_ir_file_releases_fds_and_preserves_first_error_on_close_eio():
    """Review item 8: close EIO on parent dir fd does not leak ir/ fd or replace with EBADF."""
    import errno
    import tempfile
    from unittest.mock import patch

    with tempfile.TemporaryDirectory(prefix="v03-geom-fd-") as temp:
        directory = Path(temp)
        (directory / "ir").mkdir()
        contents = b"{}"
        digest = sha256(contents)
        (directory / "ir" / f"{digest}.json").write_bytes(contents)

        original_open = os.open
        original_close = os.close
        opened_fds = []
        closed_fds = set()
        first_err = OSError(errno.EIO, "synthetic parent close failure")
        target_fd = None

        def tracked_open(path, flags, *args, **kwargs):
            nonlocal target_fd
            fd = original_open(path, flags, *args, **kwargs)
            opened_fds.append(fd)
            if path == "ir" and "dir_fd" in kwargs:
                target_fd = kwargs["dir_fd"]
            return fd

        def tracked_close(fd):
            closed_fds.add(fd)
            original_close(fd)
            if target_fd is not None and fd == target_fd:
                raise first_err

        with patch.object(os, "open", tracked_open), patch.object(os, "close", tracked_close):
            with pytest.raises(ReleaseFailed):
                diag.read_canonical_ir_file(directory, digest)

        # Every opened fd (including ir/) was closed exactly once; zero leaked fds.
        assert target_fd is not None
        assert set(opened_fds) <= closed_fds


def test_reserve_geometry_marker_rejects_empty_root_and_external_metadata(monkeypatch):
    """Recheck item 1: marker reservation always re-reads root and rejects forged metadata."""
    import tempfile

    from validation import v03_geometry as geo

    assert not hasattr(geo, "ForecastIndexMetadata")

    with tempfile.TemporaryDirectory(prefix="v03-geom-emptyroot-") as temp:
        base = Path(temp)
        fx = _build_formal_geometry_env(base)
        empty_dir = base / "empty-root"
        empty_dir.mkdir()
        empty_id = {
            "path": str(empty_dir),
            "root_id_sha256": v03_approvals.provision_root(str(empty_dir), "public_output"),
        }
        monkeypatch.setattr(v03_approvals, "PROFILES", fx["identity"]["profiles"])
        root = v03_approvals.open_root(empty_id, "public_output")
        try:
            pred = fx["pred_record"]
            forged = SimpleNamespace(
                stage="forecast",
                index={
                    "authorization": fx["pred_auth_ref"],
                    "identity": fx["identity"],
                    "deployment_sha256": pred["deployments"]["forecast"],
                },
                marker={},
                reference={"path": v03_approvals.index_name("forecast"), "sha256": "c" * 64},
                root=root,
            )
            for candidate in (None, forged):
                with pytest.raises(v03_approvals.AuthorityError):
                    reserve_geometry_marker(
                        root,
                        fx["identity"],
                        pred["deployments"]["geometry"],
                        fx["pred_auth_ref"],
                        candidate,
                        prediction_authorization=pred,
                    )
            assert not list(empty_dir.glob(".v03-geometry-*.started.json"))
        finally:
            root.close()

        # Even on a populated root, passing any non-Run external metadata object is rejected.
        pop_root = v03_approvals.open_root(fx["output_root_ref"], "public_output")
        try:
            with pytest.raises(v03_approvals.AuthorityError, match="externally constructed"):
                reserve_geometry_marker(
                    pop_root,
                    fx["identity"],
                    fx["pred_record"]["deployments"]["geometry"],
                    fx["pred_auth_ref"],
                    SimpleNamespace(stage="forecast", root=pop_root),
                    prediction_authorization=fx["pred_record"],
                )
            assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))
        finally:
            pop_root.close()


def test_legacy_score_approval_timestamp_parity_with_v02_score():
    """Recheck item 4: legacy score approval timestamps match v02_score.require_timestamp."""
    import tempfile

    from validation.v02_score import require_timestamp

    for valid in (
        "2026-12-03T10:00:00Z",
        "2026-12-03T10:00:00+00:00",
        "2026-12-03T10:00:00.123456+00:00",
        "2026-12-03T10:00:00.123456Z",
    ):
        require_timestamp(valid, "legacy")
        diag._require_legacy_utc_timestamp(valid, "legacy")

    for invalid in (
        None,
        123,
        "not-a-timestamp",
        "2026-12-03T10:00:00",
        "2026-12-03T10:00:00+08:00",
        "2026-12-03T10:00:00-05:00",
    ):
        with pytest.raises(ValueError):
            require_timestamp(invalid, "legacy")
        with pytest.raises(ValueError):
            diag._require_legacy_utc_timestamp(invalid, "legacy")

    # End-to-end check with legacy +00:00 (no microseconds) score_approval timestamp passes cleanly.
    with tempfile.TemporaryDirectory(prefix="v03-geom-legacyts-") as temp:
        fx = _build_formal_geometry_env(
            Path(temp), score_approval_timestamp="2026-12-02T10:00:00+00:00"
        )
        proc = _run_formal_cli(fx)
        assert proc.returncode == 0, proc.stderr


# --- DECISIONS-29C item 1 tests: wheel path & root disjointness before opening any wheel ---


def test_decisions_29c_wheel_path_and_root_relations_unit():
    """Unit checks for component-wise normalized path/root rules without filesystem access."""
    from unittest.mock import patch

    def make_core(archive, root):
        return {
            "distribution": "virtualgpu",
            "version": "0.24.0",
            "archive": archive,
            "root": root,
            "modules": [["virtualgpu._core", "virtualgpu/_core.py"]],
        }

    # Positive: shared string prefixes with distinct path components must NOT false-positive.
    good_core = make_core("/nonexistent/wroot_core.whl", "/nonexistent/wroot")
    good_deps = [
        {
            "distribution": "jsonschema",
            "wheel": "/nonexistent/wroot_dep1.whl",
            "root": "/nonexistent/wroot_dep1",
        },
        {
            "distribution": "rpds-py",
            "wheel": "/nonexistent/wroot_dep1_extra_pkg.whl",
            "root": "/nonexistent/wroot_dep1_extra",
        },
    ]
    diag._verify_geometry_wheel_path_relations(good_core, good_deps)
    # Also positive when a wheel sits in a sibling dir sharing the root string prefix.
    diag._verify_geometry_wheel_path_relations(
        make_core("/nonexistent/wroot2/core.whl", "/nonexistent/wroot"),
        [
            {
                "distribution": "jsonschema",
                "wheel": "/nonexistent/wroot_dep1_wheels/js.whl",
                "root": "/nonexistent/wroot_dep1",
            }
        ],
    )

    # Negative 1: duplicate wheel archive paths.
    for core, deps in (
        (
            make_core("/nonexistent/shared.whl", "/nonexistent/core_root"),
            [
                {
                    "distribution": "jsonschema",
                    "wheel": "/nonexistent/shared.whl",
                    "root": "/nonexistent/dep1_root",
                }
            ],
        ),
        (
            make_core("/nonexistent/core.whl", "/nonexistent/core_root"),
            [
                {
                    "distribution": "jsonschema",
                    "wheel": "/nonexistent/dup.whl",
                    "root": "/nonexistent/dep1_root",
                },
                {
                    "distribution": "rpds-py",
                    "wheel": "/nonexistent/dup.whl",
                    "root": "/nonexistent/dep2_root",
                },
            ],
        ),
    ):
        with pytest.raises(ValueError, match="pairwise distinct"):
            diag._verify_geometry_wheel_path_relations(core, deps)

    # Negative 2: equal, containing, or nested wheel roots.
    for core, deps in (
        (
            make_core("/nonexistent/c.whl", "/nonexistent/r"),
            [
                {
                    "distribution": "jsonschema",
                    "wheel": "/nonexistent/d.whl",
                    "root": "/nonexistent/r",
                }
            ],
        ),
        (
            make_core("/nonexistent/c.whl", "/nonexistent/r"),
            [
                {
                    "distribution": "jsonschema",
                    "wheel": "/nonexistent/d.whl",
                    "root": "/nonexistent/r/sub",
                }
            ],
        ),
        (
            make_core("/nonexistent/c.whl", "/nonexistent/r/sub"),
            [
                {
                    "distribution": "jsonschema",
                    "wheel": "/nonexistent/d.whl",
                    "root": "/nonexistent/r",
                }
            ],
        ),
        (
            make_core("/nonexistent/c.whl", "/nonexistent/core_root"),
            [
                {"distribution": "a", "wheel": "/nonexistent/a.whl", "root": "/nonexistent/dep"},
                {"distribution": "b", "wheel": "/nonexistent/b.whl", "root": "/nonexistent/dep"},
            ],
        ),
        (
            make_core("/nonexistent/c.whl", "/nonexistent/core_root"),
            [
                {"distribution": "a", "wheel": "/nonexistent/a.whl", "root": "/nonexistent/dep"},
                {
                    "distribution": "b",
                    "wheel": "/nonexistent/b.whl",
                    "root": "/nonexistent/dep/sub",
                },
            ],
        ),
        (
            make_core("/nonexistent/c.whl", "/nonexistent/core_root"),
            [
                {
                    "distribution": "a",
                    "wheel": "/nonexistent/a.whl",
                    "root": "/nonexistent/dep/sub",
                },
                {"distribution": "b", "wheel": "/nonexistent/b.whl", "root": "/nonexistent/dep"},
            ],
        ),
    ):
        with pytest.raises(ValueError, match="must not equal, contain, or lie inside"):
            diag._verify_geometry_wheel_path_relations(core, deps)

    # Negative 3: wheel archive path equals or lies inside any wheel root.
    for core, deps in (
        (make_core("/nonexistent/r", "/nonexistent/r"), []),
        (make_core("/nonexistent/r/core.whl", "/nonexistent/r"), []),
        (
            make_core("/nonexistent/dep/core.whl", "/nonexistent/core_root"),
            [{"distribution": "a", "wheel": "/nonexistent/a.whl", "root": "/nonexistent/dep"}],
        ),
        (
            make_core("/nonexistent/c.whl", "/nonexistent/core_root"),
            [{"distribution": "a", "wheel": "/nonexistent/core_root", "root": "/nonexistent/dep"}],
        ),
        (
            make_core("/nonexistent/c.whl", "/nonexistent/core_root"),
            [
                {
                    "distribution": "a",
                    "wheel": "/nonexistent/core_root/a.whl",
                    "root": "/nonexistent/dep",
                }
            ],
        ),
        (
            make_core("/nonexistent/c.whl", "/nonexistent/core_root"),
            [{"distribution": "a", "wheel": "/nonexistent/dep", "root": "/nonexistent/dep"}],
        ),
        (
            make_core("/nonexistent/c.whl", "/nonexistent/core_root"),
            [{"distribution": "a", "wheel": "/nonexistent/dep/a.whl", "root": "/nonexistent/dep"}],
        ),
        (
            make_core("/nonexistent/c.whl", "/nonexistent/core_root"),
            [
                {
                    "distribution": "a",
                    "wheel": "/nonexistent/dep2/a.whl",
                    "root": "/nonexistent/dep1",
                },
                {"distribution": "b", "wheel": "/nonexistent/b.whl", "root": "/nonexistent/dep2"},
            ],
        ),
    ):
        with pytest.raises(ValueError, match="must not equal or lie inside any wheel root"):
            diag._verify_geometry_wheel_path_relations(core, deps)

    # Direct helper guards reject BEFORE opening any wheel file or directory.
    with (
        patch.object(
            diag, "read_private_file", side_effect=AssertionError("must not open wheel archive")
        ),
        patch.object(
            diag, "open_directory", side_effect=AssertionError("must not open wheel root")
        ),
    ):
        with pytest.raises(ValueError, match="must not equal or lie inside any wheel root"):
            diag._verify_core_wheel_archive_and_tree(
                make_core("/nonexistent/r/core.whl", "/nonexistent/r"),
                "0" * 64,
                "1" * 40,
                lambda c, p: b"",
            )
        with pytest.raises(ValueError, match="must not equal, contain, or lie inside"):
            diag._verify_dependency_wheels(
                [
                    {
                        "distribution": "jsonschema",
                        "wheel": "/nonexistent/js.whl",
                        "root": "/nonexistent/core_root/nested",
                    }
                ],
                {
                    "jsonschema": {
                        "distribution": "jsonschema",
                        "version": "1",
                        "wheel_sha256": "0" * 64,
                        "roles": [],
                    }
                },
                "/nonexistent/core_root",
                "/nonexistent/checkout",
            )


@pytest.mark.parametrize(
    "case",
    [
        "core_archive_eq_dep_wheel",
        "dep_wheels_equal",
        "dep_root_inside_core_root",
        "core_root_inside_dep_root",
        "dep2_root_inside_dep1_root",
        "core_archive_inside_core_root",
        "dep_wheel_inside_core_root",
        "dep1_wheel_inside_dep2_root",
    ],
)
def test_formal_geometry_decisions_29c_wheel_path_relations_rejected_e2e(case):
    """End-to-end -I -S -B CLI rejects every DECISIONS-29C violation BEFORE opening any wheel."""
    import shutil
    import tempfile

    def mutate_env(env, base):
        core = env["core"]
        deps = env["dependency_wheels"]
        if case == "core_archive_eq_dep_wheel":
            deps[0]["wheel"] = core["archive"]
        elif case == "dep_wheels_equal":
            deps[1]["wheel"] = deps[0]["wheel"]
        elif case == "dep_root_inside_core_root":
            nested = Path(core["root"]) / "nested_dep"
            shutil.copytree(deps[0]["root"], nested)
            deps[0]["root"] = str(nested)
        elif case == "core_root_inside_dep_root":
            nested = Path(deps[0]["root"]) / "nested_core"
            shutil.copytree(core["root"], nested)
            core["root"] = str(nested)
        elif case == "dep2_root_inside_dep1_root":
            nested = Path(deps[0]["root"]) / "nested_dep2"
            shutil.copytree(deps[1]["root"], nested)
            deps[1]["root"] = str(nested)
        elif case == "core_archive_inside_core_root":
            inside = Path(core["root"]) / "core.whl"
            shutil.copy2(core["archive"], inside)
            core["archive"] = str(inside)
        elif case == "dep_wheel_inside_core_root":
            inside = Path(core["root"]) / "dep.whl"
            shutil.copy2(deps[0]["wheel"], inside)
            deps[0]["wheel"] = str(inside)
        elif case == "dep1_wheel_inside_dep2_root":
            inside = Path(deps[1]["root"]) / "dep1.whl"
            shutil.copy2(deps[0]["wheel"], inside)
            deps[0]["wheel"] = str(inside)
        deps.sort(key=lambda item: item["root"])
        # Recompute import_paths with updated roots so only DECISIONS-29C triggers rejection.
        old_tail = env["import_paths"][-1]
        default_prefix = env["import_paths"][: -(1 + len(deps) + 1)]
        env["import_paths"] = [
            *default_prefix,
            core["root"],
            *[item["root"] for item in deps],
            old_tail,
        ]

    with tempfile.TemporaryDirectory(prefix="v03-geom-29c-") as temp:
        fx = _build_formal_geometry_env(Path(temp), deployment_env_mutator=mutate_env)
        proc = _run_formal_cli(fx)
        assert proc.returncode == 1
        assert proc.stdout == ""
        assert proc.stderr == "Formal geometry failed: environment_before\n"
        assert "Traceback" not in proc.stderr
        assert temp not in proc.stderr
        assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))
        assert not (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).exists()


def test_formal_geometry_decisions_29c_rejects_before_opening_any_wheel_and_allows_shared_prefix():
    """Verify (1) path-relation failure happens before any wheel open and (2) shared string prefixes pass."""
    import shutil
    import subprocess
    import tempfile

    # (1) Prove formal entry rejects BEFORE opening core archive or any dependency wheel.
    def make_unopenable_nested_env(env, base):
        # Replace core archive with a non-existent path AND place dep[0].wheel inside core.root:
        # if core archive were opened first, read_private_file would fail before checking relations.
        env["core"]["archive"] = str(base / "does-not-exist-core.whl")
        env["dependency_wheels"][0]["wheel"] = f"{env['core']['root']}/does-not-exist-dep.whl"

    with tempfile.TemporaryDirectory(prefix="v03-geom-29c-order-") as temp:
        fx = _build_formal_geometry_env(
            Path(temp), deployment_env_mutator=make_unopenable_nested_env
        )
        # Run in an isolated -I -S -B subprocess executing the script as __main__-like namespace
        # with read_private_file & open_directory spied to prove zero wheel opens occur before rejection.
        probe = (
            "import sys\n"
            "checkout, dep_path = sys.argv[1], sys.argv[2]\n"
            "entry = f'{checkout}/validation/v03_near_l2_diagnostic.py'\n"
            "src = open(entry, 'r', encoding='utf-8').read().rsplit('\\nif __name__ == \"__main__\":', 1)[0]\n"
            "ns = {'__name__': '__main__', '__file__': entry}\n"
            "exec(compile(src, entry, 'exec'), ns)\n"
            "opened = []\n"
            "rel_errors = []\n"
            "orig_rel = ns['_verify_geometry_wheel_path_relations']\n"
            "def spy_rel(core_wheel, deps):\n"
            "    try:\n"
            "        return orig_rel(core_wheel, deps)\n"
            "    except ValueError as err:\n"
            "        rel_errors.append(str(err))\n"
            "        raise\n"
            "ns['_verify_geometry_wheel_path_relations'] = spy_rel\n"
            "orig_load_post = ns['_load_post_auth_modules']\n"
            "def wrapped_load_post():\n"
            "    orig_load_post()\n"
            "    orig_read = ns['read_private_file']\n"
            "    orig_open = ns['open_directory']\n"
            "    def spy_read(p):\n"
            "        opened.append(('read', p))\n"
            "        return orig_read(p)\n"
            "    def spy_open(p):\n"
            "        opened.append(('open', p))\n"
            "        return orig_open(p)\n"
            "    ns['read_private_file'] = spy_read\n"
            "    ns['open_directory'] = spy_open\n"
            "ns['_load_post_auth_modules'] = wrapped_load_post\n"
            "try:\n"
            "    ns['run_formal_geometry'](dep_path, entry_file=entry)\n"
            "except ns['GeometryRuleError'] as exc:\n"
            "    assert str(exc) == 'Formal geometry failed: environment_before', str(exc)\n"
            "    assert len(rel_errors) == 1 and 'must not equal or lie inside any wheel root' in rel_errors[0], rel_errors\n"
            "    assert not any('.whl' in p or '/wheel/' in p or '/deps/' in p for _, p in opened), opened\n"
            "else:\n"
            "    raise AssertionError('Expected environment_before failure')\n"
        )
        proc = subprocess.run(
            [
                fx["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                probe,
                str(fx["checkout"]),
                str(fx["deployment_path"]),
            ],
            env=fx["env"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr

    # (2) Positive end-to-end -I -S -B CLI: wheel roots and archives share literal string prefixes
    #     (.../wroot, .../wroot_js, .../wroot_rpds, .../wroot_core.whl) with distinct path components.
    def relocate_shared_prefix(env, base):
        core = env["core"]
        deps = env["dependency_wheels"]
        new_core_root = base / "wroot"
        new_core_whl = base / "wroot_core.whl"
        shutil.move(core["root"], new_core_root)
        shutil.move(core["archive"], new_core_whl)
        core["root"] = str(new_core_root)
        core["archive"] = str(new_core_whl)
        for idx, item in enumerate(deps):
            tag = "js" if item["distribution"] == "jsonschema" else f"dep{idx}"
            new_root = base / f"wroot_{tag}"
            new_whl = base / f"wroot_{tag}_archive.whl"
            shutil.move(item["root"], new_root)
            shutil.move(item["wheel"], new_whl)
            item["root"] = str(new_root)
            item["wheel"] = str(new_whl)
        deps.sort(key=lambda item: item["root"])
        old_tail = env["import_paths"][-1]
        default_prefix = env["import_paths"][: -(1 + len(deps) + 1)]
        env["import_paths"] = [
            *default_prefix,
            core["root"],
            *[item["root"] for item in deps],
            old_tail,
        ]

    with tempfile.TemporaryDirectory(prefix="v03-geom-29c-ok-") as temp:
        fx = _build_formal_geometry_env(Path(temp), deployment_env_mutator=relocate_shared_prefix)
        proc = _run_formal_cli(fx)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout == ""
        assert proc.stderr == ""
        assert (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).is_file()


# --- DECISIONS-29D tests: dependency distribution names (exact + PEP 503) and role rules ---


def test_decisions_29d_dependency_names_and_roles_unit():
    """Unit checks for PEP 503 normalization, reserved names, exact matching, and role constraints."""
    from unittest.mock import patch

    assert diag._normalize_distribution_name("NumPy") == "numpy"
    assert diag._normalize_distribution_name("VirtualGPU") == "virtualgpu"
    assert diag._normalize_distribution_name("rpds_py") == "rpds-py"
    assert diag._normalize_distribution_name("RPDS.._--py") == "rpds-py"
    assert diag._normalize_distribution_name("num_py") == "num-py"
    assert diag._normalize_distribution_name("virtual_gpu") == "virtual-gpu"

    def make_fit_env_raw(dep_rows):
        doc = {
            "python": {
                "implementation": "cpython",
                "version": "3.12.3",
                "executable_sha256": "0" * 64,
            },
            "git": {"executable": "/usr/bin/git", "sha256": "1" * 64},
            "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
            "libraries": _synthetic_fit_libraries(),
            "openblas_version": "0.3.29",
            "threads": {"openblas": 1, "omp_num_threads_env": "1"},
            "dependency_wheels": dep_rows,
        }
        raw = canonical_json(doc)
        return raw, sha256(raw)

    def pin_row(dist, roles=()):
        return {
            "distribution": dist,
            "version": "1.0.0",
            "wheel_sha256": "a" * 64,
            "roles": list(roles),
        }

    # Positive: mixed-case / underscore names that are PEP 503 distinct and not numpy/virtualgpu.
    ok_rows = sorted(
        [
            pin_row(
                "Foo_Bar",
                [{"distribution": "Foo_Bar", "member": "foo_bar/_ext.so", "sha256": "b" * 64}],
            ),
            pin_row("num_py"),
            pin_row("virtual_gpu"),
        ],
        key=lambda row: row["distribution"],
    )
    raw, digest = make_fit_env_raw(ok_rows)
    parsed = diag._load_fit_dependency_wheel_pins(raw, digest)
    assert set(parsed) == {"Foo_Bar", "num_py", "virtual_gpu"}

    # Negative tagged pins: role distribution mismatch (including PEP 503 equivalent spelling!).
    for bad_role_dist in ("rpds_py", "other-pkg"):
        bad_raw, bad_sha = make_fit_env_raw(
            [
                pin_row(
                    "rpds-py",
                    [
                        {
                            "distribution": bad_role_dist,
                            "member": "rpds/rpds.so",
                            "sha256": "b" * 64,
                        }
                    ],
                )
            ]
        )
        with pytest.raises(ValueError, match="invalid fields"):
            diag._load_fit_dependency_wheel_pins(bad_raw, bad_sha)

    # Negative tagged pins: duplicate identical role OR duplicate member with different sha256.
    for bad_roles in (
        [
            {"distribution": "rpds-py", "member": "rpds/rpds.so", "sha256": "b" * 64},
            {"distribution": "rpds-py", "member": "rpds/rpds.so", "sha256": "b" * 64},
        ],
        [
            {"distribution": "rpds-py", "member": "rpds/rpds.so", "sha256": "b" * 64},
            {"distribution": "rpds-py", "member": "rpds/rpds.so", "sha256": "c" * 64},
        ],
    ):
        bad_raw, bad_sha = make_fit_env_raw([pin_row("rpds-py", bad_roles)])
        with pytest.raises(ValueError, match="unique members"):
            diag._load_fit_dependency_wheel_pins(bad_raw, bad_sha)

    # Negative tagged pins: PEP 503 normalized duplicates.
    for pair in (
        ("JsonSchema", "jsonschema"),
        ("rpds-py", "rpds_py"),
        ("foo-bar", "foo..__bar"),
    ):
        bad_raw, bad_sha = make_fit_env_raw(
            sorted([pin_row(pair[0]), pin_row(pair[1])], key=lambda r: r["distribution"])
        )
        with pytest.raises(ValueError, match="Duplicate PEP 503 normalized distribution"):
            diag._load_fit_dependency_wheel_pins(bad_raw, bad_sha)

    # Negative tagged pins: reserved distributions (numpy / virtualgpu in any case).
    for reserved in ("numpy", "NumPy", "NUMPY", "virtualgpu", "VirtualGPU"):
        bad_raw, bad_sha = make_fit_env_raw([pin_row(reserved)])
        with pytest.raises(ValueError, match="Reserved distribution name"):
            diag._load_fit_dependency_wheel_pins(bad_raw, bad_sha)

    # Private dependency_wheels checks reject BEFORE opening any wheel.
    with patch.object(
        diag, "read_private_file", side_effect=AssertionError("must not open wheel archive")
    ):
        # Exact duplicate distribution in private list.
        with pytest.raises(ValueError, match="must be unique"):
            diag._verify_dependency_wheels(
                [
                    {
                        "distribution": "jsonschema",
                        "wheel": "/nonexistent/a.whl",
                        "root": "/nonexistent/r1",
                    },
                    {
                        "distribution": "jsonschema",
                        "wheel": "/nonexistent/b.whl",
                        "root": "/nonexistent/r2",
                    },
                ],
                {"jsonschema": pin_row("jsonschema")},
                "/nonexistent/core",
                "/nonexistent/checkout",
            )
        # PEP 503 normalized duplicate in private list.
        with pytest.raises(ValueError, match="Duplicate PEP 503 normalized distribution"):
            diag._verify_dependency_wheels(
                [
                    {
                        "distribution": "rpds-py",
                        "wheel": "/nonexistent/a.whl",
                        "root": "/nonexistent/r1",
                    },
                    {
                        "distribution": "rpds_py",
                        "wheel": "/nonexistent/b.whl",
                        "root": "/nonexistent/r2",
                    },
                ],
                {"rpds-py": pin_row("rpds-py"), "rpds_py": pin_row("rpds_py")},
                "/nonexistent/core",
                "/nonexistent/checkout",
            )
        # Reserved distribution name in private list.
        for reserved in ("numpy", "NumPy", "virtualgpu", "VirtualGPU"):
            with pytest.raises(ValueError, match="Reserved distribution name"):
                diag._verify_dependency_wheels(
                    [
                        {
                            "distribution": reserved,
                            "wheel": "/nonexistent/a.whl",
                            "root": "/nonexistent/r1",
                        }
                    ],
                    {reserved: pin_row(reserved)},
                    "/nonexistent/core",
                    "/nonexistent/checkout",
                )
        # Exact spelling comparison between pin and private record (PEP 503 equivalent must NOT match).
        with pytest.raises(ValueError, match="distribution set differs"):
            diag._verify_dependency_wheels(
                [
                    {
                        "distribution": "rpds_py",
                        "wheel": "/nonexistent/a.whl",
                        "root": "/nonexistent/r1",
                    }
                ],
                {"rpds-py": pin_row("rpds-py")},
                "/nonexistent/core",
                "/nonexistent/checkout",
            )


@pytest.mark.parametrize(
    "case",
    [
        "role_dist_mismatch_pep503",
        "role_identical_duplicate",
        "role_same_member_diff_sha",
        "pep503_duplicate_pair",
        "reserved_numpy_mixed_case",
        "reserved_virtualgpu_mixed_case",
        "pin_private_spelling_mismatch",
    ],
)
def test_formal_geometry_decisions_29d_rejected_e2e(case):
    """End-to-end -I -S -B CLI rejects every DECISIONS-29D violation with fixed error."""
    import tempfile

    def mutate_fit(fit_doc, dep_private, deps_dir):
        rows = fit_doc["dependency_wheels"]
        rpds_row = next(r for r in rows if r["distribution"] == "rpds-py")
        if case == "role_dist_mismatch_pep503":
            rpds_row["roles"][0]["distribution"] = "rpds_py"
        elif case == "role_identical_duplicate":
            rpds_row["roles"].append(dict(rpds_row["roles"][0]))
        elif case == "role_same_member_diff_sha":
            dup = dict(rpds_row["roles"][0])
            dup["sha256"] = "f" * 64
            rpds_row["roles"].append(dup)
        elif case == "pep503_duplicate_pair":
            extra_pin, extra_priv = _build_synthetic_dependency_wheel(
                deps_dir / "rpds_dup",
                distribution="rpds_py",
                version="1.0.0",
                files={"rpds_dup/__init__.py": b"X = 1\n"},
            )
            rows.append(extra_pin)
            rows.sort(key=lambda r: r["distribution"])
            dep_private.append(extra_priv)
        elif case == "reserved_numpy_mixed_case":
            extra_pin, extra_priv = _build_synthetic_dependency_wheel(
                deps_dir / "fake_numpy",
                distribution="NumPy",
                version="1.0.0",
                files={"not_numpy/__init__.py": b"X = 1\n"},
            )
            rows.append(extra_pin)
            rows.sort(key=lambda r: r["distribution"])
            dep_private.append(extra_priv)
        elif case == "reserved_virtualgpu_mixed_case":
            extra_pin, extra_priv = _build_synthetic_dependency_wheel(
                deps_dir / "fake_vgpu",
                distribution="VirtualGPU",
                version="1.0.0",
                files={"not_vgpu/__init__.py": b"X = 1\n"},
            )
            rows.append(extra_pin)
            rows.sort(key=lambda r: r["distribution"])
            dep_private.append(extra_priv)
        elif case == "pin_private_spelling_mismatch":
            for entry in dep_private:
                if entry["distribution"] == "rpds-py":
                    entry["distribution"] = "rpds_py"

    with tempfile.TemporaryDirectory(prefix="v03-geom-29d-") as temp:
        fx = _build_formal_geometry_env(Path(temp), fit_env_mutator=mutate_fit)
        proc = _run_formal_cli(fx)
        assert proc.returncode == 1
        assert proc.stdout == ""
        assert proc.stderr == "Formal geometry failed: environment_before\n"
        assert "Traceback" not in proc.stderr
        assert temp not in proc.stderr
        assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))
        assert not (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).exists()


def test_formal_geometry_decisions_29d_allows_non_reserved_underscore_name_e2e():
    """Positive e2e: dependency named num_py (normalizes to num-py, not numpy) passes cleanly."""
    import tempfile

    def add_non_reserved_dep(fit_doc, dep_private, deps_dir):
        extra_pin, extra_priv = _build_synthetic_dependency_wheel(
            deps_dir / "num_py_pkg",
            distribution="num_py",
            version="1.0.0",
            files={"num_py_helper/__init__.py": b"OK = True\n"},
        )
        fit_doc["dependency_wheels"].append(extra_pin)
        fit_doc["dependency_wheels"].sort(key=lambda r: r["distribution"])
        dep_private.append(extra_priv)

    with tempfile.TemporaryDirectory(prefix="v03-geom-29d-ok-") as temp:
        fx = _build_formal_geometry_env(Path(temp), fit_env_mutator=add_non_reserved_dep)
        proc = _run_formal_cli(fx)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout == ""
        assert proc.stderr == ""
        assert (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).is_file()


# --- 64-bit x86_64 interpreter & closed x86_64 platform tag tests ---


def test_geometry_requires_64bit_x86_64_interpreter_and_rejects_32bit_userspace():
    """Reject 32-bit CPython userspace on 64-bit x86_64 kernel and any non-x86_64 architecture."""
    import subprocess
    import tempfile
    from unittest.mock import patch

    base_kw = {
        "py_major": 3,
        "py_minor": 12,
        "is_cpython": True,
        "plat_system": "linux",
        "glibc_version": (2, 39),
    }

    # 11's counterexample: simulated 32-bit CPython userspace on a 64-bit x86_64 Linux kernel.
    with (
        patch.object(diag.platform, "machine", return_value="x86_64"),
        patch.object(sys, "maxsize", 2**31 - 1),
    ):
        for tag in (
            "cp312-cp312-linux_x86_64",
            "cp312-cp312-manylinux_2_17_x86_64",
            "cp312-cp312-manylinux2014_x86_64",
            "cp312-abi3-linux_x86_64",
            "cp312-cp312-linux_i686",
            "py3-none-any",
            "py312-none-any",
        ):
            assert not diag._wheel_tag_compatible(tag, **base_kw), tag
        with pytest.raises(ValueError, match="64-bit x86_64 Linux interpreter"):
            diag._require_approved_x86_64_interpreter()
        with pytest.raises(ValueError, match="64-bit x86_64 Linux interpreter"):
            diag._verify_wheel_interpreter_tag(b"not-opened-before-width-check", **base_kw)

    # Generic non-x86_64 architectures (even 64-bit aarch64) are disallowed; no generic <arch>.
    for bad_arch, bad_tag in (
        ("aarch64", "cp312-cp312-linux_aarch64"),
        ("aarch64", "cp312-cp312-manylinux_2_17_aarch64"),
        ("aarch64", "py3-none-any"),
        ("i686", "cp312-cp312-linux_i686"),
        ("riscv64", "cp312-cp312-linux_riscv64"),
    ):
        assert not diag._wheel_tag_compatible(
            bad_tag, **base_kw, machine=bad_arch, maxsize=2**63 - 1
        ), (bad_arch, bad_tag)
        with pytest.raises(ValueError, match="64-bit x86_64 Linux interpreter"):
            diag._verify_wheel_interpreter_tag(
                b"not-opened", **base_kw, machine=bad_arch, maxsize=2**63 - 1
            )

    # Non-64-bit maxsize values are refused even on x86_64.
    for bad_maxsize in (2**31 - 1, 0, 2**63):
        assert not diag._wheel_tag_compatible(
            "cp312-cp312-linux_x86_64", **base_kw, machine="x86_64", maxsize=bad_maxsize
        ), bad_maxsize

    # Positive: 64-bit x86_64 Linux accepts only x86_64 and pure-Python tags.
    for ok_tag in (
        "py3-none-any",
        "py312-none-any",
        "cp312-cp312-linux_x86_64",
        "cp312-cp312-manylinux1_x86_64",
        "cp312-cp312-manylinux2010_x86_64",
        "cp312-cp312-manylinux2014_x86_64",
        "cp312-cp312-manylinux_2_5_x86_64",
        "cp312-cp312-manylinux_2_17_x86_64",
        "cp38-abi3-manylinux_2_17_x86_64",
    ):
        assert diag._wheel_tag_compatible(ok_tag, **base_kw, machine="x86_64", maxsize=2**63 - 1), (
            ok_tag
        )
    for foreign_tag in (
        "cp312-cp312-linux_aarch64",
        "cp312-cp312-linux_i686",
        "cp312-cp312-manylinux_2_17_aarch64",
    ):
        assert not diag._wheel_tag_compatible(
            foreign_tag, **base_kw, machine="x86_64", maxsize=2**63 - 1
        ), foreign_tag

    # End-to-end -I -S -B formal CLI simulation: 32-bit userspace and non-x86_64 machine
    # both fail with the exact fixed error before touching wheels or writing markers/artifacts.
    with tempfile.TemporaryDirectory(prefix="v03-geom-width-cli-") as temp:
        fx = _build_formal_geometry_env(Path(temp))
        for patch_snippet in (
            "sys.maxsize = 2**31 - 1\nplatform.machine = lambda: 'x86_64'\n",
            "platform.machine = lambda: 'aarch64'\n",
        ):
            driver = (
                "import platform, sys\n"
                "entry, dep_path = sys.argv[1], sys.argv[2]\n"
                "src = open(entry, 'r', encoding='utf-8').read().rsplit('\\nif __name__ == \"__main__\":', 1)[0]\n"
                "ns = {'__name__': '__main__', '__file__': entry}\n"
                "exec(compile(src, entry, 'exec'), ns)\n"
                + patch_snippet
                + "raise SystemExit(ns['main'](['--deployment', dep_path]))\n"
            )
            proc = subprocess.run(
                [
                    fx["interpreter"],
                    "-I",
                    "-S",
                    "-B",
                    "-c",
                    driver,
                    str(fx["entry"]),
                    str(fx["deployment_path"]),
                ],
                env=fx["env"],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 1, proc.stderr
            assert proc.stdout == ""
            assert proc.stderr == "Formal geometry failed: environment_before\n"
            assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))
            assert not (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).exists()


# --- Audit-hook zero-wheel-open ordering tests (29D private metadata & x86_64 width gate) ---


@pytest.mark.parametrize(
    "case",
    [
        "exact_duplicate",
        "pep503_collision",
        "reserved_numpy",
        "reserved_virtualgpu",
        "pin_spelling_mismatch",
    ],
)
def test_formal_geometry_decisions_29d_private_names_rejected_before_any_wheel_open_audit_hook(
    case,
):
    """Audit hook proves 29D private metadata fails with ZERO opens of core or dependency wheels."""
    import json
    import subprocess
    import tempfile

    def mutate_private(env, base):
        deps = env["dependency_wheels"]
        if case == "exact_duplicate":
            deps[1]["distribution"] = deps[0]["distribution"]
        elif case == "pep503_collision":
            deps[0]["distribution"] = "acme...tools"
            deps[1]["distribution"] = "ACME___Tools"
        elif case == "reserved_numpy":
            deps[0]["distribution"] = "NuMpY"
        elif case == "reserved_virtualgpu":
            deps[0]["distribution"] = "VirtUalGPU"
        elif case == "pin_spelling_mismatch":
            for entry in deps:
                if entry["distribution"] == "rpds-py":
                    entry["distribution"] = "rpds_py"

    with tempfile.TemporaryDirectory(prefix="v03-geom-29d-audit-") as temp:
        fx = _build_formal_geometry_env(Path(temp), deployment_env_mutator=mutate_private)
        dep_env = json.loads(fx["deployment_path"].read_bytes())["environment"]
        watched_paths = [
            dep_env["core"]["archive"],
            dep_env["core"]["root"],
            *[entry["wheel"] for entry in dep_env["dependency_wheels"]],
            *[entry["root"] for entry in dep_env["dependency_wheels"]],
        ]
        watched_names = sorted({os.path.basename(p) for p in watched_paths})
        audited_driver = (
            "import json, os, sys\n"
            "entry, dep_path, paths_json, names_json = sys.argv[1:5]\n"
            "watched_paths = set(json.loads(paths_json))\n"
            "watched_names = set(json.loads(names_json))\n"
            "opened = []\n"
            "def hook(event, args):\n"
            "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
            "        p = os.fsdecode(args[0])\n"
            "        if p in watched_paths or os.path.basename(p) in watched_names:\n"
            "            opened.append(p)\n"
            "sys.addaudithook(hook)\n"
            "sys.argv = [entry, '--deployment', dep_path]\n"
            "__file__ = entry\n"
            "src = open(entry, 'rb').read()\n"
            "rc = None\n"
            "try:\n"
            "    exec(compile(src, entry, 'exec'))\n"
            "except SystemExit as exc:\n"
            "    rc = exc.code\n"
            "assert rc == 1, f'expected rc=1, got {rc}'\n"
            "assert not opened, f'wheel opened before 29D rejection: {opened}'\n"
        )
        proc = subprocess.run(
            [
                fx["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                audited_driver,
                str(fx["entry"]),
                str(fx["deployment_path"]),
                json.dumps(watched_paths),
                json.dumps(watched_names),
            ],
            env=fx["env"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stdout == ""
        assert proc.stderr == "Formal geometry failed: environment_before\n"
        assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))
        assert not (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).exists()


def test_width_gate_rejects_before_any_wheel_open_on_all_call_paths_audit_hook():
    """Audit hook proves 64-bit x86_64 gate triggers ZERO wheel opens across public, checkout, and CLI paths."""
    import json
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-width-audit-") as temp:
        base = Path(temp)
        # (A) Public verify_geometry_core_wheel AND (B) legacy verify_diagnostic_checkout path.
        core_wheel, wheel_sha, _, _ = _build_synthetic_core_wheel(base / "wheel")
        core_archive = core_wheel["archive"]
        core_root = core_wheel["root"]
        watched_paths = [core_archive, core_root]
        watched_names = sorted({os.path.basename(p) for p in watched_paths})

        public_and_checkout_probe = (
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "from types import SimpleNamespace\n"
            "from unittest.mock import patch\n"
            "from validation import v03_near_l2_diagnostic as diag\n"
            "core_wheel = json.loads(sys.argv[1])\n"
            "wheel_sha = sys.argv[2]\n"
            "watched_paths = set(json.loads(sys.argv[3]))\n"
            "watched_names = set(json.loads(sys.argv[4]))\n"
            "opened = []\n"
            "def hook(event, args):\n"
            "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
            "        p = os.fsdecode(args[0])\n"
            "        if p in watched_paths or os.path.basename(p) in watched_names:\n"
            "            opened.append(p)\n"
            "sys.addaudithook(hook)\n"
            "fake_core = SimpleNamespace(\n"
            "    __file__=str(Path(core_wheel['root']) / 'virtualgpu/_core.cpython-312-x86_64-linux-gnu.so'),\n"
            "    build_info=lambda: {'commit': '1' * 40, 'dirty': False, 'result_class': 'formal'},\n"
            ")\n"
            "for arch, maxsz in (('x86_64', 2**31 - 1), ('aarch64', 2**63 - 1)):\n"
            "    with patch.object(diag.platform, 'machine', return_value=arch), patch.object(sys, 'maxsize', maxsz):\n"
            "        # Path A: public verify_geometry_core_wheel\n"
            "        try:\n"
            "            diag.verify_geometry_core_wheel(core_wheel, wheel_sha, fake_core, '1' * 40, lambda c, p: b'')\n"
            "        except ValueError as err:\n"
            "            assert '64-bit x86_64 Linux interpreter' in str(err), str(err)\n"
            "        else:\n"
            "            raise AssertionError('Expected width gate ValueError in verify_geometry_core_wheel')\n"
            "        # Path B: legacy verify_diagnostic_checkout calling verify_geometry_core_wheel\n"
            "        with (\n"
            "            patch.object(diag, 'published_tag_revision', return_value='1' * 40),\n"
            "            patch.object(diag, 'read_published', return_value=({'score_code_commit': '1' * 40, 'profiles': {}}, '2' * 64)),\n"
            "            patch.object(diag, 'verify_score_approval', return_value='1' * 40),\n"
            "            patch.object(diag, 'require_reviewed_code', return_value='1' * 40),\n"
            "            patch.object(diag, 'verify_prediction_profiles', return_value=None),\n"
            "        ):\n"
            "            try:\n"
            "                diag.verify_diagnostic_checkout('main', {}, '3' * 64, fake_core, core_wheel, wheel_sha)\n"
            "            except ValueError as err:\n"
            "                assert '64-bit x86_64 Linux interpreter' in str(err), str(err)\n"
            "            else:\n"
            "                raise AssertionError('Expected width gate ValueError in verify_diagnostic_checkout')\n"
            "assert not opened, f'wheel opened before width gate rejection: {opened}'\n"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(v03_plan.REPO_ROOT)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc_pub = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                public_and_checkout_probe,
                json.dumps(core_wheel),
                wheel_sha,
                json.dumps(watched_paths),
                json.dumps(watched_names),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc_pub.returncode == 0, proc_pub.stdout + proc_pub.stderr

        # (C) Formal -I -S -B CLI path under simulated 32-bit userspace also opens ZERO wheels.
        fx = _build_formal_geometry_env(base / "formal")
        dep_env = json.loads(fx["deployment_path"].read_bytes())["environment"]
        cli_paths = [
            dep_env["core"]["archive"],
            dep_env["core"]["root"],
            *[entry["wheel"] for entry in dep_env["dependency_wheels"]],
            *[entry["root"] for entry in dep_env["dependency_wheels"]],
        ]
        cli_names = sorted({os.path.basename(p) for p in cli_paths})
        cli_probe = (
            "import json, os, platform, sys\n"
            "entry, dep_path, paths_json, names_json = sys.argv[1:5]\n"
            "watched_paths = set(json.loads(paths_json))\n"
            "watched_names = set(json.loads(names_json))\n"
            "opened = []\n"
            "def hook(event, args):\n"
            "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
            "        p = os.fsdecode(args[0])\n"
            "        if p in watched_paths or os.path.basename(p) in watched_names:\n"
            "            opened.append(p)\n"
            "sys.addaudithook(hook)\n"
            "src = open(entry, 'r', encoding='utf-8').read().rsplit('\\nif __name__ == \"__main__\":', 1)[0]\n"
            "ns = {'__name__': '__main__', '__file__': entry}\n"
            "exec(compile(src, entry, 'exec'), ns)\n"
            "sys.maxsize = 2**31 - 1\n"
            "platform.machine = lambda: 'x86_64'\n"
            "rc = ns['main'](['--deployment', dep_path])\n"
            "assert rc == 1, f'expected rc=1, got {rc}'\n"
            "assert not opened, f'wheel opened before width gate rejection in CLI: {opened}'\n"
        )
        proc_cli = subprocess.run(
            [
                fx["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                cli_probe,
                str(fx["entry"]),
                str(fx["deployment_path"]),
                json.dumps(cli_paths),
                json.dumps(cli_names),
            ],
            env=fx["env"],
            capture_output=True,
            text=True,
        )
        assert proc_cli.returncode == 0, proc_cli.stdout + proc_cli.stderr
        assert proc_cli.stdout == ""
        assert proc_cli.stderr == "Formal geometry failed: environment_before\n"
        assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))
        assert not (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).exists()


# --- DECISIONS-32 tests: site-packages/dist-packages in wheel roots & PEP 508 dependency names ---


def test_decisions_32_site_packages_in_wheel_roots_unit_and_e2e():
    """DECISIONS-32 item 1: approved wheel roots may contain site-packages/dist-packages; stdlib/defaults/rest may not."""
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-d32-sp-") as temp:
        base = Path(temp)
        stdlib = base / "stdlib"
        stdlib_zip = base / "python312.zip"
        stdlib_dyn = base / "lib-dynload"
        core_sp = base / "venv" / "lib" / "python3.12" / "site-packages"
        dep_dp = base / "venv" / "lib" / "python3.12" / "dist-packages"
        dep_sp_sub = base / "other" / "site-packages" / "dep_root"
        checkout = base / "checkout"
        bad_sp = base / "unapproved" / "site-packages"
        bad_dp = base / "unapproved" / "dist-packages"
        bad_checkout = base / "site-packages" / "repo"
        for d in (
            stdlib,
            stdlib_dyn,
            core_sp,
            dep_dp,
            dep_sp_sub,
            checkout,
            bad_sp,
            bad_dp,
            bad_checkout,
        ):
            d.mkdir(parents=True)
        defaults = [str(stdlib_zip), str(stdlib), str(stdlib_dyn)]
        actual_stdlib = [str(stdlib), str(stdlib_dyn)]

        # Positive unit: core root and dependency roots with site-packages/dist-packages components pass.
        diag._verify_geometry_import_paths(
            [*defaults, str(core_sp), str(dep_dp), str(dep_sp_sub), str(checkout)],
            defaults,
            [str(core_sp), str(dep_dp), str(dep_sp_sub)],
            str(checkout),
            actual_stdlib,
        )

        # Negative unit 1: stdlib root containing site-packages or dist-packages is refused.
        for bad_root in (bad_sp, bad_dp):
            with pytest.raises(ValueError, match="StandardLibrary root may not name a package"):
                diag._verify_standard_library_roots({"roots": [str(bad_root)]}, [str(bad_root)])

        # Negative unit 2: default_sys_path containing site-packages/dist-packages is refused
        # even if the same path is also listed among wheel roots.
        for bad_default in (bad_sp, bad_dp):
            bad_defaults = [*defaults, str(bad_default)]
            with pytest.raises(ValueError, match="Default interpreter import path"):
                diag._verify_geometry_import_paths(
                    [*bad_defaults, str(core_sp), str(checkout)],
                    bad_defaults,
                    [str(bad_default), str(core_sp)],
                    str(checkout),
                    actual_stdlib,
                )

        # Negative unit 3: remaining sys.path after removing approved wheel roots cannot include
        # site-packages/dist-packages (extra unapproved path OR checkout inside site-packages).
        with pytest.raises(ValueError, match="outside approved wheel roots"):
            diag._verify_geometry_import_paths(
                [*defaults, str(core_sp), str(bad_sp), str(checkout)],
                defaults,
                [str(core_sp)],
                str(checkout),
                actual_stdlib,
            )
        with pytest.raises(ValueError, match="outside approved wheel roots"):
            diag._verify_geometry_import_paths(
                [*defaults, str(core_sp), str(bad_checkout)],
                defaults,
                [str(core_sp)],
                str(bad_checkout),
                actual_stdlib,
            )

        # Positive e2e -I -S -B CLI: core root under site-packages and dependency roots under
        # site-packages & dist-packages pass full formal geometry end-to-end.
        def move_roots_to_package_dirs(env, env_base):
            core = env["core"]
            deps = env["dependency_wheels"]
            new_core_root = env_base / "venv" / "lib" / "python3.12" / "site-packages" / "core"
            new_core_root.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(core["root"], new_core_root)
            core["root"] = str(new_core_root)

            targets = [
                env_base / "venv" / "lib" / "python3.12" / "site-packages" / "dep_js",
                env_base / "venv" / "lib" / "python3.12" / "dist-packages",
            ]
            for item, target in zip(deps, targets, strict=True):
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(item["root"], target)
                item["root"] = str(target)
            deps.sort(key=lambda item: item["root"])
            old_tail = env["import_paths"][-1]
            default_prefix = env["import_paths"][: -(1 + len(deps) + 1)]
            env["import_paths"] = [
                *default_prefix,
                core["root"],
                *[item["root"] for item in deps],
                old_tail,
            ]

        fx_ok = _build_formal_geometry_env(
            base / "e2e_ok", deployment_env_mutator=move_roots_to_package_dirs
        )
        proc_ok = _run_formal_cli(fx_ok)
        assert proc_ok.returncode == 0, proc_ok.stderr
        assert proc_ok.stdout == ""
        assert proc_ok.stderr == ""
        assert (fx_ok["out_dir"] / GEOMETRY_ARTIFACT_NAME).is_file()

        # Negative e2e -I -S -B CLI: unapproved extra site-packages directory in import_paths is refused.
        def inject_unapproved_sp(env, env_base):
            rogue = env_base / "rogue" / "site-packages"
            rogue.mkdir(parents=True, exist_ok=True)
            env["import_paths"].insert(-1, str(rogue))

        fx_bad = _build_formal_geometry_env(
            base / "e2e_bad", deployment_env_mutator=inject_unapproved_sp
        )
        proc_bad = _run_formal_cli(fx_bad)
        assert proc_bad.returncode == 1
        assert proc_bad.stdout == ""
        assert proc_bad.stderr == "Formal geometry failed: environment_before\n"
        assert not list(fx_bad["out_dir"].glob(".v03-geometry-*.started.json"))
        assert not (fx_bad["out_dir"] / GEOMETRY_ARTIFACT_NAME).exists()


def test_decisions_32_pep508_dependency_names_unit_and_e2e():
    """DECISIONS-32 item 2: dependency names must match ASCII PEP 508 pattern in both pin and private records."""
    import json
    import subprocess
    import tempfile

    valid_names = ("a", "0", "A9", "jsonschema", "rpds-py", "Acme_Tools.2", "x--y..z__1")
    invalid_names = (
        "",
        "   ",
        " jsonschema",
        "jsonschema ",
        "foo bar",
        "foo\n",
        "-",
        "_",
        ".",
        "-foo",
        "foo-",
        "_foo",
        "foo_",
        ".foo",
        "foo.",
        "foo/bar",
        "foo@1",
        "n\u00e4me",
        123,
    )

    for name in valid_names:
        assert diag._is_valid_pep508_distribution_name(name), name
    for bad in invalid_names:
        assert not diag._is_valid_pep508_distribution_name(bad), repr(bad)

    def make_fit_env_raw(dep_rows):
        doc = {
            "python": {
                "implementation": "cpython",
                "version": "3.12.3",
                "executable_sha256": "0" * 64,
            },
            "git": {"executable": "/usr/bin/git", "sha256": "1" * 64},
            "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
            "libraries": _synthetic_fit_libraries(),
            "openblas_version": "0.3.29",
            "threads": {"openblas": 1, "omp_num_threads_env": "1"},
            "dependency_wheels": dep_rows,
        }
        raw = canonical_json(doc)
        return raw, sha256(raw)

    def pin_row(dist):
        return {
            "distribution": dist,
            "version": "1.0.0",
            "wheel_sha256": "a" * 64,
            "roles": [],
        }

    # Positive unit: all valid PEP 508 names accepted in both pin and private metadata.
    ok_pins_raw, ok_pins_sha = make_fit_env_raw(
        sorted([pin_row(name) for name in valid_names], key=lambda r: r["distribution"])
    )
    parsed = diag._load_fit_dependency_wheel_pins(ok_pins_raw, ok_pins_sha)
    assert set(parsed) == set(valid_names)
    diag._verify_dependency_wheel_metadata(
        [
            {
                "distribution": name,
                "wheel": f"/nonexistent/w_{idx}.whl",
                "root": f"/nonexistent/r_{idx:02d}",
            }
            for idx, name in enumerate(valid_names)
        ],
        parsed,
        "/nonexistent/core",
        "/nonexistent/checkout",
    )

    # Negative unit: every invalid PEP 508 name rejected in both tagged pins AND private metadata.
    for bad in invalid_names:
        bad_raw, bad_sha = make_fit_env_raw([pin_row(bad)])
        with pytest.raises(ValueError, match="invalid distribution"):
            diag._load_fit_dependency_wheel_pins(bad_raw, bad_sha)
        with pytest.raises(ValueError, match="invalid distribution"):
            diag._verify_dependency_wheel_metadata(
                [
                    {
                        "distribution": bad,
                        "wheel": "/nonexistent/w.whl",
                        "root": "/nonexistent/r",
                    }
                ],
                {bad: pin_row(bad)} if isinstance(bad, str) else {},
                "/nonexistent/core",
                "/nonexistent/checkout",
            )

    # Positive e2e -I -S -B CLI: single-char 'a' and dotted 'acme.tools-2' pass full formal geometry.
    def add_valid_pep508_deps(fit_doc, dep_private, deps_dir):
        for dist, pkg_dir in (("a", "pkg_a"), ("acme.tools-2", "acme_tools_2")):
            extra_pin, extra_priv = _build_synthetic_dependency_wheel(
                deps_dir / pkg_dir,
                distribution=dist,
                version="1.0.0",
                files={f"{pkg_dir}/__init__.py": b"OK = 1\n"},
            )
            fit_doc["dependency_wheels"].append(extra_pin)
            dep_private.append(extra_priv)
        fit_doc["dependency_wheels"].sort(key=lambda r: r["distribution"])

    with tempfile.TemporaryDirectory(prefix="v03-geom-d32-508-") as temp:
        base = Path(temp)
        fx_ok = _build_formal_geometry_env(base / "ok", fit_env_mutator=add_valid_pep508_deps)
        proc_ok = _run_formal_cli(fx_ok)
        assert proc_ok.returncode == 0, proc_ok.stderr
        assert proc_ok.stdout == ""
        assert proc_ok.stderr == ""
        assert (fx_ok["out_dir"] / GEOMETRY_ARTIFACT_NAME).is_file()

        # Negative e2e -I -S -B CLI with audit hook: invalid PEP 508 names in pin OR private record
        # fail with environment_before and ZERO wheel opens.
        def _assert_zero_open_refusal(fx):
            dep_env = json.loads(fx["deployment_path"].read_bytes())["environment"]
            watched_paths = [
                dep_env["core"]["archive"],
                dep_env["core"]["root"],
                *[entry["wheel"] for entry in dep_env["dependency_wheels"]],
                *[entry["root"] for entry in dep_env["dependency_wheels"]],
            ]
            watched_names = sorted({os.path.basename(p) for p in watched_paths})
            driver = (
                "import json, os, sys\n"
                "entry, dep_path, paths_json, names_json = sys.argv[1:5]\n"
                "watched_paths = set(json.loads(paths_json))\n"
                "watched_names = set(json.loads(names_json))\n"
                "opened = []\n"
                "def hook(event, args):\n"
                "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
                "        p = os.fsdecode(args[0])\n"
                "        if p in watched_paths or os.path.basename(p) in watched_names:\n"
                "            opened.append(p)\n"
                "sys.addaudithook(hook)\n"
                "sys.argv = [entry, '--deployment', dep_path]\n"
                "__file__ = entry\n"
                "rc = None\n"
                "try:\n"
                "    exec(compile(open(entry, 'rb').read(), entry, 'exec'))\n"
                "except SystemExit as exc:\n"
                "    rc = exc.code\n"
                "assert rc == 1, f'expected rc=1, got {rc}'\n"
                "assert not opened, f'wheel opened before PEP 508 refusal: {opened}'\n"
            )
            proc = subprocess.run(
                [
                    fx["interpreter"],
                    "-I",
                    "-S",
                    "-B",
                    "-c",
                    driver,
                    str(fx["entry"]),
                    str(fx["deployment_path"]),
                    json.dumps(watched_paths),
                    json.dumps(watched_names),
                ],
                env=fx["env"],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert proc.stdout == ""
            assert proc.stderr == "Formal geometry failed: environment_before\n"
            assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))
            assert not (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).exists()

        for idx, bad_pin_name in enumerate(("-bad", "foo bar")):

            def mutate_pin(fit_doc, dep_private, deps_dir, bad_name=bad_pin_name):
                fit_doc["dependency_wheels"][0]["distribution"] = bad_name
                fit_doc["dependency_wheels"].sort(key=lambda r: r["distribution"])

            fx_pin = _build_formal_geometry_env(base / f"bad_pin_{idx}", fit_env_mutator=mutate_pin)
            _assert_zero_open_refusal(fx_pin)

        for idx, bad_priv_name in enumerate(("bad-", " jsonschema", "n\u00e4me")):

            def mutate_priv(env, env_base, bad_name=bad_priv_name):
                env["dependency_wheels"][0]["distribution"] = bad_name

            fx_priv = _build_formal_geometry_env(
                base / f"bad_priv_{idx}", deployment_env_mutator=mutate_priv
            )
            _assert_zero_open_refusal(fx_priv)


def test_decisions_32_fit_expectation_required_library_roles_unit_and_e2e():
    """DECISIONS-32 item 2: geometry requires libm, numpy_core, numpy_linalg, openblas in tagged fit expectation."""
    import json
    import subprocess
    import tempfile

    def make_raw(libraries):
        doc = {
            "python": {
                "implementation": "cpython",
                "version": "3.12.3",
                "executable_sha256": "0" * 64,
            },
            "git": {"executable": "/usr/bin/git", "sha256": "1" * 64},
            "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
            "libraries": libraries,
            "openblas_version": "0.3.29",
            "threads": {"openblas": 1, "omp_num_threads_env": "1"},
            "dependency_wheels": [],
        }
        raw = canonical_json(doc)
        return raw, sha256(raw)

    # Positive unit: exact 4 required roles, and 4 required + valid extra numpy role.
    base_libs = _synthetic_fit_libraries()
    raw_ok, sha_ok = make_raw(base_libs)
    assert diag._load_fit_dependency_wheel_pins(raw_ok, sha_ok) == {}
    extra_libs = {
        **base_libs,
        "numpy_random": {
            "distribution": "numpy",
            "member": "numpy/random/_common.cpython-312-x86_64-linux-gnu.so",
            "sha256": "6" * 64,
        },
    }
    raw_extra, sha_extra = make_raw(extra_libs)
    assert diag._load_fit_dependency_wheel_pins(raw_extra, sha_extra) == {}

    # Negative unit: libm-only (11's counterexample), missing any single required role, bad types/digests/members.
    missing_cases = [
        {"libm": "2" * 64},
        {k: v for k, v in base_libs.items() if k != "libm"},
        {k: v for k, v in base_libs.items() if k != "numpy_core"},
        {k: v for k, v in base_libs.items() if k != "numpy_linalg"},
        {k: v for k, v in base_libs.items() if k != "openblas"},
        ["libm", "numpy_core", "numpy_linalg", "openblas"],
        {**base_libs, "libm": "not-a-digest"},
    ]
    for bad_libs in missing_cases:
        raw_bad, sha_bad = make_raw(bad_libs)
        with pytest.raises(
            ValueError, match="must declare libm, numpy_core, numpy_linalg, and openblas"
        ):
            diag._load_fit_dependency_wheel_pins(raw_bad, sha_bad)

    bad_role_cases = [
        {**base_libs, "openblas": "5" * 64},
        {
            **base_libs,
            "openblas": {
                "distribution": "scipy",
                "member": "numpy.libs/libscipy_openblas64_-synthetic.so",
                "sha256": "5" * 64,
            },
        },
        {
            **base_libs,
            "numpy_core": {
                "distribution": "numpy",
                "member": "numpy/_core/_multiarray_umath.so",
                "sha256": "bad-sha",
            },
        },
        {
            **base_libs,
            "numpy_linalg": {
                "distribution": "numpy",
                "member": "../escape.so",
                "sha256": "4" * 64,
            },
        },
        {
            **base_libs,
            "numpy_core": {
                "distribution": "numpy",
                "member": "numpy/_core/_multiarray_umath.so",
                "sha256": "3" * 64,
                "extra": "nope",
            },
        },
    ]
    for bad_libs in bad_role_cases:
        raw_bad, sha_bad = make_raw(bad_libs)
        with pytest.raises(ValueError):
            diag._load_fit_dependency_wheel_pins(raw_bad, sha_bad)

    # End-to-end -I -S -B CLI with audit hook: 11's libm-only counterexample and each missing required
    # library role fail with environment_before and ZERO wheel opens (no marker, no artifact).
    with tempfile.TemporaryDirectory(prefix="v03-geom-d32-libs-") as temp:
        base = Path(temp)
        for label, bad_libs in (
            ("libm_only", {"libm": "2" * 64}),
            ("missing_openblas", {k: v for k, v in base_libs.items() if k != "openblas"}),
            ("missing_numpy_core", {k: v for k, v in base_libs.items() if k != "numpy_core"}),
            ("missing_numpy_linalg", {k: v for k, v in base_libs.items() if k != "numpy_linalg"}),
        ):

            def mutate_libs(fit_doc, dep_private, deps_dir, libs=bad_libs):
                fit_doc["libraries"] = libs

            fx = _build_formal_geometry_env(base / label, fit_env_mutator=mutate_libs)
            dep_env = json.loads(fx["deployment_path"].read_bytes())["environment"]
            watched_paths = [
                dep_env["core"]["archive"],
                dep_env["core"]["root"],
                *[entry["wheel"] for entry in dep_env["dependency_wheels"]],
                *[entry["root"] for entry in dep_env["dependency_wheels"]],
            ]
            watched_names = sorted({os.path.basename(p) for p in watched_paths})
            driver = (
                "import json, os, sys\n"
                "entry, dep_path, paths_json, names_json = sys.argv[1:5]\n"
                "watched_paths = set(json.loads(paths_json))\n"
                "watched_names = set(json.loads(names_json))\n"
                "opened = []\n"
                "def hook(event, args):\n"
                "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
                "        p = os.fsdecode(args[0])\n"
                "        if p in watched_paths or os.path.basename(p) in watched_names:\n"
                "            opened.append(p)\n"
                "sys.addaudithook(hook)\n"
                "sys.argv = [entry, '--deployment', dep_path]\n"
                "__file__ = entry\n"
                "rc = None\n"
                "try:\n"
                "    exec(compile(open(entry, 'rb').read(), entry, 'exec'))\n"
                "except SystemExit as exc:\n"
                "    rc = exc.code\n"
                "assert rc == 1, f'expected rc=1, got {rc}'\n"
                "assert not opened, f'wheel opened before libraries refusal: {opened}'\n"
            )
            proc = subprocess.run(
                [
                    fx["interpreter"],
                    "-I",
                    "-S",
                    "-B",
                    "-c",
                    driver,
                    str(fx["entry"]),
                    str(fx["deployment_path"]),
                    json.dumps(watched_paths),
                    json.dumps(watched_names),
                ],
                env=fx["env"],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert proc.stdout == ""
            assert proc.stderr == "Formal geometry failed: environment_before\n"
            assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))
            assert not (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).exists()

        # Positive e2e -I -S -B CLI with all 4 required roles + valid extra role succeeds cleanly.
        def add_extra_lib_role(fit_doc, dep_private, deps_dir):
            fit_doc["libraries"] = extra_libs

        fx_ok = _build_formal_geometry_env(base / "ok_extra", fit_env_mutator=add_extra_lib_role)
        proc_ok = _run_formal_cli(fx_ok)
        assert proc_ok.returncode == 0, proc_ok.stderr
        assert proc_ok.stdout == ""
        assert proc_ok.stderr == ""
        assert (fx_ok["out_dir"] / GEOMETRY_ARTIFACT_NAME).is_file()


def test_decisions_34_fit_libraries_role_names_and_member_parity():
    """DECISIONS-34: role-name regex ^[a-z][a-z0-9_]*$ and producer-identical wheel member rules."""
    import json
    import subprocess
    import tempfile

    def make_raw(libraries):
        doc = {
            "python": {
                "implementation": "cpython",
                "version": "3.12.3",
                "executable_sha256": "0" * 64,
            },
            "git": {"executable": "/usr/bin/git", "sha256": "1" * 64},
            "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
            "libraries": libraries,
            "openblas_version": "0.3.29",
            "threads": {"openblas": 1, "omp_num_threads_env": "1"},
            "dependency_wheels": [],
        }
        raw = canonical_json(doc)
        return raw, sha256(raw)

    base_libs = _synthetic_fit_libraries()
    valid_pin = {
        "distribution": "numpy",
        "member": "numpy/random/_common.cpython-312-x86_64-linux-gnu.so",
        "sha256": "6" * 64,
    }

    # Positive role names, non-shadowing prefixes, and DECISIONS-38 producer edge cases.
    for ok_role in ("a", "lib_2", "numpy_random_2"):
        raw_ok, sha_ok = make_raw({**base_libs, ok_role: valid_pin})
        assert diag._load_fit_dependency_wheel_pins(raw_ok, sha_ok) == {}
    for ok_member in (
        "validation_helper/openblas.so",
        "numpy/sitecustomize.so",
        "numpy/.pth",
        "sitecustomize_helper/lib.so",
        "usercustomize_helper/lib.so",
    ):
        ok_libs = {
            **base_libs,
            "extra_role": {
                "distribution": "numpy",
                "member": ok_member,
                "sha256": "6" * 64,
            },
        }
        raw_ns, sha_ns = make_raw(ok_libs)
        assert diag._load_fit_dependency_wheel_pins(raw_ns, sha_ns) == {}

    # Negative role names (DECISIONS-34 item 1).
    for bad_role in (
        "",
        "_bad",
        "1bad",
        "Bad",
        "bad-name",
        "bad.name",
        "bad name",
        "bad\n",
        "\u00e9",
    ):
        raw_bad, sha_bad = make_raw({**base_libs, bad_role: valid_pin})
        with pytest.raises(ValueError, match="library role name is invalid"):
            diag._load_fit_dependency_wheel_pins(raw_bad, sha_bad)

    # Negative distributions (DECISIONS-34 item 3: exact "numpy", no case folding).
    for bad_dist in ("other", "NumPy", "NUMPY", ""):
        libs = {
            **base_libs,
            "openblas": {
                "distribution": bad_dist,
                "member": "numpy.libs/libscipy_openblas64_-synthetic.so",
                "sha256": "5" * 64,
            },
        }
        raw_bad, sha_bad = make_raw(libs)
        with pytest.raises(ValueError, match="library role is invalid"):
            diag._load_fit_dependency_wheel_pins(raw_bad, sha_bad)

    # Negative members (DECISIONS-34 & DECISIONS-38: producer _wheel_member + top-level validation/startup).
    for bad_member in (
        "validation/openblas.so",
        "validation.openblas.so",
        "validation.py",
        "validation",
        "sitecustomize",
        "sitecustomize.py",
        "sitecustomize.so",
        "sitecustomize/__init__.py",
        "usercustomize",
        "usercustomize.py",
        "usercustomize.so",
        "usercustomize/__init__.py",
        "numpy/startup.pth",
        "numpy.data/openblas.so",
        "__pycache__/openblas.pyc",
        "direct_url.json",
        "__editable__/openblas.so",
        "../escape.so",
        "/abs/openblas.so",
    ):
        libs = {
            **base_libs,
            "openblas": {
                "distribution": "numpy",
                "member": bad_member,
                "sha256": "5" * 64,
            },
        }
        raw_bad, sha_bad = make_raw(libs)
        with pytest.raises(ValueError):
            diag._load_fit_dependency_wheel_pins(raw_bad, sha_bad)

    # End-to-end -I -S -B CLI with audit hook for 11's counterexamples: empty role name,
    # invalid role name, validation/openblas.so, and validation.openblas.so -> environment_before,
    # ZERO wheel opens, no marker, no artifact.
    e2e_cases = (
        ("empty_role", {**base_libs, "": valid_pin}),
        ("upper_role", {**base_libs, "BadRole": valid_pin}),
        (
            "validation_pkg_member",
            {
                **base_libs,
                "openblas": {
                    "distribution": "numpy",
                    "member": "validation/openblas.so",
                    "sha256": "5" * 64,
                },
            },
        ),
        (
            "validation_mod_member",
            {
                **base_libs,
                "openblas": {
                    "distribution": "numpy",
                    "member": "validation.openblas.so",
                    "sha256": "5" * 64,
                },
            },
        ),
        (
            "sitecustomize_so_member",
            {
                **base_libs,
                "openblas": {
                    "distribution": "numpy",
                    "member": "sitecustomize.so",
                    "sha256": "5" * 64,
                },
            },
        ),
        (
            "usercustomize_pkg_member",
            {
                **base_libs,
                "openblas": {
                    "distribution": "numpy",
                    "member": "usercustomize/__init__.py",
                    "sha256": "5" * 64,
                },
            },
        ),
    )
    with tempfile.TemporaryDirectory(prefix="v03-geom-d34-libs-") as temp:
        base = Path(temp)
        for label, bad_libs in e2e_cases:

            def mutate_libs(fit_doc, dep_private, deps_dir, libs=bad_libs):
                fit_doc["libraries"] = libs

            fx = _build_formal_geometry_env(base / label, fit_env_mutator=mutate_libs)
            dep_env = json.loads(fx["deployment_path"].read_bytes())["environment"]
            watched_paths = [
                dep_env["core"]["archive"],
                dep_env["core"]["root"],
                *[entry["wheel"] for entry in dep_env["dependency_wheels"]],
                *[entry["root"] for entry in dep_env["dependency_wheels"]],
            ]
            watched_names = sorted({os.path.basename(p) for p in watched_paths})
            driver = (
                "import json, os, sys\n"
                "entry, dep_path, paths_json, names_json = sys.argv[1:5]\n"
                "watched_paths = set(json.loads(paths_json))\n"
                "watched_names = set(json.loads(names_json))\n"
                "opened = []\n"
                "def hook(event, args):\n"
                "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
                "        p = os.fsdecode(args[0])\n"
                "        if p in watched_paths or os.path.basename(p) in watched_names:\n"
                "            opened.append(p)\n"
                "sys.addaudithook(hook)\n"
                "sys.argv = [entry, '--deployment', dep_path]\n"
                "__file__ = entry\n"
                "rc = None\n"
                "try:\n"
                "    exec(compile(open(entry, 'rb').read(), entry, 'exec'))\n"
                "except SystemExit as exc:\n"
                "    rc = exc.code\n"
                "assert rc == 1, f'expected rc=1, got {rc}'\n"
                "assert not opened, f'wheel opened before DECISIONS-34 refusal: {opened}'\n"
            )
            proc = subprocess.run(
                [
                    fx["interpreter"],
                    "-I",
                    "-S",
                    "-B",
                    "-c",
                    driver,
                    str(fx["entry"]),
                    str(fx["deployment_path"]),
                    json.dumps(watched_paths),
                    json.dumps(watched_names),
                ],
                env=fx["env"],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert proc.stdout == ""
            assert proc.stderr == "Formal geometry failed: environment_before\n"
            assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))
            assert not (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).exists()


def test_decisions_33_validation_shadowing_and_system_exit_refusal():
    """DECISIONS-33 & DECISIONS-33A: pre-auth module shadow checks (marker-file proofs per suffix family) and early SIGINT."""
    import ast
    import importlib.machinery
    import py_compile
    import subprocess
    import tempfile

    ext_suffix = importlib.machinery.EXTENSION_SUFFIXES[0]

    # --- DECISIONS-33A item 2: AST check that ONLY os and signal precede early SIGINT install ---
    entry_path = Path(diag.__file__)
    tree = ast.parse(entry_path.read_text(encoding="utf-8"))
    seen_imports = []
    found_early_sigint = False
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, ast.Import):
            seen_imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            seen_imports.append(node.module or "")
        elif isinstance(node, ast.FunctionDef) and node.name == "_early_sigint_handler":
            continue
        elif isinstance(node, ast.If):
            if (
                isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name)
                and node.test.left.id == "__name__"
            ):
                found_early_sigint = True
                break
    assert found_early_sigint, "Missing early if __name__ == '__main__' SIGINT handler install"
    assert seen_imports == ["_signal", "posix"], seen_imports
    assert all(name in sys.builtin_module_names for name in seen_imports), seen_imports

    with tempfile.TemporaryDirectory(prefix="v03-geom-d33-") as temp:
        base = Path(temp)

        # Unit check on validation/ and every pre-authorization repository module.
        clean_dir = base / "unit_clean"
        (clean_dir / "validation").mkdir(parents=True)
        for mod_name in diag._PRE_AUTH_REPO_MODULE_NAMES:
            (clean_dir / "validation" / f"{mod_name}.py").write_bytes(b"# ok\n")
        diag._reject_validation_shadowing(str(clean_dir))
        for unit_shadow in (
            "validation.py",
            "validation/__init__.py",
            "validation/__init__.pyc",
            f"validation/__init__{ext_suffix}",
        ):
            shadow_path = clean_dir / unit_shadow
            shadow_path.write_bytes(b"")
            with pytest.raises(ValueError, match="validation package shadowing entry"):
                diag._reject_validation_shadowing(str(clean_dir))
            shadow_path.unlink()

        for mod_name in diag._PRE_AUTH_REPO_MODULE_NAMES:
            py_file = clean_dir / "validation" / f"{mod_name}.py"
            saved = py_file.read_bytes()
            py_file.unlink()
            with pytest.raises(FileNotFoundError):
                diag._reject_validation_shadowing(str(clean_dir))
            real_target = base / f"real_{mod_name}.py"
            real_target.write_bytes(saved)
            py_file.symlink_to(real_target)
            with pytest.raises(ValueError, match="not a regular file"):
                diag._reject_validation_shadowing(str(clean_dir))
            py_file.unlink()
            py_file.write_bytes(saved)
            pkg_dir = clean_dir / "validation" / mod_name
            pkg_dir.mkdir()
            with pytest.raises(ValueError, match="pre-authorization module shadowing entry"):
                diag._reject_validation_shadowing(str(clean_dir))
            pkg_dir.rmdir()
            for suf in (".pyc", ext_suffix):
                extra = clean_dir / "validation" / f"{mod_name}{suf}"
                extra.write_bytes(b"")
                with pytest.raises(ValueError, match="pre-authorization module shadowing entry"):
                    diag._reject_validation_shadowing(str(clean_dir))
                extra.unlink()

        sym_dir = base / "unit_sym_val"
        real_val = base / "real_val_target"
        sym_dir.mkdir()
        real_val.mkdir()
        (sym_dir / "validation").symlink_to(real_val)
        with pytest.raises(ValueError, match="validation directory must be a real directory"):
            diag._reject_validation_shadowing(str(sym_dir))

        # Positive e2e -I -S -B control succeeds when no shadowing entry exists.
        fx_clean = _build_formal_geometry_env(base / "clean_e2e")
        proc_clean = _run_formal_cli(fx_clean)
        assert proc_clean.returncode == 0, proc_clean.stderr
        assert (fx_clean["out_dir"] / GEOMETRY_ARTIFACT_NAME).is_file()

        def _compile_marker_pyc(marker_path: Path, dst_pyc: Path) -> None:
            src_file = base / f"_src_{dst_pyc.name}.py"
            src_file.write_text(
                f"from pathlib import Path\nPath({str(marker_path)!r}).write_text('RAN')\n",
                encoding="utf-8",
            )
            py_compile.compile(str(src_file), cfile=str(dst_pyc), doraise=True)

        # DECISIONS-33A item 3: real -I -S -B tests where planted files write a marker file
        # (NOT sys.exit(0)), covering every suffix family for validation and pre-auth repo modules.
        shadow_cases = (
            ("validation_py_marker", "validation.py", "py_marker"),
            ("validation_init_py_marker", "validation/__init__.py", "py_marker"),
            ("validation_pyc_marker", "validation.pyc", "pyc_marker"),
            ("validation_init_pyc_marker", "validation/__init__.pyc", "pyc_marker"),
            ("validation_ext_so", f"validation{ext_suffix}", "ext_so"),
            ("validation_init_ext_so", f"validation/__init__{ext_suffix}", "ext_so"),
            ("validation_py_symlink_marker", "validation.py", "symlink_marker"),
            ("validation_py_dangling_link", "validation.py", "dangling_link"),
            ("preauth_pkg_approvals", "validation/v03_approvals/__init__.py", "pkg_marker"),
            ("preauth_pkg_artifacts", "validation/v03_artifacts/__init__.py", "pkg_marker"),
            ("preauth_pkg_holdout", "validation/holdout/__init__.py", "pkg_marker"),
            ("preauth_pkg_score_code", "validation/v03_score_code/__init__.py", "pkg_marker"),
            ("preauth_pyc_approvals", "validation/v03_approvals.pyc", "pyc_marker"),
            ("preauth_ext_approvals", f"validation/v03_approvals{ext_suffix}", "ext_so"),
            ("preauth_symlink_approvals", "validation/v03_approvals.py", "replace_symlink_marker"),
            ("preauth_dangling_ext", f"validation/v03_artifacts{ext_suffix}", "dangling_link"),
        )
        for label, rel_path, kind in shadow_cases:
            fx = _build_formal_geometry_env(base / label)
            marker_file = base / f"marker-{label}.txt"
            marker_py = (
                f"from pathlib import Path\nPath({str(marker_file)!r}).write_text('SHADOW_RAN')\n"
            ).encode()
            target = fx["checkout"] / rel_path
            if kind == "py_marker":
                target.write_bytes(marker_py)
            elif kind == "pkg_marker":
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(marker_py)
            elif kind == "pyc_marker":
                _compile_marker_pyc(marker_file, target)
            elif kind == "ext_so":
                target.write_bytes(b"\x7fELF")
            elif kind == "symlink_marker":
                ext_target = base / f"ext-{label}.py"
                ext_target.write_bytes(marker_py)
                target.symlink_to(ext_target)
            elif kind == "replace_symlink_marker":
                ext_target = base / f"ext-{label}.py"
                ext_target.write_bytes(marker_py)
                target.unlink()
                target.symlink_to(ext_target)
            elif kind == "dangling_link":
                target.symlink_to(base / f"nonexistent-{label}")

            proc = _run_formal_cli(fx)
            assert proc.returncode == 1, (label, proc.returncode, proc.stdout, proc.stderr)
            assert proc.stdout == ""
            assert proc.stderr == "Formal geometry failed: bootstrap\n"
            assert not marker_file.exists(), f"{label}: planted file executed!"
            assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))
            assert not (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).exists()

            if label in (
                "validation_py_marker",
                "validation_init_py_marker",
                "preauth_pkg_approvals",
            ):
                driver = (
                    "import os, sys\n"
                    "entry, dep_path, forbidden = sys.argv[1:4]\n"
                    "opened = []\n"
                    "def hook(event, args):\n"
                    "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
                    "        if os.fsdecode(args[0]) == forbidden:\n"
                    "            opened.append(os.fsdecode(args[0]))\n"
                    "sys.addaudithook(hook)\n"
                    "sys.argv = [entry, '--deployment', dep_path]\n"
                    "__file__ = entry\n"
                    "rc = None\n"
                    "try:\n"
                    "    exec(compile(open(entry, 'rb').read(), entry, 'exec'))\n"
                    "except SystemExit as exc:\n"
                    "    rc = exc.code\n"
                    "assert rc == 1, f'expected rc=1, got {rc}'\n"
                    "assert not opened, f'shadowing file was opened: {opened}'\n"
                )
                hook_proc = subprocess.run(
                    [
                        fx["interpreter"],
                        "-I",
                        "-S",
                        "-B",
                        "-c",
                        driver,
                        str(fx["entry"]),
                        str(fx["deployment_path"]),
                        str(target),
                    ],
                    env=fx["env"],
                    capture_output=True,
                    text=True,
                )
                assert hook_proc.returncode == 0, hook_proc.stdout + hook_proc.stderr
                assert hook_proc.stdout == ""
                assert hook_proc.stderr == "Formal geometry failed: bootstrap\n"
                assert not marker_file.exists()

        # --- DECISIONS-33A item 2: real -I -S -B early SIGINT exits 130 with empty output,
        # and main() restores signal.default_int_handler at its start ---
        early_sigint_driver = (
            "import _signal, posix, sys\n"
            "entry = sys.argv[1]\n"
            "src = open(entry, 'rb').read().decode('utf-8')\n"
            "prefix = src.split('import argparse')[0]\n"
            "before = set(sys.modules)\n"
            "ns = {'__name__': '__main__', '__file__': entry}\n"
            "exec(compile(prefix, entry, 'exec'), ns)\n"
            "loaded = set(sys.modules) - before\n"
            "assert not loaded, f'early SIGINT prefix imported extra modules: {sorted(loaded)}'\n"
            "for forbidden in ('signal', 'enum', 'functools', 'collections'):\n"
            "    assert forbidden not in sys.modules, forbidden\n"
            "assert _signal.getsignal(_signal.SIGINT) is ns['_early_sigint_handler']\n"
            "posix.kill(posix.getpid(), _signal.SIGINT)\n"
        )
        p_early = subprocess.run(
            [
                fx_clean["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                early_sigint_driver,
                str(fx_clean["entry"]),
            ],
            env=fx_clean["env"],
            capture_output=True,
            text=True,
        )
        assert p_early.returncode == 130, (p_early.returncode, p_early.stdout, p_early.stderr)
        assert p_early.stdout == ""
        assert p_early.stderr == ""

        restore_driver = (
            "import signal, sys, types\n"
            "entry, dep_path = sys.argv[1:3]\n"
            "mod = types.ModuleType('__main__')\n"
            "mod.__file__ = entry\n"
            "sys.modules['__main__'] = mod\n"
            "src = open(entry, 'rb').read().decode('utf-8').rsplit('\\nif __name__ == \"__main__\":', 1)[0]\n"
            "exec(compile(src, entry, 'exec'), mod.__dict__)\n"
            "assert signal.getsignal(signal.SIGINT) is mod._early_sigint_handler\n"
            "seen = []\n"
            "def fake_run(*a, **kw):\n"
            "    seen.append(signal.getsignal(signal.SIGINT) is signal.default_int_handler)\n"
            "mod.run_formal_geometry = fake_run\n"
            "rc = mod.main(['--deployment', dep_path])\n"
            "assert rc == 0 and seen == [True], (rc, seen)\n"
        )
        p_restore = subprocess.run(
            [
                fx_clean["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                restore_driver,
                str(fx_clean["entry"]),
                str(fx_clean["deployment_path"]),
            ],
            env=fx_clean["env"],
            capture_output=True,
            text=True,
        )
        assert p_restore.returncode == 0, p_restore.stdout + p_restore.stderr
        assert p_restore.stdout == ""
        assert p_restore.stderr == ""


def test_decisions_36_geometry_wheel_outside_checkout_cli_strictness_and_output_boundary():
    """DECISIONS-36 items 2-4 in geometry: wheel outside checkout (zero wheel opens), strict CLI, and fd 1/2 output boundary."""
    import subprocess
    import tempfile

    # Unit check on lexical component-wise _check_wheel_paths_outside_checkout.
    diag._check_wheel_paths_outside_checkout(
        "/opt/work/checkout",
        ["/opt/work/checkout-wheels/core.whl"],
        ["/opt/work/checkout-wheels/core-root"],
    )
    for bad_archives, bad_roots in (
        (["/opt/work/checkout/core.whl"], ["/opt/wheels/core-root"]),
        (["/opt/wheels/core.whl"], ["/opt/work/checkout/vendor/core-root"]),
        (["/opt/wheels/core.whl"], ["/opt/work/checkout"]),
        (["/opt/wheels/core.whl"], ["/opt/work"]),
    ):
        with pytest.raises(ValueError, match="outside the checkout"):
            diag._check_wheel_paths_outside_checkout("/opt/work/checkout", bad_archives, bad_roots)
    with pytest.raises(ValueError, match="outside the checkout"):
        diag._verify_geometry_wheel_paths_outside_checkout(
            {
                "distribution": "virtualgpu",
                "version": "0.24.0",
                "archive": "/opt/work/checkout/core.whl",
                "root": "/opt/wheels/core-root",
                "modules": [["virtualgpu._core", "virtualgpu/_core.py"]],
            },
            [],
            "/opt/work/checkout",
        )

    with tempfile.TemporaryDirectory(prefix="v03-geom-d36-") as temp:
        base = Path(temp)

        # --- Item 2 real -I -S -B: wheel root or archive inside checkout refused with ZERO wheel opens ---
        def run_zero_wheel_open(fx):
            driver = (
                "import os, sys\n"
                "entry, dep_path = sys.argv[1:3]\n"
                "opened = []\n"
                "def hook(event, args):\n"
                "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
                "        p = os.fsdecode(args[0])\n"
                "        bn = os.path.basename(p)\n"
                "        if p.endswith('.whl') or 'wheel' in bn or bn == 'v03-score-approval-attempt-2.json':\n"
                "            opened.append(p)\n"
                "sys.addaudithook(hook)\n"
                "sys.argv = [entry, '--deployment', dep_path]\n"
                "__file__ = entry\n"
                "rc = None\n"
                "try:\n"
                "    exec(compile(open(entry, 'rb').read(), entry, 'exec'))\n"
                "except SystemExit as exc:\n"
                "    rc = exc.code\n"
                "assert rc == 1, f'expected rc=1, got {rc}'\n"
                "assert not opened, f'wheel opened before outside-checkout refusal: {opened}'\n"
            )
            proc = subprocess.run(
                [
                    fx["interpreter"],
                    "-I",
                    "-S",
                    "-B",
                    "-c",
                    driver,
                    str(fx["entry"]),
                    str(fx["deployment_path"]),
                ],
                env=fx["env"],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert proc.stdout == ""
            assert proc.stderr == "Formal geometry failed: environment_before\n"
            assert not list(fx["out_dir"].glob(".v03-geometry-*.started.json"))
            assert not (fx["out_dir"] / GEOMETRY_ARTIFACT_NAME).exists()

        def mutate_core_root_in_checkout(env_doc, b):
            inside = f"{b}/checkout/vendor/core-root"
            old_root = env_doc["core"]["root"]
            env_doc["core"]["root"] = inside
            env_doc["import_paths"] = [
                inside if p == old_root else p for p in env_doc["import_paths"]
            ]

        def mutate_core_archive_in_checkout(env_doc, b):
            env_doc["core"]["archive"] = (
                f"{b}/checkout/validation/v03-score-approval-attempt-2.json"
            )

        def mutate_dep_root_in_checkout(env_doc, b):
            inside = f"{b}/checkout/vendor/dep-root"
            old_root = env_doc["dependency_wheels"][0]["root"]
            env_doc["dependency_wheels"][0]["root"] = inside
            env_doc["import_paths"] = [
                inside if p == old_root else p for p in env_doc["import_paths"]
            ]

        def mutate_dep_archive_in_checkout(env_doc, b):
            env_doc["dependency_wheels"][0]["wheel"] = f"{b}/checkout/vendor/jsonschema.whl"

        for label, mutator in (
            ("core_root_in", mutate_core_root_in_checkout),
            ("core_archive_in", mutate_core_archive_in_checkout),
            ("dep_root_in", mutate_dep_root_in_checkout),
            ("dep_archive_in", mutate_dep_archive_in_checkout),
        ):
            fx_bad = _build_formal_geometry_env(base / label, deployment_env_mutator=mutator)
            run_zero_wheel_open(fx_bad)

        # --- Item 3 real -I -S -B: --dep abbreviation and repeated --deployment refused with usage / exit 2 ---
        fx_cli = _build_formal_geometry_env(base / "cli_strict")
        for bad_args in (
            ["--dep", str(fx_cli["deployment_path"])],
            ["--deployment", "/missing/file.json", "--deployment", str(fx_cli["deployment_path"])],
            [
                f"--deployment={fx_cli['deployment_path']}",
                f"--deployment={fx_cli['deployment_path']}",
            ],
        ):
            p_cli = subprocess.run(
                [fx_cli["interpreter"], "-I", "-S", "-B", str(fx_cli["entry"]), *bad_args],
                env=fx_cli["env"],
                capture_output=True,
                text=True,
            )
            assert p_cli.returncode == 2, (bad_args, p_cli.returncode, p_cli.stdout, p_cli.stderr)
            assert p_cli.stdout == ""
            assert p_cli.stderr == "Formal geometry failed: usage\n"
            assert not list(fx_cli["out_dir"].glob(".v03-geometry-*.started.json"))

        # --- Item 4 real -I -S -B: verified synthetic wheel printing via print() and os.write(1/2) leaves ZERO trace ---
        noisy_jsonschema = (
            b"import os as _os, sys as _sys\n"
            b"print('GEOM_LEAK_PRINT_STDOUT', flush=True)\n"
            b"print('GEOM_LEAK_PRINT_STDERR', file=_sys.stderr, flush=True)\n"
            b"_os.write(1, b'GEOM_LEAK_FD1_RAW\\n')\n"
            b"_os.write(2, b'GEOM_LEAK_FD2_RAW\\n')\n"
            b"class Draft202012Validator:\n"
            b"    def __init__(self, schema):\n"
            b"        self.schema = schema\n"
            b"    def validate(self, instance):\n"
            b"        return None\n"
        )
        # Success path: zero bytes on stdout and zero bytes on stderr.
        fx_noisy_ok = _build_formal_geometry_env(
            base / "noisy_ok", dep_wheel_extra_files={"jsonschema/__init__.py": noisy_jsonschema}
        )
        p_ok = _run_formal_cli(fx_noisy_ok)
        assert p_ok.returncode == 0, p_ok.stdout + p_ok.stderr
        # DECISIONS-33A item 3: four separate assertions (print/os.write x fd 1/fd 2).
        assert "GEOM_LEAK_PRINT_STDOUT" not in p_ok.stdout
        assert "GEOM_LEAK_PRINT_STDERR" not in p_ok.stderr
        assert "GEOM_LEAK_FD1_RAW" not in p_ok.stdout
        assert "GEOM_LEAK_FD2_RAW" not in p_ok.stderr
        assert p_ok.stdout == ""
        assert p_ok.stderr == ""
        assert (fx_noisy_ok["out_dir"] / GEOMETRY_ARTIFACT_NAME).is_file()

        # Failure path (after wheel import, failing at prerequisites): ONLY fixed public line on stderr, zero leak.
        fx_noisy_fail = _build_formal_geometry_env(
            base / "noisy_fail",
            dep_wheel_extra_files={"jsonschema/__init__.py": noisy_jsonschema},
        )
        (fx_noisy_fail["out_dir"] / "v03-forecast-run.json").unlink()
        p_fail = _run_formal_cli(fx_noisy_fail)
        assert p_fail.returncode == 1
        assert "GEOM_LEAK_PRINT_STDOUT" not in p_fail.stdout
        assert "GEOM_LEAK_PRINT_STDERR" not in p_fail.stderr
        assert "GEOM_LEAK_FD1_RAW" not in p_fail.stdout
        assert "GEOM_LEAK_FD2_RAW" not in p_fail.stderr
        assert p_fail.stdout == ""
        assert p_fail.stderr == "Formal geometry failed: prerequisites\n"

        # --- DECISIONS-36A item 1: stdout closed (fd 1) and stdin closed (fd 0) at exec ---
        p_closed_out = subprocess.run(
            [fx_cli["interpreter"], "-I", "-S", "-B", str(fx_cli["entry"]), "--unknown-option"],
            env=fx_cli["env"],
            stdin=subprocess.DEVNULL,
            stdout=None,
            stderr=subprocess.PIPE,
            preexec_fn=lambda: os.close(1),
            text=True,
        )
        assert p_closed_out.returncode == 2, (p_closed_out.returncode, p_closed_out.stderr)
        assert p_closed_out.stderr == "Formal geometry failed: usage\n"

        p_closed_in = subprocess.run(
            [fx_cli["interpreter"], "-I", "-S", "-B", str(fx_cli["entry"]), "--unknown-option"],
            env=fx_cli["env"],
            stdin=None,
            capture_output=True,
            preexec_fn=lambda: os.close(0),
            text=True,
        )
        assert p_closed_in.returncode == 2, (
            p_closed_in.returncode,
            p_closed_in.stdout,
            p_closed_in.stderr,
        )
        assert p_closed_in.stdout == ""
        assert p_closed_in.stderr == "Formal geometry failed: usage\n"


def test_decisions_37_item1_geometry_publish_index_binds_self_checked_bytes():
    """DECISIONS-37 item 1: geometry publish_geometry_index requires expected SHA of self-checked bytes
    and refuses disk substitution between artifact publication and index publication."""
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-d37-1-") as temp:
        base = Path(temp)
        out_dir = base / "unit_out"
        out_dir.mkdir()
        root_id_sha = v03_approvals.provision_root(str(out_dir), "public_output")
        root = v03_approvals.open_root(
            {"path": str(out_dir), "root_id_sha256": root_id_sha}, "public_output"
        )
        try:
            dummy_marker = {"path": f".v03-geometry-{'1' * 64}.started.json", "sha256": "2" * 64}
            with pytest.raises(TypeError):
                publish_geometry_index(root, dummy_marker)
            for bad_sha in (None, "", "not-a-digest", "A" * 64):
                with pytest.raises(v03_approvals.AuthorityError, match="expected the SHA-256"):
                    publish_geometry_index(root, dummy_marker, expected_artifact_sha256=bad_sha)
        finally:
            root.close()

        # Real -I -S -B counterexample: overwrite v03-near-l2-geometry.json with {}\n right before
        # publish_geometry_index runs -> refused with publication, no index written, marker kept.
        fx = _build_formal_geometry_env(base / "tamper")
        info_file = base / "tamper_info.json"
        driver = (
            "import hashlib, json, sys, types\n"
            "from pathlib import Path\n"
            "entry, dep_path, out_dir, info_path = sys.argv[1:5]\n"
            "mod = types.ModuleType('__main__')\n"
            "mod.__file__ = entry\n"
            "sys.modules['__main__'] = mod\n"
            "src = open(entry, 'rb').read().decode('utf-8').rsplit('\\nif __name__ == \"__main__\":', 1)[0]\n"
            "exec(compile(src, entry, 'exec'), mod.__dict__)\n"
            "orig_load = mod._load_post_auth_modules\n"
            "seen = {}\n"
            "def wrapped_load():\n"
            "    loaded = orig_load()\n"
            "    real_pub = mod.publish_geometry_index\n"
            "    def tamper_pub(root, marker, *, expected_artifact_sha256, prediction_authorization=None):\n"
            "        import os\n"
            "        art_path = Path(out_dir) / 'v03-near-l2-geometry.json'\n"
            "        orig_raw = art_path.read_bytes()\n"
            "        seen['expected'] = expected_artifact_sha256\n"
            "        seen['orig_sha'] = hashlib.sha256(orig_raw).hexdigest()\n"
            "        doc = json.loads(orig_raw.decode('utf-8'))\n"
            "        doc['tampered_payload'] = True\n"
            "        tampered = (json.dumps(doc, sort_keys=True, separators=(',', ':'), ensure_ascii=True) + '\\n').encode('ascii')\n"
            "        tmp_path = Path(out_dir) / '.tamper-geom.tmp'\n"
            "        tmp_path.write_bytes(tampered)\n"
            "        os.replace(tmp_path, art_path)\n"
            "        seen['called_real_pub'] = True\n"
            "        try:\n"
            "            return real_pub(root, marker, expected_artifact_sha256=expected_artifact_sha256, prediction_authorization=prediction_authorization)\n"
            "        except BaseException as exc:\n"
            "            seen['pub_exc'] = [type(exc).__name__, str(exc)]\n"
            "            raise\n"
            "    mod.publish_geometry_index = tamper_pub\n"
            "    return loaded\n"
            "mod._load_post_auth_modules = wrapped_load\n"
            "rc = mod.main(['--deployment', dep_path])\n"
            "Path(info_path).write_text(json.dumps(seen), encoding='utf-8')\n"
            "raise SystemExit(rc)\n"
        )
        proc = subprocess.run(
            [
                fx["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                driver,
                str(fx["entry"]),
                str(fx["deployment_path"]),
                str(fx["out_dir"]),
                str(info_file),
            ],
            env=fx["env"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 1, (proc.returncode, proc.stdout, proc.stderr)
        assert proc.stdout == ""
        assert proc.stderr == "Formal geometry failed: publication\n"
        seen = json.loads(info_file.read_text(encoding="utf-8"))
        assert seen["expected"] == seen["orig_sha"]
        assert seen["called_real_pub"] is True
        assert seen["pub_exc"][0] == "AuthorityError", seen
        assert "published digest" in seen["pub_exc"][1], seen
        assert not (fx["out_dir"] / "v03-geometry-run.json").exists()
        assert list(fx["out_dir"].glob(".v03-geometry-*.started.json"))


def test_formal_geometry_rejects_py3_none_linux_dependency_wheel(tmp_path):
    """DECISIONS-43 review item 1: geometry dependency wheels must NOT get py3-none Linux tag widening."""
    fx_bad = _build_formal_geometry_env(tmp_path / "bad", dep_wheel_tag="py3-none-linux_x86_64")
    proc_bad = _run_formal_cli(fx_bad)
    assert proc_bad.returncode == 1
    assert proc_bad.stderr == "Formal geometry failed: environment_before\n"
