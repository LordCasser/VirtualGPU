"""Test archive identities and scoring order without accessing workload inputs."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from validation import v03_approvals, v03_score
from validation.holdout import sha256
from validation.v02_inputs import DRAWS, SEED
from validation.v02_score import CACHES, METHODS
from validation.v03_artifacts import canonical_json
from validation.v03_coverage import freeze_coverage
from validation.v03_forecast_rows import SENSITIVITY_SCENARIOS
from validation.v03_ldmatrix import transform_sha256
from validation.v03_plan import DEVICES, FAMILIES
from validation.v03_toolchain import PUBLIC_ENVIRONMENT, toolchain_receipt

REVISION = "1" * 40
CODE = "2" * 40
DIGEST = "3" * 64
AUTH_DIGEST = "a" * 64
DEPLOY_DIGEST = "b" * 64
CORE_DIGEST = "c" * 64
EXPECTED_RECEIPT_BINDINGS = {
    "expected_authorization_sha256": AUTH_DIGEST,
    "expected_deployment_sha256": DEPLOY_DIGEST,
    "expected_core_wheel_sha256": CORE_DIGEST,
}
EXPECTATION = canonical_json(
    {
        "status": "prediction_toolchain_expected",
        "core": {"dirty": False, "result_class": "formal"},
        "git": {"executable": "/usr/bin/git", "sha256": DIGEST},
        "python": {"implementation": "cpython", "version": "3.12.3"},
        "startup_flags": {"isolated": True, "no_site": True, "dont_write_bytecode": True},
        "wheels": [{"distribution": "triton", "version": "3.9.0", "sha256": DIGEST}],
        "assemblers": [
            {
                "target": target,
                "basename": basename,
                "sha256": DIGEST,
                "version_output_sha256": DIGEST,
            }
            for target, basename in (("sm_121", "ptxas-blackwell"), ("sm_89", "ptxas"))
        ],
        "native_files": [{"role": "interpreter", "sha256": DIGEST}],
        "environment": PUBLIC_ENVIRONMENT,
    }
)


def write_toolchain_receipt(root, freeze):
    """Publish the receipt that the forecast process writes for a matching toolchain."""
    receipt = toolchain_receipt(EXPECTATION, DEPLOY_DIGEST, AUTH_DIGEST, freeze, CORE_DIGEST)
    (root / "toolchain.json").write_bytes(raw := json.dumps(receipt).encode())
    freeze["toolchain"] = {"path": "toolchain.json", "sha256": sha256(raw)}
    return receipt


@pytest.fixture
def frozen_archives(tmp_path, monkeypatch):
    from validation import v03_archives

    monkeypatch.setattr(v03_archives, "diagnostic_source_digests", lambda *args: {})
    monkeypatch.setattr(v03_archives, "verify_geometry_before_release", lambda *args: None)
    monkeypatch.setattr(v03_archives, "git", lambda *args: EXPECTATION)
    cases = [{"case_id": "fixture", "config_ids": ["tile"]}]
    inputs = {
        family: {"devices": {device: {"cases": cases} for device in DEVICES}} for family in FAMILIES
    }
    inputs["attention"]["configs"] = [{"config_id": "tile", "num_stages": 2}]
    build = {"commit": REVISION, "dirty": False, "result_class": "formal"}
    failed = {
        cache: {method: {"tile": {"status": "unsupported", "build": build}} for method in METHODS}
        for cache in CACHES
    }
    names = {f"{device}-{family}" for device in DEVICES for family in FAMILIES}
    all_forecasts = {name: {"fixture": failed} for name in names}
    all_ir = {name: {"fixture": {"tile": {"status": "unsupported"}}} for name in names}
    rtx = {name for name in names if name.startswith("rtx4070-")}
    release = {
        "inputs": {"gemm": DIGEST, "attention": DIGEST, "history": DIGEST, "aot": DIGEST},
        "capture_profiles": {device: DIGEST for device in DEVICES},
    }
    freeze = {
        "score_code_commit": CODE,
        "revision": REVISION,
        "tag_object": REVISION,
        "release_sha256": DIGEST,
        "score_approval_sha256": DIGEST,
        "profiles": {"fixture": {"sha256": DIGEST}},
        "near_l2": {"path": "geometry.json", "sha256": DIGEST},
        "build": build,
        "fits": {"path": "fit.json", "sha256": DIGEST},
        "seals": {},
    }
    identity = {
        "revision": REVISION,
        "tag_object": REVISION,
        "prediction_code_commit": CODE,
        "profiles": freeze["profiles"],
        "fits": freeze["fits"],
        "inputs": release["inputs"],
        "draws": DRAWS,
        "seed": SEED,
        "build": build,
    }
    core_forecasts = {
        name: {"fixture": {cache: {"core": failed[cache]["core"]} for cache in CACHES}}
        for name in names
    }
    archives = {
        "official": {
            **identity,
            "role": "official",
            "id": "official",
            "forecasts": all_forecasts,
            "ir": all_ir,
        },
        "sensitivity": {
            **identity,
            "role": "sensitivity",
            "id": "sensitivity",
            "ir": {name: all_ir[name] for name in rtx},
            "scenarios": {
                scenario: {
                    "profile_sha256": DIGEST,
                    "forecasts": {name: all_forecasts[name] for name in rtx},
                }
                for scenario in sorted(SENSITIVITY_SCENARIOS)
            },
        },
        "ldmatrix": {
            **identity,
            "role": "control/ldmatrix",
            "id": "ldmatrix",
            "transform_sha256": transform_sha256(),
            "variants": {
                key: {"forecasts": deepcopy(core_forecasts), "ir": deepcopy(all_ir)}
                for key in ("corrected", "legacy")
            },
        },
    }

    def write():
        refs = {}
        for key, record in archives.items():
            path = tmp_path / (key + ".json")
            path.write_bytes(raw := json.dumps(record).encode())
            refs[key] = {"path": path.name, "sha256": sha256(raw)}
        freeze["forecast_coverage"] = freeze_coverage(
            {
                "official": archives["official"],
                "sensitivity": archives["sensitivity"],
                "control/ldmatrix": archives["ldmatrix"],
            }
        )
        freeze.update(
            predictions=refs["official"],
            sensitivity=refs["sensitivity"],
            controls={"ldmatrix": refs["ldmatrix"]},
        )
        write_toolchain_receipt(tmp_path, freeze)

    return inputs, release, freeze, archives, write


@pytest.mark.parametrize(
    "change",
    (
        "swap",
        "missing",
        "unknown",
        "wrong-sha",
        "role",
        "identity",
        "tag-object",
        "build-identity",
        "cache",
        "sensitivity",
        "control_extra_method",
        "missing_official_copy",
        "coverage_receipt",
        "missing_geometry",
        "missing_toolchain",
        "toolchain_alias",
        "toolchain_build",
        "toolchain_expectation",
        "shared_copy",
        "sensitivity_shared_copy",
        "control",
    ),
)
def test_invalid_archives_stop_before_first_report_open(
    tmp_path, monkeypatch, frozen_archives, change
):
    inputs, release, freeze, archives, write = frozen_archives
    if change == "role":
        archives["ldmatrix"]["id"] = "sensitivity"
    if change == "identity":
        archives["ldmatrix"]["prediction_code_commit"] = REVISION
    if change == "tag-object":
        archives["official"]["tag_object"] = CODE
    if change == "build-identity":
        archives["ldmatrix"]["build"] = {**freeze["build"], "extra": True}
    if change == "cache":
        archives["official"]["forecasts"]["gb10-gemm"]["fixture"].pop("cold")
    if change == "control_extra_method":
        methods = archives["ldmatrix"]["variants"]["legacy"]["forecasts"]["gb10-gemm"]["fixture"][
            "cold"
        ]
        methods["roofline_wave"] = methods["core"]
    if change == "sensitivity":
        archives["sensitivity"]["scenarios"].pop(next(iter(SENSITIVITY_SCENARIOS)))
    if change == "control":
        archives["ldmatrix"]["variants"].pop("legacy")
    if change == "missing_official_copy":
        del archives["official"]["forecasts"]["gb10-gemm"]["fixture"]["warm"]["core"]["tile"]
    if change == "shared_copy":
        official = archives["official"]
        binding = {"status": "failed", "stage": "capture_aot", "reason": "fixture"}
        official["ir"]["gb10-gemm"]["fixture"]["tile"] = binding
        rows = deepcopy(official["forecasts"]["gb10-gemm"]["fixture"])
        for methods in rows.values():
            for by_key in methods.values():
                by_key["tile"].update(binding)
        rows["warm"]["roofline_wave"]["tile"] = {"status": "ok", "nominal_latency_ns": 2}
        official["forecasts"]["gb10-gemm"]["fixture"] = rows
    if change == "sensitivity_shared_copy":
        scenario = next(iter(archives["sensitivity"]["scenarios"].values()))
        rows = deepcopy(scenario["forecasts"]["rtx4070-gemm"]["fixture"])
        rows["warm"]["roofline_wave"]["tile"] = {
            "status": "failed",
            "stage": "capture_aot",
            "reason": "unexpected",
        }
        scenario["forecasts"]["rtx4070-gemm"]["fixture"] = rows
    write()
    if change == "missing_geometry":
        del freeze["near_l2"]
    if change == "missing_toolchain":
        del freeze["toolchain"]
    if change == "toolchain_alias":
        freeze["toolchain"] = freeze["predictions"]
    if change == "toolchain_build":
        receipt = write_toolchain_receipt(tmp_path, freeze)
        receipt["build"] = {**receipt["build"], "dirty": 0}
        (tmp_path / "toolchain.json").write_bytes(raw := json.dumps(receipt).encode())
        freeze["toolchain"]["sha256"] = sha256(raw)
    if change == "toolchain_expectation":
        from validation import v03_archives

        monkeypatch.setattr(v03_archives, "git", lambda *args: EXPECTATION + b" ")
    if change == "coverage_receipt":
        freeze["forecast_coverage"]["unique_artifact_mismatches"] = [{"unexpected": True}]
    if change == "swap":
        freeze["predictions"], freeze["sensitivity"] = freeze["sensitivity"], freeze["predictions"]
    if change == "missing":
        freeze["controls"].clear()
    if change == "unknown":
        freeze["controls"]["unknown"] = freeze["predictions"]
    if change == "wrong-sha":
        freeze["predictions"]["sha256"] = DIGEST
    monkeypatch.setattr(v03_score, "verify_reports", lambda *a: pytest.fail("opened a report"))
    with pytest.raises(ValueError):
        v03_score.run_scoring(
            "main",
            tmp_path,
            tmp_path,
            tmp_path / "result.json",
            freeze,
            DIGEST,
            DIGEST,
            release,
            inputs,
            **EXPECTED_RECEIPT_BINDINGS,
        )
    assert not list(tmp_path.glob(".v03-score-*"))


def test_run_uses_only_official_rows_and_rejects_second_output(
    tmp_path, monkeypatch, frozen_archives
):
    inputs, release, freeze, archives, write = frozen_archives
    write()
    snapshots = object()
    marker = tmp_path / f".v03-score-{DIGEST}.started.json"

    def prepare(_freeze, _inputs, _root, _aot, official, capture_profiles):
        assert capture_profiles == release["capture_profiles"]
        assert official == archives["official"]["forecasts"]
        return {}

    def score(_collection, raw):
        assert raw is snapshots
        assert marker.is_file()
        return {f"{d}-{f}": {"pass": True, "cases": {}} for d in DEVICES for f in FAMILIES}

    monkeypatch.setattr(v03_score, "verify_published_seals", lambda *_: None)
    monkeypatch.setattr(v03_score, "prepare_collection", prepare)
    monkeypatch.setattr(v03_score, "verify_collection_reports", lambda _: snapshots)
    monkeypatch.setattr(v03_score, "score_collection", score)
    result = tmp_path / "result.json"
    v03_score.run_scoring(
        "main",
        tmp_path,
        tmp_path,
        result,
        freeze,
        DIGEST,
        DIGEST,
        release,
        inputs,
        **EXPECTED_RECEIPT_BINDINGS,
    )
    first_result = result.read_bytes()
    with pytest.raises(FileExistsError):
        v03_score.run_scoring(
            "main",
            tmp_path,
            tmp_path,
            tmp_path / "second.json",
            freeze,
            DIGEST,
            DIGEST,
            release,
            inputs,
            **EXPECTED_RECEIPT_BINDINGS,
        )
    assert result.read_bytes() == first_result
    assert json.loads(result.read_bytes())["devices"] == {"gb10": True, "rtx4070": True}


def test_control_failure_keeps_published_score_and_blocks_reentry(
    tmp_path, monkeypatch, frozen_archives
):
    inputs, release, freeze, _, write = frozen_archives
    write()
    result = tmp_path / "result.json"
    unchanged = {}

    def control(*args):
        unchanged["bytes"] = result.read_bytes()
        raise ValueError("injected control failure")

    monkeypatch.setattr(v03_score, "verify_published_seals", lambda *_: None)
    monkeypatch.setattr(v03_score, "prepare_collection", lambda *args: {})
    monkeypatch.setattr(v03_score, "verify_collection_reports", lambda _: {})
    monkeypatch.setattr(
        v03_score,
        "score_collection",
        lambda *_: {f"{d}-{f}": {"pass": True, "cases": {}} for d in DEVICES for f in FAMILIES},
    )
    monkeypatch.setattr(v03_score, "ldmatrix_report", control)
    with pytest.raises(ValueError, match="injected control failure"):
        v03_score.run_scoring(
            "main",
            tmp_path,
            tmp_path,
            result,
            freeze,
            DIGEST,
            DIGEST,
            release,
            inputs,
            **EXPECTED_RECEIPT_BINDINGS,
        )
    assert result.read_bytes() == unchanged["bytes"]
    with pytest.raises(FileExistsError):
        v03_score.run_scoring(
            "main",
            tmp_path,
            tmp_path,
            tmp_path / "retry.json",
            freeze,
            DIGEST,
            DIGEST,
            release,
            inputs,
            **EXPECTED_RECEIPT_BINDINGS,
        )


FAMILY_OPERANDS = {"gemm": ("triton", "smem_load_AB"), "attention": ("triton-aot", "smem_load_QKV")}


def _captured(device, family):
    frontend, operand = FAMILY_OPERANDS[family]
    target = DEVICES[device]
    return {
        "status": "ok",
        "metadata": {
            "config": {},
            "frontend": frontend,
            "target_vendor": "nvidia",
            "target_arch": target,
            "toolchain": {
                "artifact_hash_version": "2",
                "ptx_sha256": "a" * 64,
                "ttgir_sha256": "b" * 64,
                "compiler": "triton",
                "compiler_version": "3.9.0",
                "assembler": "ptxas",
                "assembler_version": "13.0",
                "target_sm_compiled": target,
                "enable_fp_fusion": True,
            },
        },
        "launch": {"grid": [1, 1, 1], "dynamic_smem_bytes": 0},
        "resources": {"registers_per_thread": 32, "static_smem_bytes": 64},
        "body": {
            "prologue": {"ops": []},
            "epilogue": {"ops": []},
            "pipeline_loop": {
                "ops": [
                    {
                        "kind": "smem_load",
                        "op_id": operand,
                        "bytes_per_cta": 96,
                        "ptx_ldmatrix_bytes_per_cta": 64,
                        "ttgir_tile_bytes_per_cta": 16,
                    }
                ]
            },
        },
    }


@pytest.fixture
def produced_freeze(tmp_path, monkeypatch):
    """Write the producer's own bundle to disk and describe it in a formal freeze record."""
    from validation import v03_archives
    from validation.v02_inputs import TARGETS
    from validation.v03_artifacts import canonical_json
    from validation.v03_forecast_rows import LAUNCH_FIELDS, assemble_case_rows
    from validation.v03_geometry import (
        DIAGNOSTIC_SOURCES,
        NEAR_L2_29,
        RESIDENT_WAVE,
        official_ir_unavailable,
    )
    from validation.v03_ldmatrix import canonical_ir
    from validation.v03_predict import assemble_forecast_bundle

    build = {"commit": REVISION, "dirty": False, "result_class": "formal"}
    keys = ["matched", "compile_failed", "over_limit"]
    cases = [{"case_id": "fixture", "config_ids": keys}]
    inputs = {
        family: {
            "configs": [{"config_id": key, "num_stages": 2} for key in keys],
            "devices": {device: {"cases": cases} for device in DEVICES},
        }
        for family in FAMILIES
    }
    wave = {
        key: {
            "config_id": f"wave-{count}",
            "ctas": count,
            "full_wave_capacity": 96,
            "resident_ctas_per_sm": 2,
            "resources": {"registers_per_thread": 64, "static_smem_bytes": 49152},
        }
        for key, count in RESIDENT_WAVE.items()
    }
    inputs["aot"] = {
        "cohorts": {
            "gb10-gemm": {"cases": {key: {"wave_reference": row} for key, row in wave.items()}}
        }
    }
    release = {
        "inputs": {key: sha256(key.encode()) for key in ("gemm", "attention", "history", "aot")}
    }
    profile = json.dumps(
        {"measured": {"overhead": {field: {"value": 2.0} for field in LAUNCH_FIELDS}}}
    ).encode()
    identity = {
        "revision": REVISION,
        "tag_object": CODE,
        "build": build,
        "score_code_commit": CODE,
        "score_approval_sha256": DIGEST,
        "release_sha256": DIGEST,
        "profiles": v03_approvals.PROFILES,
        "fits": {"path": "fit.json", "sha256": DIGEST},
        "inputs": release["inputs"],
    }

    def read_aot(device, family, case):
        return {
            "matched": _captured(device, family),
            "compile_failed": {"status": "compile_failed", "reason": "fixture"},
            "over_limit": {"status": "resource_exceeded", "exceeded": ["registers_per_thread"]},
        }

    def predict(key, method, cache, ir, profile_bytes):
        scale = json.loads(profile_bytes)["measured"]["overhead"]["launch_overhead_us"]["value"]
        nominal = 1.0 + scale + ir["body"]["pipeline_loop"]["ops"][0]["bytes_per_cta"]
        if method != "core":
            return {"status": "ok", "nominal_latency_ns": nominal}
        draws = {str(index): nominal for index in range(DRAWS + 1)}
        return {"status": "ok", "nominal_latency_ns": nominal, "draws": draws, "build": build}

    def predict_case(device, family, case, configs, captured, base, variants):
        return assemble_case_rows(
            family,
            case,
            captured,
            base,
            variants,
            lambda key: deepcopy(captured[key]),
            predict,
            build,
            (),
        )

    bundle, coverage, bodies = assemble_forecast_bundle(
        identity,
        inputs,
        read_aot,
        predict_case,
        dict.fromkeys(DEVICES, profile),
        lambda: ("toolchain",),
    )
    freeze = {
        key: identity[key]
        for key in (
            "revision",
            "tag_object",
            "build",
            "score_code_commit",
            "score_approval_sha256",
            "release_sha256",
            "profiles",
            "fits",
        )
    }
    freeze.update(forecast_coverage=coverage, seals={})
    sources = {path: b"source " + path.encode() for path in DIAGNOSTIC_SOURCES}

    sources["validation/v03-prediction-toolchain.json"] = EXPECTATION

    def tagged_file(command, reference):
        revision, path = reference.split(":", 1)
        assert (command, revision) == ("show", REVISION)
        return sources[path]

    monkeypatch.setattr(v03_archives, "git", tagged_file)

    def write():
        names = {"official": "predictions", "sensitivity": "sensitivity"}
        for role, archive in bundle.items():
            path = tmp_path / (role.replace("/", "-") + ".json")
            path.write_bytes(raw := canonical_ir(archive))
            reference = {"path": path.name, "sha256": sha256(raw)}
            if role in names:
                freeze[names[role]] = reference
            else:
                freeze["controls"] = {"ldmatrix": reference}
        official_ir = bundle["official"]["ir"]
        rows = {
            family: {
                "fixture": {
                    key: {
                        cache: {
                            metric: (
                                {"status": "ok", "bytes": 1024}
                                if binding["status"] == "ok"
                                else official_ir_unavailable(binding)
                            )
                            for metric in ("w1", "w2")
                        }
                        for cache in CACHES
                    }
                    for key, binding in official_ir[f"gb10-{family}"]["fixture"].items()
                }
            }
            for family in FAMILIES
        }
        geometry = canonical_json(
            {
                "inputs": {
                    "revision": REVISION,
                    "target": TARGETS["gb10"],
                    "diagnostic_sources_sha256": {
                        path: sha256(sources[path]) for path in DIAGNOSTIC_SOURCES
                    },
                    "manifests": {family: release["inputs"][family] for family in FAMILIES},
                    "aot_sha256": release["inputs"]["aot"],
                    "ir_index_sha256": sha256(canonical_ir(official_ir)),
                    "profile_sha256": freeze["profiles"]["gb10"]["sha256"],
                    "official_predictions_sha256": freeze["predictions"]["sha256"],
                },
                "rows": rows,
                "result_sha256": sha256(canonical_ir(rows)),
                "configuration_counts": {family: len(keys) for family in FAMILIES},
                "w1_w2_hits": [],
                "resident_wave": wave,
                "near_l2_issue_29": NEAR_L2_29,
            }
        )
        (tmp_path / "geometry.json").write_bytes(geometry)
        freeze["near_l2"] = {"path": "geometry.json", "sha256": sha256(geometry)}
        write_toolchain_receipt(tmp_path, freeze)

    indexed = {
        binding["sha256"]
        for cases in bundle["official"]["ir"].values()
        for bindings in cases.values()
        for binding in bindings.values()
        if binding["status"] == "ok"
    }
    assert set(bodies) == indexed and all(sha256(raw) == key for key, raw in bodies.items())
    return inputs, release, freeze, bundle, write


def test_produced_bundle_passes_the_archive_verifier(tmp_path, produced_freeze):
    from validation.v03_archives import verify_archives

    inputs, release, freeze, bundle, write = produced_freeze
    write()
    official = bundle["official"]["forecasts"]["rtx4070-gemm"]["fixture"]["warm"]
    assert official["core"]["matched"]["status"] == "ok"
    assert official["core"]["compile_failed"]["stage"] == "capture_aot"
    assert official["neusight_style"]["over_limit"]["status"] == "unsupported"
    verify_archives(
        tmp_path,
        freeze,
        inputs,
        release["inputs"],
        v03_score.CONTROL_IDS,
        **EXPECTED_RECEIPT_BINDINGS,
    )
    rows = json.loads((tmp_path / "geometry.json").read_bytes())["rows"]["gemm"]["fixture"]
    assert rows["compile_failed"]["warm"]["w1"] == {
        "status": "missing",
        "reason": "official IR missing (capture_aot): fixture",
    }
    assert rows["over_limit"]["cold"]["w2"]["status"] == "unsupported"
    assert rows["matched"]["warm"]["w2"] == {"status": "ok", "bytes": 1024}


ROLE_FIELDS_ERROR = "{}: archive fields differ from its registered role"


@pytest.mark.parametrize(
    ("change", "error"),
    (
        ("missing-code-commit", ROLE_FIELDS_ERROR.format("official")),
        ("missing-inputs", ROLE_FIELDS_ERROR.format("sensitivity")),
        ("approval-field-name", ROLE_FIELDS_ERROR.format("control/ldmatrix")),
        ("different-inputs", "official: archive identity differs from the approved freeze"),
        ("wrong-sha", "sensitivity: archive SHA-256 mismatch"),
        ("swap-official-sensitivity", ROLE_FIELDS_ERROR.format("official")),
        ("swap-official-control", ROLE_FIELDS_ERROR.format("official")),
    ),
)
def test_produced_bundle_with_changed_identity_or_reference_is_rejected(
    tmp_path, produced_freeze, change, error
):
    from validation.v03_archives import verify_archives

    inputs, release, freeze, bundle, write = produced_freeze
    official = bundle["official"]
    if change == "missing-code-commit":
        del official["prediction_code_commit"]
    if change == "missing-inputs":
        del bundle["sensitivity"]["inputs"]
    if change == "approval-field-name":
        control = bundle["control/ldmatrix"]
        control["score_code_commit"] = control.pop("prediction_code_commit")
    if change == "different-inputs":
        official["inputs"] = {**official["inputs"], "aot": DIGEST}
    write()
    if change == "wrong-sha":
        freeze["sensitivity"]["sha256"] = DIGEST
    if change == "swap-official-sensitivity":
        freeze["predictions"], freeze["sensitivity"] = freeze["sensitivity"], freeze["predictions"]
    if change == "swap-official-control":
        freeze["predictions"], freeze["controls"]["ldmatrix"] = (
            freeze["controls"]["ldmatrix"],
            freeze["predictions"],
        )
    with pytest.raises(ValueError) as caught:
        verify_archives(
            tmp_path,
            freeze,
            inputs,
            release["inputs"],
            v03_score.CONTROL_IDS,
            **EXPECTED_RECEIPT_BINDINGS,
        )
    assert str(caught.value) == error


SOURCE = "4" * 40
OTHER_SOURCE = "5" * 40


@pytest.fixture
def sealed_collection(tmp_path, monkeypatch, frozen_archives):
    """Add synthetic receipts and empty sealed files for every registered case-session."""
    inputs, release, freeze, _, write = frozen_archives
    aot_directory = tmp_path / "aot"
    aot_directory.mkdir()
    members = json.dumps({"tile": {"status": "resource_exceeded", "exceeded": ["fixture"]}})
    (aot_directory / "fixture.json").write_bytes(members.encode())
    aot_sha = sha256(members.encode())
    names = sorted(f"{device}-{family}" for device in DEVICES for family in FAMILIES)
    inputs["aot"] = {
        "manifests": dict.fromkeys(FAMILIES, DIGEST),
        "cohorts": {
            name: {"cases": {"fixture": {"aot_file": "fixture.json", "aot_sha256": aot_sha}}}
            for name in names
        },
    }
    seals = {}
    for name in names:
        device, family = name.split("-")
        seals[name] = {
            "device": device,
            "family": family,
            "release_sha256": DIGEST,
            "pending": [],
            "failures": {},
            "reports": {
                f"fixture-session-{session}.json": {
                    "case_id": "fixture",
                    "session": session,
                    "attempt": 1,
                    "status": "complete",
                    "sha256": DIGEST,
                    "aot_sha256": aot_sha,
                    "manifest_sha256": DIGEST,
                    "release_sha256": DIGEST,
                    "profile_sha256": DIGEST,
                    "kernel_key": "fixture",
                    "source_commit": SOURCE,
                }
                for session in (1, 2, 3)
            },
        }

    def write_seals():
        write()
        for name, seal in seals.items():
            sealed = tmp_path / name / "sealed"
            sealed.mkdir(parents=True)
            for filename, row in (seal["reports"] | seal["failures"]).items():
                if "sha256" in row:
                    (sealed / filename).touch()
            path = tmp_path / f"{name}-seal.json"
            path.write_bytes(raw := json.dumps(seal).encode())
            freeze["seals"][name] = {"path": path.name, "sha256": sha256(raw)}

    monkeypatch.setattr(v03_score, "verify_published_seals", lambda *_: None)
    return inputs, release, freeze, seals, aot_directory, write_seals


def _retry_third_session(seal, source):
    reports = seal["reports"]
    failed = {**reports.pop("fixture-session-3.json"), "status": "protocol_failed"}
    failed["source_commit"] = OTHER_SOURCE
    seal["failures"]["fixture-session-3.json"] = failed
    reports["fixture-session-3-attempt-2.json"] = {
        **failed,
        "attempt": 2,
        "status": "complete",
        "source_commit": source,
    }


@pytest.mark.parametrize("retried", (False, True))
def test_sessions_from_one_source_commit_reach_scoring(
    tmp_path, monkeypatch, sealed_collection, retried
):
    inputs, release, freeze, seals, aot_directory, write_seals = sealed_collection
    if retried:
        # The failed first attempt used another commit. Only the effective retry is compared.
        _retry_third_session(seals["gb10-gemm"], SOURCE)
    write_seals()
    marker = tmp_path / f".v03-score-{DIGEST}.started.json"
    verified = []

    def verify(collection):
        assert not marker.exists()
        entry = collection["gb10-gemm"]["fixture"]
        assert entry["capture"]["source"]["commit"] == SOURCE
        assert len(entry["failed"]) == retried
        verified.append(collection)
        return {}

    def score(collection, _snapshots):
        assert marker.is_file()
        return {name: {"pass": True, "cases": {}} for name in collection}

    monkeypatch.setattr(v03_score, "verify_collection_reports", verify)
    monkeypatch.setattr(v03_score, "score_collection", score)
    result = tmp_path / "result.json"
    v03_score.run_scoring(
        "main",
        tmp_path,
        aot_directory,
        result,
        freeze,
        DIGEST,
        DIGEST,
        release,
        inputs,
        **EXPECTED_RECEIPT_BINDINGS,
    )
    assert len(verified) == 1 and result.is_file()


@pytest.mark.parametrize(
    "change", ("different", "missing", "abbreviated", "not-text", "retry-different")
)
def test_mixed_source_commits_stop_before_marker_and_reports(
    tmp_path, monkeypatch, sealed_collection, change
):
    inputs, release, freeze, seals, aot_directory, write_seals = sealed_collection
    seal = seals["rtx4070-attention"]
    row = seal["reports"]["fixture-session-2.json"]
    if change == "different":
        row["source_commit"] = OTHER_SOURCE
    if change == "missing":
        del row["source_commit"]
    if change == "abbreviated":
        for report in seal["reports"].values():
            report["source_commit"] = SOURCE[:12]
    if change == "not-text":
        for report in seal["reports"].values():
            report["source_commit"] = 4
    if change == "retry-different":
        _retry_third_session(seal, OTHER_SOURCE)
    write_seals()

    def opened(*args):
        pytest.fail("A sealed report was read after inconsistent receipts")

    monkeypatch.setattr(v03_score, "verify_reports", opened)
    monkeypatch.setattr(v03_score, "report_timings", opened)
    result = tmp_path / "result.json"
    with pytest.raises(ValueError, match="one valid source commit"):
        v03_score.run_scoring(
            "main",
            tmp_path,
            aot_directory,
            result,
            freeze,
            DIGEST,
            DIGEST,
            release,
            inputs,
            **EXPECTED_RECEIPT_BINDINGS,
        )
    assert not list(tmp_path.glob(".v03-score-*")) and not result.exists()
    assert not list(tmp_path.glob("v03-control-*"))


@pytest.mark.parametrize(
    "change",
    (
        "session-true",
        "session-float",
        "session-text",
        "session-four",
        "attempt-true",
        "attempt-float",
        "attempt-zero",
        "attempt-text",
        "failed-attempt-float",
    ),
)
def test_receipts_need_integer_sessions_and_attempts(
    tmp_path, monkeypatch, sealed_collection, change
):
    inputs, release, freeze, seals, aot_directory, write_seals = sealed_collection
    seal = seals["gb10-attention"]
    row = seal["reports"].pop("fixture-session-1.json")
    session = {"session-true": True, "session-float": 1.0, "session-text": "1"}.get(change, 1)
    attempt = {"attempt-true": True, "attempt-float": 1.0, "attempt-text": "1"}.get(change, 1)
    if change == "attempt-zero":
        attempt = 0
    name = "fixture-session-1.json"
    if change == "session-four":
        session = 4
        row = seal["reports"].pop("fixture-session-3.json")
    seal["reports"][name] = {**row, "session": session, "attempt": attempt}
    if change == "failed-attempt-float":
        _retry_third_session(seal, SOURCE)
        seal["failures"]["fixture-session-3.json"]["attempt"] = 1.0
    write_seals()

    def opened(*args):
        pytest.fail("Scoring continued with an invalid session or attempt")

    monkeypatch.setattr(v03_score, "require_hard_links", opened)
    with pytest.raises(ValueError, match="session and attempt"):
        v03_score.run_scoring(
            "main",
            tmp_path,
            aot_directory,
            tmp_path / "result.json",
            freeze,
            DIGEST,
            DIGEST,
            release,
            inputs,
            **EXPECTED_RECEIPT_BINDINGS,
        )
    assert not list(tmp_path.glob(".v03-score-*"))


@pytest.mark.parametrize(
    ("change", "error"),
    (
        ("legacy-code-commit-kept", ROLE_FIELDS_ERROR.format("official")),
        ("legacy-approval-digest", ROLE_FIELDS_ERROR.format("sensitivity")),
        ("unknown-top-level", ROLE_FIELDS_ERROR.format("control/ldmatrix")),
        (
            "unknown-scenario-field",
            "sensitivity: scenarios fields differ from the registered role",
        ),
        (
            "unknown-variant-field",
            "control/ldmatrix: variants fields differ from the registered role",
        ),
        ("missing-transform", ROLE_FIELDS_ERROR.format("control/ldmatrix")),
    ),
)
def test_produced_bundle_with_fields_outside_its_role_is_rejected(
    tmp_path, produced_freeze, change, error
):
    from validation.v03_archives import verify_archives

    inputs, release, freeze, bundle, write = produced_freeze
    if change == "legacy-code-commit-kept":
        # The correct field stays. An older, contradictory field rides along.
        bundle["official"]["score_code_commit"] = REVISION
    if change == "legacy-approval-digest":
        bundle["sensitivity"]["score_approval_sha256"] = DIGEST
    if change == "unknown-top-level":
        bundle["control/ldmatrix"]["note"] = "unregistered"
    if change == "unknown-scenario-field":
        next(iter(bundle["sensitivity"]["scenarios"].values()))["note"] = "unregistered"
    if change == "unknown-variant-field":
        bundle["control/ldmatrix"]["variants"]["legacy"]["note"] = "unregistered"
    if change == "missing-transform":
        del bundle["control/ldmatrix"]["transform_sha256"]
    write()
    with pytest.raises(ValueError) as caught:
        verify_archives(
            tmp_path,
            freeze,
            inputs,
            release["inputs"],
            v03_score.CONTROL_IDS,
            **EXPECTED_RECEIPT_BINDINGS,
        )
    assert str(caught.value) == error


@pytest.mark.parametrize("swap", ("authorization", "deployment", "core", "all-three"))
def test_archive_verification_rejects_swapped_toolchain_receipt_bindings(
    tmp_path, produced_freeze, swap
):
    from validation.v03_archives import verify_archives

    inputs, release, freeze, _bundle, write = produced_freeze
    write()
    receipt = json.loads((tmp_path / "toolchain.json").read_bytes())
    other = "9" * 64
    if swap in ("authorization", "all-three"):
        receipt["authorization_sha256"] = other
    if swap in ("deployment", "all-three"):
        receipt["deployment_sha256"] = other
    if swap in ("core", "all-three"):
        receipt["core_wheel_sha256"] = other
    raw = json.dumps(receipt).encode()
    (tmp_path / "toolchain.json").write_bytes(raw)
    freeze["toolchain"]["sha256"] = sha256(raw)

    with pytest.raises(ValueError, match="differs from expected"):
        verify_archives(
            tmp_path,
            freeze,
            inputs,
            release["inputs"],
            v03_score.CONTROL_IDS,
            **EXPECTED_RECEIPT_BINDINGS,
        )


@pytest.mark.parametrize(
    "missing_kw",
    (
        "expected_authorization_sha256",
        "expected_deployment_sha256",
        "expected_core_wheel_sha256",
    ),
)
def test_verify_archives_rejects_none_expected_receipt_sha(tmp_path, produced_freeze, missing_kw):
    from validation.v03_archives import verify_archives
    from validation.v03_score import CONTROL_IDS

    inputs, release, freeze, _bundle, write = produced_freeze
    write()
    kwargs = dict(EXPECTED_RECEIPT_BINDINGS)
    kwargs[missing_kw] = None
    with pytest.raises(ValueError, match="SHA-256"):
        verify_archives(tmp_path, freeze, inputs, release["inputs"], CONTROL_IDS, **kwargs)


@pytest.mark.parametrize("swap", ("authorization", "deployment", "core", "all-three"))
def test_run_scoring_rejects_swapped_toolchain_receipt_bindings(
    tmp_path, monkeypatch, frozen_archives, swap
):
    inputs, release, freeze, _archives, write = frozen_archives
    write()
    receipt = json.loads((tmp_path / "toolchain.json").read_bytes())
    other = "9" * 64
    if swap in ("authorization", "all-three"):
        receipt["authorization_sha256"] = other
    if swap in ("deployment", "all-three"):
        receipt["deployment_sha256"] = other
    if swap in ("core", "all-three"):
        receipt["core_wheel_sha256"] = other
    raw = json.dumps(receipt).encode()
    (tmp_path / "toolchain.json").write_bytes(raw)
    freeze["toolchain"]["sha256"] = sha256(raw)

    monkeypatch.setattr(v03_score, "verify_reports", lambda *a: pytest.fail("opened a report"))
    with pytest.raises(ValueError, match="differs from expected"):
        v03_score.run_scoring(
            "main",
            tmp_path,
            tmp_path,
            tmp_path / "result.json",
            freeze,
            DIGEST,
            DIGEST,
            release,
            inputs,
            **EXPECTED_RECEIPT_BINDINGS,
        )
    assert not list(tmp_path.glob(".v03-score-*"))


def test_v03_score_main_passes_three_expected_receipt_shas_from_authority(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    authority = SimpleNamespace(
        authorization={"sha256": AUTH_DIGEST},
        record={"deployments": {"forecast": DEPLOY_DIGEST}},
        identity={"build": {"wheel_sha256": CORE_DIGEST}},
    )
    captured = {}

    monkeypatch.setattr(v03_score, "published_main", lambda: "main")
    monkeypatch.setattr(v03_score, "load_plan", lambda _m: ({}, DIGEST, {}))
    monkeypatch.setattr(
        v03_score,
        "_verified_freeze_with_authority",
        lambda *args: ({"stub": True}, DIGEST, DIGEST, authority),
    )

    def fake_run_scoring(*args, **kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr(v03_score, "run_scoring", fake_run_scoring)
    monkeypatch.setattr(
        sys,
        "argv",
        ["v03_score.py", str(tmp_path), str(tmp_path), str(tmp_path / "out.json")],
    )
    v03_score.main()
    assert captured["kwargs"] == EXPECTED_RECEIPT_BINDINGS


@pytest.fixture
def indexed_freeze(tmp_path, produced_freeze, request):
    from validation.v03_predict import publish_verified_freeze

    inputs, release, freeze, _bundle, write = produced_freeze
    write()
    output = tmp_path / "public"
    output.mkdir()
    root_ref = {
        "path": str(output),
        "root_id_sha256": v03_approvals.provision_root(str(output), "public_output"),
    }
    checkout = str(tmp_path / "checkout")
    paths, deployments = {}, {}
    for stage in ("forecast", "geometry"):
        path = tmp_path / f"v03-{stage}-deployment.json"
        record = {
            "stage": stage,
            "nonce": "a" * 32,
            "checkout": checkout,
            "output_root": root_ref,
            "input_roots": {},
        }
        if stage == "forecast":
            record.update(
                input_roots={"aot": {"path": str(tmp_path / "aot")}},
                private_evidence_root={
                    "path": str(tmp_path / "evidence"),
                    "root_id_sha256": DIGEST,
                },
                toolchain={},
            )
        else:
            record["environment"] = {}
            if getattr(request, "param", None) == "different_root_identity":
                record["output_root"] = {**root_ref, "root_id_sha256": DIGEST}
        path.write_bytes(raw := canonical_json(record))
        paths[stage], deployments[stage] = str(path), sha256(raw)

    authorization = {
        "path": v03_approvals.APPROVALS["prediction"][0],
        "commit": CODE,
        "sha256": AUTH_DIGEST,
    }
    identity = {
        "revision": REVISION,
        "tag_object": CODE,
        "build": {**freeze["build"], "wheel_sha256": CORE_DIGEST},
        "profiles": v03_approvals.PROFILES,
        "registrations": {
            name: {"path": path, "commit": CODE, "sha256": DIGEST}
            for name, path in v03_approvals.REGISTRATION_PATHS.items()
        },
    }
    authority = v03_approvals.Authority(
        v03_approvals._INTERNAL,
        identity=identity,
        authorization=authorization,
        record={**identity, "deployments": deployments},
        deployment_sha256=None,
    )
    freeze["prediction_authorization"] = authorization
    root = v03_approvals.open_root(root_ref, "public_output")
    try:
        marker = v03_approvals.reserve_marker(
            root, "forecast", identity, deployments["forecast"], authorization
        )
        receipt = toolchain_receipt(
            EXPECTATION, deployments["forecast"], AUTH_DIGEST, freeze, CORE_DIGEST
        )
        (tmp_path / "toolchain.json").write_bytes(canonical_json(receipt))
        for reference, filename in (
            (freeze["predictions"], "v03-predictions.json"),
            (freeze["sensitivity"], "v03-sensitivity.json"),
            (freeze["controls"]["ldmatrix"], "v03-ldmatrix-control.json"),
            (freeze["toolchain"], "v03-prediction-toolchain-receipt.json"),
        ):
            moved = (tmp_path / reference["path"]).rename(output / filename)
            reference.update(path=filename, sha256=sha256(moved.read_bytes()))

        def publish_index(stage, marker, names):
            return v03_approvals.publish_index(
                root, stage, marker, {name: sha256((output / name).read_bytes()) for name in names}
            )

        freeze["forecast_run"] = publish_index(
            "forecast", marker, v03_approvals.STAGE_OUTPUTS["forecast"]
        )
        forecast = v03_approvals.read_run(root, "forecast", freeze["forecast_run"]["sha256"])
        marker = v03_approvals.reserve_marker(
            root, "geometry", identity, deployments["geometry"], authorization, forecast
        )
        name = "v03-near-l2-geometry.json"
        (tmp_path / freeze["near_l2"]["path"]).rename(output / name)
        freeze["near_l2"]["path"] = name
        freeze["geometry_run"] = publish_index(
            "geometry", marker, v03_approvals.STAGE_OUTPUTS["geometry"]
        )
    finally:
        root.close()

    def publish():
        return publish_verified_freeze(
            freeze,
            inputs,
            release["inputs"],
            authority=authority,
            checkout=checkout,
            forecast_deployment_path=paths["forecast"],
            geometry_deployment_path=paths["geometry"],
        )

    return freeze, output, root_ref, publish


def test_publish_freeze_checks_two_completed_indexes(indexed_freeze):
    freeze, output, _root_ref, publish = indexed_freeze
    publish()
    assert (output / "v03-freeze-amendment.json").read_bytes() == canonical_json(freeze)
    with pytest.raises(FileExistsError):
        publish()


@pytest.mark.parametrize("indexed_freeze", ("different_root_identity",), indirect=True)
def test_freeze_rejects_deployments_for_different_roots(indexed_freeze):
    _freeze, output, _root_ref, publish = indexed_freeze
    with pytest.raises(ValueError, match="same approved output root"):
        publish()
    assert not (output / "v03-freeze-amendment.json").exists()


def test_freeze_rejects_unauthorized_deployment(indexed_freeze):
    _freeze, output, _root_ref, publish = indexed_freeze
    path = output.parent / "v03-geometry-deployment.json"
    record = json.loads(path.read_bytes())
    record["nonce"] = "b" * 32
    path.write_bytes(canonical_json(record))
    with pytest.raises(ValueError, match="Deployment: bytes differ from the authorized digest"):
        publish()
    assert not (output / "v03-freeze-amendment.json").exists()


def test_freeze_rejects_indexed_geometry_with_invalid_result(indexed_freeze):
    freeze, output, _root_ref, publish = indexed_freeze
    artifact_path = output / freeze["near_l2"]["path"]
    artifact = json.loads(artifact_path.read_bytes())
    artifact["result_sha256"] = DIGEST
    artifact_path.write_bytes(raw := canonical_json(artifact))
    freeze["near_l2"]["sha256"] = sha256(raw)
    index_path = output / freeze["geometry_run"]["path"]
    index = json.loads(index_path.read_bytes())
    artifact_ref = next(ref for ref in index["artifacts"] if ref["path"] == artifact_path.name)
    artifact_ref["sha256"] = freeze["near_l2"]["sha256"]
    index_path.unlink()
    index_path.write_bytes(raw := canonical_json(index))
    freeze["geometry_run"]["sha256"] = sha256(raw)
    with pytest.raises(ValueError, match="Near-L2.*digest"):
        publish()
    assert not (output / "v03-freeze-amendment.json").exists()


@pytest.mark.parametrize("stage", ("forecast", "geometry"))
@pytest.mark.parametrize(
    ("change", "error"),
    (
        ("missing_reference", "expected the .* index reference"),
        ("missing_file", "Index: missing or not canonical"),
        ("bad_sha", "Index: bytes differ from the bound digest"),
        ("missing_sha", "expected the .* index reference"),
    ),
)
def test_freeze_rejects_invalid_completion_index(indexed_freeze, stage, change, error):
    freeze, output, _root_ref, publish = indexed_freeze
    key = f"{stage}_run"
    if change == "missing_reference":
        del freeze[key]
    elif change == "missing_file":
        (output / freeze[key]["path"]).unlink()
    elif change == "missing_sha":
        del freeze[key]["sha256"]
    else:
        freeze[key]["sha256"] = DIGEST

    with pytest.raises(ValueError, match=error):
        publish()
    assert not (output / "v03-freeze-amendment.json").exists()


def test_freeze_rejects_swapped_indexes(indexed_freeze):
    freeze, output, _root_ref, publish = indexed_freeze
    freeze["forecast_run"], freeze["geometry_run"] = freeze["geometry_run"], freeze["forecast_run"]
    with pytest.raises(ValueError, match="expected the forecast index reference"):
        publish()
    assert not (output / "v03-freeze-amendment.json").exists()


def _rewrite_geometry_marker(output, freeze, forecast_sha):
    """Rehash the changed marker and index so that only the forecast edge is invalid."""
    index_path = output / freeze["geometry_run"]["path"]
    index = json.loads(index_path.read_bytes())
    marker = next(ref for ref in index["artifacts"] if ref["path"].endswith(".started.json"))
    marker_path = output / marker["path"]
    record = json.loads(marker_path.read_bytes())
    record["forecast_run"]["sha256"] = forecast_sha
    marker_path.unlink()
    marker_path.write_bytes(raw := canonical_json(record))
    marker["sha256"] = sha256(raw)
    index_path.unlink()
    index_path.write_bytes(raw := canonical_json(index))
    freeze["geometry_run"]["sha256"] = sha256(raw)


def test_freeze_rejects_geometry_marker_naming_another_forecast(indexed_freeze):
    freeze, output, _root_ref, publish = indexed_freeze
    _rewrite_geometry_marker(output, freeze, DIGEST)
    with pytest.raises(ValueError, match="Index: bytes differ from the bound digest"):
        publish()
    assert not (output / "v03-freeze-amendment.json").exists()


def test_freeze_rejects_forecast_replaced_during_geometry_read(indexed_freeze, monkeypatch):
    from validation import v03_predict

    freeze, output, _root_ref, publish = indexed_freeze
    path = output / freeze["forecast_run"]["path"]
    original = path.read_bytes()
    replacement = json.loads(original)
    replacement["timestamp_utc"] = "2026-12-08T15:00:00.000000+00:00"
    modified = canonical_json(replacement)
    _rewrite_geometry_marker(output, freeze, sha256(modified))

    read_geometry_run = v03_predict.read_geometry_run

    def read_with_replacement(*args, **kwargs):
        path.unlink()
        path.write_bytes(modified)
        try:
            return read_geometry_run(*args, **kwargs)
        finally:
            path.write_bytes(original)

    monkeypatch.setattr(v03_predict, "read_geometry_run", read_with_replacement)
    with pytest.raises(ValueError, match="geometry marker refers to another forecast index"):
        publish()
    assert not (output / "v03-freeze-amendment.json").exists()


@pytest.mark.parametrize(
    "field", ("predictions", "sensitivity", "controls", "toolchain", "near_l2")
)
def test_freeze_rejects_archive_ref_outside_its_index(indexed_freeze, field):
    freeze, output, _root_ref, publish = indexed_freeze
    reference = freeze["controls"]["ldmatrix"] if field == "controls" else freeze[field]
    (output / "alternate.json").write_bytes((output / reference["path"]).read_bytes())
    reference["path"] = "alternate.json"

    with pytest.raises(ValueError, match="reference differs from"):
        publish()
    assert not (output / "v03-freeze-amendment.json").exists()


def test_freeze_rejects_cross_role_hard_links(indexed_freeze):
    from validation.v03_predict import _verify_distinct_run_files

    freeze, output, root_ref, _publish = indexed_freeze
    root = v03_approvals.open_root(root_ref, "public_output")
    try:
        forecast = v03_approvals.read_run(root, "forecast")
        geometry = v03_approvals.read_run(root, "geometry")
        # Index verification already checked semantics. Isolate the inode guard with
        # two role names sharing both their bytes and their inode.
        path = output / freeze["near_l2"]["path"]
        path.unlink()
        path.hardlink_to(output / freeze["predictions"]["path"])
        geometry_artifacts = geometry.index["artifacts"]
        geometry_ref = next(ref for ref in geometry_artifacts if ref["path"] == path.name)
        geometry_ref["sha256"] = freeze["predictions"]["sha256"]
        geometry_files = SimpleNamespace(
            reference=geometry.reference, index={"artifacts": geometry_artifacts}
        )
        with pytest.raises(ValueError, match="multiple roles refer to the same path or file"):
            _verify_distinct_run_files(root, forecast, geometry_files)
    finally:
        root.close()
