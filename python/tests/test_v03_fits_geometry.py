"""Exercise the pre-opening fit and geometry gates without labels or real fits."""

import json
import math
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from validation import v03_approvals, v03_predict, v03_score
from validation.holdout import sha256
from validation.neusight import EfficiencyFit
from validation.v03_artifacts import canonical_json
from validation.v03_fit_historical import _fit_bundle
from validation.v03_fits import (
    HISTORICAL_MANIFEST,
    STAGE2_FAMILY_ROWS,
    load_authorized_fit,
    load_fit_bundle,
    verify_fit_identity,
)
from validation.v03_fits import STAGE2_FEATURE_WIDTH as FEATURE_WIDTHS
from validation.v03_geometry import (
    DIAGNOSTIC_SOURCES,
    HIGH_BYTES,
    LOW_BYTES,
    NEAR_L2_29,
    RESIDENT_WAVE,
    UNCOMPUTABLE_REASON,
    verify_geometry_before_release,
)
from validation.v03_ldmatrix import canonical_ir

DIGEST = "a" * 64
REVISION = "b" * 40
TAG = "c" * 40


@pytest.fixture
def authorized_fit(tmp_path):
    root_path = tmp_path / "forecast"
    root_path.mkdir()
    root_path_ref = {
        "path": str(root_path),
        "root_id_sha256": v03_approvals.provision_root(str(root_path), "public_output"),
    }
    native = {"commit": REVISION, "dirty": False, "result_class": "formal"}
    identity = {
        "revision": REVISION,
        "tag_object": TAG,
        "build": {**native, "wheel_sha256": DIGEST},
        "profiles": v03_approvals.PROFILES,
        "registrations": {
            role: {"path": path, "commit": "d" * 40, "sha256": DIGEST}
            for role, path in v03_approvals.REGISTRATION_PATHS.items()
        },
    }
    timestamp = "2026-12-03T10:01:00.000000+00:00"
    matrix_auth, fit_auth, prediction_auth = (
        {"path": v03_approvals.APPROVALS[stage][0], "sha256": ch * 64, "commit": ch * 40}
        for stage, ch in (("matrix", "1"), ("fit", "2"), ("prediction", "3"))
    )
    environment = {"path": "validation/v03-fit-environment.json", "sha256": DIGEST}
    python = {"implementation": "cpython", "version": "3.12.3", "executable_sha256": DIGEST}

    published = {}

    def publish(path, value):
        raw = value if isinstance(value, bytes) else canonical_json(value)
        (root_path / path).write_bytes(raw)
        published[path] = sha256(raw)
        return {"path": path, "sha256": published[path]}

    def mark(stage, auth):
        path = v03_approvals.marker_name(stage, auth["sha256"])
        return publish(
            path,
            {
                "status": "started",
                "stage": stage,
                "identity": identity,
                "timestamp_utc": timestamp,
                "deployment_sha256": DIGEST,
                "authorization": auth,
            },
        )

    def index(stage, mark_ref):
        with_root = v03_approvals.open_root(root_path_ref, "public_output")
        try:
            expected = {name: published[name] for name in v03_approvals.STAGE_OUTPUTS[stage]}
            return v03_approvals.publish_index(with_root, stage, mark_ref, expected)
        finally:
            with_root.close()

    mark_matrix = mark("matrix", matrix_auth)
    matrix_env = publish("v03-matrix-environment-receipt.json", {"stage": "matrix"})
    fit_code = {path: DIGEST for path in v03_approvals.CODE_ROOTS["fit_code_sha256"]}
    shared = {
        "identity": identity,
        "historical_inputs_sha256": HISTORICAL_MANIFEST,
        "families": {family: [{}] * count for family, count in STAGE2_FAMILY_ROWS.items()},
    }
    matrix_ref = publish(
        "v03-fit-matrix.json",
        {
            **shared,
            "fit_code_sha256": fit_code,
            "environment_receipt": matrix_env,
        },
    )
    inventory_ref = publish("v03-fit-row-inventory.json", shared)
    matrix_run = index("matrix", mark_matrix)
    build_ref = publish(
        "v03-fit-build-receipt.json",
        {
            "identity": identity,
            "environment_expectation": environment,
            "python": python,
            "private_build_sha256": DIGEST,
        },
    )
    comparison = {path: DIGEST for path in v03_approvals.CODE_ROOTS["comparison_code_sha256"]}
    matrix = {
        "historical_inputs_sha256": HISTORICAL_MANIFEST,
        "build_receipt": build_ref,
        "environment_expectation": environment,
        "deployment_sha256": DIGEST,
        "fit_code_sha256": fit_code,
        "comparison_code_sha256": comparison,
    }

    def class_a(family):
        return {"pass": True, "checked_rows": STAGE2_FAMILY_ROWS[family], "failures": []}

    common = {
        "identity": identity,
        "timestamp_utc": timestamp,
        "status": "PASS",
        "deployment_sha256": DIGEST,
        "comparison_code_sha256": comparison,
        "private_environment_sha256": DIGEST,
        "matrix_run": matrix_run,
        "matrix": matrix_ref,
        "row_inventory": inventory_ref,
    }
    stage1 = publish(
        "v03-fit-stage1-receipt.json",
        {
            **common,
            "stage": 1,
            "authorization": matrix_auth,
            "environment_receipt": matrix_env,
            "families": {family: class_a(family) for family in FEATURE_WIDTHS},
        },
    )
    fit = {
        "matrix_run": matrix_run,
        "matrix": matrix_ref,
        "row_inventory": inventory_ref,
        "stage1_receipt": stage1,
        "deployment_sha256": DIGEST,
    }
    mark_fit = mark("fit", fit_auth)
    fit_env = publish("v03-fit-environment-receipt.json", {"stage": "fit"})
    solved = {
        family: (
            EfficiencyFit(np.full(width, -0.0), np.ones(width), np.zeros(width), -0.0),
            np.full(STAGE2_FAMILY_ROWS[family], -0.0),
        )
        for family, width in FEATURE_WIDTHS.items()
    }
    authorizations = {"matrix": (matrix, matrix_auth), "fit": (fit, fit_auth)}
    bundle = _fit_bundle(
        SimpleNamespace(identity=identity, authorizations=authorizations, record=fit),
        fit_env,
        solved,
    )
    difference = dict.fromkeys(("official", "reference", "absolute", "relative", "normalized"), "0")
    stage2 = {
        **common,
        "stage": 2,
        "authorization": fit_auth,
        "stage1_receipt": stage1,
        "environment_receipt": fit_env,
        "epsilon": "0.000001",
        "penalty": "1.0",
        "families": {
            family: {
                "class_a": class_a(family),
                "class_b": {
                    **class_a(family),
                    "maxima": dict.fromkeys("abcde", "0"),
                    "e_worst_row": None,
                    "diagnostics": {
                        **dict.fromkeys(("center", "scale", "weights"), [difference] * width),
                        "intercept": difference,
                        "kappa_inf": "1",
                        "residual_l2_approx": None,
                    },
                },
            }
            for family, width in FEATURE_WIDTHS.items()
        },
    }
    prediction = {
        "release_sha256": DIGEST,
        "score_approval_sha256": DIGEST,
        "toolchain_expectation_sha256": DIGEST,
    }

    def refresh_bundle(raw=None):
        fits = publish("v03-fit-bundle.json", bundle if raw is None else raw)
        (root_path / "v03-fit-run.json").unlink(missing_ok=True)
        fit_run = index("fit", mark_fit)
        prediction.update({"fits": fits, "fit_run": fit_run})
        stage2.update({"fit_run": fit_run, "fits": fits})
        refresh_stage2()

    def refresh_stage2():
        prediction["stage2_receipt"] = publish("v03-fit-stage2-receipt.json", stage2)

    refresh_bundle()
    authorizations["prediction"] = prediction, prediction_auth
    authority = SimpleNamespace(
        identity=identity,
        authorizations=authorizations,
        record=prediction,
        authorization=prediction_auth,
        extra={
            "fit": dict(fit_code),
            "comparison": dict(comparison),
            "environment_expectation": environment,
            "python": python,
        },
    )
    forecast = {
        "revision": REVISION,
        "tag_object": TAG,
        "build": native,
        "profiles": identity["profiles"],
        "release_sha256": DIGEST,
        "score_approval_sha256": DIGEST,
    }
    return SimpleNamespace(
        path=root_path,
        root=root_path_ref,
        authority=authority,
        forecast=forecast,
        bundle=bundle,
        refresh_bundle=refresh_bundle,
        refresh_stage2=refresh_stage2,
        stage2=stage2,
        publish=publish,
    )


def _verify_forecast_evidence(fixture):
    root = v03_approvals.open_root(fixture.root, "public_output")
    authority = fixture.authority
    try:
        verify_fit_identity(authority, fixture.forecast)

        def read_stage(stage, digest):
            return v03_approvals.read_run(root, stage, digest)

        load_authorized_fit(root.descriptor, authority, read_stage)
    finally:
        root.close()


def test_forecast_loads_producer_bundle_bytes_and_preserves_numeric_bits(authorized_fit):
    fi = authorized_fit
    root = v03_approvals.open_root(fi.root, "public_output")
    try:
        run = v03_approvals.read_run(root, "fit", fi.authority.record["fit_run"]["sha256"])
        raw = run.outputs["v03-fit-bundle.json"]
    finally:
        root.close()
    shutil.rmtree(fi.path)

    fits = v03_predict.load_prediction_fits(
        raw, fi.authority.identity, fi.authority.record["fits"]["sha256"]
    )
    assert set(fits) == {"gemm", "attention"}
    for family, coefficients in fits.items():
        assert isinstance(coefficients, EfficiencyFit)
        assert canonical_json(coefficients.to_json()) == canonical_json(
            fi.bundle["fits"][family]["coefficients"]
        )
        assert math.copysign(1.0, coefficients.intercept) == -1.0


@pytest.mark.parametrize("change", ("sha", "tag", "wheel", "registration", "dirty_type"))
def test_forecast_bundle_bytes_require_exact_sha_and_identity(authorized_fit, change):
    from copy import deepcopy

    raw = (authorized_fit.path / "v03-fit-bundle.json").read_bytes()
    identity = deepcopy(authorized_fit.authority.identity)
    digest = sha256(raw)
    if change == "sha":
        digest = "0" * 64
    elif change == "tag":
        identity["tag_object"] = "0" * 40
    elif change == "wheel":
        identity["build"]["wheel_sha256"] = "0" * 64
    elif change == "registration":
        identity["registrations"]["execution"]["sha256"] = "0" * 64
    else:
        identity["build"]["dirty"] = 0
    with pytest.raises(
        ValueError, match="SHA-256 mismatch" if change == "sha" else "authorized identity"
    ):
        v03_predict.load_prediction_fits(raw, identity, digest)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("wrong_native", "identity differs"),
        ("missing_fit_index", "Index: missing"),
        ("missing_matrix_index", "Index: missing"),
        ("wrong_marker", "listed outputs differ"),
        ("wrong_stage1", "bytes differ from the authorized reference"),
        ("wrong_stage2", "Stage 2 receipt digest"),
        ("missing_closure_file", "tagged bindings"),
        ("extra_closure_file", "tagged bindings"),
        ("wrong_closure_digest", "tagged bindings"),
        ("wrong_comparison_digest", "tagged bindings"),
        ("wrong_build_receipt", "metadata differs"),
        ("wrong_build_identity", "Build receipt differs"),
        ("wrong_stage1_identity", "Stage 1 receipt is not PASS"),
        ("stage1_family_pass", "Stage 1 receipt family is not a complete PASS"),
        ("stage1_family_checked_rows", "Stage 1 receipt family is not a complete PASS"),
        ("stage1_family_failures", "Stage 1 receipt family is not a complete PASS"),
        ("wrong_registration", "metadata differs"),
        ("wrong_inventory", "metadata differs"),
        ("wrong_matrix", "metadata differs"),
        ("wrong_environment", "metadata differs"),
        ("stage2_fail", "not PASS"),
        ("stage2_other_index", "binding graph"),
        ("stage2_other_stage1", "binding graph"),
        ("wrong_stage2_path", "Stage 2 receipt path"),
    ],
)
def test_forecast_rejects_unbound_fit_evidence(authorized_fit, change, message):
    fi = authorized_fit
    if change == "wrong_native":
        fi.forecast["build"] = {**fi.forecast["build"], "dirty": True}
    elif change in ("missing_fit_index", "missing_matrix_index"):
        (fi.path / f"v03-{change.split('_')[1]}-run.json").unlink()
    elif change == "wrong_marker":
        next(fi.path.glob(".v03-fit-*.started.json")).write_bytes(b"{}")
    elif change == "wrong_stage1":
        fi.publish("v03-fit-stage1-receipt.json", {})
    elif change == "wrong_stage2":
        fi.publish("v03-fit-stage2-receipt.json", {})
    elif change == "wrong_build_identity":
        name = "v03-fit-build-receipt.json"
        receipt = json.loads((fi.path / name).read_bytes())
        receipt["identity"]["build"]["wheel_sha256"] = "0" * 64
        ref = fi.publish(name, receipt)
        fi.authority.authorizations["matrix"][0]["build_receipt"] = ref
        fi.bundle["build_receipt"] = ref
        fi.refresh_bundle()
    elif change == "wrong_stage1_identity" or change.startswith("stage1_family_"):
        name = "v03-fit-stage1-receipt.json"
        receipt = json.loads((fi.path / name).read_bytes())
        if change == "wrong_stage1_identity":
            receipt["identity"]["build"]["wheel_sha256"] = "0" * 64
        else:
            field = change.removeprefix("stage1_family_")
            receipt["families"]["attention"][field] = {
                "pass": False,
                "checked_rows": STAGE2_FAMILY_ROWS["attention"] - 1,
                "failures": [{"rule": "A04", "row_index": 0, "field": "measured_ns"}],
            }[field]
        ref = fi.publish(name, receipt)
        fi.authority.authorizations["fit"][0]["stage1_receipt"] = ref
        fi.stage2["stage1_receipt"] = ref
        fi.refresh_stage2()
    elif change == "wrong_stage2_path":
        fi.authority.record["stage2_receipt"]["path"] = "other.json"
    elif change in ("missing_closure_file", "extra_closure_file", "wrong_closure_digest"):
        tagged = fi.authority.extra["fit"]
        key = next(iter(tagged))
        if change == "missing_closure_file":
            tagged.pop(key)
        elif change == "extra_closure_file":
            tagged["validation/extra.py"] = DIGEST
        else:
            tagged[key] = "0" * 64
    elif change == "wrong_comparison_digest":
        comparison = fi.authority.extra["comparison"]
        comparison[next(iter(comparison))] = "0" * 64
    elif change == "wrong_registration":
        fi.bundle["identity"] = {**fi.bundle["identity"], "registrations": {}}
        fi.refresh_bundle()
    elif change in ("stage2_fail", "stage2_other_index", "stage2_other_stage1"):
        if change == "stage2_fail":
            fi.stage2["status"] = "FAIL"
        else:
            ref = "fit_run" if change == "stage2_other_index" else "stage1_receipt"
            fi.stage2[ref] = {**fi.stage2[ref], "sha256": "0" * 64}
        fi.refresh_stage2()
    else:
        key = change.removeprefix("wrong_")
        key = {"inventory": "row_inventory", "environment": "environment_receipt"}.get(key, key)
        fi.bundle[key] = {**fi.bundle[key], "sha256": "0" * 64}
        fi.refresh_bundle()
    with pytest.raises(ValueError, match=message):
        _verify_forecast_evidence(fi)


@pytest.mark.parametrize(
    "mutation",
    [
        "trailing_space",
        "duplicate",
        "utf16",
        "overflow",
        "target_int",
        "int_coeff",
        "short_target",
        "short_vector",
        "negative_target",
        "zero_scale",
        "wrong_digest",
    ],
)
def test_fit_loader_rejects_bad_bytes_and_numeric_values(authorized_fit, mutation):
    bundle = authorized_fit.bundle
    entry = bundle["fits"]["gemm"]
    coefficients = entry["coefficients"]
    if mutation == "target_int":
        entry["target"][0] = 0
    if mutation == "int_coeff":
        coefficients["center"][0] = 0
    if mutation == "short_target":
        entry["target"].pop()
    if mutation == "short_vector":
        coefficients["weights"].pop()
    if mutation == "negative_target":
        entry["target"][0] = -1.0
    if mutation == "zero_scale":
        coefficients["scale"][0] = 0.0
    raw = canonical_json(bundle)
    if mutation == "trailing_space":
        raw += b" "
    if mutation == "duplicate":
        raw = raw.replace(b'"intercept":', b'"intercept":0.0,"intercept":', 1)
    if mutation == "utf16":
        raw = raw.decode().encode("utf-16")
    if mutation == "overflow":
        raw = raw.replace(b'"intercept":-0.0', b'"intercept":1e999', 1)
    digest = DIGEST if mutation == "wrong_digest" else sha256(raw)
    with pytest.raises(ValueError):
        load_fit_bundle(raw, digest, identity=authorized_fit.authority.identity)


@pytest.mark.parametrize(
    "change",
    [
        "ok",
        "fit_check",
        "authorization",
        "toolchain_wheel",
        "toolchain_dirty_zero",
        "index",
        "stage_authority",
        "wrong_freeze_addition",
    ],
)
def test_verified_freeze_checks_fit_in_separate_scoring_directory(
    authorized_fit, tmp_path, monkeypatch, change
):
    fi = authorized_fit
    scoring = tmp_path / "scoring"
    freeze = {
        **fi.forecast,
        "timestamp_utc": "2026-12-03T10:04:00+00:00",
        "prediction_authorization": fi.authority.authorization,
        "fits": fi.authority.record["fits"],
        "fit_check": fi.authority.record["stage2_receipt"],
    }
    freeze["toolchain"] = fi.publish(
        "v03-prediction-toolchain-receipt.json",
        {
            "status": "prediction_toolchain_observed",
            "revision": REVISION,
            "tag_object": TAG,
            "build": {**freeze["build"], "dirty": 0}
            if change == "toolchain_dirty_zero"
            else freeze["build"],
            "authorization_sha256": fi.authority.authorization["sha256"],
            "expectation_sha256": DIGEST,
            "core_wheel_sha256": "9" * 64 if change == "toolchain_wheel" else DIGEST,
        },
    )
    shutil.copytree(fi.path, scoring, ignore=shutil.ignore_patterns(v03_approvals.ROOT_ID))
    if change == "fit_check":
        freeze["fit_check"] = {**freeze["fit_check"], "sha256": "0" * 64}
    if change == "authorization":
        freeze["prediction_authorization"] = {
            **freeze["prediction_authorization"],
            "sha256": "0" * 64,
        }
    if change == "index":
        (scoring / "v03-fit-run.json").unlink()
    opened = {"freeze_sha256": DIGEST, "timestamp_utc": "2026-12-03T10:05:00+00:00"}
    monkeypatch.setattr(
        v03_score,
        "read_published",
        lambda main, path, status: (freeze if path == v03_score.FREEZE else opened, DIGEST),
    )
    monkeypatch.setattr(v03_score, "introduction", lambda main, path: sha256(path.encode())[:40])
    monkeypatch.setattr(v03_score, "require_ancestor", lambda *_: None)
    monkeypatch.setattr(v03_score, "require_strict_record", lambda *_: None)
    monkeypatch.setattr(v03_score, "verify_seal_order", lambda *_: None)
    monkeypatch.setattr(v03_score, "published_tag_revision", lambda: REVISION)
    monkeypatch.setattr(v03_score, "verify_score_approval", lambda *_: REVISION)
    monkeypatch.setattr(v03_score, "require_reviewed_code", lambda *_, **kw: REVISION)
    monkeypatch.setattr(v03_score, "verify_scoring_dependencies", lambda: None)
    monkeypatch.setattr(v03_score, "verify_prediction_profiles", lambda *_: None)
    monkeypatch.setattr(v03_score, "require_tagged_core", lambda *_: None)
    monkeypatch.setattr(v03_score, "git", lambda *_: TAG.encode())
    import virtualgpu

    monkeypatch.setattr(
        virtualgpu, "_core", SimpleNamespace(build_info=lambda: freeze["build"]), raising=False
    )

    monkeypatch.setattr(v03_score, "tagged_fit_bindings", lambda *_: fi.authority.extra)

    def authority_reader(checkout, main_pin, frozen_at, reader):
        assert main_pin == "e" * 40
        assert frozen_at == sha256(v03_score.FREEZE.encode())[:40]

        def introduction(path):
            assert path == v03_score.FREEZE
            return "f" * 40 if change == "wrong_freeze_addition" else frozen_at

        assert (
            reader(SimpleNamespace(introduction=introduction), TAG, REVISION) == fi.authority.extra
        )
        cls = (
            v03_approvals.Authority
            if change == "stage_authority"
            else v03_approvals.ScoringAuthority
        )
        return cls(v03_approvals._INTERNAL, **vars(fi.authority))

    monkeypatch.setattr(v03_score, "read_scoring_authority", authority_reader)
    shutil.rmtree(fi.path)
    if change == "ok":
        assert v03_score.verified_freeze("e" * 40, {}, DIGEST, scoring)[0] == freeze
    else:
        message = {
            "fit_check": "freeze differs",
            "authorization": "freeze differs",
            "toolchain_wheel": "frozen forecast wheel",
            "toolchain_dirty_zero": "frozen forecast wheel",
            "index": "Index: missing",
            "stage_authority": "requires its verified scoring authority",
            "wrong_freeze_addition": "freeze commit differs from its published addition",
        }[change]
        with pytest.raises(ValueError, match=message):
            v03_score.verified_freeze("e" * 40, {}, DIGEST, scoring)


@pytest.fixture
def geometry_package(tmp_path):
    from copy import deepcopy

    suite = {
        family: {
            "devices": {
                "gb10": {
                    "cases": [
                        {
                            "case_id": family,
                            "config_ids": ["config", "uncomputable", "failed_cfg", "unsup_cfg"],
                        }
                    ]
                }
            }
        }
        for family in FEATURE_WIDTHS
    }
    wave = {
        key: {
            "config_id": f"cfg-{count}",
            "ctas": count,
            "full_wave_capacity": 96,
            "resident_ctas_per_sm": 2,
            "resources": {"registers_per_thread": 64, "static_smem_bytes": 49152},
        }
        for key, count in RESIDENT_WAVE.items()
    }
    suite["aot"] = {
        "cohorts": {
            "gb10-gemm": {"cases": {key: {"wave_reference": row} for key, row in wave.items()}}
        }
    }
    official = {
        "ir": {
            f"gb10-{family}": {
                family: {
                    "config": {"status": "ok", "sha256": DIGEST},
                    "uncomputable": {"status": "ok", "sha256": DIGEST},
                    "failed_cfg": {
                        "status": "failed",
                        "stage": "capture_aot",
                        "reason": "compile error",
                    },
                    "unsup_cfg": {"status": "unsupported", "reason": ["smem_limit"]},
                }
            }
            for family in FEATURE_WIDTHS
        }
    }
    raw = canonical_ir(official)
    (tmp_path / "official.json").write_bytes(raw)
    freeze = {
        "revision": REVISION,
        "predictions": {"path": "official.json", "sha256": sha256(raw)},
        "profiles": {"gb10": {"sha256": DIGEST}},
    }
    source = dict.fromkeys(DIAGNOSTIC_SOURCES, DIGEST)
    release = {key: DIGEST for key in ("aot", "gemm", "attention")}
    ok_row = {
        "warm": {
            "w1": {"status": "ok", "bytes": LOW_BYTES},
            "w2": {"status": "ok", "bytes": HIGH_BYTES},
        },
        "cold": {
            "w1": {"status": "ok", "bytes": HIGH_BYTES + 1},
            "w2": {"status": "ok", "bytes": LOW_BYTES - 1},
        },
    }
    uncomputable_row = {
        cache: {
            metric: {"status": "uncomputable", "reason": UNCOMPUTABLE_REASON}
            for metric in ("w1", "w2")
        }
        for cache in ("warm", "cold")
    }
    failed_row = {
        cache: {
            metric: {
                "status": "missing",
                "reason": "official IR missing (capture_aot): compile error",
            }
            for metric in ("w1", "w2")
        }
        for cache in ("warm", "cold")
    }
    unsup_row = {
        cache: {
            metric: {"status": "unsupported", "reason": '["smem_limit"]'} for metric in ("w1", "w2")
        }
        for cache in ("warm", "cold")
    }
    rows = {
        family: {
            family: {
                "config": deepcopy(ok_row),
                "uncomputable": deepcopy(uncomputable_row),
                "failed_cfg": deepcopy(failed_row),
                "unsup_cfg": deepcopy(unsup_row),
            }
        }
        for family in FEATURE_WIDTHS
    }
    report = {
        "inputs": {
            "revision": REVISION,
            "target": "sm_121",
            "diagnostic_sources_sha256": source,
            "manifests": {family: DIGEST for family in FEATURE_WIDTHS},
            "aot_sha256": DIGEST,
            "ir_index_sha256": sha256(canonical_ir(official["ir"])),
            "profile_sha256": DIGEST,
            "official_predictions_sha256": freeze["predictions"]["sha256"],
        },
        "rows": rows,
        "configuration_counts": {family: 4 for family in FEATURE_WIDTHS},
        "w1_w2_hits": [
            {
                "family": family,
                "case_id": family,
                "config_id": "config",
                "cache": "warm",
                "metric": metric,
            }
            for family in FEATURE_WIDTHS
            for metric in ("w1", "w2")
        ],
        "resident_wave": wave,
        "near_l2_issue_29": NEAR_L2_29,
    }

    def write():
        report["result_sha256"] = sha256(canonical_ir(report["rows"]))
        payload = canonical_json(report)
        (tmp_path / "geometry.json").write_bytes(payload)
        freeze["near_l2"] = {"path": "geometry.json", "sha256": sha256(payload)}

    return freeze, suite, release, official, source, report, write


def test_geometry_distinguishes_closed_band_and_unavailable(tmp_path, geometry_package):
    freeze, suite, release, official, source, report, write = geometry_package
    write()
    assert (
        verify_geometry_before_release(tmp_path, freeze, suite, release, official, source) == report
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_artifact",
        "missing_case",
        "wrong_config",
        "missing_cache",
        "wrong_digest",
        "wrong_code",
        "bad_flag",
        "unknown_status",
        "incorrect_triplet",
        "combined_near_l2",
        "ok_as_missing",
        "failed_as_uncomputable",
        "failed_stage_mismatch",
        "unsup_as_missing",
        "w1_w2_availability_split",
        "w1_w2_reason_split",
        "uncomputable_as_unsupported",
        "unsupported_as_uncomputable",
    ],
)
def test_geometry_rejects_unbound_or_incomplete_artifacts(tmp_path, geometry_package, mutation):
    freeze, suite, release, official, source, report, write = geometry_package
    if mutation == "missing_case":
        report["rows"]["attention"].clear()
    if mutation == "wrong_config":
        entries = report["rows"]["gemm"]["gemm"]
        entries["other"] = entries.pop("config")
    if mutation == "missing_cache":
        del report["rows"]["gemm"]["gemm"]["config"]["cold"]
    if mutation == "wrong_code":
        report["inputs"]["diagnostic_sources_sha256"] = {}
    if mutation == "bad_flag":
        report["w1_w2_hits"].pop()
    if mutation == "unknown_status":
        report["rows"]["gemm"]["gemm"]["config"]["warm"]["w1"] = {"status": "unknown"}
    if mutation == "incorrect_triplet":
        report["resident_wave"] = {}
    if mutation == "combined_near_l2":
        report["near_l2_issue_29"] = {}
    if mutation == "ok_as_missing":
        report["rows"]["gemm"]["gemm"]["config"]["cold"] = {
            metric: {"status": "missing", "reason": "forged"} for metric in ("w1", "w2")
        }
    if mutation == "failed_as_uncomputable":
        report["rows"]["gemm"]["gemm"]["failed_cfg"]["warm"] = {
            metric: {"status": "uncomputable", "reason": UNCOMPUTABLE_REASON}
            for metric in ("w1", "w2")
        }
    if mutation == "failed_stage_mismatch":
        report["rows"]["gemm"]["gemm"]["failed_cfg"]["warm"] = {
            metric: {
                "status": "missing",
                "reason": "official IR missing (frozen_frontend): compile error",
            }
            for metric in ("w1", "w2")
        }
    if mutation == "unsup_as_missing":
        report["rows"]["gemm"]["gemm"]["unsup_cfg"]["warm"] = {
            metric: {"status": "missing", "reason": '["smem_limit"]'} for metric in ("w1", "w2")
        }
    if mutation == "w1_w2_availability_split":
        report["rows"]["gemm"]["gemm"]["config"]["cold"]["w2"] = {
            "status": "uncomputable",
            "reason": UNCOMPUTABLE_REASON,
        }
    if mutation == "w1_w2_reason_split":
        report["rows"]["gemm"]["gemm"]["uncomputable"]["warm"]["w2"] = {
            "status": "unsupported",
            "reason": "Occupancy(TooMuchSharedMemory { bytes: 1, max: 0 })",
        }
    if mutation == "uncomputable_as_unsupported":
        report["rows"]["gemm"]["gemm"]["uncomputable"]["warm"] = {
            metric: {"status": "unsupported", "reason": UNCOMPUTABLE_REASON}
            for metric in ("w1", "w2")
        }
    if mutation == "unsupported_as_uncomputable":
        report["rows"]["gemm"]["gemm"]["uncomputable"]["warm"] = {
            metric: {"status": "uncomputable", "reason": "Occupancy(TooMuchSharedMemory)"}
            for metric in ("w1", "w2")
        }
    write()
    if mutation == "missing_artifact":
        del freeze["near_l2"]
    if mutation == "wrong_digest":
        freeze["near_l2"]["sha256"] = DIGEST
    with pytest.raises(ValueError):
        verify_geometry_before_release(tmp_path, freeze, suite, release, official, source)


def test_freeze_is_never_published_without_geometry(tmp_path, monkeypatch):
    from validation import v03_predict

    def rejected(*args, **kwargs):
        raise ValueError("The freeze has no independent near-L2 artifact")

    monkeypatch.setattr(v03_predict, "verify_archives", rejected)
    destination = tmp_path / "freeze.json"
    with pytest.raises(ValueError, match="no independent"):
        v03_predict.publish_verified_freeze(
            tmp_path,
            destination,
            {},
            {},
            {},
            expected_authorization_sha256=DIGEST,
            expected_deployment_sha256=DIGEST,
            expected_core_wheel_sha256=DIGEST,
        )
    assert not destination.exists()
