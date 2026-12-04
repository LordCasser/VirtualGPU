"""Preserve #86 dispositions across all rows derived from one configuration."""

import json
import math
from copy import deepcopy

from validation.holdout import sha256
from validation.v02_score import CACHES, METHODS
from validation.v03_aot_identity import compare_artifacts
from validation.v03_ldmatrix import canonical_ir, restore_operand_bytes

SHARED_FAILURE_STAGES = frozenset({"capture_aot", "frozen_frontend", "artifact_match"})


LAUNCH_FIELDS = (
    "launch_overhead_us",
    "host_launch_overhead_us",
    "per_cta_launch_latency_ns",
)
SENSITIVITY_FACTORS = {"0": 0, "0.25": 0.25, "4": 4}
SENSITIVITY_SCENARIOS = {
    f"{field}/{factor}"
    for field in (*LAUNCH_FIELDS, "all_launch_fields")
    for factor in SENSITIVITY_FACTORS
}


def sensitivity_profiles(profile_bytes):
    profile = json.loads(profile_bytes)
    profiles = {}
    for scenario in sorted(SENSITIVITY_SCENARIOS):
        field, factor = scenario.split("/")
        adjusted = deepcopy(profile)
        overhead = adjusted["measured"]["overhead"]
        for name in LAUNCH_FIELDS if field == "all_launch_fields" else (field,):
            value = overhead[name]["value"]
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError("Invalid carried launch value")
            overhead[name]["value"] = value * SENSITIVITY_FACTORS[factor]
        profiles[scenario] = canonical_ir(adjusted)
    return profiles


def prepare_configuration(captured, extract, frontend_errors):
    status = captured["status"]
    if status == "resource_exceeded":
        return None, {"status": "unsupported", "reason": captured["exceeded"]}
    if status == "compile_failed":
        return None, {"status": "failed", "stage": "capture_aot", "reason": captured["reason"]}
    if status != "ok":
        raise ValueError("Unknown released AOT configuration status")
    try:
        ir = extract()
    except frontend_errors as exc:
        return None, {"status": "failed", "stage": "frozen_frontend", "reason": str(exc)}
    comparison = compare_artifacts(captured, ir)
    evidence = {"sha256": sha256(canonical_ir(ir)), "artifact_check": comparison}
    if comparison["status"] != "matched" or not comparison["ttgir_match"]:
        return None, {
            **evidence,
            "status": "failed",
            "stage": "artifact_match",
            "reason": "Frozen artifact differs from capture AOT",
        }
    return ir, {"status": "ok", **evidence}


def _forecast_row(status, method, cache, ir, profile, predict, build):
    if status["status"] == "ok":
        return predict(method, cache, ir, profile)
    row = {key: value for key, value in status.items() if key != "sha256"}
    if method == "core":
        row["build"] = build
    return row


def _methods(status, ir, profile, predict, build, names):
    return {
        cache: {
            method: _forecast_row(status, method, cache, ir, profile, predict, build)
            for method in names
        }
        for cache in CACHES
    }


def forecast_configuration(family, ir, status, profile, sensitivity_profiles, predict, build):
    """Fan out the shared AOT outcome and record the two ldmatrix core arms."""
    official = _methods(status, ir, profile, predict, build, METHODS)
    sensitivity = {
        scenario: _methods(status, ir, variant, predict, build, METHODS)
        for scenario, variant in sensitivity_profiles.items()
    }
    if status["status"] == "ok":
        legacy, receipt = restore_operand_bytes(ir, family)
        legacy_status = {"status": "ok", "sha256": receipt["legacy_ir_sha256"], **receipt}
    else:
        legacy, legacy_status = None, dict(status)
    return {
        "official": official,
        "sensitivity": sensitivity,
        "control": {
            "corrected": {cache: {"core": official[cache]["core"]} for cache in CACHES},
            "legacy": _methods(legacy_status, legacy, profile, predict, build, ("core",)),
        },
        "ir": {"official": status, "legacy": legacy_status},
    }


def prepare_forecast_run(observe_toolchain, generate_archives):
    """Return an unpublished archive bundle only if both boundary checks agree."""
    from validation.v03_toolchain import require_unchanged_toolchain

    before = observe_toolchain()
    archives = generate_archives()
    require_unchanged_toolchain(before, observe_toolchain())
    return archives


def assemble_case_rows(family, case, captured, profile, variants, extract, predict, build, errors):
    """Keep the full registered case inventory in each applicable archive."""
    if set(captured) != set(case["config_ids"]):
        raise ValueError("Released AOT configuration coverage differs from the registered case")

    results = {}
    bodies = {}
    for key in case["config_ids"]:
        ir, status = prepare_configuration(captured[key], lambda key=key: extract(key), errors)
        if ir is not None:
            # The archived digest indexes these exact bytes for the geometry diagnostic.
            bodies[status["sha256"]] = canonical_ir(ir)
        results[key] = forecast_configuration(
            family,
            ir,
            status,
            profile,
            variants,
            lambda method, cache, payload, variant_profile, key=key: predict(
                key, method, cache, payload, variant_profile
            ),
            build,
        )
    return {
        "forecasts": _case_methods(results, lambda row: row["official"], METHODS),
        "sensitivity": {
            name: _case_methods(results, lambda row, name=name: row["sensitivity"][name], METHODS)
            for name in variants
        },
        "controls": {
            name: _case_methods(results, lambda row, name=name: row["control"][name], ("core",))
            for name in ("corrected", "legacy")
        },
        "ir": {
            variant: {key: row["ir"][variant] for key, row in results.items()}
            for variant in ("official", "legacy")
        },
        "ir_bodies": bodies,
    }


def _case_methods(results, branch, names):
    return {
        cache: {
            method: {key: branch(row)[cache][method] for key, row in results.items()}
            for method in names
        }
        for cache in CACHES
    }
