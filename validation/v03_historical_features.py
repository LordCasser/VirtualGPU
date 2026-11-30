"""Verify historical IR identity before extracting baseline feature inputs."""

import hashlib
import json
import math
import re
from dataclasses import asdict
from pathlib import Path

from validation import attention_baseline, baseline, neusight
from validation.score import check_artifact

GEMM_CONFIG = re.compile(
    r"m([1-9][0-9]*)n([1-9][0-9]*)k([1-9][0-9]*)-w([1-9][0-9]*)-s([1-9][0-9]*)-g([1-9][0-9]*)"
)
LEGACY_PROFILES = {
    "gb10": "6f4c9340e206cc60d05e7557a5acdffd2610e6778ac360ccc22faeb61bc542a1",
    "rtx4070": "3bb13b7307eabb803465a05cbcd939b78a6252bb2c54f3dc761c069ac2a8ed91",
}
LEGACY_BUILDERS = {
    attention_baseline: "219805284419f7947da074374872b5a3cadea0827f41032e16fa7499aa7fddd9",
    baseline: "ba1cc7d6e1798bfdfd66158b3a1c41f0414ba5dd474b05f677fc0862fbbd8766",
    neusight: "b1fc317d0357accc103bcf2bbe2b2463f08ecdccf89a91cdbfb3032c7b4e814b",
}


def artifact_feature_inputs(jit, ir):
    """Return the raw resource and instruction fields of a matched artifact."""
    if jit["status"] != "ok":
        raise ValueError("Historical configuration has no eligible timing artifact")
    identity = check_artifact(jit, ir)
    if identity["status"] != "matched" or not identity["ttgir_match"]:
        raise ValueError(f"Historical timing and IR artifacts differ: {identity}")
    shapes = sorted(
        {
            "x".join(map(str, op["inst_mnk"]))
            for op in ir["body"]["pipeline_loop"]["ops"]
            if op["kind"] == "mma"
        }
    )
    if not shapes or ("mma_shapes" in jit and sorted(set(jit["mma_shapes"])) != shapes):
        raise ValueError("Historical MMA instruction shapes are missing or inconsistent")
    return {
        "registers_per_thread": ir["resources"]["registers_per_thread"],
        "shared_bytes": ir["resources"]["static_smem_bytes"] + ir["launch"]["dynamic_smem_bytes"],
        "mma_shapes": shapes,
    }


def historical_gemm_tile(workload, config, jit, ir, profile, cache):
    _check_cache(cache)
    decoded = gemm_config_from_report(config["config_id"], jit)
    if any(config[key] != value for key, value in decoded.items()):
        raise ValueError("Historical GEMM manifest geometry disagrees with the report")
    fields = artifact_feature_inputs(jit, ir)
    return neusight.tile_features(workload, {**config, **fields}, profile, cache)


ATTENTION_MANIFEST_SHA256 = "c5bd04c81ac3469a1e089a1b71ac32d6746d07c2be8bd7f3f765f4556e4f7aea"
ATTENTION_SUITE_SHA256 = "a1273886f7d48505f90191ce0bbf2df74dd6f9707fe9089551c2e15347ff5cfe"
ATTENTION_FIELDS = {
    "batch": "Z",
    "query_heads": "H",
    "kv_heads": "H_kv",
    "seq_len": "N_CTX",
    "head_dim": "HEAD_DIM",
    "causal": "causal",
}


def _check_cache(cache):
    if cache not in ("warm", "cold"):
        raise ValueError("Unknown historical cache regime")


def _one_row(rows, field, key):
    matches = [row for row in rows if row[field] == key]
    if len(matches) != 1:
        raise ValueError("Historical manifest entry must be unique and present")
    return matches[0]


def _workload_shape(shape, workload):
    return (
        isinstance(shape, list)
        and len(shape) == len(workload)
        and all(
            type(actual) is type(expected) and actual == expected
            for actual, expected in zip(shape, workload.values(), strict=True)
        )
    )


def matched_attention_inputs(device, config_id, report, ir, manifest_bytes, *, suite_bytes=None):
    """Resolve the registered v0.2 attention inputs and check all workload evidence."""
    if hashlib.sha256(manifest_bytes).hexdigest() != ATTENTION_MANIFEST_SHA256:
        raise ValueError("Historical attention manifest SHA-256 mismatch")
    manifest = json.loads(manifest_bytes)
    if device not in ("gb10", "rtx4070"):
        raise ValueError("Unregistered historical attention device")
    cohort = manifest["devices"][device]
    case_id = report["case_id"]
    report_manifest = ATTENTION_MANIFEST_SHA256
    if device == "rtx4070":
        if (
            cohort["manifest"] != "validation/attention-suite.json"
            or cohort["manifest_sha256"] != ATTENTION_SUITE_SHA256
            or suite_bytes is None
            or hashlib.sha256(suite_bytes).hexdigest() != ATTENTION_SUITE_SHA256
        ):
            raise ValueError("Historical RTX 4070 attention requires the bound suite")
        if case_id not in cohort["case_ids"]:
            raise ValueError("Historical attention case is outside the held-out suite")
        rows = json.loads(suite_bytes)
        report_manifest = ATTENTION_SUITE_SHA256
    else:
        rows = {"cases": cohort["cases"], "configs": manifest["configs"]}

    case = _one_row(rows["cases"], "case_id", case_id)
    config = _one_row(rows["configs"], "config_id", config_id)
    if (
        report["split"] != "holdout"
        or case["split"] != "holdout"
        or config_id not in case["config_ids"]
        or report["manifest_sha256"] != report_manifest
        or report["gpu"]["arch"] != cohort["target"]
        or ir["metadata"]["target_arch"] != cohort["target"]
    ):
        raise ValueError("Historical attention report or IR provenance disagrees with the manifest")

    workload = {key: case[key] for key in ATTENTION_FIELDS}
    metadata = ir["metadata"]["config"]
    ir_shape = [metadata.get(key) for key in ATTENTION_FIELDS.values()]
    if (
        not _workload_shape(report.get("shape"), workload)
        or not _workload_shape(ir_shape, workload)
        or (
            "workload" in report
            and not _workload_shape([report["workload"].get(key) for key in workload], workload)
        )
    ):
        raise ValueError("Historical attention workload disagrees across report, manifest and IR")
    jit = report["configs"][config_id]
    _check_attention_config(config_id, config, jit)
    for field, ir_field in (
        ("block_m", "BM"),
        ("block_n", "BN"),
        ("num_warps", "num_warps"),
        ("num_stages", "num_stages"),
    ):
        if config[field] != metadata.get(ir_field):
            raise ValueError("Historical attention IR geometry disagrees with the manifest")
    return workload, {**config, **artifact_feature_inputs(jit, ir)}


def historical_attention_tile(
    device, config_id, report, ir, manifest_bytes, profile, cache, *, suite_bytes=None
):
    _check_cache(cache)
    workload, config = matched_attention_inputs(
        device, config_id, report, ir, manifest_bytes, suite_bytes=suite_bytes
    )
    return attention_baseline.tile_features(workload, config, profile, cache)


def gemm_config_from_report(config_id, jit):
    match = GEMM_CONFIG.fullmatch(config_id)
    if match is None:
        raise ValueError("Invalid historical GEMM configuration key")
    bm, bn, bk, warps, stages, group = map(int, match.groups())
    config = {"tile": [bm, bn, bk], "num_warps": warps, "num_stages": stages, "group_m": group}
    if jit["tile"] != config["tile"] or jit["num_warps"] != warps:
        raise ValueError("Historical GEMM report geometry disagrees with its key")
    return config


def _check_attention_config(config_id, config, jit):
    if (
        config_id
        != f"m{config['block_m']}n{config['block_n']}-w{config['num_warps']}-s{config['num_stages']}"
        or any(config[field] != jit[field] for field in ("num_warps", "num_stages"))
    ):
        raise ValueError("Historical attention report geometry disagrees with its manifest")


def verified_legacy_features(
    family, device, workload, config_id, config, jit, cache, raw_profile, tile
):
    """Recover raw inputs only after reproducing the indexed features exactly."""
    if (
        family not in ("gemm", "attention")
        or device not in LEGACY_PROFILES
        or (family == "attention" and device != "rtx4070")
        or cache not in ("warm", "cold")
        or jit["status"] != "ok"
    ):
        raise ValueError("Unregistered legacy feature source or ineligible timing")
    if hashlib.sha256(raw_profile).hexdigest() != LEGACY_PROFILES[device]:
        raise ValueError("Historical feature replay requires the exact v0.2 profile")
    builder = neusight if family == "gemm" else attention_baseline
    for module in (baseline, builder):
        if (
            hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            != LEGACY_BUILDERS[module]
        ):
            raise ValueError("Historical feature builder differs from v0.2")

    profile = json.loads(raw_profile)
    if family == "gemm":
        config = gemm_config_from_report(config_id, jit)
        geometry = (*config["tile"], config["num_warps"], config["num_stages"], config["group_m"])
        if list(tile["values"][6:12]) != [math.log2(value) for value in geometry]:
            raise ValueError("Historical GEMM key disagrees with the indexed features")
        mma_shapes = jit["mma_shapes"]
        if mma_shapes != ["16x8x16"]:
            raise ValueError("Unexpected MMA instruction shape in registered GEMM reports")
    else:
        _check_attention_config(config_id, config, jit)
        curves = profile["measured"]["compute"]["mma_tflops_per_sm_by_warps"]
        prefix = "mma.sync:f16:f16:f32:"
        mma_shapes = [
            key.removeprefix(prefix)
            for key, curve in curves.items()
            if key.startswith(prefix) and curve
        ]
        if mma_shapes != ["16x8x16"]:
            raise ValueError("The indexed attention MMA shape cannot be inferred uniquely")

    fields = {
        **config,
        "mma_shapes": mma_shapes,
        "registers_per_thread": jit["registers_per_thread"],
        "shared_bytes": jit["shared_bytes"],
    }
    observed = asdict(builder.tile_features(workload, fields, profile, cache))
    observed["values"] = list(observed["values"])
    if observed != tile:
        raise ValueError("Historical feature replay differs from the indexed tile")
    return fields
