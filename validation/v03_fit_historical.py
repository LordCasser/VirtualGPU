"""Prepare historical fit inputs under the proposed matrix rules.

The isolated file entry provides the matrix and fit commands. Shared
authority and environment checks run before the commands use their inputs.
"""

# ruff: noqa: E402
import _signal
from posix import _exit

# Both os and signal can still be unloaded at isolated startup.
if __name__ == "__main__":
    _signal.signal(_signal.SIGINT, lambda *_: _exit(130))

import argparse
import fcntl
import json
import math
import os
import re
import signal
import stat
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from importlib.machinery import all_suffixes
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile

if __name__ != "__main__":
    from validation import attention_baseline, neusight
    from validation.score import ARTIFACT_HASH_VERSION
    from validation.v02_score import (
        check_cache_control,
        check_receipt,
        require_digest,
        require_timestamp,
        sealed_retry_slots,
    )
    from validation.v03_approvals import (
        PROFILES,
        publish_index,
        read_run,
        require_bound_run,
        require_stage_timestamp,
        reserve_marker,
        write_private_evidence,
    )
    from validation.v03_artifacts import (
        ReleaseFailed,
        Releases,
        open_child,
        open_directory,
        publish_exclusive,
        read_canonical,
        read_regular,
        strict_json,
        unique_object,
    )
    from validation.v03_artifacts import (
        canonical_json as matrix_json,
    )
    from validation.v03_fits import SOURCES
    from validation.v03_historical_features import (
        ATTENTION_FIELDS,
        LEGACY_PROFILES,
        historical_attention_tile,
        historical_gemm_tile,
        verified_legacy_features,
    )
    from validation.v03_historical_fit import (
        FEATURE_WIDTHS,
        ROW_FIELDS,
        ROW_KEY,
        _finite_number,
        checked_tile,
        fit_historical,
        historical_median,
        row_identity,
    )
    from validation.v03_historical_inputs import (
        MANIFEST_LINE,
        MANIFEST_SHA256,
        checked_name,
        verify_historical_inputs,
    )

    _INVENTORY_FIELDS = {*ROW_KEY, "report_sha256"}


PUBLIC_FAILURE = "Historical producer stopped; preserve any existing attempt evidence"

_FAMILIES = ("gemm", "attention")
_AUXILIARY = {
    "build_list.py",
    "copy-log.json",
    "copy_reports.py",
    "report-list.json",
    "index/attention-training-inputs.json",
    "index/fit_historical.py",
    "index/gemm-training-inputs.json",
}
_CACHE_STATES = ("warm", "cold")
_ORDINALS = (1, 2, 3)
# Each tuple binds the public history key and the private copy directory.
_SOURCE_PATHS = {
    "gb10-phase2-primary": ("gb10-phase2-primary", "phase2-gb10/primary/sealed"),
    "gb10-phase2-secondary": ("gb10-phase2-secondary", "phase2-gb10/secondary/sealed"),
    "gb10-v02-gemm": ("v02-gb10-gemm", "v02-gb10/gemm/sealed"),
    "rtx4070-m2-development": ("rtx4070-m2-development", "m2"),
    "rtx4070-phase1-workload": ("rtx4070-phase1-workload-holdout", "holdout-sealed"),
    "rtx4070-v02-gemm": ("v02-rtx4070-gemm", "v02-rtx4070/gemm/sealed"),
    "gb10-v02-attention": ("v02-gb10-attention", "v02-gb10/attention/sealed"),
    "rtx4070-attention-development": (
        "rtx4070-phase4-development",
        "attention-fde371d/development",
    ),
    "rtx4070-attention-holdout": ("rtx4070-phase4-v02-holdout", "attention-fde371d/holdout-sealed"),
}
_M2 = "rtx4070-m2-development"
_P1 = "rtx4070-phase1-workload"
_P2 = {"gb10-phase2-primary": "primary", "gb10-phase2-secondary": "secondary"}
_AD = "rtx4070-attention-development"
_RA = "rtx4070-attention-holdout"
_RG = "rtx4070-v02-gemm"
_IR_COHORTS = {
    _RG: "rtx4070-gemm",
    "gb10-v02-gemm": "gb10-gemm",
    _RA: "rtx4070-attention",
    "gb10-v02-attention": "gb10-attention",
}
_TARGET = {"gb10": "sm_121", "rtx4070": "sm_89"}
_RETRY_CASE = "v02-rtx4070-prefill-1536"
_RETRY_NAME = f"{_RETRY_CASE}-session-2.json"
_RETRY_PREFIX = "results/v02-rtx4070/retry-prefill-1536-session-2/gemm/sealed/"
_RETRY_DIGEST = "d2670a0c060f85ea6808acbece7c50c2c411bcb15aa19ebdb8b01dec763efc22"
_PHASE2_REVISION = "129a6f55d3dcbf5c261a8397296400f91f291fe1"
_PHASE2_ARCHIVE = "8d1744a806d7b45a1e2e4b86dd74a43dce3c9eca599ca3ee43a808ffc172b635"
_PHASE2_HARNESSES = {
    "d42128eea58ba09d831deb6e62861b59de122bbb",
    "42689c8f9e2a6514eab1a9e23806597bafd3a6c2",
    "fd5c94740f7479356aa4e7e1ea8e3570c19fe1f8",
}
_INDEX_SHA = {
    "gemm": "c7924ebec9810b5e112e5df6d76cde48126f175d7905295734db152e2a5323ca",
    "attention": "7940bd244e576fd0efe24aee96659e0bc7c8d47e83efa603aa4f3fc6bb3ec819",
}
_OLD_SOURCES = {
    "gemm": {_M2, _P1, *_P2},
    "attention": {_AD},
}
# From the SHA-bound public v0.2 frozen fit. The features files are not inputs.
_OLD_FEATURES_SHA = {
    "gemm": "bfc99d573e5bb5dd444fbd67c78866451ce07c3673cfa45355a85e9f8d0665e9",
    "attention": "73d8efd90bcde5d4278038130653349a397bbb6819eeb4adda6a8905ce369ab4",
}


def _index_rows(rows, family, *, inventory=False):
    indexed = {}
    for row in rows:
        if inventory:
            if (
                type(row) is not dict
                or row.keys() != _INVENTORY_FIELDS
                or any(type(row[field]) is not str or not row[field] for field in ROW_KEY)
                or row["cache"] not in _CACHE_STATES
            ):
                raise ValueError("Invalid historical inventory row fields")
            key = tuple(row[field] for field in ROW_KEY)
            hashes = row["report_sha256"]
            if type(hashes) is not list or len(hashes) != 3:
                raise ValueError("Expected three effective report digests")
            for digest in hashes:
                require_digest(digest, "Effective report")
        else:
            key = row_identity(row)
        source = SOURCES.get(key[0])
        if (
            source is None
            or source[0] != family
            or (not inventory and source[1:3] != (row["device"], row["original_split"]))
        ):
            raise ValueError("Historical source provenance differs from registration")
        if key in indexed:
            raise ValueError("Duplicate historical row")
        indexed[key] = row
    return indexed


def order_rows(rows, expected_inventory):
    """Validate the synthetic interface and sort by the four registered keys."""
    if any(
        type(data) is not dict or data.keys() != set(_FAMILIES)
        for data in (rows, expected_inventory)
    ):
        raise ValueError("Expected outer GEMM and attention families")
    result = {}
    for family in _FAMILIES:
        expected = _index_rows(expected_inventory[family], family, inventory=True)
        actual = _index_rows(rows[family], family)
        if expected.keys() != actual.keys():
            raise ValueError(f"Missing or extra historical matrix rows in {family}")
        for row in actual.values():
            checked_tile(row, family)
        result[family] = [actual[key] for key in sorted(actual)]
    return result


def _historical_json(raw, digest):
    """Check historical bytes before strict parsing or any legacy comparisons."""
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Historical evidence SHA-256 mismatch")
    result = strict_json(raw)
    if type(result) is not dict and type(result) is not list:
        raise ValueError("Historical evidence must be an object or array")
    return result


def report_plan(history):
    """Derive the report slots from a bound public history object, without member reads."""
    result = {}
    for source, (key, directory) in _SOURCE_PATHS.items():
        family = SOURCES[source][0]
        cases = history[family][key]["cases"]
        count = 9 if family == "gemm" else 8
        if type(cases) is not dict or len(cases) != count:
            raise ValueError("Historical case census differs from registration")
        result[source] = {}
        for case in cases:
            if type(case) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", case):
                raise ValueError("Invalid historical case key")
            caches = {}
            for cache in _CACHE_STATES:
                prefix = directory + ("/clean-cold" if source == _M2 and cache == "cold" else "")
                paths = [f"reports/results/{prefix}/{case}-session-{n}.json" for n in _ORDINALS]
                if (source, case) == (_RG, _RETRY_CASE):
                    paths[1] = f"reports/{_RETRY_PREFIX}{_RETRY_NAME}"
                caches[cache] = tuple(paths)
            result[source][case] = caches
    files = {
        name
        for entries in result.values()
        for caches in entries.values()
        for paths in caches.values()
        for name in paths
    }
    if len(files) != 261 or f"reports/{_RETRY_PREFIX}{_RETRY_NAME}" not in files:
        raise ValueError("Historical report plan differs from the registered census")
    return result, files


def _declared_copy(root):
    """R01: read and verify only the manifest before deriving input names."""
    with Releases(
        lambda: ReleaseFailed("Historical manifest directory could not be closed")
    ) as held:
        directory = held.acquire(open_directory, os.fspath(root))
        raw, _ = read_regular(directory, "SHA256SUMS")
    if sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Historical manifest SHA-256 mismatch")
    files = {}
    for line in raw.decode("ascii").splitlines():
        match = MANIFEST_LINE.fullmatch(line)
        if match is None:
            raise ValueError("Malformed historical manifest entry")
        digest, name = match.groups()
        checked_name(name)
        if name in files:
            raise ValueError("Duplicate historical manifest entry")
        files[name] = digest
    return files


def _bound_copy(root, planned_files, sealed_digests, *, declared=None):
    """Compare names and sealed receipts before the legacy verifier opens members."""
    files = _declared_copy(root) if declared is None else declared
    if files.keys() != planned_files | _AUXILIARY:
        raise ValueError("Historical manifest differs from the independent file plan")
    if any(
        name not in planned_files or files[name] != digest
        for name, digest in sealed_digests.items()
    ):
        raise ValueError("Historical manifest differs from a published receipt")
    inputs = verify_historical_inputs(root)
    if inputs.files != files or inputs.manifest_sha256 != MANIFEST_SHA256:
        raise ValueError("Historical copy differs from the verified manifest")
    return inputs


def canonical_json(data):
    """Use the v0.2 writer's finite, compact JSON byte convention."""
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode(
        "utf-8"
    )


def _nonfinite_json(value):
    raise ValueError(f"Nonfinite historical JSON number: {value}")


def _finite_json_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        _nonfinite_json(value)
    return parsed


def read_fixed_json(raw, expected_sha256):
    """Require the caller's digest and the canonical bytes before consuming a fixed matrix."""
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Fixed historical JSON SHA-256 mismatch")
    try:
        data = json.loads(
            raw,
            object_pairs_hook=unique_object,
            parse_constant=_nonfinite_json,
            parse_float=_finite_json_float,
        )
        canonical = canonical_json(data)
    except RecursionError:
        raise ValueError("Historical JSON nesting is too deep") from None
    if canonical != raw:
        raise ValueError("Expected canonical historical JSON bytes")
    return data


def read_fixed_file(path, expected_sha256):
    """Read the same bytes that are SHA-checked, rejecting symlinked path components."""
    path = Path(path).absolute()
    with Releases(
        lambda: ReleaseFailed("Fixed historical JSON directory could not be closed")
    ) as held:
        directory = held.acquire(open_directory, str(path.parent))
        raw, identity = read_regular(directory, path.name)
        current = held.acquire(open_directory, str(path.parent))
        directory_stat, current_stat = os.fstat(directory), os.fstat(current)
        if (directory_stat.st_dev, directory_stat.st_ino) != (
            current_stat.st_dev,
            current_stat.st_ino,
        ):
            raise ValueError("Fixed historical JSON path was replaced while reading")
        if read_regular(current, path.name) != (raw, identity):
            raise ValueError("Fixed historical JSON path was replaced while reading")
    return read_fixed_json(raw, expected_sha256)


def solve_families(training):
    """Check both row orders before invoking either family solver."""
    if training.keys() != set(_FAMILIES) or any(not training[family] for family in _FAMILIES):
        raise ValueError("Expected nonempty GEMM and attention training rows")
    for family in _FAMILIES:
        keys = map(row_identity, training[family])
        if any(left >= right for left, right in pairwise(keys)):
            raise ValueError(f"Historical {family} row keys must be strictly increasing")
    return {family: fit_historical(training[family], family=family) for family in _FAMILIES}


def _sync_directory(path):
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def publish_once(output, marker, *, attempt, build):
    """Reserve the authorized attempt, then publish a complete JSON without replacement."""
    if output.resolve() == marker.resolve() or os.path.lexists(output):
        raise FileExistsError("Expected a new historical output distinct from the attempt marker")
    with marker.open("xb") as stream:
        stream.write(canonical_json(attempt))
        stream.flush()
        os.fsync(stream.fileno())
    _sync_directory(marker.parent)

    raw = canonical_json(build())
    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(stream.name, output)
    os.unlink(stream.name)
    _sync_directory(output.parent)


def _same_fields(left, right, fields):
    return all(left[field] == right[field] for field in fields)


def _verify_phase2_uuids(reports):
    """K05: DECISIONS-9 replaces the old order-dependent UUID accumulator."""
    try:
        values = [report["gpu"]["uuid"] for report in reports if type(report["gpu"]) is dict]
    except (KeyError, TypeError):
        raise ValueError("Invalid Phase 2 UUID evidence") from None
    if len(values) != len(reports) or not values:
        raise ValueError("Invalid Phase 2 UUID evidence")
    first = values[0]
    if any(bool(value) != bool(first) or (first and value != first) for value in values):
        raise ValueError("Inconsistent Phase 2 UUID evidence")


def _planned_receipts(source, planned, seal, manifest_sha):
    """R03/R06/K03/K05/K09: reconcile published slots before reading report files."""
    if source == _M2 or source == _AD:
        return {}
    if source in _P2:
        if seal["device"] != "GB10":
            raise ValueError("Invalid Phase 2 seal device")
        prefix = f"{_P2[source]}/sealed/"
    else:
        if seal["manifest_sha256"] != manifest_sha:
            raise ValueError("Historical seal manifest SHA mismatch")
        prefix = ""
    reports = {name: row for name, row in seal["reports"].items() if name.startswith(prefix)}
    slots = {
        f"{prefix}{case}-session-{ordinal}.json": caches["warm"][ordinal - 1]
        for case, caches in planned.items()
        for ordinal in _ORDINALS
    }
    if reports.keys() != slots.keys():
        raise ValueError("Historical seal has an unexpected report census")
    if source in _IR_COHORTS:
        # v02_inputs.case_inputs deliberately tests truthiness for both seal flags.
        if (
            set(seal["aot_sha256_by_case"]) != planned.keys()
            or seal.get("pending")
            or seal.get("protocol_failures_without_report")
            or any(row.get("status", "complete") != "complete" for row in reports.values())
        ):
            raise ValueError("Historical seal is incomplete")
        retry_slots = sealed_retry_slots(seal)
        if retry_slots != ({_RETRY_NAME} if source == _RG else set()):
            raise ValueError("Unexpected historical retry slots")
    for receipt in reports.values():
        if source in _IR_COHORTS:
            check_receipt(receipt, "Historical receipt", legacy=source == _RA)
        else:
            require_digest(receipt.get("sha256"), "Historical receipt")
            require_timestamp(receipt.get("timestamp_utc"), "Historical receipt")
    return {path: reports[slot] for slot, path in slots.items()}


def _verify_retry(seal, retry, retry_digest):
    """K10: v02_score.retry_receipts retained metadata; no failed report is read."""
    effective = seal["reports"][_RETRY_NAME]
    history = seal.get("failed_reports", {}).get(_RETRY_NAME)
    if (
        not {"report_path", "repeat_of", "retry_receipt_sha256"} <= effective.keys()
        or not history
        or retry is None
        or retry_digest != effective.get("retry_receipt_sha256")
        or effective["report_path"] != _RETRY_PREFIX + _RETRY_NAME
        or effective["sha256"] != _RETRY_DIGEST
    ):
        raise ValueError("Invalid historical retry linkage")
    original = [row for row in history if row["receipt"]["sha256"] == effective.get("repeat_of")]
    if len(original) != 1 or len(history) != 1:
        raise ValueError("Historical retry does not bind the single failure")
    failure = original[0]["receipt"]
    require_digest(failure.get("sha256"), "Failed receipt")
    require_timestamp(failure.get("timestamp_utc"), "Failed receipt")
    if (
        failure.get("status") != "protocol_failed"
        or original[0]["report_path"] != f"results/v02-rtx4070/gemm/sealed/{_RETRY_NAME}"
    ):
        raise ValueError("Historical retry does not bind the original failed slot")
    expected = {
        "case_id": _RETRY_CASE,
        "session": 2,
        "order_seed": 102,
        "retry_attempt": 1,
        "original_report": _RETRY_NAME,
        "retry_of_sha256": failure["sha256"],
        "original_receipt": failure,
        "retry_report": effective["report_path"],
        "capture_revision": seal["source"]["commit"],
        "manifest_sha256": seal["manifest_sha256"],
        "profile_sha256": seal["profile_sha256"],
        "wave_boundary_sha256": seal["wave_boundary_sha256"],
        "aot_sha256": seal["aot_sha256_by_case"][_RETRY_CASE],
        "original_seal": "validation/v02-rtx4070-gemm-seal.json",
        "retry_receipt": {
            key: effective[key] for key in ("sha256", "timestamp_utc", "status", "complete_blocks")
        },
    }
    if effective.get("order_seed") != 102 or any(
        retry.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("Historical retry receipt differs from its seal")
    if datetime.fromisoformat(effective["timestamp_utc"]) <= datetime.fromisoformat(
        failure["timestamp_utc"]
    ):
        raise ValueError("Historical retry does not follow its failed capture")


def _identity_and_protocol(source, case, report, ordinal, caches, manifest_sha, receipt, seal):
    """K01/K03/K05-K08/K11-K14: checks whose operands are in one report."""
    _, device, split, _ = SOURCES[source]
    if (
        report["case_id"] != case["case_id"]
        or report["split"] != split
        or report["shape"] != case["shape"]
        or report["manifest_sha256"] != manifest_sha
        or (receipt is not None and report["timestamp_utc"] != receipt["timestamp_utc"])
    ):
        raise ValueError("Historical report identity differs")
    protocol = report["protocol"]
    if protocol["blocks"] != 10:
        raise ValueError("Historical report must declare ten blocks")
    if source == _M2:
        # experiment.load_case: the default is for an absent key, never null.
        if not set(caches) <= set(protocol.get("cache_states", _CACHE_STATES)) or (
            "cold" in caches
            and (
                protocol.get("cold_flush") != "read_cg"
                or protocol["eviction_bytes"] < 2 * protocol["l2_bytes"]
            )
        ):
            raise ValueError("Historical M2 cache policy differs")
    elif source != _P1:
        if protocol["order_seed"] != 100 + ordinal or protocol["cache_states"] != list(
            _CACHE_STATES
        ):
            raise ValueError("Historical numbered session protocol differs")
    if source in _P2:
        gpu = report.get("gpu")
        if type(gpu) is not dict or "uuid" not in gpu:
            raise ValueError("Invalid Phase 2 UUID evidence")
        if (
            report["frozen_revision"] != _PHASE2_REVISION
            or report["cohort"] != _P2[source]
            or report["source"]["commit"] not in _PHASE2_HARNESSES
            or report["prediction_archive_sha256"] != _PHASE2_ARCHIVE
            or report["gpu"]["arch"] != "sm_121"
        ):
            raise ValueError("Historical Phase 2 provenance differs")
        if (
            protocol["thermal_warmup_seconds"] < 60
            or protocol["cold_flush"] != "read_cg"
            or protocol["timer"] != "cuda_graph_single_launch"
            or report["complete_blocks"] != 10
        ):
            raise ValueError("Historical Phase 2 cache policy differs")
    if source == _AD:
        workload = {key: case[key] for key in ATTENTION_FIELDS}
        if any(
            type(report["workload"].get(key)) is not type(value) or report["workload"][key] != value
            for key, value in workload.items()
        ):
            raise ValueError("Historical attention development workload differs")
        if protocol["thermal_warmup_seconds"] != 2:
            raise ValueError("Historical attention development warmup differs")
    if source in _IR_COHORTS:
        legacy = source == _RA
        if (
            report["aot_sha256"] != seal["aot_sha256_by_case"][case["case_id"]]
            or report["gpu"]["arch"] != _TARGET[device]
        ):
            raise ValueError("Historical v0.2 capture provenance differs")
        if legacy:
            if report["kernel_key"] != seal["kernel_key"]:
                raise ValueError("Historical reused attention kernel differs")
        elif report["source"] != seal["source"] or report.get("profile_sha256") != seal.get(
            "profile_sha256"
        ):
            raise ValueError("Historical v0.2 source or profile differs")
        if (
            protocol["cold_flush"] != "read_cg"
            or protocol["timer"] != "cuda_graph_single_launch"
            or protocol["l2_bytes"] <= 0
            or protocol["eviction_bytes"] < max(3 * protocol["l2_bytes"], 128 * 1024**2)
            or (device == "gb10" and protocol["thermal_warmup_seconds"] < 60)
            or report.get("complete_blocks", 10 if legacy else None) != 10
            or report.get("collection_status", "complete" if legacy else None) != "complete"
        ):
            raise ValueError("Historical v0.2 cache or completion policy differs")
        check_cache_control(report.get("cache_control_ns"), "Historical capture")


def _trial_grid(source, report, caches, selected, declared):
    """R01/K01/K02/K04/K07/K08/K14: the retained effective sample grid."""
    configs = report["configs"]
    if source in _IR_COHORTS:
        if not configs.keys() <= declared:
            raise ValueError("Unexpected historical declared configuration")
        statuses = {key: configs.get(key, {"status": "missing"})["status"] for key in declared}
    else:
        if source == _AD and configs.keys() != declared:
            raise ValueError("Historical attention suite census differs")
        statuses = {key: row["status"] for key, row in configs.items()}
    if {key for key, status in statuses.items() if status == "ok"} != selected:
        raise ValueError("Historical successful configuration census differs")
    if SOURCES[source][0] == "attention" and any(
        status != "launch_failed" for key, status in statuses.items() if key not in selected
    ):
        raise ValueError("Historical attention launch failure census differs")

    if source in _P2 and selected:
        protocol = report["protocol"]
        if protocol["eviction_bytes"] < max(3 * protocol["l2_bytes"], 128 * 1024**2):
            raise ValueError("Historical Phase 2 cold eviction is undersized")
    timings = {}
    for sample in report["samples"]:
        cache, config, block = (sample[field] for field in ("cache", "config_id", "block"))
        # Only M2 original warm reports have an explicitly ignored regime.
        if source == _M2 and cache == "cold" and caches == ("warm",):
            continue
        if (
            type(block) is not int
            or block not in range(10)
            or cache not in caches
            or config not in selected
        ):
            raise ValueError("Historical sample is outside its effective trial grid")
        if source == _P1:
            jit = configs[config]
            if jit.get("artifact_hash_version") != ARTIFACT_HASH_VERSION or not jit.get(
                "ptx_sha256"
            ):
                raise ValueError(
                    "Historical Phase 1 sampled configuration has invalid JIT evidence"
                )
        key = (cache, config, block)
        value = sample["latency_ns"]
        if key in timings or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid or duplicate historical timing sample")
        timings[key] = value
    if len(timings) != 10 * len(caches) * len(selected):
        raise ValueError("Historical report is missing effective blocks")
    return timings


# R04/R05: compare the recorded cross-session projection, then use validated
# report/IR resources with the registered builders. Unknown fields never enter
# the new matrix, and absent optional fields are not inserted into old reports.
_JIT_FIELDS = (
    "tile",
    "num_warps",
    "num_stages",
    "group_m",
    "registers_per_thread",
    "shared_bytes",
    "mma_shapes",
    "artifact_hash_version",
    "ptx_sha256",
    "ttgir_sha256",
    "grid",
    "compiler",
    "compiler_version",
    "assembler",
    "assembler_version",
    "target_sm_compiled",
    "enable_fp_fusion",
    "ptx_options",
    "disable_ptxas_opt",
)


def _jit_projection(jit):
    combined = {**jit.get("toolchain", {}), **jit}
    if "grid" in combined:
        combined["grid"] = [*combined["grid"], 1, 1][:3]
    return {key: combined[key] for key in _JIT_FIELDS if key in combined}


def _compare_sessions(source, reports, active, caches):
    """K01/K02/K04 and v10 cross-session resource equality."""
    first = reports[0]
    for report in reports[1:]:
        if source == _M2:
            fields = ("gpu", "software", "kernel_sha256")
            protocol = ("clock_policy", "timer", "l2_bytes", "blocks")
            if "cold" in caches:
                protocol += ("eviction_bytes",)
            if (
                not _same_fields(first, report, fields)
                or not _same_fields(first["protocol"], report["protocol"], protocol)
                or {key: jit["status"] for key, jit in first["configs"].items()}
                != {key: jit["status"] for key, jit in report["configs"].items()}
            ):
                raise ValueError("Historical M2 session metadata differs")
        elif source == _P1:
            if not _same_fields(
                first, report, ("case_id", "gpu", "kernel_sha256", "manifest_sha256")
            ) or not _same_fields(
                first["protocol"],
                report["protocol"],
                ("clock_policy", "timer", "l2_bytes", "eviction_bytes"),
            ):
                raise ValueError("Historical Phase 1 session metadata differs")
        if any(
            _jit_projection(first["configs"][config]) != _jit_projection(report["configs"][config])
            for config in active
        ):
            raise ValueError("Historical JIT inputs differ across effective sessions")


def _rebuilt_legacy_tile(source, case, config, report, cache, old_tile, old_profile, profile):
    """R04: the old tile is an oracle for replay only."""
    family, device, _, _ = SOURCES[source]
    workload = case["workload"]
    jit = report["configs"][config["config_id"]]
    fields = verified_legacy_features(
        family,
        device,
        workload,
        config["config_id"],
        config,
        jit,
        cache,
        old_profile,
        old_tile,
    )
    builder = neusight if family == "gemm" else attention_baseline
    return builder.tile_features(workload, fields, profile, cache)


def _rebuilt_ir_tile(source, case, config, report, ir, cache, manifest_raw, suite_raw, profile):
    """R05: require registered JIT/IR match including TTGIR."""
    family, device, _, _ = SOURCES[source]
    if family == "gemm":
        return historical_gemm_tile(
            case["workload"],
            config,
            report["configs"][config["config_id"]],
            ir,
            profile,
            cache,
        )
    return historical_attention_tile(
        device,
        config["config_id"],
        report,
        ir,
        manifest_raw,
        profile,
        cache,
        suite_bytes=suite_raw,
    )


def _new_rows(source, case_id, config_id, cache, values, digests, tile):
    """Create the two narrow rows without converting computed binary64 values."""
    family, device, split, _ = SOURCES[source]
    identity = {"source": source, "case_id": case_id, "config_id": config_id, "cache": cache}
    matrix = {
        **identity,
        "device": device,
        "original_split": split,
        "sample_count": len(values),
        "measured_ns": historical_median(values),
        "tile": {**asdict(tile), "values": list(tile.values)},
    }
    checked_tile(matrix, family)
    return matrix, {**identity, "report_sha256": list(digests)}


def matrix_artifact_bytes(matrix, inventory, *, identity, fit_code_sha256, environment_receipt):
    """Build canonical artifacts after checking the fixed census and sole row formats."""
    ordered = order_rows(matrix, inventory)
    counts = Counter(row["source"] for rows in ordered.values() for row in rows)
    if counts != {source: spec[3] for source, spec in SOURCES.items()} or [
        len(ordered[family]) for family in _FAMILIES
    ] != [3612, 1128]:
        raise ValueError("Historical rows differ from the fixed source census")
    ordered_inventory = {
        family: sorted(inventory[family], key=lambda row: tuple(row[field] for field in ROW_KEY))
        for family in _FAMILIES
    }
    shared = {"identity": identity, "historical_inputs_sha256": MANIFEST_SHA256}
    return (
        matrix_json(
            {
                **shared,
                "fit_code_sha256": fit_code_sha256,
                "environment_receipt": environment_receipt,
                "families": ordered,
            }
        ),
        matrix_json({**shared, "families": ordered_inventory}),
    )


def publish_matrix_artifacts(directory, artifacts):
    """Publish under the fixed names, propagating collisions and interruptions.

    Return hashes of the published bytes. Preserve the first artifact if the
    second write fails.
    """
    matrix_raw, inventory_raw = artifacts
    publish_exclusive(directory, _MATRIX, matrix_raw)
    publish_exclusive(directory, _INVENTORY, inventory_raw)
    return {_MATRIX: sha256(matrix_raw).hexdigest(), _INVENTORY: sha256(inventory_raw).hexdigest()}


_V02_TAG = "ea2ced7e13023f528b859e7ad8860f9373d773e8"
_V02_COMMIT = "e70824b9c3ea5d6818a5bef306ee21c9e5d2d74a"
_V02_FREEZE = "validation/v02-freeze-amendment.json"
_V02_FREEZE_ADDITION = "6d007ac5074c79e7bdf8b6ee1e988867d38943c8"
_V02_FREEZE_BLOB = "f655ed69fc8b01d42d1e1b02773b55a33ca76b74"
_V02_RETRY = "validation/v02-rtx4070-gemm-retry.json"
_V02_SEALS = {
    _RG: "validation/v02-rtx4070-gemm-seal.json",
    "gb10-v02-gemm": "validation/v02-gb10-gemm-seal.json",
    _RA: "validation/attention-holdout-seal.json",
    "gb10-v02-attention": "validation/v02-gb10-attention-seal.json",
}
_IR_INDEX_SHA = "0e035af50243427b72bc74af85efe9061854f20928c52bef6c465dc0beadb264"


def _public_blob_json(history, revision, path, digest):
    raw = history.blob(revision, path)
    return raw, _historical_json(raw, digest)


def _fixed_v02_metadata(history):
    """K15: resolve the v0.2 tag using the existing authority callback reader."""
    legacy_tag = history.legacy_tag()
    if legacy_tag != (_V02_TAG, _V02_COMMIT) or not history.reaches(history.pin, _V02_COMMIT):
        raise ValueError("Historical v0.2 tag identity differs")
    entry = history.entry(history.pin, _V02_FREEZE)
    if (
        entry is None
        or entry[1] != _V02_FREEZE_BLOB
        or history.introduction(_V02_FREEZE) != _V02_FREEZE_ADDITION
        or not history.reaches(_V02_FREEZE_ADDITION, _V02_COMMIT)
    ):
        raise ValueError("Historical v0.2 freeze Git identity differs")
    freeze = strict_json(history.blob(history.pin, _V02_FREEZE))
    if (
        (freeze["result_class"], freeze["tag"], freeze["tag_object"])
        != ("formal", "v0.2-final", _V02_TAG)
        or (freeze["draws"], freeze["seed"], freeze["pair_margin"]) != (32, 17, 0.05)
        or set(freeze["cohort_inputs"]) != set(_IR_COHORTS.values())
    ):
        raise ValueError("Historical v0.2 freeze metadata differs")
    build = freeze["build"]
    if (
        build["commit"] != _V02_COMMIT
        or build["dirty"] is not False
        or build["result_class"] != "formal"
    ):
        raise ValueError("Historical v0.2 build metadata differs")
    for field in ("binary_sha256", "fit_sha256", "aot_index_sha256", "prediction_archive_sha256"):
        require_digest(freeze.get(field), "Historical freeze binding")
    require_timestamp(freeze.get("recorded_utc"), "Historical freeze time")

    profiles = {}
    for device, digest in LEGACY_PROFILES.items():
        raw, _ = _public_blob_json(history, _V02_COMMIT, f"profiles/{device}.json", digest)
        profiles[device] = raw
    _, frozen_fit = _public_blob_json(
        history,
        history.pin,
        "validation/v02-frozen-fit.json",
        freeze["fit_sha256"],
    )
    if (
        frozen_fit["core_revision"] != _V02_COMMIT
        or frozen_fit["tag_object"] != _V02_TAG
        or frozen_fit["profile_sha256"] != LEGACY_PROFILES
        or any(
            frozen_fit["fits"][family]["training_inputs_sha256"] != digest
            for family, digest in _INDEX_SHA.items()
        )
    ):
        raise ValueError("Historical training index provenance differs")
    return freeze, profiles


def _unique_records(rows, key):
    indexed = {}
    for row in rows:
        if row[key] in indexed:
            raise ValueError("Duplicate historical public record")
        indexed[row[key]] = row
    return indexed


def _v02_source(history, freeze, profiles, source):
    """K09/K15: v02_inputs.case_inputs projections with no historical AOT reads."""
    family, device, _, _ = SOURCES[source]
    cohort = freeze["cohort_inputs"][_IR_COHORTS[source]]
    for field in (
        "plan_sha256",
        "manifest_sha256",
        "seal_sha256",
        "profile_sha256",
        "training_inputs_sha256",
    ):
        require_digest(cohort.get(field), "Historical cohort binding")
    plan_raw, plan = _public_blob_json(
        history,
        _V02_COMMIT,
        f"validation/v02-{family}-holdout.json",
        cohort["plan_sha256"],
    )
    seal_path = _V02_SEALS[source]
    seal_raw, seal = _public_blob_json(history, _V02_COMMIT, seal_path, cohort["seal_sha256"])
    if seal_raw != history.blob(history.pin, seal_path):
        raise ValueError("Historical v0.2 seal differs from published bytes")
    device_case = plan["devices"][device]
    if device_case["target"] != _TARGET[device]:
        raise ValueError("Historical v0.2 target differs")
    if source == _RA:
        # v02_inputs.case_inputs and matched_attention_inputs share this suite binding.
        if (
            device_case["manifest"] != "validation/attention-suite.json"
            or device_case["seal"] != seal_path
            or device_case["seal_sha256"] != cohort["seal_sha256"]
            or device_case["manifest_sha256"] != cohort["manifest_sha256"]
        ):
            raise ValueError("Historical reused attention plan differs")
        suite_raw, suite = _public_blob_json(
            history,
            _V02_COMMIT,
            device_case["manifest"],
            cohort["manifest_sha256"],
        )
        cases = _unique_records(
            (row for row in suite["cases"] if row["case_id"] in device_case["case_ids"]),
            "case_id",
        )
        if cases.keys() != set(device_case["case_ids"]) or len(device_case["case_ids"]) != len(
            cases
        ):
            raise ValueError("Historical reused attention case references differ")
        configs = _unique_records(suite["configs"], "config_id")
    else:
        if sha256(plan_raw).hexdigest() != cohort["manifest_sha256"]:
            raise ValueError("Historical v0.2 inline manifest digest differs")
        suite_raw = None
        cases = _unique_records(device_case["cases"], "case_id")
        configs = _unique_records(plan["configs"], "config_id")
    if any(case["split"] != "holdout" for case in cases.values()):
        raise ValueError("Historical v0.2 case split differs")
    profile = strict_json(profiles[device])
    if (
        cohort["profile_sha256"] != LEGACY_PROFILES[device]
        or cohort["profile_revision"] != profile["provenance"]["profile_revision"]
        or cohort["training_inputs_sha256"] != _INDEX_SHA[family]
    ):
        raise ValueError("Historical v0.2 profile or index binding differs")
    if source == _RG:
        retry_raw = history.blob(_V02_COMMIT, _V02_RETRY)
        if retry_raw != history.blob(history.pin, _V02_RETRY):
            raise ValueError("Historical retry is not the published receipt")
        digest = seal["reports"][_RETRY_NAME]["retry_receipt_sha256"]
        _verify_retry(seal, _historical_json(retry_raw, digest), digest)
    return cases, configs, seal, plan_raw, suite_raw


def _read_ir_index(raw, declared):
    """R05: match the entire TSV against independently derived case/config keys."""
    if sha256(raw).hexdigest() != _IR_INDEX_SHA:
        raise ValueError("Historical IR index SHA-256 mismatch")
    lines = raw.decode("ascii").splitlines()
    if not lines or lines[0] != "cohort\tcase\tconfiguration\tir_sha256":
        raise ValueError("Historical IR index header differs")
    indexed = {}
    for line in lines[1:]:
        cohort, case, config, digest = line.split("\t")
        key = (cohort, case, config)
        require_digest(digest, "Historical IR")
        if key in indexed:
            raise ValueError("Duplicate historical IR index key")
        indexed[key] = digest
    if len(indexed) != 1104 or indexed.keys() != declared:
        raise ValueError("Historical IR key census differs")
    return indexed


def _shape_for_case(family, case):
    return case["shape"] if family == "gemm" else [case[key] for key in ATTENTION_FIELDS]


def _case_for_builder(family, case):
    if family == "gemm":
        return {**case, "workload": case["shape"]}
    return {**case, "workload": {key: case[key] for key in ATTENTION_FIELDS}}


def _collect_case(
    inputs,
    source,
    case,
    slots,
    selected,
    declared,
    manifest_sha,
    receipts,
    seal,
    phase2_reports,
    modern_sessions,
    modern_devices,
):
    """Join strict verified bytes by planned slot, then run all report/trial checks.

    selected is the bound old-index or public GEMM case key set. The
    attention eligibility census comes from all three effective reports.
    """
    family, device, _, _ = SOURCES[source]
    report_groups = (
        [(("warm",), slots["warm"]), (("cold",), slots["cold"])]
        if source == _M2
        else [(_CACHE_STATES, slots["warm"])]
    )
    if source != _M2 and selected["warm"] != selected["cold"]:
        raise ValueError("Historical case eligibility differs by regime")
    grouped = {}
    cases_seen = set()
    previous_m2 = None
    for caches, paths in report_groups:
        slot_rows = []
        timings = {}
        for ordinal, path in zip(_ORDINALS, paths, strict=True):
            raw = inputs.read(path)
            report = _historical_json(raw, inputs.files[path])
            receipt = receipts.get(path)
            _identity_and_protocol(
                source, case, report, ordinal, caches, manifest_sha, receipt, seal
            )
            if source == _M2:
                # experiment.load_case compares hardware across both directories.
                if previous_m2 is not None and not _same_fields(
                    report, previous_m2, ("gpu", "software", "kernel_sha256")
                ):
                    raise ValueError("Historical M2 hardware differs across regimes")
                previous_m2 = report
            session = report["session_id"]
            if source == _M2 or source == _P1:
                if session in cases_seen:
                    raise ValueError("Duplicate historical case session")
                cases_seen.add(session)
            elif source in _P2:
                if session in phase2_reports:
                    raise ValueError("Duplicate historical Phase 2 session")
                phase2_reports[session] = report
            elif source in _IR_COHORTS:
                uuid = report["gpu"]["uuid"]
                if (
                    not uuid
                    or uuid != modern_devices.setdefault(device, uuid)
                    or session in modern_sessions
                ):
                    raise ValueError("Inconsistent historical v0.2 device or session")
                modern_sessions.add(session)
            slot_rows.append(report)

        eligible = selected[caches[0]]
        if family == "attention":
            eligible = _attention_eligible(slot_rows, declared)
            if source == _AD and eligible != selected[caches[0]]:
                raise ValueError("Historical attention index and report keys differ")
        for report in slot_rows:
            grid = _trial_grid(source, report, caches, eligible, declared)
            for key, value in grid.items():
                timings.setdefault(key[:2], []).append(value)

        _compare_sessions(source, slot_rows, eligible, caches)
        if source == _M2:
            # Status consistency is retained across the original and replacement sets.
            statuses = [
                {key: jit["status"] for key, jit in report["configs"].items()}
                for report in slot_rows
            ]
            if grouped and statuses[0] != {
                key: jit["status"] for key, jit in grouped["warm"][0][0]["configs"].items()
            }:
                raise ValueError("Historical M2 candidate statuses differ across regimes")
        for cache in caches:
            grouped[cache] = (
                slot_rows,
                [inputs.files[path] for path in paths],
                {key: values for (regime, key), values in timings.items() if regime == cache},
            )
    return grouped


def _verify_old_row(row, values, old):
    """R04: compare old medians and sample counts using legacy numeric equality."""
    if old["sample_count"] != len(values) or old["measured_ns"] != historical_median(values):
        raise ValueError("Historical replay differs from the indexed timing")
    if tuple(old[field] for field in ROW_KEY) != tuple(row[field] for field in ROW_KEY):
        raise ValueError("Historical replay differs from the indexed row key")


def _old_case_rows(source, case, configs, grouped, old_rows, old_profile, profile):
    """R04: produce rows from already verified legacy inputs using the new profile."""
    rows = []
    family = SOURCES[source][0]
    case = _case_for_builder(family, case)
    for cache, (reports, digests, timings) in grouped.items():
        for config_id, values in timings.items():
            key = (source, case["case_id"], config_id, cache)
            old = old_rows[key]
            identity = dict(zip(ROW_KEY, key, strict=True))
            _verify_old_row(identity, values, old)
            config = {"config_id": config_id} if family == "gemm" else configs[config_id]
            tile = _rebuilt_legacy_tile(
                source,
                case,
                config,
                reports[0],
                cache,
                old["tile"],
                old_profile,
                profile,
            )
            rows.append(_new_rows(source, case["case_id"], config_id, cache, values, digests, tile))
    return rows


def _ir_case_rows(source, case, configs, grouped, irs, manifest_raw, suite_raw, profile):
    """R05: verify the exact bound artifact for every effective JIT report."""
    rows = []
    family = SOURCES[source][0]
    case = _case_for_builder(family, case)
    for cache, (reports, digests, timings) in grouped.items():
        for config_id, values in timings.items():
            ir = irs[config_id]
            config = configs[config_id]
            tiles = [
                _rebuilt_ir_tile(
                    source, case, config, report, ir, cache, manifest_raw, suite_raw, profile
                )
                for report in reports
            ]
            rows.append(
                _new_rows(source, case["case_id"], config_id, cache, values, digests, tiles[0])
            )
    return rows


def _planned_sources(history, revision, history_sha):
    """Resolve the allowed public metadata and the exact report/IR input plan.

    The caller supplies the verified v0.3 tag and published history from
    the authority callback; this helper does not launch Git or open reports.
    """
    _, registered = _public_blob_json(
        history,
        revision,
        "validation/v03-holdout-history.json",
        history_sha,
    )
    slots, filenames = report_plan(registered)
    freeze, profiles = _fixed_v02_metadata(history)
    sources = {}
    sealed_digests = {}
    ir_keys = set()
    for source, (history_key, _) in _SOURCE_PATHS.items():
        family, _, split, _ = SOURCES[source]
        entry = registered[family][history_key]
        manifest_sha = entry["manifest_sha256"]
        require_digest(manifest_sha, "Historical manifest")
        plan_raw, suite_raw = None, None
        if source in _IR_COHORTS:
            cases, configs, seal, plan_raw, suite_raw = _v02_source(
                history, freeze, profiles, source
            )
            if manifest_sha != seal["manifest_sha256"]:
                raise ValueError("Historical public manifest bindings differ")
        elif source == _AD:
            _, suite = _public_blob_json(
                history, revision, "validation/attention-suite.json", manifest_sha
            )
            cases = _unique_records(
                (case for case in suite["cases"] if case["split"] == "development"),
                "case_id",
            )
            configs, seal = _unique_records(suite["configs"], "config_id"), None
        else:
            cases = {
                case: {"case_id": case, "shape": shape, "split": split}
                for case, shape in entry["cases"].items()
            }
            configs, seal = {}, None
            if source == _P1 or source in _P2:
                path, digest = (
                    (
                        "validation/holdout-seal.json",
                        "14df3e947b38ea7f7cd9cda9be0ad7bcad33213b75506379ef9e47575f293ce9",
                    )
                    if source == _P1
                    else (
                        "validation/phase2-gb10-seal.json",
                        "d9a883e0335932673ae93692d65c19eb4ea87f67de9eac5a66e80d08be09651c",
                    )
                )
                _, seal = _public_blob_json(history, revision, path, digest)
        if cases.keys() != entry["cases"].keys():
            raise ValueError("Historical public case keys differ")
        for key, case in cases.items():
            shape = _shape_for_case(family, case)
            comparable = shape if family == "gemm" else case["seq_len"]
            if comparable != entry["cases"][key] or case["split"] != split:
                raise ValueError("Historical public case geometry differs")
            case = {**case, "shape": shape}
            cases[key] = case
            if configs:
                wanted = case["config_ids"]
                if len(wanted) != len(set(wanted)) or not set(wanted) <= configs.keys():
                    raise ValueError("Historical public configuration keys differ")
                if source in _IR_COHORTS:
                    ir_keys.update((_IR_COHORTS[source], key, config) for config in wanted)
        receipts = _planned_receipts(source, slots[source], seal, manifest_sha)
        sealed_digests.update({path: row["sha256"] for path, row in receipts.items()})
        sources[source] = (cases, configs, seal, receipts, manifest_sha, plan_raw, suite_raw)

    ir_raw = history.blob(revision, "docs/results/analysis/v0.3-r1-speed-ir-sha256.tsv")
    training_profiles = {
        device: _public_blob_json(history, revision, ref["path"], ref["sha256"])[1]
        for device, ref in PROFILES.items()
    }
    return (
        sources,
        profiles,
        slots,
        filenames,
        sealed_digests,
        _read_ir_index(ir_raw, ir_keys),
        training_profiles,
    )


def _verified_matrix_inputs(root, history, revision, history_sha):
    """Read the manifest, derive the public plan and only then admit members."""
    declared = _declared_copy(root)
    public_plan = _planned_sources(history, revision, history_sha)
    filenames, receipts = public_plan[3:5]
    return _bound_copy(root, filenames, receipts, declared=declared), public_plan


def _ir_records(root, index, cohort, case_id, eligible):
    if not eligible:
        return {}
    result = {}
    with Releases(lambda: ReleaseFailed("Historical IR directory could not be closed")) as held:
        directory = held.acquire(open_directory, os.fspath(root))
        for name in ("ir", cohort, case_id):
            directory = held.acquire(open_child, directory, name)
        for config in sorted(eligible):
            raw, _ = read_regular(directory, f"{config}.json")
            result[config] = _historical_json(raw, index[cohort, case_id, config])
    return result


def _attention_eligible(reports, declared):
    """DECISIONS-21: use the three SHA-verified effective reports."""
    first = None
    for report in reports:
        configs = report["configs"]
        if type(configs) is not dict or configs.keys() != declared:
            raise ValueError("Historical attention configuration census differs")
        statuses = {
            key: jit.get("status") if type(jit) is dict else None for key, jit in configs.items()
        }
        if any(status not in ("ok", "launch_failed") for status in statuses.values()):
            raise ValueError("Historical attention status is not registered")
        if first is not None and statuses != first:
            raise ValueError("Historical attention status differs across sessions")
        first = statuses
    return {key for key, status in first.items() if status == "ok"}


def _collect_prepared_rows(inputs, source_plan, slots, old_rows, ir_index):
    """Validate key selection and session evidence before rebuilding features."""
    by_case = {}
    for source, case, config, cache in old_rows:
        if case not in source_plan[source][0]:
            raise ValueError("Historical eligible key has an unexpected case or cache")
        by_case.setdefault((source, case, cache), set()).add(config)
    phase2, modern_sessions, modern_devices = {}, set(), {}
    data = {}
    for source, (cases, _configs, seal, receipts, manifest_sha, _, _) in source_plan.items():
        family = SOURCES[source][0]
        retained = excluded = 0
        for case, specimen in cases.items():
            declared = set(specimen.get("config_ids", ()))
            eligible = {
                cache: declared
                if source in _IR_COHORTS
                else by_case.get((source, case, cache), set())
                for cache in _CACHE_STATES
            }
            if declared and any(not keys <= declared for keys in eligible.values()):
                raise ValueError("Historical eligible configuration is not registered")
            group = _collect_case(
                inputs,
                source,
                specimen,
                slots[source][case],
                eligible,
                declared,
                manifest_sha,
                receipts,
                seal,
                phase2,
                modern_sessions,
                modern_devices,
            )
            data[source, case] = group
            retained += sum(len(timings) for _, _, timings in group.values())
            if family == "attention":
                excluded += _attention_excluded(source, case, declared, group, ir_index)
        _verify_source_census(source, retained, excluded)
    if len(phase2) != 54:
        raise ValueError("Historical Phase 2 session census differs")
    _verify_phase2_uuids(list(phase2.values()))
    return data


def _verify_source_census(source, retained, excluded):
    family, _, _, expected = SOURCES[source]
    if retained != expected:
        raise ValueError("Historical eligible keys differ from the fixed source census")
    if family == "attention" and excluded != 40:
        raise ValueError("Historical attention exclusion census differs")


def _attention_excluded(source, case, declared, group, ir_index):
    warm, cold = (group[cache][2].keys() for cache in _CACHE_STATES)
    if warm != cold:
        raise ValueError("Historical attention eligibility differs by regime")
    failed = declared - warm
    if source in _IR_COHORTS and any(
        (_IR_COHORTS[source], case, config) not in ir_index for config in failed
    ):
        raise ValueError("Historical attention failure is missing its IR index entry")
    return len(failed)


def _prepare_matrix_rows(inputs, ir_root, public_plan):
    """Build both families from the verified copy and the bound public plan."""
    sources, profiles, slots, filenames, receipts, ir_index, training_profiles = public_plan
    if (
        inputs.manifest_sha256 != MANIFEST_SHA256
        or inputs.files.keys() != filenames | _AUXILIARY
        or any(inputs.files[path] != digest for path, digest in receipts.items())
    ):
        raise ValueError("Historical copy differs from the verified manifest")
    old_rows = {}
    for family in _FAMILIES:
        old_rows.update(_read_legacy_index(inputs, family))
    groups = _collect_prepared_rows(inputs, sources, slots, old_rows, ir_index)
    matrix = {family: [] for family in _FAMILIES}
    inventory = {family: [] for family in _FAMILIES}
    for (source, case_id), group in groups.items():
        family, device, _, _ = SOURCES[source]
        cases, configs, _, _, _, manifest_raw, suite_raw = sources[source]
        case = cases[case_id]
        profile = training_profiles[device]
        if source in _IR_COHORTS:
            eligible = {config for _, _, timings in group.values() for config in timings}
            irs = _ir_records(ir_root, ir_index, _IR_COHORTS[source], case_id, eligible)
            pairs = _ir_case_rows(
                source, case, configs, group, irs, manifest_raw, suite_raw, profile
            )
        else:
            pairs = _old_case_rows(
                source, case, configs, group, old_rows, profiles[device], profile
            )
        for row, evidence in pairs:
            matrix[family].append(row)
            inventory[family].append(evidence)
    return order_rows(matrix, inventory), {
        family: sorted(rows, key=lambda row: tuple(row[field] for field in ROW_KEY))
        for family, rows in inventory.items()
    }


def _read_legacy_index(inputs, family):
    """R04: validate the historical writer's original transport after SHA checks."""
    digest = _INDEX_SHA[family]
    name = f"index/{family}-training-inputs.json"
    if inputs.files[name] != digest:
        raise ValueError("Historical training index binding differs")
    index = _historical_json(inputs.read(name), digest)
    if type(index) is not dict or index.keys() != {
        "features_sha256",
        "profile_sha256",
        "historical_file_sha256",
        "rows",
    }:
        raise ValueError("Unexpected historical training index fields")
    if (
        index["features_sha256"] != _OLD_FEATURES_SHA[family]
        or index["profile_sha256"] != LEGACY_PROFILES
    ):
        raise ValueError("Historical training index metadata differs")
    files = index["historical_file_sha256"]
    if type(files) is not dict or not files:
        raise ValueError("Invalid historical training index file digest map")
    # These are historical path spellings. Never resolve them against the copy.
    for path, file_digest in files.items():
        checked_name(path)
        require_digest(file_digest, "Historical training index file")
    if type(index["rows"]) is not list:
        raise ValueError("Expected historical training index row array")
    rows = {}
    preceding = None
    for row in index["rows"]:
        key = _legacy_row_key(row, family)
        if preceding is not None and key <= preceding:
            raise ValueError("Historical training index keys are not strictly increasing")
        rows[key] = row
        preceding = key
    if Counter(key[0] for key in rows) != {
        source: SOURCES[source][3] for source in _OLD_SOURCES[family]
    }:
        raise ValueError("Historical training index source census differs")
    return rows


def _legacy_row_key(row, family):
    if type(row) is not dict or row.keys() != ROW_FIELDS | {"split"}:
        raise ValueError("Unexpected historical training index row fields")
    key = row_identity(row)
    if (
        key[0] not in _OLD_SOURCES[family]
        or (row["device"], row["original_split"]) != SOURCES[key[0]][1:3]
        or row["split"] != "development"
    ):
        raise ValueError("Historical training index row provenance differs")
    measured, count = row["measured_ns"], row["sample_count"]
    if type(count) is not int or count != 30 or not _finite_number(measured) or measured <= 0:
        raise ValueError("Invalid historical training index timing")
    tile = row["tile"]
    if type(tile) is not dict or tile.keys() != {"values", "wave_floor_ns", "waves", "launch_ns"}:
        raise ValueError("Unexpected historical training index tile fields")
    values, floor, waves, launch = (
        tile[k] for k in ("values", "wave_floor_ns", "waves", "launch_ns")
    )
    if (
        type(values) is not list
        or len(values) != FEATURE_WIDTHS[family]
        or not all(_finite_number(value) for value in values)
        or not _finite_number(floor)
        or floor <= 0
        or type(waves) is not int
        or not _finite_number(waves)
        or waves <= 0
        or not _finite_number(launch)
        or launch < 0
    ):
        raise ValueError("Invalid historical training index tile")
    return key


_MATRIX = "v03-fit-matrix.json"
_INVENTORY = "v03-fit-row-inventory.json"
_BUILD = "v03-fit-build-receipt.json"
_STAGE1 = "v03-fit-stage1-receipt.json"
_FIT_SETTINGS = {
    "target": "log(max(((measured_ns - launch_ns) / waves) / wave_floor_ns, 1.0))",
    "normalization": "feature_mean_population_std",
    "ridge_penalty": 1.0,
}


def _artifact_ref(name, raw):
    return {"path": name, "sha256": sha256(raw).hexdigest()}


def _read_bound_artifact(root, name, expected):
    root.recheck()
    raw, _ = read_regular(root.descriptor, name)
    if _artifact_ref(name, raw) != expected:
        raise ValueError("An approved producer artifact differs")
    return read_canonical(raw)


def _fit_prerequisites(root, authority, environment):
    """Check the approved, completed matrix and independent PASS before fitting."""
    matrix_approval, matrix_ref = authority.authorizations["matrix"]
    approval = authority.record
    run = read_run(root, "matrix", approval["matrix_run"]["sha256"])
    require_bound_run(run, matrix_ref, matrix_approval["deployment_sha256"], authority.identity)
    if run.reference != approval["matrix_run"]:
        raise ValueError("The approved matrix run reference differs")
    outputs = run.outputs
    for name, key in ((_MATRIX, "matrix"), (_INVENTORY, "row_inventory")):
        if _artifact_ref(name, outputs[name]) != approval[key]:
            raise ValueError("An approved matrix input reference differs")
    matrix = read_canonical(outputs[_MATRIX])
    inventory = read_canonical(outputs[_INVENTORY])
    env_name = "v03-matrix-environment-receipt.json"
    env_raw = outputs[env_name]
    env_ref = _artifact_ref(env_name, env_raw)
    environment.require_receipt(read_canonical(env_raw), "matrix")
    shared = {"identity": authority.identity, "historical_inputs_sha256": MANIFEST_SHA256}
    matrix_fields = {
        **shared,
        "fit_code_sha256": matrix_approval["fit_code_sha256"],
        "environment_receipt": env_ref,
    }
    for document, expected in ((matrix, matrix_fields), (inventory, shared)):
        if (
            type(document) is not dict
            or document.keys() != expected.keys() | {"families"}
            or any(
                matrix_json(document[key]) != matrix_json(value) for key, value in expected.items()
            )
            or type(document["families"]) is not dict
            or document["families"].keys() != set(_FAMILIES)
            or any(type(rows) is not list for rows in document["families"].values())
        ):
            raise ValueError("Completed matrix artifact identity or fields differ")
    rows = order_rows(matrix["families"], inventory["families"])
    counts = Counter(row["source"] for family in _FAMILIES for row in rows[family])
    if counts != {source: spec[3] for source, spec in SOURCES.items()}:
        raise ValueError("Completed matrix source counts differ")
    for family in _FAMILIES:
        actual = rows[family]
        if matrix["families"][family] != actual or [
            tuple(row[field] for field in ROW_KEY) for row in inventory["families"][family]
        ] != [row_identity(row) for row in actual]:
            raise ValueError("Completed matrix and row inventory order differ")

    receipt = _read_bound_artifact(root, _STAGE1, approval["stage1_receipt"])
    _require_stage1_pass(
        receipt,
        {
            "stage": 1,
            "status": "PASS",
            "identity": authority.identity,
            "authorization": matrix_ref,
            "deployment_sha256": matrix_approval["deployment_sha256"],
            "comparison_code_sha256": matrix_approval["comparison_code_sha256"],
            "matrix_run": run.reference,
            "matrix": approval["matrix"],
            "row_inventory": approval["row_inventory"],
            "environment_receipt": env_ref,
        },
        {family: len(rows[family]) for family in _FAMILIES},
    )
    return rows


def _require_stage1_pass(receipt, bindings, counts):
    if (
        type(receipt) is not dict
        or receipt.keys()
        != bindings.keys() | {"timestamp_utc", "private_environment_sha256", "families"}
        or type(receipt["stage"]) is not int
        or any(matrix_json(receipt[key]) != matrix_json(value) for key, value in bindings.items())
        or type(receipt["families"]) is not dict
        or receipt["families"].keys() != counts.keys()
    ):
        raise ValueError("The independent stage 1 receipt is not an approved PASS")
    require_stage_timestamp(receipt["timestamp_utc"], "Stage 1 receipt")
    require_digest(receipt["private_environment_sha256"], "Stage 1 environment")
    for family, count in counts.items():
        result = receipt["families"][family]
        if (
            type(result) is not dict
            or result.keys() != {"pass", "checked_rows", "failures"}
            or result["pass"] is not True
            or type(result["checked_rows"]) is not int
            or result["checked_rows"] != count
            or result["failures"] != []
        ):
            raise ValueError("The independent stage 1 family is not a complete PASS")


def _fit_bundle(authority, environment_ref, solved):
    matrix_approval, _ = authority.authorizations["matrix"]
    return {
        "identity": authority.identity,
        "historical_inputs_sha256": MANIFEST_SHA256,
        "fit_code_sha256": matrix_approval["fit_code_sha256"],
        "matrix": authority.record["matrix"],
        "row_inventory": authority.record["row_inventory"],
        "environment_receipt": environment_ref,
        "build_receipt": matrix_approval["build_receipt"],
        "sources": {
            source: {"family": family, "device": device, "original_split": split, "rows": count}
            for source, (family, device, split, count) in SOURCES.items()
        },
        "settings": _FIT_SETTINGS,
        "fits": {
            family: {
                "target": target.tolist(),
                "coefficients": fit.to_json(),
            }
            for family, (fit, target) in solved.items()
        },
    }


def produce_stage(stage, authority, deployment, root, evidence, environment, *, on_started=None):
    """Run one matrix or fit attempt with verified stage authority and runtime."""
    if stage not in ("matrix", "fit"):
        raise ValueError("Unknown historical producer stage")
    matrix_approval, _ = authority.authorizations["matrix"]
    if matrix_approval["historical_inputs_sha256"] != MANIFEST_SHA256:
        raise ValueError("The published historical manifest binding differs")
    environment.require_build(_read_bound_artifact(root, _BUILD, matrix_approval["build_receipt"]))
    training = _fit_prerequisites(root, authority, environment) if stage == "fit" else None
    before = environment.observe()
    marker = reserve_marker(
        root, stage, authority.identity, authority.deployment_sha256, authority.authorization
    )
    if on_started is not None:
        on_started()
    if stage == "matrix":
        inputs = deployment["input_roots"]
        public = authority.extra["historical_history"]
        plan = _planned_sources(public, authority.revision, public.history_sha256)
        verified = _bound_copy(inputs["historical_inputs"]["path"], plan[3], plan[4])
        result = _prepare_matrix_rows(verified, inputs["historical_ir"]["path"], plan)
    else:
        result = solve_families(training)
    after = environment.observe()
    private_raw, public_raw = environment.receipts(stage, before, after)
    env_name = f"v03-{stage}-environment-receipt.json"
    env_reference = _artifact_ref(env_name, public_raw)
    if stage == "matrix":
        artifacts = matrix_artifact_bytes(
            *result,
            identity=authority.identity,
            fit_code_sha256=matrix_approval["fit_code_sha256"],
            environment_receipt=env_reference,
        )
    else:
        bundle = matrix_json(_fit_bundle(authority, env_reference, result))
    write_private_evidence(evidence, stage, f"v03-{stage}-private-environment.json", private_raw)
    root.recheck()
    if stage == "matrix":
        expected = publish_matrix_artifacts(root.descriptor, artifacts)
    else:
        bundle_name = "v03-fit-bundle.json"
        publish_exclusive(root.descriptor, bundle_name, bundle)
        expected = {bundle_name: sha256(bundle).hexdigest()}
    root.recheck()
    publish_exclusive(root.descriptor, env_name, public_raw)
    expected[env_name] = env_reference["sha256"]
    return publish_index(root, stage, marker, expected)


class _ProducerArguments(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Use the fixed historical producer stage and its deployment path\n")


def _require_validation_namespace(checkout):
    # This check runs before importing anything from the checkout.
    validation = Path(checkout) / "validation"
    if not stat.S_ISDIR(validation.lstat().st_mode):
        raise ValueError("Expected a real validation directory")
    # Fixed transitive imports used by the two fitting authorization paths.
    modules = (
        "v03_fit_environment",
        "v03_approvals",
        "v03_artifacts",
        "v03_fit_closure",
        "v03_dependencies",
        "holdout",
    )
    suffixes = all_suffixes()
    alternatives = [
        stem.with_name(stem.name + suffix)
        for stem in (validation, validation / "__init__")
        for suffix in suffixes
    ]
    for name in modules:
        if not stat.S_ISREG((validation / (name + ".py")).lstat().st_mode):
            raise ValueError("Expected a regular pre-authorization module")
        alternatives.append(validation / name)
        alternatives.extend(validation / (name + suffix) for suffix in suffixes if suffix != ".py")
    for alternative in alternatives:
        try:
            alternative.lstat()
        except FileNotFoundError:
            continue
        raise ValueError("The validation namespace is shadowed")


def _silence_output():
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        os.dup2(null, 2)
    finally:
        if null > 2:
            os.close(null)


def _main():
    """File entry under the approved isolated interpreter startup."""
    signal.signal(signal.SIGINT, signal.default_int_handler)
    parser = _ProducerArguments(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("matrix", "fit"))
    parser.add_argument("deployment")
    args = parser.parse_args()
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        parser.exit(1, "Historical producer requires -I -S -B\n")
    checkout = str(Path(__file__).absolute().parents[1])
    default_paths = list(sys.path)
    if checkout in default_paths:
        parser.exit(1, "Unexpected historical producer import paths\n")
    stderr = fcntl.fcntl(2, fcntl.F_DUPFD_CLOEXEC, 3)
    try:
        _require_validation_namespace(checkout)
        _silence_output()
        sys.path.append(checkout)
        from validation.v03_fit_environment import run_producer

        run_producer(checkout, args.stage, args.deployment, default_paths)
    except (Exception, SystemExit, KeyboardInterrupt) as error:
        os.write(stderr, (PUBLIC_FAILURE + "\n").encode("utf-8"))
        raise SystemExit(130 if isinstance(error, KeyboardInterrupt) else 1) from None
    finally:
        os.close(stderr)


if __name__ == "__main__":
    _main()
