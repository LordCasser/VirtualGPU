"""Validate the independent pre-opening GB10 geometry artifact."""

import json
import os
import re
from pathlib import PurePosixPath

from validation.holdout import sha256
from validation.v02_inputs import TARGETS
from validation.v03_approvals import (
    INDEX_KEYS,
    STAGE_OUTPUTS,
    AuthorityError,
    Root,
    Run,
    checked_identity,
    index_name,
    marker_name,
    output_names,
    read_run,
    require_bound_run,
    require_stage_timestamp,
    utc_now,
)
from validation.v03_artifacts import (
    ReleaseFailed,
    Releases,
    canonical_json,
    create_exclusive,
    open_child,
    open_directory,
    publish_exclusive,
    read_canonical,
    read_regular,
    strict_json,
)
from validation.v03_fits import (
    FIT_BUNDLE_SETTINGS as FIT_BUNDLE_SETTINGS,
)
from validation.v03_fits import (
    FIT_BUNDLE_SOURCES as FIT_BUNDLE_SOURCES,
)
from validation.v03_fits import (
    STAGE2_FAMILY_ROWS as STAGE2_FAMILY_ROWS,
)
from validation.v03_fits import (
    STAGE2_FEATURE_WIDTH as STAGE2_FEATURE_WIDTH,
)
from validation.v03_fits import (
    verify_fit_prerequisites as _verify_fit_prerequisites,
)
from validation.v03_ldmatrix import canonical_ir

CACHES = ("warm", "cold")
FAMILIES = ("gemm", "attention")
SHARED_FAILURE_STAGES = frozenset({"capture_aot", "frozen_frontend", "artifact_match"})
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_FORECAST_MARKER_KEYS = frozenset(
    {"status", "stage", "timestamp_utc", "identity", "deployment_sha256", "authorization"}
)
_GEOMETRY_MARKER_KEYS = _FORECAST_MARKER_KEYS | {"forecast_run"}
_PREDICTION_AUTH_PATH = "validation/v03-approvals/prediction.json"


def require_digest(value, label):
    if type(value) is not str or _DIGEST_RE.fullmatch(value) is None:
        raise ValueError(f"{label}: expected a 64-character lowercase SHA-256 digest")
    return value


GEOMETRY_ARTIFACT_NAME = "v03-near-l2-geometry.json"
OFFICIAL_PREDICTIONS_NAME = "v03-predictions.json"
GEOMETRY_TOP_LEVEL_KEYS = frozenset(
    {
        "inputs",
        "result_sha256",
        "rows",
        "configuration_counts",
        "w1_w2_hits",
        "resident_wave",
        "near_l2_issue_29",
    }
)
WAVE_REFERENCE_KEYS = frozenset(
    {"config_id", "ctas", "full_wave_capacity", "resident_ctas_per_sm", "resources"}
)
WAVE_RESOURCE_KEYS = frozenset({"registers_per_thread", "static_smem_bytes"})
DIAGNOSTIC_SOURCES = (
    "crates/vgpu-core/src/from_ir.rs",
    "crates/vgpu-core/src/l2/mod.rs",
    "crates/vgpu-core/src/python.rs",
    "validation/v03_near_l2_diagnostic.py",
)
UNCOMPUTABLE_REASON = "L2 geometry requires inline strided access maps"
LOW_BYTES = 18 * 1024**2
HIGH_BYTES = 30 * 1024**2
NOT_AVAILABLE = {"missing", "unsupported", "uncomputable"}
RESIDENT_WAVE = {
    "v03-gb10-wave-below": 95,
    "v03-gb10-wave-exact": 96,
    "v03-gb10-wave-above": 97,
}
NEAR_L2_29 = {
    "rtx4070-gemm": {"v03-rtx4070-mask-mnk-small": 32.3, "v03-rtx4070-decode-small": 38.1},
    "rtx4070-attention": {
        "b2-q16-kv16-s2688-d128-full": 42.0,
        "b1-q24-kv24-s3840-d128-causal": 45.0,
    },
    "gb10-attention": {"b2-q12-kv12-s2176-d128-full": 25.5, "b2-q32-kv8-s2563-d128-causal": 20.0},
}


def diagnostic_source_digests(revision, read_tagged_file):
    return {path: sha256(read_tagged_file(revision, path)) for path in DIAGNOSTIC_SOURCES}


def checked_wave_reference(record):
    """Validate one complete WaveReference object without hard-coding resource values."""
    if type(record) is not dict or set(record) != WAVE_REFERENCE_KEYS:
        raise ValueError("WaveReference must contain the exact five registered keys")
    if not isinstance(record["config_id"], str) or not record["config_id"].strip():
        raise ValueError("WaveReference config_id must be a non-empty string")
    for field in ("ctas", "full_wave_capacity", "resident_ctas_per_sm"):
        if type(record[field]) is not int:
            raise ValueError(f"WaveReference {field} must be an integer")
    resources = record["resources"]
    if type(resources) is not dict or set(resources) != WAVE_RESOURCE_KEYS:
        raise ValueError("WaveReference resources must contain the exact two registered keys")
    for field in ("registers_per_thread", "static_smem_bytes"):
        if type(resources[field]) is not int:
            raise ValueError(f"WaveReference resources.{field} must be an integer")
    return record


def resident_wave_triplet(inputs):
    """Extract and validate the complete public AOT wave_reference triplet."""
    cases = inputs["aot"]["cohorts"]["gb10-gemm"]["cases"]
    triplet = {}
    for key, count in RESIDENT_WAVE.items():
        case = cases.get(key)
        if type(case) is not dict or "wave_reference" not in case:
            raise ValueError("Public AOT audit lacks a registered resident-wave case")
        record = checked_wave_reference(case["wave_reference"])
        if record["ctas"] != count or record["full_wave_capacity"] != 96:
            raise ValueError("Public AOT audit differs from the registered resident-wave triplet")
        triplet[key] = record
    return triplet


def _format_official_reason(reason):
    if isinstance(reason, str):
        if reason.strip():
            return reason
        raise ValueError("Official IR unavailable reason must be non-empty")
    if isinstance(reason, (list, dict)) and reason:
        return json.dumps(reason, sort_keys=True, separators=(",", ":"), allow_nan=False)
    raise ValueError("Official IR unavailable reason must be a non-empty string or structure")


def official_ir_unavailable(ir_record):
    """Map a non-ok official IR binding to its unique expected geometry metric record."""
    if type(ir_record) is not dict:
        raise ValueError("Official IR binding must be a JSON object")
    status = ir_record.get("status")
    if status == "unsupported":
        return {"status": "unsupported", "reason": _format_official_reason(ir_record.get("reason"))}
    if status == "failed":
        stage = ir_record.get("stage")
        if not isinstance(stage, str) or stage not in SHARED_FAILURE_STAGES:
            raise ValueError("Official IR failure must name a registered failure stage")
        reason = ir_record.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Official IR failure must carry a non-empty string reason")
        return {"status": "missing", "reason": f"official IR missing ({stage}): {reason}"}
    raise ValueError(f"Unsupported official IR status for geometry: {status!r}")


def _metric(entry):
    if type(entry) is not dict or "status" not in entry:
        raise ValueError("Expected an explicit geometry metric object")
    status = entry["status"]
    if status == "ok":
        if (
            set(entry) != {"status", "bytes"}
            or type(entry["bytes"]) is not int
            or not 0 <= entry["bytes"] < 2**64
        ):
            raise ValueError("Invalid GB10 model-footprint byte count")
        return LOW_BYTES <= entry["bytes"] <= HIGH_BYTES
    if (
        status not in NOT_AVAILABLE
        or set(entry) != {"status", "reason"}
        or not isinstance(entry["reason"], str)
        or not entry["reason"].strip()
    ):
        raise ValueError("Expected an explicit unavailable geometry reason")
    return False


def _validate_cache_pair(metrics, ir):
    if type(metrics) is not dict or set(metrics) != {"w1", "w2"}:
        raise ValueError("Both model footprints must be reported explicitly")
    in_band = {metric: _metric(metrics[metric]) for metric in ("w1", "w2")}
    w1, w2 = metrics["w1"], metrics["w2"]
    if ir["status"] != "ok":
        if w1["status"] == "ok" or w2["status"] == "ok":
            raise ValueError("Geometry reports bytes without a matched official IR")
        expected = official_ir_unavailable(ir)
        if w1 != expected or w2 != expected:
            raise ValueError("Geometry unavailable status differs from the official IR record")
        return in_band
    if w1["status"] == "missing" or w2["status"] == "missing":
        raise ValueError("Geometry cannot mark a matched official IR as missing")
    if w1["status"] == "ok" and w2["status"] == "ok":
        return in_band
    if w1["status"] == "ok" or w2["status"] == "ok":
        raise ValueError("Geometry W1 and W2 cannot disagree on availability for one cache regime")
    if w1 != w2:
        raise ValueError("Geometry W1 and W2 must share the same unavailable status and reason")
    if w1["status"] == "uncomputable" and w1["reason"] != UNCOMPUTABLE_REASON:
        raise ValueError("Geometry uncomputable status requires the inline strided access reason")
    if w1["status"] == "unsupported" and w1["reason"] == UNCOMPUTABLE_REASON:
        raise ValueError("Inline strided access limitation must be classified as uncomputable")
    return in_band


def _coverage(rows, inputs, official_ir):
    if type(rows) is not dict:
        raise ValueError("Geometry rows must be a JSON object")
    expected = {
        family: {
            case["case_id"]: set(case["config_ids"])
            for case in inputs[family]["devices"]["gb10"]["cases"]
        }
        for family in FAMILIES
    }
    if rows.keys() != expected.keys():
        raise ValueError("Geometry must cover both GB10 families")
    result = []
    for family, cases in expected.items():
        if type(rows[family]) is not dict or rows[family].keys() != cases.keys():
            raise ValueError("Geometry case coverage differs from the manifest")
        for case, keys in cases.items():
            records = rows[family][case]
            if type(records) is not dict or set(records) != keys:
                raise ValueError("Geometry configuration coverage differs from the manifest")
            for config in sorted(keys):
                record = records[config]
                ir = official_ir[f"gb10-{family}"][case][config]
                if type(record) is not dict or set(record) != set(CACHES):
                    raise ValueError("Geometry must cover both cache regimes")
                for cache in CACHES:
                    in_band = _validate_cache_pair(record[cache], ir)
                    for metric in ("w1", "w2"):
                        if in_band[metric]:
                            result.append(
                                {
                                    "family": family,
                                    "case_id": case,
                                    "config_id": config,
                                    "cache": cache,
                                    "metric": metric,
                                }
                            )
    return result


def verify_geometry(artifact, freeze, inputs, release_inputs, official, sources):
    if type(artifact) is not dict or set(artifact) != GEOMETRY_TOP_LEVEL_KEYS:
        raise ValueError("Near-L2 geometry artifact must contain the exact seven registered keys")
    if set(sources) != set(DIAGNOSTIC_SOURCES):
        raise ValueError("Incomplete tagged near-L2 diagnostic sources")
    for digest in sources.values():
        require_digest(digest, "Near-L2 source")
    expected = {
        "revision": freeze["revision"],
        "target": TARGETS["gb10"],
        "diagnostic_sources_sha256": sources,
        "manifests": {family: release_inputs[family] for family in FAMILIES},
        "aot_sha256": release_inputs["aot"],
        "ir_index_sha256": sha256(canonical_ir(official["ir"])),
        "profile_sha256": freeze["profiles"]["gb10"]["sha256"],
        "official_predictions_sha256": freeze["predictions"]["sha256"],
    }
    if artifact["inputs"] != expected:
        raise ValueError("Near-L2 geometry inputs differ from the frozen official inputs")
    require_digest(artifact["result_sha256"], "Near-L2 results")
    rows = artifact["rows"]
    if artifact["result_sha256"] != sha256(canonical_ir(rows)):
        raise ValueError("Near-L2 result digest mismatch")
    hits = _coverage(rows, inputs, official["ir"])
    counts = {family: sum(map(len, cases.values())) for family, cases in rows.items()}
    if artifact["configuration_counts"] != counts:
        raise ValueError("Near-L2 configuration counts differ from the manifest")
    if artifact["w1_w2_hits"] != hits:
        raise ValueError("Near-L2 flags differ from the registered closed band")
    triplet = resident_wave_triplet(inputs)
    resident_wave = artifact["resident_wave"]
    if type(resident_wave) is not dict or set(resident_wave) != set(RESIDENT_WAVE):
        raise ValueError("Near-L2 resident-wave summary differs from the public AOT audit")
    for key in RESIDENT_WAVE:
        checked_wave_reference(resident_wave[key])
    if resident_wave != triplet:
        raise ValueError("Near-L2 resident-wave summary differs from the public AOT audit")
    if artifact["near_l2_issue_29"] != NEAR_L2_29:
        raise ValueError("Near-L2 issue 29 list differs from the registration")
    return artifact


def read_relative_regular(root, relative):
    """Read a canonical relative file under root using Releases, open_directory, open_child, read_regular."""
    if type(relative) is not str:
        raise ValueError("An archive needs a relative path")
    path = PurePosixPath(relative)
    if path.is_absolute() or not path.parts or ".." in path.parts or path.as_posix() != relative:
        raise ValueError(f"Noncanonical archive path: {relative!r}")
    root_str = os.fspath(root)
    with Releases(lambda: ReleaseFailed("Archive directory could not be closed")) as held:
        directory = held.acquire(open_directory, root_str)
        for part in path.parts[:-1]:
            child = held.acquire(open_child, directory, part)
            if not held.release(directory):
                raise ReleaseFailed("Archive directory could not be closed")
            directory = child
        return read_regular(directory, path.name)


def read_geometry_artifact(root, relative, expected_sha256):
    """Read a geometry artifact once without symlinks, verifying SHA-256 and canonical bytes."""
    require_digest(expected_sha256, "Near-L2 geometry")
    raw, _ = read_relative_regular(root, relative)
    if sha256(raw) != expected_sha256:
        raise ValueError("near_l2: archive SHA-256 mismatch")
    record = read_canonical(raw)
    if type(record) is not dict:
        raise ValueError("near_l2: expected a JSON object")
    return record


def verify_geometry_before_release(root, freeze, inputs, release_inputs, official, sources):
    if "near_l2" not in freeze:
        raise ValueError("The freeze has no independent near-L2 artifact")
    official_ref = freeze.get("predictions")
    near_l2_ref = freeze["near_l2"]
    for role, reference in (("official", official_ref), ("near_l2", near_l2_ref)):
        if type(reference) is not dict or reference.keys() != {"path", "sha256"}:
            raise ValueError(f"{role}: expected an archive path and SHA-256")
    if official_ref["path"] == near_l2_ref["path"]:
        raise ValueError("Multiple archive roles refer to the same path or file")
    official_raw, official_id = read_relative_regular(root, official_ref["path"])
    geometry_raw, geometry_id = read_relative_regular(root, near_l2_ref["path"])
    if official_id == geometry_id:
        raise ValueError("Multiple archive roles refer to the same path or file")
    if sha256(official_raw) != official_ref["sha256"]:
        raise ValueError("official: archive SHA-256 mismatch")
    if sha256(geometry_raw) != near_l2_ref["sha256"]:
        raise ValueError("near_l2: archive SHA-256 mismatch")
    if strict_json(official_raw) != official:
        raise ValueError("Official archive differs from the geometry binding")
    artifact = read_canonical(geometry_raw)
    return verify_geometry(artifact, freeze, inputs, release_inputs, official, sources)


def _require_public_root(root):
    if not isinstance(root, Root) or root.purpose != "public_output":
        raise AuthorityError("Expected an open public_output root")
    root.recheck()


def _verify_prediction_auth_ref(ref, label):
    if (
        type(ref) is not dict
        or set(ref) != {"path", "commit", "sha256"}
        or ref["path"] != _PREDICTION_AUTH_PATH
        or type(ref["commit"]) is not str
        or _COMMIT_RE.fullmatch(ref["commit"]) is None
        or type(ref["sha256"]) is not str
        or _DIGEST_RE.fullmatch(ref["sha256"]) is None
    ):
        raise AuthorityError(f"{label}: invalid prediction authorization reference")
    return ref


def _verify_stage_marker_record(raw, stage):
    try:
        started = read_canonical(raw)
    except ValueError:
        raise AuthorityError(f"Marker: {stage} attempt marker is not canonical JSON") from None
    expected_keys = _GEOMETRY_MARKER_KEYS if stage == "geometry" else _FORECAST_MARKER_KEYS
    if type(started) is not dict or set(started) != expected_keys:
        raise AuthorityError(f"Marker: malformed {stage} attempt marker")
    if started["status"] != "started" or started["stage"] != stage:
        raise AuthorityError(f"Marker: unexpected status or stage for {stage}")
    require_stage_timestamp(started["timestamp_utc"], f"{stage} marker")
    checked_identity(started["identity"])
    _verify_prediction_auth_ref(started["authorization"], f"{stage} marker")
    if (
        type(started["deployment_sha256"]) is not str
        or _DIGEST_RE.fullmatch(started["deployment_sha256"]) is None
    ):
        raise AuthorityError(f"Marker: invalid deployment digest for {stage}")
    if stage == "geometry":
        ref = started["forecast_run"]
        if (
            type(ref) is not dict
            or set(ref) != {"path", "sha256"}
            or ref["path"] != index_name("forecast")
            or type(ref["sha256"]) is not str
            or _DIGEST_RE.fullmatch(ref["sha256"]) is None
        ):
            raise AuthorityError("Marker: invalid geometry forecast_run reference")
    return started


def _read_forecast_index_metadata(root, expected_sha256=None):
    """Strictly read and verify only forecast index and marker metadata from root (no output bodies)."""
    _require_public_root(root)
    try:
        raw, _ = read_regular(root.descriptor, index_name("forecast"))
        index = read_canonical(raw)
    except ValueError:
        raise AuthorityError(
            "Index: forecast completion index is missing or not canonical"
        ) from None
    index_sha = sha256(raw)
    if expected_sha256 is not None and index_sha != expected_sha256:
        raise AuthorityError("Index: forecast completion index bytes differ from the bound digest")
    if type(index) is not dict or set(index) != set(INDEX_KEYS):
        raise AuthorityError("Index: forecast completion index has unexpected keys")
    if index["status"] != "complete" or index["stage"] != "forecast":
        raise AuthorityError("Index: unexpected forecast status or stage")
    require_stage_timestamp(index["timestamp_utc"], "Forecast index")
    checked_identity(index["identity"])
    auth = _verify_prediction_auth_ref(index["authorization"], "Forecast index")
    if (
        type(index["deployment_sha256"]) is not str
        or _DIGEST_RE.fullmatch(index["deployment_sha256"]) is None
    ):
        raise AuthorityError("Index: unexpected forecast deployment digest")
    f_marker_name = marker_name("forecast", auth["sha256"])
    expected_paths = sorted((f_marker_name, *STAGE_OUTPUTS["forecast"]))
    artifacts = index["artifacts"]
    if (
        type(artifacts) is not list
        or any(
            type(entry) is not dict
            or set(entry) != {"path", "sha256"}
            or type(entry["path"]) is not str
            or type(entry["sha256"]) is not str
            or _DIGEST_RE.fullmatch(entry["sha256"]) is None
            for entry in artifacts
        )
        or [entry["path"] for entry in artifacts] != expected_paths
    ):
        raise AuthorityError("Index: forecast artifacts list differs from the registered outputs")
    marker_digest = {entry["path"]: entry["sha256"] for entry in artifacts}[f_marker_name]
    try:
        marker_raw, _ = read_regular(root.descriptor, f_marker_name)
    except ValueError:
        raise AuthorityError("Index: forecast attempt marker is missing") from None
    if sha256(marker_raw) != marker_digest:
        raise AuthorityError("Index: forecast attempt marker digest differs from index")
    started = _verify_stage_marker_record(marker_raw, "forecast")
    if any(started[k] != index[k] for k in ("identity", "deployment_sha256", "authorization")):
        raise AuthorityError("Index: forecast attempt marker differs from index")
    return index, started, {"path": index_name("forecast"), "sha256": index_sha}


def _verify_forecast_index_binding(
    forecast_index,
    forecast_reference,
    *,
    authorization,
    identity,
    geometry_deployment_sha256,
    forecast_run_ref=None,
    prediction_authorization=None,
):
    checked_identity(identity)
    require_digest(geometry_deployment_sha256, "Geometry deployment")
    if forecast_index["authorization"] != authorization or forecast_index["identity"] != identity:
        raise AuthorityError("Geometry and forecast differ in authorization or identity")
    if forecast_run_ref is not None and forecast_reference != forecast_run_ref:
        raise AuthorityError(
            "Geometry marker forecast_run differs from the verified forecast index"
        )
    forecast_deployment = forecast_index["deployment_sha256"]
    if forecast_deployment == geometry_deployment_sha256:
        raise AuthorityError("Geometry and forecast must use distinct deployments")
    if prediction_authorization is not None:
        if (
            type(prediction_authorization) is not dict
            or type(prediction_authorization.get("deployments")) is not dict
            or set(prediction_authorization["deployments"]) != {"forecast", "geometry"}
        ):
            raise AuthorityError(
                "Prediction authorization must bind forecast and geometry deployments"
            )
        deployments = prediction_authorization["deployments"]
        if (
            forecast_deployment != deployments["forecast"]
            or geometry_deployment_sha256 != deployments["geometry"]
        ):
            raise AuthorityError(
                "Forecast or geometry deployment differs from the prediction authorization"
            )


def verify_forecast_index_prerequisites(
    root,
    *,
    authorization,
    identity,
    geometry_deployment_sha256,
    prediction_authorization=None,
):
    """Verify forecast completion index and marker metadata from root without opening forecast bodies."""
    index, _started, reference = _read_forecast_index_metadata(root)
    _verify_forecast_index_binding(
        index,
        reference,
        authorization=authorization,
        identity=identity,
        geometry_deployment_sha256=geometry_deployment_sha256,
        prediction_authorization=prediction_authorization,
    )
    return dict(reference)


def verify_geometry_forecast_binding(
    forecast_run,
    *,
    authorization,
    identity,
    geometry_deployment_sha256,
    forecast_run_ref=None,
    prediction_authorization=None,
    geometry_artifact=None,
):
    """Verify that geometry and a verified forecast Run share exact prediction authorization and identity."""
    if not isinstance(forecast_run, Run) or forecast_run.stage != "forecast":
        raise AuthorityError("Geometry requires a verified forecast run")
    _verify_forecast_index_binding(
        forecast_run.index,
        forecast_run.reference,
        authorization=authorization,
        identity=identity,
        geometry_deployment_sha256=geometry_deployment_sha256,
        forecast_run_ref=forecast_run_ref,
        prediction_authorization=prediction_authorization,
    )
    if prediction_authorization is not None:
        require_bound_run(
            forecast_run,
            authorization,
            prediction_authorization["deployments"]["forecast"],
            identity,
        )
    if geometry_artifact is not None:
        if type(geometry_artifact) is not dict or type(geometry_artifact.get("inputs")) is not dict:
            raise ValueError("Geometry artifact inputs must be a JSON object")
        if OFFICIAL_PREDICTIONS_NAME not in forecast_run.outputs:
            raise AuthorityError("Forecast run is missing the official predictions archive")
        official_sha = sha256(forecast_run.outputs[OFFICIAL_PREDICTIONS_NAME])
        listed = [
            entry["sha256"]
            for entry in forecast_run.index["artifacts"]
            if entry["path"] == OFFICIAL_PREDICTIONS_NAME
        ]
        if listed != [official_sha]:
            raise AuthorityError("Forecast index official predictions digest mismatch")
        if geometry_artifact["inputs"].get("official_predictions_sha256") != official_sha:
            raise ValueError("Geometry artifact official_predictions_sha256 differs from forecast")
        if geometry_artifact["inputs"].get("revision") != identity["revision"]:
            raise ValueError("Geometry artifact revision differs from the bound identity")
        if (
            geometry_artifact["inputs"].get("profile_sha256")
            != identity["profiles"]["gb10"]["sha256"]
        ):
            raise ValueError("Geometry artifact profile_sha256 differs from the bound identity")


def reserve_geometry_marker(
    root,
    identity,
    geometry_deployment_sha256,
    authorization,
    forecast_run=None,
    *,
    prediction_authorization=None,
):
    """Reserve the geometry marker after strictly re-reading forecast index and marker from root.

    Does not trust any externally constructed metadata object; opens only the forecast
    index and forecast marker on disk (never forecast output bodies). If a verified
    Run is passed for compatibility, it must belong to the same root and match the
    freshly read forecast index.
    """
    _require_public_root(root)
    index, _started, reference = _read_forecast_index_metadata(root)
    _verify_forecast_index_binding(
        index,
        reference,
        authorization=authorization,
        identity=identity,
        geometry_deployment_sha256=geometry_deployment_sha256,
        prediction_authorization=prediction_authorization,
    )
    if forecast_run is not None:
        if not isinstance(forecast_run, Run) or forecast_run.stage != "forecast":
            raise AuthorityError("Marker: externally constructed forecast metadata is not accepted")
        if forecast_run.root is not root:
            raise AuthorityError("Marker: geometry needs the verified forecast run of this root")
        if forecast_run.reference != reference or forecast_run.index != index:
            raise AuthorityError(
                "Marker: supplied forecast run differs from the root forecast index"
            )
    record = {
        "status": "started",
        "stage": "geometry",
        "timestamp_utc": utc_now(),
        "identity": identity,
        "deployment_sha256": geometry_deployment_sha256,
        "authorization": authorization,
        "forecast_run": reference,
    }
    try:
        raw = canonical_json(record)
    except (TypeError, ValueError):
        raise AuthorityError("Marker: unexpected fields") from None
    _verify_stage_marker_record(raw, "geometry")
    pattern = re.compile(r"\.v03-geometry-[0-9a-f]{64}\.started\.json")
    names = set(os.listdir(root.descriptor))
    if names & set(output_names("geometry")) or any(pattern.fullmatch(n) for n in names):
        raise FileExistsError("This stage already has a marker or outputs")
    name = marker_name("geometry", authorization["sha256"])
    root.recheck()
    create_exclusive(root.descriptor, name, raw)
    return {"path": name, "sha256": sha256(raw)}


def publish_geometry_index(
    root,
    marker,
    *,
    expected_artifact_sha256,
    prediction_authorization=None,
):
    """Verify marker and geometry artifact bytes once and publish the index from those same bytes."""
    _require_public_root(root)
    if (
        type(expected_artifact_sha256) is not str
        or _DIGEST_RE.fullmatch(expected_artifact_sha256) is None
    ):
        raise AuthorityError("Index: expected the SHA-256 of the geometry artifact")
    if (
        type(marker) is not dict
        or set(marker) != {"path", "sha256"}
        or type(marker["path"]) is not str
        or not marker["path"].startswith(".v03-geometry-")
        or type(marker["sha256"]) is not str
        or _DIGEST_RE.fullmatch(marker["sha256"]) is None
    ):
        raise AuthorityError("Index: expected a geometry attempt marker reference")
    try:
        marker_raw, _ = read_regular(root.descriptor, marker["path"])
    except ValueError:
        raise AuthorityError("Index: geometry attempt marker is missing") from None
    if sha256(marker_raw) != marker["sha256"]:
        raise AuthorityError("Index: the attempt marker belongs to another attempt")
    started = _verify_stage_marker_record(marker_raw, "geometry")
    if marker["path"] != marker_name("geometry", started["authorization"]["sha256"]):
        raise AuthorityError("Index: the attempt marker belongs to another attempt")
    try:
        artifact_raw, _ = read_regular(root.descriptor, GEOMETRY_ARTIFACT_NAME)
        artifact = read_canonical(artifact_raw)
    except ValueError:
        raise AuthorityError("Index: geometry artifact is missing or not canonical") from None
    artifact_sha = sha256(artifact_raw)
    if artifact_sha != expected_artifact_sha256:
        raise AuthorityError("Index: geometry artifact bytes differ from the published digest")
    forecast_run = read_run(root, "forecast", started["forecast_run"]["sha256"])
    verify_geometry_forecast_binding(
        forecast_run,
        authorization=started["authorization"],
        identity=started["identity"],
        geometry_deployment_sha256=started["deployment_sha256"],
        forecast_run_ref=started["forecast_run"],
        prediction_authorization=prediction_authorization,
        geometry_artifact=artifact,
    )
    references = sorted(
        (
            {"path": marker["path"], "sha256": marker["sha256"]},
            {"path": GEOMETRY_ARTIFACT_NAME, "sha256": artifact_sha},
        ),
        key=lambda entry: entry["path"],
    )
    record = {
        "status": "complete",
        "stage": "geometry",
        "timestamp_utc": utc_now(),
        "identity": started["identity"],
        "authorization": started["authorization"],
        "deployment_sha256": started["deployment_sha256"],
        "artifacts": references,
    }
    raw = canonical_json(record)
    root.recheck()
    publish_exclusive(root.descriptor, index_name("geometry"), raw)
    return {"path": index_name("geometry"), "sha256": sha256(raw)}


def read_geometry_run(
    root,
    *,
    expected_sha256=None,
    authorization=None,
    identity=None,
    geometry_deployment_sha256=None,
    prediction_authorization=None,
):
    """Read a completed geometry run once and verify canonical artifact and forecast binding."""
    geometry_run = read_run(root, "geometry", expected_sha256=expected_sha256)
    forecast_run = read_run(root, "forecast", geometry_run.marker["forecast_run"]["sha256"])
    try:
        artifact = read_canonical(geometry_run.outputs[GEOMETRY_ARTIFACT_NAME])
    except ValueError:
        raise AuthorityError("Index: geometry artifact is not canonical JSON") from None
    verify_geometry_forecast_binding(
        forecast_run,
        authorization=geometry_run.index["authorization"],
        identity=geometry_run.index["identity"],
        geometry_deployment_sha256=geometry_run.index["deployment_sha256"],
        forecast_run_ref=geometry_run.marker["forecast_run"],
        prediction_authorization=prediction_authorization,
        geometry_artifact=artifact,
    )
    if authorization is not None or identity is not None or geometry_deployment_sha256 is not None:
        require_bound_run(
            geometry_run,
            geometry_run.index["authorization"] if authorization is None else authorization,
            (
                geometry_run.index["deployment_sha256"]
                if geometry_deployment_sha256 is None
                else geometry_deployment_sha256
            ),
            geometry_run.index["identity"] if identity is None else identity,
        )
    return geometry_run, forecast_run, artifact


def verify_fit_prerequisites(root, authority):
    """Verify the authorized fit and Stage 2 receipt in the geometry output root."""
    return _verify_fit_prerequisites(
        root.descriptor, authority, lambda stage, digest: read_run(root, stage, digest)
    )
