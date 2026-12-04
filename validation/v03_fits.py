"""Read v0.3 fit evidence bound to the published stage authorizations."""

import math
import re
from decimal import Decimal, InvalidOperation

from validation.holdout import sha256
from validation.v03_approvals import AuthorityError, require_bound_run, require_stage_timestamp
from validation.v03_artifacts import canonical_json, read_canonical, read_regular

FAMILIES = ("gemm", "attention")
CACHES = ("warm", "cold")
_DECIMAL_RE = re.compile(r"-?[0-9]+(?:\.[0-9]+)?(?:E[+-][0-9]+)?")
HISTORICAL_MANIFEST = "e0128ad31f379973ea23bc06572dd1040bf4a348670bae1c04ee05dffd26c79b"

SOURCES = {
    "rtx4070-m2-development": ("gemm", "rtx4070", "development", 510),
    "rtx4070-phase1-workload": ("gemm", "rtx4070", "holdout", 648),
    "gb10-phase2-primary": ("gemm", "gb10", "development", 510),
    "gb10-phase2-secondary": ("gemm", "gb10", "holdout", 648),
    "rtx4070-v02-gemm": ("gemm", "rtx4070", "holdout", 648),
    "gb10-v02-gemm": ("gemm", "gb10", "holdout", 648),
    "rtx4070-attention-development": ("attention", "rtx4070", "development", 376),
    "rtx4070-attention-holdout": ("attention", "rtx4070", "holdout", 376),
    "gb10-v02-attention": ("attention", "gb10", "holdout", 376),
}
STAGE2_FAMILY_ROWS = {"gemm": 3612, "attention": 1128}
STAGE2_FEATURE_WIDTH = {"gemm": 13, "attention": 14}
_CLASS_A_KEYS = frozenset({"pass", "checked_rows", "failures"})
_CLASS_B_KEYS = frozenset(
    {"pass", "checked_rows", "failures", "maxima", "e_worst_row", "diagnostics"}
)
_MAXIMA_KEYS = frozenset({"a", "b", "c", "d", "e"})
_ROW_KEY_FIELDS = frozenset({"source", "case_id", "config_id", "cache"})
_DIAGNOSTICS_KEYS = frozenset(
    {"center", "scale", "intercept", "weights", "kappa_inf", "residual_l2_approx"}
)
_DIFFERENCE_KEYS = frozenset({"official", "reference", "absolute", "relative", "normalized"})
_FIT_ENTRY_KEYS = frozenset({"target", "coefficients"})
_FIT_COEFF_KEYS = frozenset({"center", "scale", "weights", "intercept"})
_FIT_SOURCE_ENTRY_KEYS = frozenset({"family", "device", "original_split", "rows"})
FIT_BUNDLE_SOURCES = {
    source: {"family": family, "device": device, "original_split": split, "rows": count}
    for source, (family, device, split, count) in SOURCES.items()
}
FIT_BUNDLE_SETTINGS = {
    "target": "log(max(((measured_ns - launch_ns) / waves) / wave_floor_ns, 1.0))",
    "normalization": "feature_mean_population_std",
    "ridge_penalty": 1.0,
}
FIT_BUNDLE_NAME = "v03-fit-bundle.json"
FIT_ENVIRONMENT_RECEIPT_NAME = "v03-fit-environment-receipt.json"
STAGE2_RECEIPT_NAME = "v03-fit-stage2-receipt.json"
FIT_BUNDLE_KEYS = frozenset(
    {
        "identity",
        "historical_inputs_sha256",
        "fit_code_sha256",
        "matrix",
        "row_inventory",
        "environment_receipt",
        "build_receipt",
        "sources",
        "settings",
        "fits",
    }
)
STAGE2_RECEIPT_KEYS = frozenset(
    {
        "identity",
        "timestamp_utc",
        "status",
        "authorization",
        "deployment_sha256",
        "comparison_code_sha256",
        "private_environment_sha256",
        "stage",
        "matrix_run",
        "fit_run",
        "matrix",
        "row_inventory",
        "fits",
        "stage1_receipt",
        "environment_receipt",
        "epsilon",
        "penalty",
        "families",
    }
)


def _require_digest(value, label):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise AuthorityError(f"{label}: expected a SHA-256 digest")


def _require_decimal(value, label):
    if type(value) is not str or _DECIMAL_RE.fullmatch(value) is None:
        raise AuthorityError(f"{label}: expected a canonical Decimal string")
    try:
        parsed = Decimal(value)
    except InvalidOperation:
        raise AuthorityError(f"{label}: invalid Decimal string") from None
    if not parsed.is_finite():
        raise AuthorityError(f"{label}: non-finite Decimal string")
    return parsed


def _verify_difference(value, label):
    if type(value) is not dict or set(value) != _DIFFERENCE_KEYS:
        raise AuthorityError(f"{label}: Difference must have exact five registered fields")
    for field in ("official", "reference", "absolute", "normalized"):
        _require_decimal(value[field], f"{label}.{field}")
    if value["relative"] is not None:
        _require_decimal(value["relative"], f"{label}.relative")


def _verify_row_key(value, label):
    if type(value) is not dict or set(value) != _ROW_KEY_FIELDS:
        raise AuthorityError(f"{label}: RowKey must have exact four registered fields")
    for field in ("source", "case_id", "config_id", "cache"):
        if type(value[field]) is not str or not value[field]:
            raise AuthorityError(f"{label}.{field}: expected a non-empty string")
    if value["cache"] not in CACHES:
        raise AuthorityError(f"{label}.cache: unexpected cache regime")


def _verify_fit_bundle_sources(sources):
    if type(sources) is not dict or set(sources) != set(FIT_BUNDLE_SOURCES):
        raise AuthorityError("Fit bundle sources must match the nine registered historical sources")
    for source_id, expected in FIT_BUNDLE_SOURCES.items():
        row = sources[source_id]
        if (
            type(row) is not dict
            or set(row) != _FIT_SOURCE_ENTRY_KEYS
            or type(row["rows"]) is not int
            or row != expected
        ):
            raise AuthorityError(f"Fit bundle source {source_id} differs from the registered table")


def _verify_fit_bundle_settings(settings):
    if (
        type(settings) is not dict
        or set(settings) != set(FIT_BUNDLE_SETTINGS)
        or settings["target"] != FIT_BUNDLE_SETTINGS["target"]
        or settings["normalization"] != FIT_BUNDLE_SETTINGS["normalization"]
        or type(settings["ridge_penalty"]) is not float
        or settings["ridge_penalty"] != FIT_BUNDLE_SETTINGS["ridge_penalty"]
    ):
        raise AuthorityError("Fit bundle settings differ from the registered values")


def _verify_fit_entry(entry, family):
    expected_rows = STAGE2_FAMILY_ROWS[family]
    expected_width = STAGE2_FEATURE_WIDTH[family]
    if type(entry) is not dict or set(entry) != _FIT_ENTRY_KEYS:
        raise AuthorityError(f"Fit bundle {family} entry has unexpected fields")
    targets = entry["target"]
    if (
        type(targets) is not list
        or len(targets) != expected_rows
        or any(type(val) is not float or not math.isfinite(val) or val < 0.0 for val in targets)
    ):
        raise AuthorityError(f"Fit bundle {family} target array is invalid")
    coeffs = entry["coefficients"]
    if type(coeffs) is not dict or set(coeffs) != _FIT_COEFF_KEYS:
        raise AuthorityError(f"Fit bundle {family} coefficients have unexpected fields")
    if type(coeffs["intercept"]) is not float or not math.isfinite(coeffs["intercept"]):
        raise AuthorityError(f"Fit bundle {family} intercept must be a finite float")
    for name in ("center", "scale", "weights"):
        vec = coeffs[name]
        if (
            type(vec) is not list
            or len(vec) != expected_width
            or any(type(val) is not float or not math.isfinite(val) for val in vec)
        ):
            raise AuthorityError(f"Fit bundle {family} {name} vector is invalid")
    if any(val <= 0.0 for val in coeffs["scale"]):
        raise AuthorityError(f"Fit bundle {family} scale values must be positive")


def _verify_stage2_family_pass(family, entry, epsilon_dec):
    expected_rows = STAGE2_FAMILY_ROWS[family]
    expected_width = STAGE2_FEATURE_WIDTH[family]
    if type(entry) is not dict or set(entry) != {"class_a", "class_b"}:
        raise AuthorityError("Stage 2 receipt family result has unexpected fields")

    class_a = entry["class_a"]
    if (
        type(class_a) is not dict
        or set(class_a) != _CLASS_A_KEYS
        or class_a["pass"] is not True
        or type(class_a["checked_rows"]) is not int
        or class_a["checked_rows"] != expected_rows
        or class_a["failures"] != []
    ):
        raise AuthorityError("Stage 2 receipt class_a did not PASS with expected schema")

    class_b = entry["class_b"]
    if (
        type(class_b) is not dict
        or set(class_b) != _CLASS_B_KEYS
        or class_b["pass"] is not True
        or type(class_b["checked_rows"]) is not int
        or class_b["checked_rows"] != expected_rows
        or class_b["failures"] != []
    ):
        raise AuthorityError("Stage 2 receipt class_b did not PASS with expected schema")

    maxima = class_b["maxima"]
    if type(maxima) is not dict or set(maxima) != _MAXIMA_KEYS:
        raise AuthorityError("Stage 2 receipt class_b maxima has unexpected fields")
    e_val = None
    for key in ("a", "b", "c", "d", "e"):
        val = _require_decimal(maxima[key], f"Stage 2 {family}.class_b.maxima.{key}")
        if val < 0 or val > epsilon_dec:
            raise AuthorityError(f"Stage 2 {family}.class_b.maxima.{key} out of PASS bounds")
        if key == "e":
            e_val = val
    worst = class_b["e_worst_row"]
    if e_val == 0:
        if worst is not None:
            raise AuthorityError("Stage 2 class_b e_worst_row must be null when maxima.e is zero")
    else:
        _verify_row_key(worst, f"Stage 2 {family}.class_b.e_worst_row")

    diagnostics = class_b["diagnostics"]
    if type(diagnostics) is not dict or set(diagnostics) != _DIAGNOSTICS_KEYS:
        raise AuthorityError("Stage 2 receipt class_b diagnostics has unexpected fields")
    for vec_name in ("center", "scale", "weights"):
        vec = diagnostics[vec_name]
        if type(vec) is not list or len(vec) != expected_width:
            raise AuthorityError(
                f"Stage 2 {family}.class_b.diagnostics.{vec_name} has unexpected length"
            )
        for idx, diff in enumerate(vec):
            _verify_difference(diff, f"Stage 2 {family}.class_b.diagnostics.{vec_name}[{idx}]")
    _verify_difference(diagnostics["intercept"], f"Stage 2 {family}.class_b.diagnostics.intercept")
    _require_decimal(diagnostics["kappa_inf"], f"Stage 2 {family}.class_b.diagnostics.kappa_inf")
    if diagnostics["residual_l2_approx"] is not None:
        _require_decimal(
            diagnostics["residual_l2_approx"],
            f"Stage 2 {family}.class_b.diagnostics.residual_l2_approx",
        )


def load_fit_bundle(raw, digest, *, identity):
    """Validate the exact authorized bundle bytes, identity and numeric schema."""
    _require_digest(digest, "Fit bundle")
    if type(raw) is not bytes or sha256(raw) != digest:
        raise AuthorityError("Fit bundle SHA-256 mismatch")
    try:
        bundle = read_canonical(raw)
    except ValueError:
        raise AuthorityError("Fit bundle is not canonical JSON") from None
    if type(bundle) is not dict or set(bundle) != FIT_BUNDLE_KEYS:
        raise AuthorityError("Fit bundle has unexpected fields")
    if canonical_json(bundle["identity"]) != canonical_json(identity):
        raise AuthorityError("Fit bundle metadata differs from the authorized identity")
    _verify_fit_bundle_sources(bundle["sources"])
    _verify_fit_bundle_settings(bundle["settings"])
    if type(bundle["fits"]) is not dict or set(bundle["fits"]) != set(FAMILIES):
        raise AuthorityError("Fit bundle must contain both registered families")
    for family, entry in bundle["fits"].items():
        _verify_fit_entry(entry, family)
    return bundle


def verify_fit_identity(authority, identity):
    """Reconcile native build and legacy references with the published identity."""
    authorized = authority.identity
    native = {key: authorized["build"][key] for key in ("commit", "dirty", "result_class")}
    if (
        any(identity.get(key) != authorized[key] for key in ("revision", "tag_object", "profiles"))
        or identity.get("build") != native
        or native["dirty"] is not identity["build"]["dirty"]
        or any(
            identity.get(key) != authority.record[key]
            for key in ("release_sha256", "score_approval_sha256")
        )
    ):
        raise AuthorityError("Prediction or score identity differs from its authorization")


def verify_frozen_fit(authority, freeze):
    """Bind the freeze's legacy fit and two new references to published authority."""
    if any(
        freeze.get(field) != reference
        for field, reference in (
            ("prediction_authorization", authority.authorization),
            ("fits", authority.record["fits"]),
            ("fit_check", authority.record["stage2_receipt"]),
        )
    ):
        raise AuthorityError("The freeze differs from the authorized fit evidence")


def _bound_record(directory, reference, name):
    try:
        raw, _ = read_regular(directory, name)
        record = read_canonical(raw)
    except ValueError:
        raise AuthorityError(f"{name}: missing or not canonical JSON") from None
    if reference != {"path": name, "sha256": sha256(raw)} or type(record) is not dict:
        raise AuthorityError(f"{name}: bytes differ from the authorized reference")
    return record


def _verify_matrix_inputs(directory, authority, read_stage_run):
    matrix, matrix_auth = authority.authorizations["matrix"]
    fit, _ = authority.authorizations["fit"]
    identity = authority.identity
    run = read_stage_run("matrix", fit["matrix_run"]["sha256"])
    require_bound_run(run, matrix_auth, matrix["deployment_sha256"], identity)
    if run.reference != fit["matrix_run"]:
        raise AuthorityError("Matrix run reference differs from the fit authorization")
    artifacts = {ref["path"]: ref for ref in run.index["artifacts"]}
    for role, name in (
        ("matrix", "v03-fit-matrix.json"),
        ("row_inventory", "v03-fit-row-inventory.json"),
    ):
        if fit[role] != artifacts.get(name):
            raise AuthorityError("The matrix run differs from the authorized matrix and inventory")
    shared = {"identity": identity, "historical_inputs_sha256": HISTORICAL_MANIFEST}
    documents = {
        "v03-fit-matrix.json": {
            **shared,
            "fit_code_sha256": matrix["fit_code_sha256"],
            "environment_receipt": artifacts["v03-matrix-environment-receipt.json"],
        },
        "v03-fit-row-inventory.json": shared,
    }
    for name, fields in documents.items():
        try:
            document = read_canonical(run.outputs[name])
        except ValueError:
            raise AuthorityError(
                "The completed matrix or inventory is not canonical JSON"
            ) from None
        if (
            type(document) is not dict
            or document.keys() != fields.keys() | {"families"}
            or any(document[key] != value for key, value in fields.items())
            or type(document["families"]) is not dict
            or document["families"].keys() != STAGE2_FAMILY_ROWS.keys()
            or any(
                type(rows) is not list or len(rows) != STAGE2_FAMILY_ROWS[family]
                for family, rows in document["families"].items()
            )
        ):
            raise AuthorityError("The completed matrix or inventory metadata differs")
    stage1 = _bound_record(directory, fit["stage1_receipt"], "v03-fit-stage1-receipt.json")
    expected = {
        "identity": identity,
        "stage": 1,
        "status": "PASS",
        "authorization": matrix_auth,
        "deployment_sha256": matrix["deployment_sha256"],
        "comparison_code_sha256": matrix["comparison_code_sha256"],
        "matrix_run": run.reference,
        "matrix": fit["matrix"],
        "row_inventory": fit["row_inventory"],
        "environment_receipt": artifacts["v03-matrix-environment-receipt.json"],
    }
    if (
        stage1.keys()
        != expected.keys() | {"timestamp_utc", "private_environment_sha256", "families"}
        or type(stage1["stage"]) is not int
        or any(stage1[key] != value for key, value in expected.items())
    ):
        raise AuthorityError("Stage 1 receipt is not PASS or differs from the binding graph")
    require_stage_timestamp(stage1["timestamp_utc"], "Stage 1 receipt")
    _require_digest(stage1["private_environment_sha256"], "Stage 1 private environment")
    if type(stage1["families"]) is not dict or set(stage1["families"]) != set(FAMILIES):
        raise AuthorityError("Stage 1 receipt families differ from the registered set")
    for family, result in stage1["families"].items():
        if (
            type(result) is not dict
            or result.keys() != _CLASS_A_KEYS
            or result["pass"] is not True
            or type(result["checked_rows"]) is not int
            or result["checked_rows"] != STAGE2_FAMILY_ROWS[family]
            or result["failures"] != []
        ):
            raise AuthorityError("Stage 1 receipt family is not a complete PASS")

    build = _bound_record(directory, matrix["build_receipt"], "v03-fit-build-receipt.json")
    if (
        build.keys() != {"identity", "environment_expectation", "python", "private_build_sha256"}
        or build["identity"] != identity
        or build["environment_expectation"] != matrix["environment_expectation"]
        or build["python"] != authority.extra["python"]
    ):
        raise AuthorityError("Build receipt differs from the authorized identity or environment")
    _require_digest(build["private_build_sha256"], "Private build record")


def verify_scored_fit_wheel(directory, authority, freeze):
    """Check the authorized wheel digest against the frozen toolchain observation."""
    receipt = _bound_record(
        directory, freeze.get("toolchain"), "v03-prediction-toolchain-receipt.json"
    )
    expected = {
        "status": "prediction_toolchain_observed",
        "revision": freeze["revision"],
        "tag_object": freeze["tag_object"],
        "build": freeze["build"],
        "authorization_sha256": authority.authorization["sha256"],
        "expectation_sha256": authority.record["toolchain_expectation_sha256"],
        "core_wheel_sha256": authority.identity["build"]["wheel_sha256"],
    }
    build = receipt.get("build")
    if (
        type(build) is not dict
        or build.get("dirty") is not False
        or any(receipt.get(key) != value for key, value in expected.items())
    ):
        raise AuthorityError("The frozen forecast wheel differs from the fit authorization")


def load_authorized_fit(directory, authority, read_stage_run):
    """Load only a complete, independently checked fit from the approved evidence."""
    matrix, _ = authority.authorizations["matrix"]
    tagged = authority.extra
    if (
        type(tagged) is not dict
        or tagged.keys() != {"fit", "comparison", "environment_expectation", "python"}
        or matrix["historical_inputs_sha256"] != HISTORICAL_MANIFEST
        or matrix["fit_code_sha256"] != tagged["fit"]
        or matrix["comparison_code_sha256"] != tagged["comparison"]
        or matrix["environment_expectation"] != tagged["environment_expectation"]
    ):
        raise AuthorityError("Fitting sources or environment differ from the tagged bindings")
    _, bundle, _ = verify_fit_prerequisites(directory, authority, read_stage_run)
    _verify_matrix_inputs(directory, authority, read_stage_run)
    return bundle


def verify_stage2_receipt(directory, authority, fit_env_ref):
    """Verify v03-fit-stage2-receipt.json PASS status, schema, and binding graph without opening bundles."""
    pred_record = authority.record
    matrix_record, _ = authority.authorizations["matrix"]
    fit_record, fit_auth_ref = authority.authorizations["fit"]
    identity = authority.identity

    stage2_ref = pred_record["stage2_receipt"]
    if stage2_ref["path"] != STAGE2_RECEIPT_NAME:
        raise AuthorityError("Stage 2 receipt path differs from the registered name")
    try:
        stage2_raw, _ = read_regular(directory, STAGE2_RECEIPT_NAME)
        receipt = read_canonical(stage2_raw)
    except ValueError:
        raise AuthorityError("Stage 2 receipt is missing or not canonical JSON") from None
    if sha256(stage2_raw) != stage2_ref["sha256"]:
        raise AuthorityError("Stage 2 receipt digest differs from the prediction authorization")
    if type(receipt) is not dict or set(receipt) != STAGE2_RECEIPT_KEYS:
        raise AuthorityError("Stage 2 receipt has unexpected fields")

    require_stage_timestamp(receipt["timestamp_utc"], "Stage 2 receipt")
    _require_digest(receipt["private_environment_sha256"], "Stage 2 private environment")
    if (
        type(receipt["stage"]) is not int
        or receipt["stage"] != 2
        or receipt["status"] != "PASS"
        or receipt["identity"] != identity
        or receipt["authorization"] != fit_auth_ref
        or receipt["deployment_sha256"] != fit_record["deployment_sha256"]
        or receipt["comparison_code_sha256"] != matrix_record["comparison_code_sha256"]
        or receipt["matrix_run"] != fit_record["matrix_run"]
        or receipt["fit_run"] != pred_record["fit_run"]
        or receipt["matrix"] != fit_record["matrix"]
        or receipt["row_inventory"] != fit_record["row_inventory"]
        or receipt["fits"] != pred_record["fits"]
        or receipt["stage1_receipt"] != fit_record["stage1_receipt"]
        or receipt["environment_receipt"] != fit_env_ref
        or receipt["epsilon"] != "0.000001"
        or receipt["penalty"] != "1.0"
    ):
        raise AuthorityError("Stage 2 receipt is not PASS or differs from the binding graph")

    epsilon_dec = Decimal(receipt["epsilon"])
    families = receipt["families"]
    if type(families) is not dict or set(families) != set(FAMILIES):
        raise AuthorityError("Stage 2 receipt families differ from the registered set")
    for family in FAMILIES:
        _verify_stage2_family_pass(family, families[family], epsilon_dec)
    return receipt


def verify_fit_prerequisites(directory, authority, read_stage_run):
    """Verify the fit index, bundle and Stage 2 PASS against their authorizations.

    Checks canonical bytes, exact SHAs, identical Identity, PASS status, complete Class A/B
    schema, and the full binding graph between matrix, fit, and prediction authorizations
    without recalculating coefficients.
    """
    pred_record = authority.record
    matrix_record, _ = authority.authorizations["matrix"]
    fit_record, fit_auth_ref = authority.authorizations["fit"]
    identity = authority.identity

    fit_run = read_stage_run("fit", pred_record["fit_run"]["sha256"])
    require_bound_run(fit_run, fit_auth_ref, fit_record["deployment_sha256"], identity)
    if fit_run.reference != pred_record["fit_run"]:
        raise AuthorityError("Fit run reference differs from the prediction authorization")

    if FIT_BUNDLE_NAME not in fit_run.outputs:
        raise AuthorityError("Fit run is missing the fit bundle")
    bundle_raw = fit_run.outputs[FIT_BUNDLE_NAME]
    if pred_record["fits"]["path"] != FIT_BUNDLE_NAME:
        raise AuthorityError("Fit bundle path differs from the prediction authorization")
    bundle = load_fit_bundle(bundle_raw, pred_record["fits"]["sha256"], identity=identity)
    fit_env_refs = [
        entry
        for entry in fit_run.index["artifacts"]
        if entry["path"] == FIT_ENVIRONMENT_RECEIPT_NAME
    ]
    if len(fit_env_refs) != 1:
        raise AuthorityError("Fit run is missing the fit environment receipt reference")
    fit_env_ref = fit_env_refs[0]

    if (
        bundle["historical_inputs_sha256"] != matrix_record["historical_inputs_sha256"]
        or bundle["fit_code_sha256"] != matrix_record["fit_code_sha256"]
        or bundle["matrix"] != fit_record["matrix"]
        or bundle["row_inventory"] != fit_record["row_inventory"]
        or bundle["environment_receipt"] != fit_env_ref
        or bundle["build_receipt"] != matrix_record["build_receipt"]
    ):
        raise AuthorityError("Fit bundle metadata differs from the bound authorizations")

    receipt = verify_stage2_receipt(directory, authority, fit_env_ref)
    return fit_run, bundle, receipt
