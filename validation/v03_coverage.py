"""Report forecast availability without changing the numerical scoring rules."""

from collections import Counter
from itertools import combinations

from validation.score import PRACTICAL_MARGIN, predicted_pair
from validation.v03_forecast_rows import SHARED_FAILURE_STAGES


def _shared_failure(row):
    if row["status"] != "failed":
        return None
    if (
        row.get("stage") not in SHARED_FAILURE_STAGES
        or not isinstance(row.get("reason"), str)
        or not row["reason"]
    ):
        raise ValueError("Forecast failure must name a registered stage and a reason")
    return row["status"], row["stage"], row["reason"]


def check_shared_failures(forecasts, ir_bindings):
    """Require every applicable forecast to propagate the configuration's shared failure."""
    for cohort, cases in forecasts.items():
        for case_id, caches in cases.items():
            for key, binding in ir_bindings[cohort][case_id].items():
                rows = [
                    method.get(key) for methods in caches.values() for method in methods.values()
                ]
                if any(row is None for row in rows):
                    raise ValueError(f"{cohort}/{case_id}/{key}: missing official forecast copy")
                expected = _shared_failure(binding)
                for row in rows:
                    if _shared_failure(row) != expected:
                        raise ValueError(
                            f"{cohort}/{case_id}/{key}: inconsistent shared forecast failure"
                        )
                    if expected and expected[1] == "artifact_match":
                        comparison = binding.get("artifact_check")
                        if (
                            not isinstance(comparison, dict)
                            or not (
                                comparison.get("status") == "mismatch"
                                or comparison.get("ttgir_match") is False
                            )
                            or row.get("artifact_check") != comparison
                        ):
                            raise ValueError(
                                f"{cohort}/{case_id}/{key}: inconsistent artifact comparison"
                            )


def _counts(records):
    statuses = Counter(row["status"] for row in records.values())
    failures = Counter(row["stage"] for row in records.values() if _shared_failure(row))
    return {
        "successful": statuses.get("ok", 0),
        "manifest_total": len(records),
        "status_counts": dict(statuses),
        "failed_by_stage": dict(failures),
        "missing": {
            key: {field: row[field] for field in ("status", "stage", "reason") if field in row}
            for key, row in records.items()
            if row["status"] != "ok"
        },
    }


def _archive_coverage(forecasts):
    return {
        cohort: {
            "failed_rows_by_stage": dict(
                Counter(
                    row["stage"]
                    for case in cases.values()
                    for methods in case.values()
                    for records in methods.values()
                    for row in records.values()
                    if _shared_failure(row)
                )
            ),
            "cases": {
                key: {
                    cache: {method: _counts(records) for method, records in methods.items()}
                    for cache, methods in case.items()
                }
                for key, case in cases.items()
            },
        }
        for cohort, cases in forecasts.items()
    }


def freeze_coverage(archives):
    official = archives["official"]
    sensitivity = archives["sensitivity"]["scenarios"]
    control = archives["control/ldmatrix"]["variants"]
    mismatches = [
        {
            "cohort": cohort,
            "case_id": case,
            "config_id": config,
            "reason": row["reason"],
            "artifact_check": row["artifact_check"],
        }
        for cohort, cases in sorted(official["ir"].items())
        for case, rows in sorted(cases.items())
        for config, row in sorted(rows.items())
        if row.get("stage") == "artifact_match"
    ]
    return {
        "official": _archive_coverage(official["forecasts"]),
        "sensitivity": {
            key: _archive_coverage(row["forecasts"]) for key, row in sensitivity.items()
        },
        "control/ldmatrix": {
            key: _archive_coverage(row["forecasts"]) for key, row in control.items()
        },
        "unique_artifact_mismatches": mismatches,
        "spill_forecasts": [
            {"cohort": cohort, "case_id": case, "cache": cache, "config_id": config}
            for cohort, cases in sorted(official["forecasts"].items())
            for case, regimes in sorted(cases.items())
            for cache, methods in sorted(regimes.items())
            for config, row in sorted(methods.get("core", {}).items())
            if "spill" in row.get("flags", ())
        ],
    }


def descriptive_coverage(official, published_score):
    """Join frozen forecast coverage with the unchanged published score."""
    return {
        cohort: {
            case: {
                cache: {
                    method: {
                        "metrics": {
                            key: scores[key]
                            for key in (
                                "kendall_tau_b",
                                "top_k_regret",
                                "mean_absolute_relative_error",
                            )
                        },
                        "prediction_coverage": _counts(records),
                        "scoring_coverage": {
                            "scored": scores["scored_configs"],
                            "eligible_measured": scores["measured_configs"],
                        },
                    }
                    for method, records in methods.items()
                    for scores in [
                        published_score["cohorts"][cohort]["cases"][case]["cache"][cache][method]
                    ]
                }
                for cache, methods in forecasts.items()
            }
            for case, forecasts in cases.items()
        }
        for cohort, cases in official["forecasts"].items()
    }


def sensitivity_case_report(official, varied):
    """Describe a registered case's sensitivity using predictions alone."""
    return {
        cache: {
            method: _describe_variant(method, official[cache][method], records)
            for method, records in methods.items()
        }
        for cache, methods in varied.items()
    }


def _describe_variant(method, official, varied):
    if set(official) != set(varied):
        raise ValueError("Sensitivity changed the configuration inventory")
    orders = [
        sorted(
            (key for key, row in records.items() if row["status"] == "ok"),
            key=lambda key: (records[key]["nominal_latency_ns"], key),
        )
        for records in (official, varied)
    ]
    common = sorted(set(orders[0]) & set(orders[1]))
    changes = []
    for a, b in combinations(sorted(official), 2):
        before = _forecast_pair(method, official[a], official[b])
        after = _forecast_pair(method, varied[a], varied[b])
        if before != after:
            changes.append({"configs": [a, b], "official": before, "sensitivity": after})
    return {
        "nominal_latency_ns": {
            key: {
                "official": official[key]["nominal_latency_ns"],
                "sensitivity": varied[key]["nominal_latency_ns"],
            }
            for key in common
        },
        "ranks": dict(zip(("official", "sensitivity"), orders, strict=True)),
        "shortlists": {"official": orders[0][:5], "sensitivity": orders[1][:5]},
        "changed_pair_predictions": changes,
        "official_coverage": _counts(official),
        "sensitivity_coverage": _counts(varied),
    }


def _forecast_pair(method, first, second):
    if first["status"] != "ok" or second["status"] != "ok":
        return "unavailable"
    if method == "core":
        return predicted_pair(first["draws"], second["draws"])
    a, b = first["nominal_latency_ns"], second["nominal_latency_ns"]
    if max(a, b) <= min(a, b) * (1 + PRACTICAL_MARGIN):
        return "indistinguishable"
    return "a_faster" if a < b else "b_faster"
