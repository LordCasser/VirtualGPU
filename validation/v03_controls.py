"""Report the registered byte-accounting comparison without a scoring verdict."""

from collections import defaultdict
from statistics import median

from validation.score import kendall_tau_b
from validation.v03_archives import CACHES


def _ranking(measured, predicted):
    shortlist = sorted(predicted, key=lambda key: (predicted[key], key))[:5]
    eligible = [measured[key] for key in shortlist if key in measured]
    return {
        "kendall_tau_b": kendall_tau_b(measured, predicted),
        "top_five_regret": min(eligible) / min(measured.values()) - 1 if eligible else None,
    }


def _error_summary(pairs, descriptive):
    corrected = median(entry[0] for entry in pairs) if pairs else None
    legacy = median(entry[1] for entry in pairs) if pairs else None
    return {
        "paired_configs": len(pairs),
        "signed_median_error": {"corrected": corrected, "legacy": legacy},
        "confirmation": (None if descriptive or not pairs else abs(corrected) <= abs(legacy)),
        "descriptive_only": descriptive,
    }


def ldmatrix_report(control, measurements, attention_stages):
    """Compare frozen arms using medians from the already verified timing snapshot."""
    variants = {key: row["forecasts"] for key, row in control["variants"].items()}
    report = {}
    for cohort, cases in measurements.items():
        report[cohort] = {}
        for cache in CACHES:
            pairs = []
            stage_pairs = defaultdict(list)
            missing = {}
            rankings = {}
            for case_id, case in cases.items():
                observed = case[cache]
                predicted = {
                    variant: {
                        key: row["nominal_latency_ns"]
                        for key, row in forecasts[cohort][case_id][cache]["core"].items()
                        if row["status"] == "ok"
                    }
                    for variant, forecasts in variants.items()
                }
                common = (
                    observed.keys() & predicted["corrected"].keys() & predicted["legacy"].keys()
                )
                missing[case_id] = sorted(observed.keys() - common)
                rankings[case_id] = {
                    variant: _ranking(observed, predictions)
                    for variant, predictions in predicted.items()
                }
                for key in sorted(common):
                    point = tuple(
                        predicted[variant][key] / observed[key] - 1
                        for variant in ("corrected", "legacy")
                    )
                    pairs.append(point)
                    if cohort.endswith("-attention"):
                        stage_pairs[attention_stages[key]].append(point)
            report[cohort][cache] = {
                **_error_summary(pairs, False),
                "by_num_stages": {
                    str(stage): _error_summary(rows, stage == 2)
                    for stage, rows in sorted(stage_pairs.items())
                },
                "missing_paired_configs": missing,
                "descriptive_rankings": rankings,
            }
    return report
