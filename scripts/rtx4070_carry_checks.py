"""Apply the registered RTX 4070 carry-over checks to the bound campaign output."""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "microbench")]

import non_mma_check as nm  # noqa: E402
import recheck_mechanisms as rm  # noqa: E402
import rtx4070_carry as carry  # noqa: E402
from virtualgpu import _core  # noqa: E402

TOLERANCE = 1e-12
FACTORS = (0, 0.25, 4)
F3_ARMS = {
    "f0": "ac7c3b467f30f5666809e8c82ee7226dee407187",
    "f3": "1fc80996b46991cd18ca605f063b67669152f69e",
}
NOT_DECIDED = "not decided"
CARRIED = "carried over, not rechecked"
ADMITTED = "admitted"
PROOF = "no spill and all CTAs initially resident; one common CTA launch shift cancels"
RELATIVE = "relative"
DIMENSIONLESS = "dimensionless"
NON_MMA_COLUMNS = {
    "prediction": RELATIVE,
    "signed_error": DIMENSIONLESS,
    "prediction_per_mhz": RELATIVE,
    "absolute_miss": DIMENSIONLESS,
}
MECHANISM_COLUMNS = {"prediction": RELATIVE, "signed_error": DIMENSIONLESS}
SUMMARY_COLUMNS = dict.fromkeys(("mdape", "mape", "signed_median"), DIMENSIONLESS)
F3_COLUMNS = {"criterion_change": DIMENSIONLESS}


def trials(profile):
    yield "baseline", profile
    for names in (*((field,) for field in carry.LAUNCH_FIELDS), carry.LAUNCH_FIELDS):
        for factor in FACTORS:
            changed = copy.deepcopy(profile)
            for name in names:
                leaf = changed["measured"]["overhead"][name]
                leaf["value"] *= factor
            label = names[0] if len(names) == 1 else "all_launch_fields"
            yield f"{label}*{factor}", changed


def close(value, reference):
    return (
        math.isfinite(value)
        and math.isfinite(reference)
        and abs(value - reference) <= TOLERANCE * (abs(reference) if reference else 1)
    )


def close_dimensionless(value, reference):
    return (
        math.isfinite(value)
        and math.isfinite(reference)
        and abs(value - reference) <= TOLERANCE * max(1.0, abs(reference))
    )


def numerical_check(columns):
    return {
        "columns": columns,
        RELATIVE: "abs(change) <= 1e-12 * abs(baseline); absolute 1e-12 at zero",
        DIMENSIONLESS: "abs(change) <= 1e-12 * max(1, abs(baseline))",
        "thresholds": "withhold if distance <= 1e-12 * max(1, abs(threshold))",
    }


def finite_or_null(value):
    return value if math.isfinite(value) else None


def inspect(numbers, columns, thresholds=(), decisions=()):
    """Compare every trial with the baseline and keep the registered threshold tests exact."""
    base = numbers[0]
    compare = {RELATIVE: close, DIMENSIONLESS: close_dimensionless}
    checks = [compare[rule] for rule in columns.values()]
    if any(
        len(row) != len(checks)
        or not all(check(value, ref) for check, value, ref in zip(checks, row, base, strict=True))
        for row in numbers
    ):
        return "numeric sensitivity"
    if any(
        close_dimensionless(row[i], threshold) for row in numbers for i, threshold in thresholds
    ):
        return "within tolerance of a registered threshold"
    if decisions and any(choice != decisions[0] for choice in decisions):
        return "registered decision changed under perturbation"
    return None


def spill_free(ir):
    resources = ir["resources"]
    return resources["spill_scope"] == "none" and all(
        resources[k] == 0 for k in ("spill_loads_bytes", "spill_stores_bytes", "stack_frame_bytes")
    )


def single_wave(outputs):
    return all(r["status"] == "ok" and 0 < r["waves"] <= 1 for r in outputs)


def predict(core, irs, text, cache):
    return core.predict_batch(
        [json.dumps(ir) for ir in irs], text, l2_state=cache, draws=0, seed=17
    )


def non_mma_gate(variants, mma, sfu, core):
    _, profile = variants[0]
    field = profile["measured"]["compute"]["non_mma_issue_rate_per_sm_gips"]
    if field.get("source") != "measured" or "provisional" in field:
        return {"status": NOT_DECIDED, "reason": "non-MMA issue rate is not measured"}
    ffma, mix, curve = nm.points(profile, mma, sfu)
    for p in [ffma, *curve]:
        p["sm_count"] = profile["specs"]["sm_count"]
        p["measured"] = st.median(p["rounds"])
    sets = {"A": [ffma, mix], "B": [ffma, *curve]}
    irs = {
        reading: [nm.ir(p, n, reading) for p in pts for n in (p["steps"], p["steps"] // 2)]
        for reading, pts in sets.items()
    }
    if any(not spill_free(ir) for group in irs.values() for ir in group):
        return {"status": NOT_DECIDED, "reason": "spill table can enter the prediction"}

    results = {}
    for reading, pts in sets.items():
        predictions = [[] for _ in pts]
        proof = [True for _ in pts]
        for _, variant in variants:
            text = json.dumps(variant)
            out = predict(core, irs[reading], text, "warm")
            # The frozen predicted_rates uses these exact IRs, the same simulation and
            # makespan difference. Keep its arithmetic to avoid a second interpretation.
            for i, (a, b) in enumerate(zip(out[::2], out[1::2], strict=True)):
                proof[i] &= single_wave((a, b))
            if not all(proof):
                break
            for row, rate in zip(predictions, nm.predicted_rates(text, pts, reading), strict=True):
                row.append(rate)
        if not all(proof):
            return {
                "status": NOT_DECIDED,
                "reason": f"single-wave proof failed for reading {reading}",
            }
        clock = field["value"] / field["per_cycle"]["value"]
        rows = []
        for p, rates in zip(pts, predictions, strict=True):
            measured = p["measured"]
            judged = reading == "B" and p in (ffma, mix)
            values = [
                (rate, rate / measured - 1, rate / clock, abs(rate - measured) / measured)
                for rate in rates
            ]
            reason = inspect(
                values,
                NON_MMA_COLUMNS,
                [(3, nm.MISS_MAX)] if judged else (),
                [nm.missed(rate, measured) for rate in rates] if judged else (),
            )
            rows.append(
                {
                    "kernel": p["kernel"],
                    "warps": p["warps"],
                    "judged": judged,
                    "status": NOT_DECIDED if reason else ADMITTED,
                    "reason": reason,
                    "proof": PROOF,
                    "measured": measured,
                    "trial_values": [
                        [finite_or_null(value) for value in trial] for trial in values
                    ],
                }
            )
        results[reading] = rows
    return {
        "rows": results,
        "value_order": list(NON_MMA_COLUMNS),
        "status": (
            ADMITTED
            if all(r["status"] == ADMITTED for group in results.values() for r in group)
            else NOT_DECIDED
        ),
    }


def mechanism_rows(mech, variants, core):
    _, profile = variants[0]
    section, field = mech["path"]
    points = profile["measured"][section].get(field) or []
    keep = mech.get("keep", lambda q, points, profile: True)
    groups = {}
    rows = []
    for point in points:
        if not keep(point, points, profile):
            continue
        row = {"point": mech["label"](point)}
        if mech["name"] == "miss_merging":
            row["sharing"] = point["sharing"]
        if mech["name"] == "spill_l1_boundary":
            rows.append({**row, "status": CARRIED, "reason": "reads the carried spill table"})
            continue
        spec, cache = mech["build"](profile, point)
        specs = [spec]
        if "baseline" in mech:
            specs.append(mech["baseline"](profile, point))
        irs = [rm.kernel(steps=n, **spec) for spec in specs for n in rm.LENGTHS]
        rows.append(row)
        if not all(map(spill_free, irs)):
            row.update(status=NOT_DECIDED, reason="spill table can enter the prediction")
            continue
        groups.setdefault(cache, []).append((point, row, irs, []))
    for cache, group in groups.items():
        all_irs = [ir for _, _, irs, _ in group for ir in irs]
        for _, variant in variants:
            out = predict(core, all_irs, json.dumps(variant), cache)
            index = 0
            for point, row, irs, values in group:
                pair = out[index : index + len(irs)]
                index += len(irs)
                if not single_wave(pair):
                    row.update(status=NOT_DECIDED, reason="single-wave proof unavailable")
                    continue
                span = rm.LENGTHS[1] - rm.LENGTHS[0]
                step = (pair[1]["time_ns"] - pair[0]["time_ns"]) / span
                if len(pair) == 4:
                    step -= (pair[3]["time_ns"] - pair[2]["time_ns"]) / span
                predicted = mech.get("convert", lambda q, ns: ns)(point, step)
                values.append((predicted, predicted / mech["measured"](point) - 1))
        for point, row, _, values in group:
            if "status" in row:
                continue
            reason = inspect(values, MECHANISM_COLUMNS)
            row.update(
                status=NOT_DECIDED if reason else ADMITTED,
                proof=PROOF,
                reason=reason,
                measured=mech["measured"](point),
                trial_values=[[finite_or_null(value) for value in trial] for trial in values],
            )
    return rows


def mechanisms(variants, core):
    return {mech["name"]: mechanism_rows(mech, variants, core) for mech in rm.MECHANISMS}


def summarize(rows, trial):
    errors = [r["trial_values"][trial][1] for r in rows]
    return st.median(abs(e) for e in errors), st.mean(abs(e) for e in errors), st.median(errors)


def mechanism_summary(rows, count):
    return {
        name: {"mdape_mape_signed_median": summarize(points, 0)}
        if points
        and all(p["status"] == ADMITTED for p in points)
        and inspect([summarize(points, i) for i in range(count)], SUMMARY_COLUMNS) is None
        else {"status": CARRIED if name == "spill_l1_boundary" else NOT_DECIDED}
        for name, points in rows.items()
    }


def f3_criteria(f0, f3, count):
    results = {}

    def decision(name, pairs, get, threshold, strict=False):
        if not pairs or any(
            old["status"] != ADMITTED or new["status"] != ADMITTED for old, new in pairs
        ):
            results[name] = {"status": NOT_DECIDED, "reason": "an input point is not admitted"}
            return
        baseline, candidate = zip(*pairs, strict=True)
        changes = [get(baseline, candidate, i) for i in range(count)]
        choices = [x < threshold if strict else x <= threshold for x in changes]
        reason = inspect([(x,) for x in changes], F3_COLUMNS, [(0, threshold)], choices)
        results[name] = {
            "status": NOT_DECIDED if reason else ("passed" if choices[0] else "failed"),
            "reason": reason,
            "trial_values": [finite_or_null(change) for change in changes],
            "threshold": threshold,
            "strict": strict,
        }

    def paired(name):
        a, b = f0[name], f3[name]
        if [r["point"] for r in a] != [r["point"] for r in b]:
            raise ValueError(f"{name}: F0 and F3 point sets differ")
        return list(zip(a, b, strict=True))

    def change(metric):
        return lambda a, b, i: summarize(b, i)[metric] - summarize(a, i)[metric]

    merging = paired("miss_merging")
    decision("miss_merging.mdape", merging, change(0), -0.0063, strict=True)
    decision("miss_merging.mape", merging, change(1), 0, strict=True)
    for a, b in merging:
        if a.get("sharing") == 1:
            decision(
                f"unshared.{a['point']}",
                [(a, b)],
                lambda old, new, i: abs(
                    new[0]["trial_values"][i][1] - old[0]["trial_values"][i][1]
                ),
                0.005,
            )
    unshared = [entry for name, entry in results.items() if name.startswith("unshared.")]
    if len(unshared) != sum(r.get("sharing") == 1 for r in f3["miss_merging"]) or not unshared:
        results["unshared"] = {"status": NOT_DECIDED, "reason": "unshared point coverage differs"}
    for name in ("port_floor_serial_fill", "port_floor_sync_loop"):
        decision(f"{name}.mdape", paired(name), change(0), 0.005)
        decision(f"{name}.mape", paired(name), change(1), 0.01)
    for name in (
        "closed_loop_dram",
        "closed_loop_l2",
        "closed_loop_mma",
        "lsu_pipe",
        "dependent_chain",
    ):
        decision(f"{name}.mdape", paired(name), change(0), 0.005)
    states = {row["status"] for row in results.values()}
    return {
        "rows": results,
        "numerical_check": numerical_check(F3_COLUMNS),
        "spill_l1_boundary": CARRIED,
        "status": NOT_DECIDED
        if NOT_DECIDED in states
        else ("failed" if "failed" in states else "passed"),
    }


def profile_inputs(campaign):
    receipt, receipt_sha = campaign.receipt()
    merged, reduction_sha = campaign.reduction(receipt_sha)
    path = campaign.output / "profile.json"
    data = path.read_bytes()
    sha = carry.lc.sha256(data)
    built = json.loads((campaign.output / "profile-build.json").read_text())
    if built != {
        "profile_sha256": sha,
        "reduction_sha256": reduction_sha,
        "device_inputs_sha256": carry.digest(campaign.output / "device-inputs.json"),
    }:
        raise ValueError("profile build does not match the profile, reduction or device inputs")
    profile = json.loads(data)
    carry.cp.validate_profile(profile)
    carry.verify_profile(profile)
    binding = profile["provenance"]["capture_protocol"]["rtx4070_carry"]
    if (
        binding["rule_three_sha256"] != receipt_sha
        or binding["reduction_sha256"] != reduction_sha
        or receipt["rule_three"] != profile["provenance"]["capture_protocol"]["rule_three"]
    ):
        raise ValueError("profile does not match the Rule 3 and reduction receipts")
    return merged, list(trials(profile)), sha


def non_mma(out, binding, variants, mma, sfu):
    gate = non_mma_gate(variants, mma, sfu, _core)
    carry.write(
        out / "non-mma-gate.json",
        {**binding, **gate, "numerical_check": numerical_check(NON_MMA_COLUMNS)},
    )
    if gate["status"] == ADMITTED:
        _, profile = variants[0]
        result = nm.check_gpu(profile, json.dumps(profile), mma, sfu)
    else:
        result = {"verdict": NOT_DECIDED, "reason": "carry-over sensitivity check failed"}
    carry.write(
        out / "non-mma.json",
        {
            **binding,
            **result,
            "gate_sha256": carry.digest(out / "non-mma-gate.json"),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("mechanisms", "non-mma", "f0", "f3", "f3-verdict"))
    check = parser.parse_args().check
    campaign = carry.campaign()
    out = campaign.output
    merged, variants, sha = profile_inputs(campaign)
    labels = [label for label, _ in variants]
    binding = {"profile_sha256": sha, "trials": labels}
    if check == "f3-verdict":
        arms = [json.loads((out / f"{arm}.json").read_text()) for arm in F3_ARMS]
        for arm, expected in zip(arms, F3_ARMS.values(), strict=True):
            if (
                not rm.clean_build(arm["core"])
                or arm["core"]["commit"] != expected
                or any(arm[k] != v for k, v in binding.items())
            ):
                raise ValueError("F0/F3 receipt differs from the registered core or profile")
        result = f3_criteria(*(arm["rows"] for arm in arms), len(labels))
        carry.write(
            out / "f3-verdict.json",
            {
                **binding,
                **result,
                "arm_sha256": {arm: carry.digest(out / f"{arm}.json") for arm in F3_ARMS},
            },
        )
        return
    core = _core.build_info()
    if not rm.clean_build(core) or (check in F3_ARMS and core["commit"] != F3_ARMS[check]):
        raise ValueError("a clean formal build of the required core is needed")
    binding["core"] = core
    if check == "non-mma":
        non_mma(out, binding, variants, merged["mma"], merged["sfu-shfl"])
    else:
        rows = mechanisms(variants, _core)
        result = {
            **binding,
            "rows": rows,
            "value_order": list(MECHANISM_COLUMNS),
            "numerical_check": numerical_check(MECHANISM_COLUMNS),
        }
        if check == "mechanisms":
            result["summary"] = mechanism_summary(rows, len(variants))
            result["summary_numerical_check"] = numerical_check(SUMMARY_COLUMNS)
        carry.write(out / f"{check}.json", result)


if __name__ == "__main__":
    main()
