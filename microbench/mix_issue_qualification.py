"""CPU-only qualification shared by mix-study calibration and judgment."""

from __future__ import annotations

import math
from statistics import median

from microbench import capture_posthoc
from microbench.mix_issue_points import BODY_SIZES

STREAMS = ("launch_ns_samples", "cycles_per_instruction_samples")
VALID_PROCESSES = 5
MAX_REPLACEMENTS = 2
SAMPLES = 15


def _streams(raw, inventory):
    """Index exactly one list per stream for each registered physical point."""
    streams = {stream: {} for stream in STREAMS}
    seen = set()
    for row in raw:
        key = (row["point"], row["body"])
        if key in seen:
            raise ValueError(f"duplicate timing point: {key}")
        seen.add(key)
        for stream in STREAMS:
            samples = row[stream]
            if len(samples) != SAMPLES or not capture_posthoc.valid_samples(samples):
                raise ValueError(f"invalid {stream} list: {key}")
            if not all(math.isfinite(value) for value in samples):
                raise ValueError(f"non-finite {stream} list: {key}")
            streams[stream][key] = samples
    if not seen or seen != inventory:
        raise ValueError("timing lists differ from the registered inventory")
    return streams


def assess_process(raw, inventory, *, integrated, host_status):
    """Rules 1 and 2 or an integrated host failure void one whole process."""
    if type(integrated) is not bool:
        raise ValueError("integrated must be a device-query boolean")
    streams = _streams(raw, inventory)
    checks = {}
    for name, lists in streams.items():
        iqr = [key for key, values in lists.items() if capture_posthoc.iqr_ratio(values) > 0.10]
        spikes = [key for key, values in lists.items() if max(values) / min(values) > 1.50]
        n = len(lists)
        checks[name] = {
            "rule1": {"flagged": sorted(iqr), "allowed": capture_posthoc.allowed_failures(0.05, n)},
            "rule2": {
                "flagged": sorted(spikes),
                "allowed": capture_posthoc.allowed_failures(0.15, n),
            },
        }
    reasons = [
        f"{name}:{rule}"
        for name, rules in checks.items()
        for rule, item in rules.items()
        if len(item["flagged"]) > item["allowed"]
    ]
    if integrated and host_status != "passed":
        reasons.append("host_check")
    return {"status": "void" if reasons else "valid", "rules": checks, "reasons": reasons}


def next_process(statuses):
    """All void causes consume the same replacement budget, once per process."""
    valid = voids = 0
    outcome = "collect"
    for status in statuses:
        if outcome != "collect":
            raise ValueError("process recorded after qualification or stop")
        if status == "valid":
            valid += 1
        elif status == "void":
            voids += 1
        else:
            raise ValueError(f"unexpected process status: {status}")
        if valid == VALID_PROCESSES:
            outcome = "qualify"
        elif voids > MAX_REPLACEMENTS:
            outcome = "not decided"
    return outcome


def qualify(valid_raws, inventory):
    """Check the two reproducibility streams, then the per-point body-size control."""
    if len(valid_raws) != VALID_PROCESSES:
        return {"status": "not decided", "reason": "fewer than five valid processes"}
    points = sorted({point for point, _ in inventory})
    if not points or inventory != {(point, body) for point in points for body in BODY_SIZES}:
        raise ValueError("each logical point requires both registered body sizes")
    streams = [_streams(raw, inventory) for raw in valid_raws]
    medians = {
        name: {key: [median(run[name][key]) for run in streams] for key in sorted(inventory)}
        for name in STREAMS
    }
    rules = {}
    for name, rows in medians.items():
        flags = [
            key for key, values in rows.items() if max(values) - min(values) > 0.10 * median(values)
        ]
        rules[name] = {
            "flagged": flags,
            "allowed": capture_posthoc.allowed_failures(0.05, len(rows)),
        }
    result = {"status": "not decided", "rule3": rules}
    if any(len(check["flagged"]) > check["allowed"] for check in rules.values()):
        return {**result, "reason": "rule 3"}

    cycles = medians["cycles_per_instruction_samples"]
    body_checks = {}
    for point in points:
        short = median(cycles[point, 256])
        long = median(cycles[point, 512])
        ratio = short / long
        body_checks[point] = {
            "short": short,
            "long": long,
            "change": abs(ratio - 1.0),
            "passed": 0.99 <= ratio <= 1.01,
        }
    result["body_size"] = body_checks
    if any(not check["passed"] for check in body_checks.values()):
        return {**result, "reason": "body size"}
    return {
        **result,
        "status": "qualified",
        "process_medians": {point: cycles[point, 512] for point in points},
        "short_process_medians": {point: cycles[point, 256] for point in points},
    }
