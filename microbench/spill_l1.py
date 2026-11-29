"""CPU reduction and readings for the registered GB10 spill L1 diagnostic."""

from __future__ import annotations

import math
import statistics as st
from collections import defaultdict
from itertools import product

from microbench import capture_posthoc, long_launch

MODE = "spill-l1-diagnostic"
ARMS = ("LB", "GD", "LD", "GB")
WARPS = tuple(range(6, 11))
FRAMES = (4096, 512, 128)
WORKING_SETS = tuple(k * 1024 for k in (16, 32, 64, *range(96, 161, 4), 192, 224, 256, 320))
RELOAD_KEYS = tuple(product(ARMS, WARPS, FRAMES))
COUNTER_KEYS = set(product(("LB", "LD"), (6, 8, 10), FRAMES))
CONTEXTS = 5
PROCESSES = 3
REPLACEMENTS = 2
PILOT_NS = 2_500_000
FORMAL_NS = long_launch.CAPTURE_MIN_NS
LOADS = 128
S_CLIFF_BYTES = 102.42 * 1024
S_TOLERANCE_BYTES = 8 * 1024
DEPENDENT_LIMITATION = (
    "Sequential LD and GD addresses permit prefetching, which could hide a dependence effect. "
    "Near-low dependent timing leaves both possibilities open."
)


def arm_order(context):
    shift = (context - 1) % len(ARMS)
    return ARMS[shift:] + ARMS[:shift]


def reload_key(point):
    return point["arm"], point["warps"], point["frame_bytes_per_thread"]


def step_multiple(frame):
    return frame // math.gcd(frame, LOADS * 4)


def point_values(point, field, count):
    values = point[field]
    long_launch.check_samples(MODE, {"launch_ns_samples": values}, count)
    return values


def flags_for_group(lists):
    if not lists:
        raise ValueError("No duration lists")
    rules = {
        "rule1": (0.05, lambda values: capture_posthoc.iqr_ratio(values) > 0.10),
        "rule2": (0.15, lambda values: max(values) / min(values) > 1.5),
    }
    result = {}
    for name, (share, fails) in rules.items():
        flagged = [key for key, values in lists.items() if fails(values)]
        allowed = capture_posthoc.allowed_failures(share, len(lists))
        result[name] = {"flagged": flagged, "allowed": allowed, "passed": len(flagged) <= allowed}
    return result


def duration_lists(raw):
    samples = raw["samples"]
    reload = {
        (p["context"], *reload_key(p)): point_values(p, "launch_ns_samples", samples)
        for p in raw["reload"]
    }
    s = {
        (p["ws_bytes"], field): point_values(p, field, samples)
        for p in raw["s"]
        for field in ("launch_ns_samples", "window_ns_samples")
    }
    if len(reload) != 300 or len(s) != 48:
        raise ValueError("Expected 300 reload lists and 48 S duration lists")
    return {"reload": reload, "s": s}


def process_rules(raw):
    return {group: flags_for_group(lists) for group, lists in duration_lists(raw).items()}


def process_values(raw):
    lists = duration_lists(raw)
    by_point = defaultdict(list)
    for (_, *key), durations in lists["reload"].items():
        by_point[tuple(key)].append(st.median(durations))
    if set(by_point) != set(RELOAD_KEYS) or any(len(v) != CONTEXTS for v in by_point.values()):
        raise ValueError("Expected five context medians for each reload point")
    return {
        "reload": {key: st.median(medians) for key, medians in by_point.items()},
        "s": {ws: st.median(lists["s"][ws, "window_ns_samples"]) for ws in WORKING_SETS},
    }


def rule_three(raws):
    if len(raws) != PROCESSES:
        raise ValueError("Rule 3 needs exactly three valid processes")
    processes = [process_values(raw) for raw in raws]
    result = {}
    for group in ("reload", "s"):
        flagged = []
        for key in processes[0][group]:
            values = [p[group][key] for p in processes]
            if (max(values) - min(values)) / st.median(values) > 0.10:
                flagged.append(key)
        allowed = capture_posthoc.allowed_failures(0.05, len(processes[0][group]))
        result[group] = {"flagged": flagged, "allowed": allowed, "passed": len(flagged) <= allowed}
    return result


def reduce_capture(record):
    rows = []
    for run in record["runs"]:
        if not run["valid"]:
            continue
        values = process_values(run["raw"])
        rows.append(
            {
                "process": run["process"],
                "reload": [
                    {
                        "arm": arm,
                        "warps": warps,
                        "frame_bytes_per_thread": frame,
                        "median_context_launch_ns": duration,
                    }
                    for (arm, warps, frame), duration in values["reload"].items()
                ],
                "s": [
                    {"ws_bytes": ws, "median_window_ns": duration}
                    for ws, duration in values["s"].items()
                ],
            }
        )
    return {
        "binary_sha256": record["binary_sha256"],
        "freeze_sha256": record["freeze_sha256"],
        "processes": rows,
    }


def reference_ratio(low, frame, high):
    return (frame - low) / (high - low) if high >= low + low / 10 else None


def timing_reading(ratios):
    if len(ratios) != PROCESSES * CONTEXTS or None in ratios:
        return "unresolved"
    if sum(r <= 0.20 for r in ratios) >= 12:
        return "near low"
    if sum(r >= 0.50 for r in ratios) >= 12:
        return "toward high"
    return "unresolved"


def s_control(cliffs, flagged):
    value = st.median(cliffs)
    return {
        "cliff_bytes": value,
        "passed": not flagged and abs(value - S_CLIFF_BYTES) <= S_TOLERANCE_BYTES,
    }


def counter_fraction(point):
    hits, requests = point["hits"], point["requests"]
    if (
        type(hits) is not int
        or type(requests) is not int
        or not 0 <= hits <= requests
        or not requests
    ):
        raise ValueError("Local-load sector counts need a positive denominator and bounded hits")
    return hits / requests


def hit_band(fraction):
    if fraction >= 0.80:
        return "high"
    if fraction <= 0.50:
        return "low"
    return "undetermined"


def counter_readings(record, binary_sha256):
    """Read a separately released counter receipt. This function never invokes a profiler."""
    if record is None:
        return {"reason": "counters not collected", "points": []}
    if record["binary_sha256"] != binary_sha256:
        raise ValueError("Counter receipt uses a different binary")
    if record.get("limitation"):
        if record.get("points"):
            raise ValueError("A counter limitation receipt cannot provide substitute data")
        return {"reason": record["limitation"], "points": []}
    if (
        record["scope"] != "timed_local_load_loop"
        or record.get("includes_initialization_or_stores") is not False
    ):
        raise ValueError("Counters must cover local loads in the timed body alone")
    metrics = record["metric_names"]
    if set(metrics) != {"hits", "requests"} or not all(
        isinstance(name, str) and name for name in metrics.values()
    ):
        raise ValueError("Expected named local-load sector metrics")
    if metrics["hits"] == metrics["requests"] or not record["replay_settings"]:
        raise ValueError("Counter metrics and replay settings must be recorded")
    rows = record["points"]
    counts = {reload_key(row): counter_fraction(row) for row in rows}
    if len(rows) != 18 or counts.keys() != COUNTER_KEYS:
        raise ValueError("Expected the 18 registered local counter points")
    readings = []
    for arm, warps in product(("LB", "LD"), (6, 8, 10)):
        low, frame, high = (counts[arm, warps, size] for size in (128, 512, 4096))
        qualified = hit_band(low) == "high" and hit_band(high) == "low"
        readings.append(
            {
                "arm": arm,
                "warps": warps,
                "eligible": qualified,
                "hits_128_fraction": low,
                "hits_512_fraction": frame if qualified else None,
                "hits_4096_fraction": high,
                "reading": hit_band(frame) if qualified else "undetermined",
            }
        )
    return {"reason": None, "points": readings, "receipt": record}


def arm_readings(raws, flags, process_numbers=None):
    points = []
    if process_numbers is None:
        process_numbers = range(1, len(raws) + 1)
    for process, raw in zip(process_numbers, raws, strict=True):
        contexts = defaultdict(dict)
        for p in raw["reload"]:
            contexts[p["context"]][reload_key(p)] = p
        for context, rows in contexts.items():
            for arm, warps in product(ARMS, WARPS):
                keys = [(arm, warps, frame) for frame in (128, 512, 4096)]
                refs = [rows[key] for key in keys]
                times = [st.median(p["launch_ns_samples"]) / p["kernel_steps"] for p in refs]
                points.append(
                    {
                        "process": process,
                        "context": context,
                        "arm": arm,
                        "warps": warps,
                        "step_ns": dict(zip((128, 512, 4096), times, strict=True)),
                        "clocks": [
                            {k: p.get(k) for k in ("sm_mhz_before", "sm_mhz_after")} for p in refs
                        ],
                        "reference_separated": times[2] >= times[0] + times[0] / 10,
                        "has_rule3_flag": any(key in flags for key in keys),
                        "ratio": reference_ratio(*times),
                    }
                )
    return points


def aggregate_arms(points):
    by_arm = defaultdict(list)
    for point in points:
        by_arm[point["arm"], point["warps"]].append(point)
    return {
        key: "unresolved"
        if any(row["has_rule3_flag"] for row in rows)
        else timing_reading([row["ratio"] for row in rows])
        for key, rows in by_arm.items()
    }


def direction_by_process(context_points, local, global_arm, warps):
    ratios = {
        (p["process"], p["context"], p["arm"]): p["ratio"]
        for p in context_points
        if p["warps"] == warps
    }
    return [
        {
            "process": process,
            "contexts_in_direction": sum(
                ratios[process, context, local] < ratios[process, context, global_arm]
                for context in range(1, CONTEXTS + 1)
            ),
        }
        for process in sorted({key[0] for key in ratios})
    ]


def local_global(arms, points, local, companion, warps, controls):
    left, right = arms[local, warps], arms[companion, warps]
    row = {"local": local, "global": companion, "reading": "unresolved"}
    if local == "LD":
        row["limitation"] = DEPENDENT_LIMITATION
    if controls and left == "near low":
        if right == "near low":
            row["reading"] = "shared coalesced traversal"
        if right == "toward high":
            row["reading"] = "local backing or layout"
            row["contexts_in_direction_by_process"] = direction_by_process(
                points, local, companion, warps
            )
    return row


def joint_readings(arms, points, control, counters):
    controls = control["passed"] and all(arms["LB", w] == "near low" for w in WARPS)
    by_counter = {(p["arm"], p["warps"]): p["reading"] for p in counters["points"]}
    result = []
    for warps in (8, 9, 10):
        ld = arms["LD", warps]
        lb_hits = by_counter.get(("LB", warps))
        ld_hits = by_counter.get(("LD", warps))
        result.append(
            {
                "footprint_kib": 16 * warps,
                "controls_passed": controls,
                "load_pattern": "supported" if controls and ld == "toward high" else "unresolved",
                "load_pattern_limitation": DEPENDENT_LIMITATION,
                "latency_hiding": "supported" if controls and lb_hits == "low" else "unresolved",
                "pattern_and_residence": "supported"
                if controls and lb_hits == "high" and ld_hits == "low"
                else "unresolved",
                "address_spaces": [
                    local_global(arms, points, local, mirror, warps, controls)
                    for local, mirror in (("LB", "GB"), ("LD", "GD"))
                ],
            }
        )
    return result


def judge(record, counters=None):
    from microbench.spill_l1_cliff import cliff

    timing_scope = {
        "interval": "complete CUDA launch",
        "limitation": (
            "Initialization and the placement epilogue contribute once per launch. "
            "Frame-dependent fixed work can affect the registered latency ratio. "
            "Per-step times use the complete launch duration."
        ),
        "logical_initialization_words_written_per_lane": {frame: frame // 4 for frame in FRAMES},
        "logical_words_loaded_per_lane_per_step": LOADS,
    }
    valid_rows = [row for row in record["runs"] if row["valid"]]
    valid = [row["raw"] for row in valid_rows]
    if record.get("error") or len(valid) != PROCESSES:
        return {
            "status": "unresolved",
            "reason": "fewer than three valid processes or capture error",
            "timing_scope": timing_scope,
        }
    rules = rule_three(valid)
    if not all(rule["passed"] for rule in rules.values()):
        return {
            "status": "unresolved",
            "reason": "rule 3 allowance exceeded",
            "rule3": rules,
            "timing_scope": timing_scope,
        }
    cliffs = [
        cliff(
            [
                {
                    "ws_bytes": p["ws_bytes"],
                    "latency_ns_samples": p["latency_ns_samples"],
                }
                for p in raw["s"]
            ]
        )
        for raw in valid
    ]
    control = s_control(cliffs, rules["s"]["flagged"])
    process_numbers = [row["process"] for row in valid_rows]
    control["process_cliffs"] = [
        {"process": process, "cliff_bytes": value}
        for process, value in zip(process_numbers, cliffs, strict=True)
    ]
    points = arm_readings(valid, set(rules["reload"]["flagged"]), process_numbers)
    arms = aggregate_arms(points)
    try:
        cache = counter_readings(counters, record["binary_sha256"])
    except (KeyError, TypeError, ValueError) as exc:
        cache = {"reason": f"unqualified counter receipt: {exc}", "points": []}
    return {
        "status": "reported",
        "timing_scope": timing_scope,
        "rule3": rules,
        "s_control": control,
        "contexts": points,
        "footprints": [
            {
                "arm": arm,
                "warps": warps,
                "footprint_kib": 16 * warps,
                "reading": reading,
                **({"limitation": DEPENDENT_LIMITATION} if arm in ("LD", "GD") else {}),
            }
            for (arm, warps), reading in arms.items()
        ],
        "counters": cache,
        "joint": joint_readings(arms, points, control, cache),
    }
