"""Frozen schedule and process orchestration for the opt-in GB10 diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from microbench import spill_l1 as spill

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnostic_capture as dc  # noqa: E402

lc = dc.long_capture
ll = dc.long_launch
SCHEDULE = f"{spill.MODE}.schedule"


class VoidProcess(ValueError):
    """A recorded formal process that failed a registered replacement gate."""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reload_order():
    return [
        (context, arm, warps, frame)
        for context in range(1, spill.CONTEXTS + 1)
        for warps in spill.WARPS
        for frame in spill.FRAMES
        for arm in spill.arm_order(context)
    ]


def validate_clock(point):
    for key in ("sm_mhz_before", "sm_mhz_after"):
        value = point[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Missing or invalid clock probe: {key}")


def validate_geometry(raw, pilot):
    if raw["samples"] != (3 if pilot else 15) or raw["warmup"] != (1 if pilot else 3):
        raise ValueError("Sample or warmup count differs from the protocol")
    if [p["ws_bytes"] for p in raw["s"]] != list(spill.WORKING_SETS):
        raise ValueError("S working sets differ from the registration")
    realized = [(p["context"], *spill.reload_key(p)) for p in raw["reload"]]
    if realized != reload_order():
        raise ValueError("Reload point geometry, context or allocation order differs")
    if len(raw["stack_limits"]) != spill.CONTEXTS or len(set(raw["stack_limits"])) != 1:
        raise ValueError("The default stack limit differed between contexts")
    if raw["stack_limits"][0] <= 0:
        raise ValueError("Invalid stack limit")
    for p in raw["s"]:
        if (p["config"], p["threads"], p["grid"], p["smem_request_bytes"], p["stride_words"]) != (
            "S",
            128,
            1,
            0,
            32,
        ):
            raise ValueError("S launch shape or stride differs from the old probe")
        latency = spill.point_values(p, "latency_ns_samples", raw["samples"])
        windows = spill.point_values(p, "window_ns_samples", raw["samples"])
        if any(
            abs(estimate - window / p["steps"]) > 0.000050001
            for estimate, window in zip(latency, windows, strict=True)
        ):
            raise ValueError("S latency differs from the reported window and length")
    for p in raw["reload"]:
        frame = p["frame_bytes_per_thread"]
        units = p["steps"]
        steps_per_unit = spill.step_multiple(frame)
        if (
            p["grid"] != 48
            or p["threads"] != 32 * p["warps"]
            or p["smem_request_bytes"] != 0
            or p["reload_count"] != spill.LOADS
            or p["stride_words"] != 1
            or p["steps_per_schedule_unit"] != steps_per_unit
            or p["kernel_steps"] != units * steps_per_unit
            or not 1 <= p["kernel_steps"] <= 1 << 24
        ):
            raise ValueError("Reload launch geometry or traversal length differs")
    if not pilot:
        for p in raw["s"] + raw["reload"]:
            validate_clock(p)


def validate_placement(raw):
    pairs = {}
    for p in raw["reload"]:
        key = p["context"], p["arm"][1], p["warps"], p["frame_bytes_per_thread"]
        sm_ids = p["sm_ids"]
        count = raw["samples"] * len(p.get("sizing_trials", [None]))
        if len(sm_ids) != count or any(
            len(ids) != 48
            or len(set(ids)) != 48
            or any(type(sm) is not int or not 0 <= sm < 0xFFFFFFFF for sm in ids)
            for ids in sm_ids
        ):
            raise VoidProcess("Reload launch did not observe one CTA on each of 48 SMs")
        if p["active_ctas_per_sm"] < 1:
            raise VoidProcess("Reload kernel cannot reside on the device")
        if p["arm"] == "LB" and p["active_ctas_per_sm"] != p["original_lb_active_ctas_per_sm"]:
            raise VoidProcess("Instrumented LB differs from the original CTA residency")
        maps = {tuple(sorted(ids)) for ids in sm_ids}
        if len(maps) != 1:
            raise VoidProcess("Reload launch placement changed between timed samples")
        current = p["active_ctas_per_sm"], maps.pop()
        if key in pairs and current != pairs[key]:
            raise VoidProcess(f"Matched pair differs in residency or SM placement: {key}")
        pairs[key] = current


def runtime_resources(raw):
    rows = {}
    fields = ("registers_per_thread", "local_bytes", "static_shared_bytes", "max_threads_per_block")
    for point in raw["reload"]:
        arm, warps, frame = spill.reload_key(point)
        key = f"{arm}/{warps}/{frame}"
        values = {field: point[field] for field in fields}
        if (
            values["registers_per_thread"] <= 0
            or values["max_threads_per_block"] < warps * 32
            or values["local_bytes"] < 0
            or values["static_shared_bytes"] < 0
        ):
            raise ValueError(f"Unexpected CUDA function attributes for {key}")
        if key in rows and rows[key] != values:
            raise ValueError(f"CUDA function attributes changed between contexts for {key}")
        rows[key] = values
    return rows


def lengths(raw):
    return [p["steps"] for p in raw["s"] + raw["reload"]]


def min_windows(raw):
    return [
        min(p["launch_ns_samples"] + p.get("window_ns_samples", []))
        for p in raw["s"] + raw["reload"]
    ]


def pilot_trials(point, steps_per_unit, *, control):
    """Verify and identify the final observed candidate without rescaling samples."""
    trials = point["sizing_trials"]
    limit = 1 << (26 if control else 24)
    lengths = []
    for trial in trials:
        if type(trial["steps"]) is not int or not 1 <= trial["steps"] * steps_per_unit <= limit:
            raise ValueError("A pilot trial length is outside the registered range")
        lengths.append(trial["steps"] * steps_per_unit)
        spill.point_values(trial, "launch_ns_samples", 3)
        if control:
            spill.point_values(trial, "window_ns_samples", 3)
    if not lengths or any(after <= before for before, after in zip(lengths, lengths[1:])):
        raise ValueError("Pilot candidate lengths must be present and increasing")

    final = trials[-1]
    fields = ("launch_ns_samples", "window_ns_samples") if control else ("launch_ns_samples",)
    if final["steps"] != point["steps"] or any(final[field] != point[field] for field in fields):
        raise ValueError("The final pilot observation differs from its recorded trial")
    fastest = min(min(final[field]) for field in fields)
    if fastest < spill.PILOT_NS:
        raise ValueError("A final pilot observation was below 2.5 ms")
    return {
        "candidate_kernel_steps": lengths,
        "final_kernel_steps": lengths[-1],
        "fastest_final_ns": fastest,
    }


def make_freeze(raw):
    validate_geometry(raw, pilot=True)
    spill.duration_lists(raw)
    validate_placement(raw)
    for point in raw["s"]:
        pilot_trials(point, 1, control=True)
    by_key = defaultdict(list)
    for point in raw["reload"]:
        trial = pilot_trials(point, point["steps_per_schedule_unit"], control=False)
        by_key[spill.reload_key(point)].append({"context": point["context"], **trial})

    selected = {}
    sizing = []
    for (arm, warps, frame), contexts in by_key.items():
        longest = max(item["final_kernel_steps"] for item in contexts)
        selected[arm, warps, frame] = longest // spill.step_multiple(frame)
        sizing.append(
            {
                "arm": arm,
                "warps": warps,
                "frame_bytes_per_thread": frame,
                "selected_kernel_steps": longest,
                "selected_contexts": [
                    c["context"] for c in contexts if c["final_kernel_steps"] == longest
                ],
                "contexts": contexts,
            }
        )
    frozen = [p["steps"] for p in raw["s"]] + [selected[spill.reload_key(p)] for p in raw["reload"]]
    schedule = "".join(f"{length}\n" for length in frozen)
    return schedule, {
        "mode": spill.MODE,
        "lengths": frozen,
        "reload_sizing": sizing,
        "stack_limit": raw["stack_limits"][0],
        "resources": runtime_resources(raw),
        "schedule_sha256": hashlib.sha256(schedule.encode()).hexdigest(),
    }


def formal_rules(raw, freeze, host):
    validate_geometry(raw, pilot=False)
    if lengths(raw) != freeze["lengths"] or raw["stack_limits"][0] != freeze["stack_limit"]:
        raise ValueError("Formal run differs from the frozen lengths or default stack limit")
    if runtime_resources(raw) != freeze["resources"]:
        raise ValueError("Formal CUDA function attributes differ from the pilot")
    spill.duration_lists(raw)
    reasons = []
    if min(min_windows(raw)) < spill.FORMAL_NS:
        reasons.append("launch or window below 1.0 ms")
    try:
        validate_placement(raw)
    except VoidProcess as exc:
        reasons.append(str(exc))
    if host["status"] != "passed":
        reasons.append("formal host check")
    rules = spill.process_rules(raw)
    for group, verdicts in rules.items():
        reasons += [
            f"{group} {rule}" for rule, verdict in verdicts.items() if not verdict["passed"]
        ]
    return reasons, rules


def select_processes(run_one):
    runs = []
    for process in range(1, spill.PROCESSES + spill.REPLACEMENTS + 1):
        runs.append(run_one(process))
        if sum(row["valid"] for row in runs) == spill.PROCESSES:
            break
        if sum(not row["valid"] for row in runs) > spill.REPLACEMENTS:
            break
    return runs


def pre_launch(binary, run_dir, phase):
    gate = {}
    try:
        report = run_dir / f"{phase}-thermal-timeout.json"
        trace, stability = lc.thermal_gate(binary, report)
        gate["thermal"] = {"trace": trace, "stability": stability}
        gate["host_quiet"] = dc.host_quiet.wait_for_quiet_host([os.getpid()])
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        gate["error"] = str(exc)
        raise
    finally:
        lc.write_new(run_dir / f"{phase}-gates.json", gate)


def run_process(binary, run_dir, phase, schedule, samples, warmup, probe):
    pre_launch(binary, run_dir, phase)
    try:
        result = dc.host_quiet.run_traced(
            dc.bench(binary, spill.MODE, schedule, samples, warmup, probe)
        )
    except subprocess.CalledProcessError as exc:
        (run_dir / f"{phase}.stdout").write_text(exc.stdout or "")
        (run_dir / f"{phase}.stderr").write_text(exc.stderr or "")
        raise
    stdout = result.pop("stdout")
    (run_dir / f"{phase}.stdout").write_text(stdout)
    lc.write_new(run_dir / f"{phase}-trace.json", result)
    return json.loads(stdout), result["host_check"]


def device_identity(binary):
    lc.dram_reference.require_lock()
    device = lc.query(binary)
    if (
        device["name"],
        device["integrated"],
        device["major"],
        device["minor"],
        device["sm_count"],
    ) != ("NVIDIA GB10", True, 12, 1, 48):
        raise ValueError("This diagnostic requires the registered GB10 geometry")
    return {
        "query": {
            key: value for key, value in device.items() if key not in {"clock_khz", "mem_clock_khz"}
        },
        "uuid": lc.dram_reference.current_uuid(),
        "binary_sha256": digest(binary),
    }


def pilot(binary, run_dir, preflight):
    from microbench.spill_l1_checks import require_preflight

    lc.dram_reference.require_lock()
    run_dir.mkdir()
    proof = require_preflight(preflight, binary)
    identity = device_identity(binary)
    if identity["uuid"] != proof["device_uuid"]:
        raise ValueError("Preflight and pilot use different devices")
    raw, host = run_process(binary, run_dir, "pilot", "pilot", 3, 1, False)
    lc.write_new(run_dir / "pilot.json", raw)
    if host["status"] != "passed":
        raise ValueError("Pilot host check failed")
    schedule, freeze = make_freeze(raw)
    static = json.loads((preflight.parent / "static.json").read_text())
    registers = {
        (row["arm"], row["frame_bytes_per_thread"]): row["resources"]["REG"]
        for row in static["instances"]
    }
    for row in raw["reload"]:
        arm, _, frame = spill.reload_key(row)
        if row["registers_per_thread"] != registers[arm, frame]:
            raise ValueError("Pilot register count differs from the reviewed cubin")
    freeze.update(
        {
            "identity": identity,
            "pilot_sha256": digest(run_dir / "pilot.json"),
            "preflight_sha256": digest(preflight),
            "preflight_path": str(preflight.resolve()),
        }
    )
    (run_dir / SCHEDULE).write_text(schedule, newline="\n")
    lc.write_new(run_dir / "freeze.json", freeze)


def capture(binary, run_dir):
    lc.dram_reference.require_lock()
    freeze_path = run_dir / "freeze.json"
    freeze = json.loads(freeze_path.read_text())
    if digest(Path(freeze["preflight_path"])) != freeze["preflight_sha256"]:
        raise ValueError("Preflight digest differs")
    if digest(run_dir / "pilot.json") != freeze["pilot_sha256"]:
        raise ValueError("Pilot digest differs")
    schedule = run_dir / SCHEDULE
    ll.check_schedule(freeze, schedule.read_bytes())
    if device_identity(binary) != freeze["identity"]:
        raise ValueError("Capture differs from the frozen device or binary")
    # An on-disk marker reserves the one formal invocation, even if a startup gate fails.
    lc.write_new(run_dir / "formal-started.json", {"freeze_sha256": digest(freeze_path)})
    ledger = {"binary_sha256": digest(binary), "freeze_sha256": digest(freeze_path), "runs": []}

    def run_one(process):
        raw, host = run_process(binary, run_dir, f"process-{process}", schedule, 15, 3, True)
        row = {"process": process, "raw": raw, "host_check": host, "valid": False}
        ledger["runs"].append(row)
        reasons, rules = formal_rules(raw, freeze, host)
        row.update({"valid": not reasons, "reasons": reasons, "rules": rules})
        return row

    try:
        select_processes(run_one)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        ledger["error"] = str(exc)
        raise
    finally:
        lc.write_new(run_dir / "capture.json", ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    p = commands.add_parser("pilot")
    p.add_argument("binary", type=Path)
    p.add_argument("run_dir", type=Path)
    p.add_argument("preflight", type=Path)
    c = commands.add_parser("capture")
    c.add_argument("binary", type=Path)
    c.add_argument("run_dir", type=Path)
    r = commands.add_parser("reduce")
    r.add_argument("capture", type=Path)
    r.add_argument("output", type=Path)
    j = commands.add_parser("judge")
    j.add_argument("capture", type=Path)
    j.add_argument("output", type=Path)
    j.add_argument("--counters", type=Path)
    args = parser.parse_args()
    if args.action == "pilot":
        pilot(args.binary.resolve(), args.run_dir, args.preflight)
    elif args.action == "capture":
        capture(args.binary.resolve(), args.run_dir)
    elif args.action == "reduce":
        reduced = spill.reduce_capture(json.loads(args.capture.read_text()))
        lc.write_new(args.output, {"capture_sha256": digest(args.capture), **reduced})
    else:
        counters = json.loads(args.counters.read_text()) if args.counters else None
        lc.write_new(args.output, spill.judge(json.loads(args.capture.read_text()), counters))


if __name__ == "__main__":
    main()
