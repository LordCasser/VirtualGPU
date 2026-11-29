"""Reduce one terminal mix-study phase without opening the other phase's files.

Run with python -m microbench.mix_issue_reduce from the study checkout.
The output retains the identity of the raw inputs that supported qualification.
Only qualified reductions expose rows. The descriptive section records the
available process evidence for publication and is outside the scoring inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from microbench.mix_issue_points import (
    CALIBRATION,
    JUDGMENT,
    physical_inventory,
    validate_selection,
)
from microbench.mix_issue_qualification import assess_process, next_process, qualify

DEVICES = {"rtx4070": False, "gb10": True}
TARGETS = {"rtx4070": "sm_89", "gb10": "sm_121"}
REGISTRATION_REVISIONS = (
    (
        "docs/results/analysis/v0.3-mix-issue-rate-registration.md",
        "efc0714ce0f464b3d008821c561ea7a9dd754684",
        "a83e7abccde87661f742d5231465b9e621998f1f93f24c987a2d60192ad64105",
    ),
    (
        "docs/results/analysis/v0.3-mix-issue-rate-mov-amendment.md",
        "4f3806ca8a2d0992f000bbf6a05a9e3ce0847e88",
        "df56f1b830d291bd96b72d5a074cc2d09e5b44733b5b9b86b850b7702e1e85c9",
    ),
    (
        "docs/results/analysis/v0.3-mix-issue-rate-chain-amendment.md",
        "fb41df3d1cc4ecbb469d7203138661079711c32d",
        "230654d103fdaf873ac849e4d7a97a12de1b8c18f7c8df93737fc3196181754b",
    ),
)
DESCRIPTIVE_STREAMS = (
    "launch_ns_samples",
    "window_ns_samples",
    "cycles_per_instruction_samples",
)


def artifact_type(phase, artifact):
    return f"mix-issue-{phase}-{artifact}-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical_bytes(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def registration_manifest():
    return [
        {"path": path, "commit": commit, "sha256": sha}
        for path, commit, sha in REGISTRATION_REVISIONS
    ]


def check_sha(value, name):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise ValueError(f"invalid {name} SHA-256")
    return value


def _read(run_dir, name, expected=None):
    path = run_dir / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or non-regular artifact: {name}")
    data = path.read_bytes()
    actual = digest(data)
    if expected is not None and actual != check_sha(expected, name):
        raise ValueError(f"SHA mismatch: {name}")
    return json.loads(data), actual


def _identity(record, phase, device, role):
    if record.get("type") != artifact_type(phase, role) or record.get("device") != device:
        raise ValueError(f"wrong device or phase for {role}")


def _check_build_evidence(run_dir, manifest, phase, device, inventory):
    for key in ("binary_sha256", "code_sha256"):
        check_sha(manifest[key], key)
    registration, _ = _read(run_dir, "registration.json")
    if registration != registration_manifest():
        raise ValueError("registration manifest omits, changes or reorders an effective revision")
    if digest(canonical_bytes(registration)) != manifest["registration_sha256"]:
        raise ValueError("registration SHA mismatch")

    compiler, _ = _read(run_dir, "compiler.json", manifest["compiler_sha256"])
    _identity(compiler, phase, device, "compiler")
    if (
        compiler["binary_sha256"] != manifest["binary_sha256"]
        or compiler["target"] != TARGETS[device]
    ):
        raise ValueError("compiler receipt uses the wrong binary or target")
    for key in ("compiler_binary_sha256", "source_sha256"):
        check_sha(compiler[key], key)
    if not compiler["version"] or not compiler["argv"]:
        raise ValueError("compiler receipt is missing its version or command")
    policy = compiler["build_policy"]
    if not policy["construction"] or not policy["codegen_argv"]:
        raise ValueError("compiler receipt is missing its build policy")
    if digest(canonical_bytes(policy)) != manifest["build_policy_sha256"]:
        raise ValueError("build policy SHA mismatch")

    allowlist, _ = _read(run_dir, "allowlist.json", manifest["allowlist_sha256"])
    _identity(allowlist, phase, device, "allowlist")
    allowed = {(row["point"], row["body"]) for row in allowlist["variants"]}
    if len(allowlist["variants"]) != len(allowed) or allowed != inventory:
        raise ValueError("allowlist differs from the registered phase")

    sass, _ = _read(run_dir, "sass-check.json", manifest["sass_sha256"])
    _identity(sass, phase, device, "sass-check")
    for key in ("binary_sha256", "compiler_sha256", "allowlist_sha256"):
        if sass[key] != manifest[key]:
            raise ValueError(f"SASS receipt is inconsistent with {key}")
    checked = {(row["point"], row["body"]) for row in sass["variants"]}
    if len(sass["variants"]) != len(checked) or checked != allowed:
        raise ValueError("SASS check does not cover the allowlist")
    for row in sass["variants"]:
        if row["status"] != "passed":
            raise ValueError("SASS check did not pass for every variant")
        check_sha(row["sass_sha256"], "variant SASS")
        check_sha(row["resources_sha256"], "variant resources")


def _descriptive_process(process, entry, all_keys, receipt=None):
    points = {
        (row.get("point"), row.get("body")): row
        for row in (process.get("points") or [])
        if isinstance(row, dict)
    }

    def observed_samples(row, stream):
        values = row.get(stream)
        if not isinstance(values, list):
            return None
        return [v if type(v) in (float, int) and math.isfinite(v) else None for v in values]

    return {
        "status": entry["status"],
        "host_status": process.get("host_status"),
        "error": process.get("error"),
        "rules_one_two": receipt,
        "points": [
            {
                "point": point,
                "body": body,
                **{
                    stream: observed_samples(points.get((point, body), {}), stream)
                    for stream in DESCRIPTIVE_STREAMS
                },
            }
            for point, body in sorted(all_keys)
        ],
    }


def _verify_raw_points(raw, schedule):
    if not isinstance(raw, list) or len(raw) != len(schedule):
        raise ValueError("raw point count differs from schedule")
    for row, (key, length) in zip(raw, schedule.items(), strict=True):
        if (row["point"], row["body"]) != key or row["trips"] != length:
            raise ValueError("raw identity, order or trip count differs from schedule")
        for stream in ("launch_ns_samples", "window_ns_samples"):
            values = row[stream]
            if len(values) != 15 or not all(
                type(v) in (float, int) and math.isfinite(v) and v >= 1e6 for v in values
            ):
                raise ValueError(f"capture floor or sample count failed for {key}, {stream}")


def _reduce(run_dir, phase, device):
    if device not in DEVICES:
        raise ValueError(f"unregistered device: {device}")
    run_dir = Path(run_dir)
    if run_dir.name != device or run_dir.parent.name != phase:
        raise ValueError(f"expected the {phase}/{device} directory")
    for directory in (run_dir.parent, run_dir):
        if directory.is_symlink():
            raise ValueError("phase and device directories must not be symlinks")
    manifest, manifest_sha = _read(run_dir, "capture-manifest.json")
    _identity(manifest, phase, device, "capture")
    predicted = manifest.get("prediction_sha256")
    if phase == JUDGMENT:
        check_sha(predicted, "frozen predictions")
    elif predicted is not None:
        raise ValueError("calibration cannot bind a prediction bundle")
    selection = manifest["inventory_selection"]
    validate_selection(selection)
    static, _ = _read(
        run_dir, "static-qualification.json", selection["static_qualification_sha256"]
    )
    registered_mode = {"full": "full", "1:1-only": "one_to_one"}
    if (
        static.get("type") != "mix-issue-static-qualification-v1"
        or registered_mode.get(static.get("decision")) != selection["mode"]
    ):
        raise ValueError("capture inventory does not match the static qualification")
    inventory = physical_inventory(phase, selection=selection)
    _check_build_evidence(run_dir, manifest, phase, device, inventory)
    schedule, schedule_sha = _read(run_dir, "schedule.json", manifest["schedule_sha256"])
    _identity(schedule, phase, device, "schedule")
    if schedule["binary_sha256"] != manifest["binary_sha256"]:
        raise ValueError("schedule and manifest use different binaries")
    trip_counts = {}
    for row in schedule["points"]:
        key = (row["point"], row["body"])
        if key in trip_counts or type(row["trips"]) is not int or row["trips"] <= 0:
            raise ValueError("invalid or duplicate scheduled point")
        trip_counts[key] = row["trips"]
    if trip_counts.keys() != inventory:
        raise ValueError("schedule differs from the registered inventory")
    state, state_sha = _read(run_dir, "capture-state.json")
    _identity(state, phase, device, "state")
    if state["capture_manifest_sha256"] != manifest_sha:
        raise ValueError("state is not bound to the capture manifest")
    if state["status"] not in ("complete", "stopped"):
        raise ValueError("capture is not in a terminal state")

    valid_raws = []
    dispositions = []
    raw_hashes = {}
    observed = []
    for index, entry in enumerate(state["processes"]):
        if next_process(dispositions) != "collect":
            raise ValueError("unexpected process after the registered stop condition")
        name = f"process-{index:02d}.json"
        process, raw_hashes[name] = _read(run_dir, name, entry["sha256"])
        _identity(process, phase, device, "process")
        if process["capture_manifest_sha256"] != manifest_sha:
            raise ValueError("process is not bound to the capture manifest")
        if entry["status"] == "stopped":
            if state["status"] != "stopped" or index + 1 != len(state["processes"]):
                raise ValueError("aborted process must terminate capture")
            if not process.get("error"):
                raise ValueError("aborted process is missing its error receipt")
            observed.append(_descriptive_process(process, entry, inventory))
            continue
        rows = process["points"]
        _verify_raw_points(rows, trip_counts)
        receipt = assess_process(
            rows, inventory, integrated=DEVICES[device], host_status=process["host_status"]
        )
        if entry["status"] != receipt["status"]:
            raise ValueError("stored process status differs from rule replay")
        observed.append(_descriptive_process(process, entry, inventory, receipt))
        dispositions.append(receipt["status"])
        if receipt["status"] == "valid":
            valid_raws.append(rows)

    ready = next_process(dispositions) == "qualify"
    if ready != (state["status"] == "complete"):
        raise ValueError("terminal capture status differs from qualification")
    qualification = qualify(valid_raws, inventory)
    result = {
        "type": artifact_type(phase, "reduction"),
        "device": device,
        "status": qualification["status"],
        "inventory_selection": selection,
        "bindings": {
            "capture_manifest_sha256": manifest_sha,
            "capture_state_sha256": state_sha,
            "schedule_sha256": schedule_sha,
            "binary_sha256": manifest["binary_sha256"],
            "code_sha256": manifest["code_sha256"],
            "sass_sha256": manifest["sass_sha256"],
            "compiler_sha256": manifest["compiler_sha256"],
            "allowlist_sha256": manifest["allowlist_sha256"],
            "build_policy_sha256": manifest["build_policy_sha256"],
            "registration_sha256": manifest["registration_sha256"],
            "prediction_sha256": predicted,
            "raw_sha256": raw_hashes,
        },
        "descriptive": {
            "processes": observed,
            "qualification": {
                k: v
                for k, v in qualification.items()
                if k not in ("process_medians", "short_process_medians")
            },
        },
    }
    if qualification["status"] == "qualified":
        rows = {}
        for point, long in qualification["process_medians"].items():
            short = qualification["short_process_medians"][point]
            rows[point] = {
                "process_medians": long,
                "median": median(long),
                "short_process_medians": short,
                "short_median": median(short),
            }
        result["rows"] = rows
    else:
        result["reason"] = state.get("stop_reason") or qualification["reason"]
    return result


def reduce_calibration(run_dir, device):
    return _reduce(run_dir, CALIBRATION, device)


def reduce_judgment(run_dir, device):
    return _reduce(run_dir, JUDGMENT, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="phase", required=True)
    for phase in (CALIBRATION, JUDGMENT):
        cmd = subcommands.add_parser(phase)
        cmd.add_argument("device", choices=DEVICES)
        cmd.add_argument("run_dir", type=Path)
        cmd.add_argument("output", type=Path)
    args = parser.parse_args()
    reducer = reduce_calibration if args.phase == CALIBRATION else reduce_judgment
    expected_output_dir = args.run_dir.parent.parent / "reduced" / args.phase / args.device
    if args.output != expected_output_dir / "reduction.json":
        parser.error(f"write the result to {expected_output_dir / 'reduction.json'}")
    record = reducer(args.run_dir, args.device)
    expected_output_dir.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(record, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
