"""Reduce one terminal mix-study phase without opening the other phase's files.

Run with python -m microbench.mix_issue_reduce from the study checkout.
The output retains the identity of the raw inputs that supported qualification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from microbench.mix_issue_points import CALIBRATION, JUDGMENT, physical_inventory
from microbench.mix_issue_qualification import assess_process, next_process, qualify

DEVICES = {"rtx4070": False, "gb10": True}


def artifact_type(phase, artifact):
    return f"mix-issue-{phase}-{artifact}-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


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
    for key in ("binary_sha256", "code_sha256", "sass_sha256", "registration_sha256"):
        check_sha(manifest[key], key)
    schedule, schedule_sha = _read(run_dir, "schedule.json", manifest["schedule_sha256"])
    _identity(schedule, phase, device, "schedule")
    if schedule["binary_sha256"] != manifest["binary_sha256"]:
        raise ValueError("schedule and manifest use different binaries")
    inventory = physical_inventory(phase)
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
            continue
        rows = process["points"]
        _verify_raw_points(rows, trip_counts)
        receipt = assess_process(
            rows, inventory, integrated=DEVICES[device], host_status=process["host_status"]
        )
        if entry["status"] != receipt["status"]:
            raise ValueError("stored process status differs from rule replay")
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
        "bindings": {
            "capture_manifest_sha256": manifest_sha,
            "capture_state_sha256": state_sha,
            "schedule_sha256": schedule_sha,
            "binary_sha256": manifest["binary_sha256"],
            "code_sha256": manifest["code_sha256"],
            "sass_sha256": manifest["sass_sha256"],
            "registration_sha256": manifest["registration_sha256"],
            "prediction_sha256": predicted,
            "raw_sha256": raw_hashes,
        },
        "qualification": {k: v for k, v in qualification.items() if k != "process_medians"},
    }
    if qualification["status"] == "qualified":
        result["rows"] = {
            point: {"process_medians": medians, "median": median(medians)}
            for point, medians in qualification["process_medians"].items()
        }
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
