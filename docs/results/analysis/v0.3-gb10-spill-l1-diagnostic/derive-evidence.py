"""Export the registered Rule 1 and Rule 2 samples and flags from the formal receipt."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

CAPTURE_SHA256 = "10940528e4e9f1ab65a8b52963ee01f07ddd2597f4bbf223b4e1975cbd1fc34e"
IDENTITY = (
    "process",
    "group",
    "arm",
    "warps",
    "frame_bytes",
    "context",
    "working_set_bytes",
    "timing",
)
SAMPLES = 15
TIMINGS = {"launch_ns_samples": "launch", "window_ns_samples": "window"}


def durations(raw):
    if raw["samples"] != SAMPLES:
        raise ValueError("Unexpected sample budget")
    for point in raw["reload"]:
        arm = point["arm"]
        if arm not in ("LB", "LD", "GB", "GD"):
            raise ValueError("Unexpected reload arm")
        key = (point["context"], arm, point["warps"], point["frame_bytes_per_thread"])
        context, arm, warps, frame = key
        yield key, ("reload", arm, warps, frame, context, "", "launch"), point["launch_ns_samples"]
    for point in raw["s"]:
        working_set = point["ws_bytes"]
        for field, timing in TIMINGS.items():
            yield (working_set, field), ("S", "", "", "", "", working_set, timing), point[field]


def export(capture, output):
    raw_bytes = capture.read_bytes()
    if hashlib.sha256(raw_bytes).hexdigest() != CAPTURE_SHA256:
        raise ValueError("Capture SHA-256 mismatch")
    record = json.loads(raw_bytes)
    sample_rows = []
    flag_rows = []
    for run in record["runs"]:
        computed = {group: {"rule1": [], "rule2": []} for group in ("reload", "s")}
        for key, point, values in durations(run["raw"]):
            if len(values) != SAMPLES or not all(math.isfinite(x) and x > 0 for x in values):
                raise ValueError("Invalid sample list")
            sample_rows.append((run["process"], *point, *values))
            q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
            ratios = {
                "rule1": (q3 - q1) / statistics.median(values),
                "rule2": max(values) / min(values),
            }
            for (rule, ratio), limit in zip(ratios.items(), (0.1, 1.5), strict=True):
                if ratio > limit:
                    computed[point[0].lower()][rule].append(list(key))
                    flag_rows.append((run["process"], *point, rule, ratio))
        for group, rules in computed.items():
            for rule, keys in rules.items():
                if keys != run["rules"][group][rule]["flagged"]:
                    raise ValueError(f"Flag mismatch for process {run['process']} {group} {rule}")
    for name, header, rows in (
        (
            "duration-samples.csv",
            (*IDENTITY, *(f"sample_{n}_ns" for n in range(1, SAMPLES + 1))),
            sample_rows,
        ),
        ("flagged-lists.csv", (*IDENTITY, "rule", "ratio"), flag_rows),
    ):
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path, help="Existing directory without either output file")
    args = parser.parse_args()
    export(args.capture, args.output)
