"""Check assembly and launch placement for the registered sync-load-share mode."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

MODE = "sync-load-share"
REUSE_MODE = "sync-load-reuse"
LOADS = ("default", "cg")
CARVEOUT = 102400
RESERVED = 1024
GRANULARITY = 128
PREVIOUS_CARVEOUT = 65536
KEY_FIELDS = ("level", "ctas_per_sm", "sharing", "load")
L2_POINTS = {("l2", 1, "none", load) for load in LOADS} | set(
    product(("l2",), (2, 3, 4), ("none", "a_only", "full"), LOADS)
)
DRAM_POINTS = set(product(("dram",), (2,), ("none", "full"), LOADS))
POINTS_BY_TARGET = {121: L2_POINTS | DRAM_POINTS, 89: L2_POINTS}
REUSE_POINTS = set(product(("l2", "dram"), (1,), ("disjoint",), LOADS)) | set(
    product(("l2", "dram"), (2,), ("disjoint", "shared"), LOADS)
)
ARCHITECTURES = ("sm_89", "sm_121", "sm_121a")
# SHARED reported for both selected sync-load kernel pairs in the sm_121 measurement build.
SM121_SYNC_LOAD_REPORTED_SHARED_BYTES = 1024


def smem_request(ctas):
    return (CARVEOUT // ctas - RESERVED) // GRANULARITY * GRANULARITY


def kernel_pattern(mode):
    symbol = {MODE: "12share_kernel", REUSE_MODE: "6kernel"}[mode]
    return rf"_ZN15sync_load_reuse{symbol}ILb([01])E"


def sass_check(sass, mode=MODE):
    """Check matching vector loads and matching work in the two kernel instances."""
    pattern = re.compile(kernel_pattern(mode))
    bodies = {}
    current = None
    for line in sass.splitlines():
        header = re.match(r"\s*Function\s*:\s*(\S+)", line)
        if header:
            kernel = pattern.match(header[1])
            current = None
            if kernel:
                current = LOADS[int(kernel[1])]
                if current in bodies:
                    raise ValueError("Pass disassembly for one architecture.")
                bodies[current] = []
            continue
        if current is not None:
            inst = re.match(r"\s*/\*[0-9a-f]+\*/\s*(?:@!?\w+\s+)?([\w.]+)([^;]*);", line, re.I)
            if inst:
                bodies[current].append((inst[1], inst[2]))

    instances = {}
    for name in LOADS:
        body = bodies.get(name, [])
        memory = Counter(op for op, _ in body if op.split(".")[0] in {"LDG", "LDL", "STL"})
        work = Counter(op for op, _ in body if op.split(".")[0] in {"BAR", "STS", "LDSM", "HMMA"})
        uses_smid = any(
            op in {"S2R", "S2UR"} and re.search(r"\bSR_(?:VIRTUAL)?SMID\b", args)
            for op, args in body
        )
        instances[name] = {"memory": dict(memory), "work": dict(work), "reads_smid": uses_smid}
    default, cg = (instances[name] for name in LOADS)
    plain_loads, bypass_loads = default["memory"], cg["memory"]
    count = plain_loads.get("LDG.E.128", 0)
    work_ops = {op.split(".")[0] for op in default["work"]}
    passed = (
        count > 0
        and plain_loads == {"LDG.E.128": count}
        and bypass_loads == {"LDG.E.128.STRONG.GPU": count}
        and work_ops == {"BAR", "STS", "LDSM", "HMMA"}
        and default["work"] == cg["work"]
        and default["reads_smid"]
        and cg["reads_smid"]
    )
    return {"status": "passed" if passed else "failed", "instances": instances}


def binary_receipt(binary, output, mode, arch, cuobjdump="cuobjdump"):
    """Bind the actual binary to its device SASS and per-instance resources."""
    digest = sha256(binary.read_bytes()).hexdigest()
    command = [str(cuobjdump), "-arch", arch]
    resources = subprocess.check_output([*command, "-res-usage", str(binary)], text=True)
    symbols = re.findall(
        rf"^\s*Function ({kernel_pattern(mode)}[^:\s]+):\n\s*([^\n]+)",
        resources,
        re.M,
    )
    if sorted(branch for _, branch, _ in symbols) != ["0", "1"]:
        raise ValueError("Expected exactly two selected kernel instances in the binary.")
    sass = subprocess.check_output(
        [*command, "-sass", "-fun", ",".join(name for name, _, _ in symbols), str(binary)],
        text=True,
    )
    if sha256(binary.read_bytes()).hexdigest() != digest:
        raise ValueError("The binary changed during disassembly.")
    result = sass_check(sass, mode)
    expected_shared = SM121_SYNC_LOAD_REPORTED_SHARED_BYTES if arch == "sm_121" else 0
    for _, branch, info in symbols:
        usage = {name: int(value) for name, value in re.findall(r"(\w+):(\d+)", info)}
        result["instances"][LOADS[int(branch)]]["resources"] = usage
        if (
            usage.get("STACK") != 0
            or usage.get("LOCAL") != 0
            or usage.get("SHARED") != expected_shared
        ):
            result["status"] = "failed"
    result |= {
        "mode": mode,
        "architecture": arch,
        "binary_sha256": digest,
        "sass_sha256": sha256(sass.encode()).hexdigest(),
        "resources_sha256": sha256(resources.encode()).hexdigest(),
    }
    for suffix, raw in (("sass.txt", sass), ("resources.txt", resources)):
        with output.with_suffix(f".{suffix}").open("x") as stream:
            stream.write(raw)
    return result


def point_checks(raw, mode=MODE, *, strict_trace=True):
    """Validate the frozen geometry and keep a reason for every void point."""
    rows = raw["points"]
    keys = [tuple(row[name] for name in KEY_FIELDS) for row in rows]
    if mode == REUSE_MODE:
        expected = REUSE_POINTS if raw["compute_capability"] in POINTS_BY_TARGET else None
    else:
        expected = POINTS_BY_TARGET.get(raw["compute_capability"])
    if expected is None or len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("The raw points do not match the registered device grid.")
    if (
        raw["shared_mem_per_sm_bytes"] != CARVEOUT
        or raw["reserved_shared_mem_per_cta_bytes"] != RESERVED
    ):
        raise ValueError("The device does not match the registered carveout geometry.")
    sms, slots, samples, warmup = (
        raw[field] for field in ("sm_count", "smid_slots", "samples", "warmup")
    )
    if not all(type(n) is int for n in (sms, slots, samples, warmup)) or not (
        0 < sms <= slots and samples > 0 and warmup > 0
    ):
        raise ValueError("Invalid SM count, SM ID range, sample count or warmup count.")

    dram_region = 4 << 20
    if mode == REUSE_MODE:
        l2_bytes = raw.get("l2_bytes")
        if type(l2_bytes) is not int or l2_bytes <= 0:
            raise ValueError("The legacy mode requires a positive integer L2 size.")
        dram_region = max(dram_region, 16 * l2_bytes // (2 * sms))

    results = []
    pilot = "sizing_trials" in rows[0]
    for key, row in zip(keys, rows, strict=True):
        level, ctas, _, _ = key
        request = smem_request(ctas)
        claimed = row["dynamic_smem_bytes"]
        total = (claimed + RESERVED) * ctas
        region = (64 << 10) if level == "l2" else dram_region
        if claimed != request or not PREVIOUS_CARVEOUT < total <= CARVEOUT:
            raise ValueError(f"{key}: shared-memory request does not force the largest carveout.")
        if row["region_bytes"] != region:
            raise ValueError(f"{key}: unexpected region size.")

        errors = []
        placements = row.get("smids_by_launch", [])
        trial_count = 1
        if pilot:
            trials = row.get("sizing_trials", [])
            if (
                samples != 3
                or not 1 <= len(trials) <= 8
                or any(len(trial["launch_ns_samples"]) != samples for trial in trials)
            ):
                raise ValueError(f"{key}: incomplete pilot trial trace.")
            trial_count = len(trials)
        elif "sizing_trials" in row:
            raise ValueError(f"{key}: unexpected pilot trials in a formal process.")
        if not isinstance(placements, list):
            placements = []
        times = row.get("launch_ns_samples")
        if len(placements) != trial_count * (warmup + samples) or (
            not isinstance(times, list) or len(times) != samples
        ):
            if strict_trace:
                raise ValueError(f"{key}: incomplete launch trace.")
            errors.append("incomplete launch trace")
        bad_launches = []
        for index, smids in enumerate(placements):
            if (
                not isinstance(smids, list)
                or len(smids) != sms * ctas
                or any(type(smid) is not int or not 0 <= smid < slots for smid in smids)
                or len(counts := Counter(smids)) != sms
                or any(count != ctas for count in counts.values())
            ):
                bad_launches.append(index)
        if row.get("ctas_per_sm_fit") != ctas:
            errors.append("occupancy does not match the requested CTA count")
        if bad_launches:
            errors.append("observed placement does not match the requested CTA count")
        results.append(
            {
                "point": dict(zip(KEY_FIELDS, key, strict=True)),
                "status": "void" if errors else "valid",
                "errors": errors,
                "bad_launches": bad_launches,
            }
        )
    return {"points": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("sass-check", "check-points"):
        command = commands.add_parser(name)
        command.add_argument("input", type=Path)
        command.add_argument("output", type=Path)
        command.add_argument("--mode", choices=(MODE, REUSE_MODE), default=MODE)
    binary = commands.add_parser("check-binary")
    binary.add_argument("input", type=Path)
    binary.add_argument("output", type=Path)
    binary.add_argument("--mode", choices=(MODE, REUSE_MODE), default=MODE)
    binary.add_argument("--arch", choices=ARCHITECTURES, required=True)
    binary.add_argument("--cuobjdump", type=Path, default=Path("cuobjdump"))
    args = parser.parse_args()
    if args.command == "check-binary":
        result = binary_receipt(args.input, args.output, args.mode, args.arch, args.cuobjdump)
    else:
        raw = args.input.read_text()
        result = (
            sass_check(raw, args.mode)
            if args.command == "sass-check"
            else point_checks(json.loads(raw), args.mode)
        )
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    if result.get("status") == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
