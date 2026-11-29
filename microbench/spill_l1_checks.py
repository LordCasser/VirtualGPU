"""Static and untimed coverage receipts for the registered GB10 spill experiment."""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import re
import subprocess
from itertools import zip_longest
from pathlib import Path

from microbench import barrier_step, spill_l1

ROOT = Path(__file__).resolve().parents[1]
LEGACY = "dee7568d3161a956007bd6946f585648cd155618"
# SHA-256 of the original UTF-8 text from dee7568, with no newline normalization.
# The C++ segments include their trailing newline. The AST cliff segment does not.
LEGACY_SOURCE_SHA256 = {
    "lb_kernel": "32a86c76a0383dc5eb159dbcfcae9001ef58b761bb23f3bdd1c55a5dc4196314",
    "s_kernel": "302b7df4cbe74fe84fdd7c528a724470384f2c5739df713f3e9e33898ee87801",
    "cliff": "d200ec6745c317d6413a429ab9481d316ac5ffbb555c35f454a7c4b9cea8a740",
}
LB_REFERENCE = "microbench/src/m2_kernels.cuh"
LB_INSTRUMENTED = "microbench/src/spill_l1_local.cuh"
TIMED_FUNCTION = re.compile(
    r"spill_l1_(?P<space>local|global)_kernel(?:<(?P<words>32|128|1024),\s*(?P<serial>true|false)>|"
    r"IL(?:i|j)(?P<mangled_words>32|128|1024)ELb(?P<mangled_serial>[01])EE)"
)
LB_ORIGINAL = re.compile(
    r"spill_reload_latency_kernel(?:<(?P<plain>32|128|1024),\s*false>|"
    r"IL(?:i|j)(?P<mangled>32|128|1024)ELb0EE)"
)
SASS_WORD = re.compile(r"/\*\s*(0x[0-9a-f]{16})\s*\*/")
ARTIFACTS = ("ptx.txt", "sass.txt", "resources.txt", "tool-version.txt", "lb-source.diff")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_text(path):
    return (ROOT / path).read_bytes().decode("utf-8")


def unique_offset(text, marker):
    if text.count(marker) != 1:
        raise ValueError(f"Expected exactly one source boundary: {marker!r}")
    return text.index(marker)


def require_source_pin(text, pin, path):
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != LEGACY_SOURCE_SHA256[pin]:
        raise ValueError(f"{path} differs from the registered {pin} source pin")


def lb_source_pair():
    reference = source_text(LB_REFERENCE)
    signature = (
        "template <int FRAME_U32, bool SERIAL_CHAIN>\n__global__ void spill_reload_latency_kernel"
    )
    reference = reference[unique_offset(reference, signature) :]
    reference = reference[: unique_offset(reference, "\ntemplate <bool SERIAL_CHAIN>")]
    require_source_pin(reference, "lb_kernel", LB_REFERENCE)

    current = source_text(LB_INSTRUMENTED)
    current = current[unique_offset(current, "template <int FRAME_U32") :]
    canonical = current.replace("spill_l1_local_kernel", "spill_reload_latency_kernel", 1)
    canonical = canonical.replace("int steps, uint32_t* sm_ids)", "int steps)", 1)
    marker = "  if (tid == 0) sm_ids[blockIdx.x] = read_smid();\n"
    unique_offset(canonical, marker)
    require_source_pin(canonical.replace(marker, "", 1), "lb_kernel", LB_INSTRUMENTED)
    return reference, current


def legacy_checks():
    lb_source_pair()
    chase_path = "microbench/src/spill_l1_chase.cuh"
    chase = source_text(chase_path)
    require_source_pin(chase[unique_offset(chase, "template <int Tag>") :], "s_kernel", chase_path)

    cliff_path = "microbench/spill_l1_cliff.py"
    text = source_text(cliff_path)
    functions = [
        node
        for node in ast.parse(text).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "cliff"
    ]
    if len(functions) != 1:
        raise ValueError("Expected exactly one cliff function")
    require_source_pin(ast.get_source_segment(text, functions[0]), "cliff", cliff_path)
    return {
        "revision": LEGACY,
        "source_sha256": dict(LEGACY_SOURCE_SHA256),
        "s_kernel": "identical",
        "local_kernel": "only the SM receipt and renamed entry",
        "s_cliff": "identical",
    }


def function_key(name):
    match = TIMED_FUNCTION.search(name)
    if match:
        fields = match.groupdict()
        frame = 4 * int(fields["words"] or fields["mangled_words"])
        dependent = fields["serial"] == "true" or fields["mangled_serial"] == "1"
        return ("L" if fields["space"] == "local" else "G") + ("D" if dependent else "B"), frame
    if re.search(r"carveout_probe_chase_kernel(?:<3>|ILi3EE)", name):
        return "S", 0
    return None


def architecture(text):
    arches = set(re.findall(r"^arch = (sm_\d+[a-z]?)\s*$", text, re.MULTILINE))
    if not arches or not arches <= {"sm_121", "sm_121a"}:
        raise ValueError(f"Expected only the GB10 target in disassembly, found {sorted(arches)}")


def resources(text):
    architecture(text)
    rows = {}
    current = None
    for line in text.splitlines():
        if match := re.fullmatch(r"\s*Function (.+):\s*", line):
            current = function_key(match[1])
        if current and (entry := dict(re.findall(r"\b(REG|STACK|LOCAL|SHARED):(\d+)", line))):
            if set(entry) != {"REG", "STACK", "LOCAL", "SHARED"} or current in rows:
                raise ValueError(f"Invalid or duplicate resources for {current}")
            rows[current] = {key: int(value) for key, value in entry.items()}
    expected = {(arm, frame) for arm in spill_l1.ARMS for frame in spill_l1.FRAMES} | {("S", 0)}
    if rows.keys() != expected:
        raise ValueError(
            f"Missing or unexpected resource instances: {sorted(rows.keys() ^ expected)}"
        )
    for (arm, frame), row in rows.items():
        if row["STACK"] != (frame if arm.startswith("L") else 0) or row["LOCAL"]:
            raise ValueError(f"{arm}/{frame}: unexpected STACK/LOCAL/SHARED use: {row}")
        if row["REG"] <= 0:
            raise ValueError(f"{arm}/{frame}: invalid register count")
    return rows


def lb_frame(name, original=False):
    if original:
        if match := LB_ORIGINAL.search(name):
            return 4 * int(match["plain"] or match["mangled"])
    elif (key := function_key(name)) is not None and key[0] == "LB":
        return key[1]
    return None


def lb_reference_resources(text):
    rows = {}
    frame = None
    for line in text.splitlines():
        if match := re.fullmatch(r"\s*Function (.+):\s*", line):
            frame = lb_frame(match[1], original=True)
        if frame and (entry := dict(re.findall(r"\b(REG|STACK|LOCAL|SHARED):(\d+)", line))):
            if frame in rows or set(entry) != {"REG", "STACK", "LOCAL", "SHARED"}:
                raise ValueError(f"Invalid or duplicate uninstrumented LB resources for {frame}")
            rows[frame] = {key: int(value) for key, value in entry.items()}
    if rows.keys() != set(spill_l1.FRAMES):
        raise ValueError("Expected all three uninstrumented LB resource entries")
    return rows


def encoded_lb_functions(sass):
    """Read both 64-bit words, including each instruction's control encoding."""
    functions = {}
    key = None
    for line in sass.splitlines():
        if match := re.match(r"\s*Function : (\S+)", line):
            original = lb_frame(match[1], original=True)
            recorded = lb_frame(match[1])
            key = None
            if original:
                key = ("original", original)
            elif recorded:
                key = ("instrumented", recorded)
            if key in functions:
                raise ValueError(f"Duplicate LB SASS function {key}")
            if key is not None:
                functions[key] = []
            continue
        if key is None or not (word := SASS_WORD.search(line)):
            continue
        if match := re.match(r"\s*/\*([0-9a-f]+)\*/\s*(.*?);", line):
            functions[key].append([int(match[1], 16), match[2].strip(), word[1]])
        else:
            functions[key][-1].append(word[1])
    if set(functions) != set(
        (kind, frame) for kind in ("original", "instrumented") for frame in spill_l1.FRAMES
    ):
        raise ValueError("Expected six exact LB SASS instances")
    return functions


def normalized_lb_loop(rows):
    """Select the innermost single interval containing all LB reload instructions."""
    decoded = []
    for address, instruction, *_ in rows:
        predicate, body = (
            instruction.split(maxsplit=1) if instruction.startswith("@") else ("", instruction)
        )
        opcode, *operands = body.split(maxsplit=1)
        args = operands[0] if operands else ""
        decoded.append((address, opcode, args, predicate))
    loads = [addr for addr, op, _, _ in decoded if scalar_load(op, True)]
    intervals = (
        [(lo, hi) for lo, hi in backwards_edges(decoded) if lo <= min(loads) and max(loads) <= hi]
        if loads
        else []
    )
    if not intervals:
        raise ValueError("No LB outer loop contains the complete load body")
    lo, hi = min(intervals, key=lambda interval: interval[1] - interval[0])
    body = []
    for (addr, op, args, pred), encoded in zip(decoded, rows, strict=True):
        if not lo <= addr <= hi:
            continue
        if len(encoded) != 4:
            raise ValueError("Missing LB instruction or control word")
        if op.startswith(("BRA", "BSSY", "CALL", "JMP")):
            args = re.sub(r"0x([0-9a-f]+)\b", lambda m: str(int(m[1], 16) - lo), args)
        body.append((addr - lo, pred, op, args, *encoded[2:]))
    return body


def compare_lb(sass, usage):
    functions = encoded_lb_functions(sass)
    registered = lb_reference_resources(usage)
    instrumented = resources(usage)
    results = []
    for frame in spill_l1.FRAMES:
        old = normalized_lb_loop(functions["original", frame])
        new = normalized_lb_loop(functions["instrumented", frame])
        index, expected, actual = next(
            (
                (i, before, after)
                for i, (before, after) in enumerate(zip_longest(old, new))
                if before != after
            ),
            (None, None, None),
        )
        results.append(
            {
                "frame_bytes_per_thread": frame,
                "original_resources": registered[frame],
                "instrumented_resources": instrumented["LB", frame],
                "resources_identical": registered[frame] == instrumented["LB", frame],
                "original_loop_instructions": len(old),
                "instrumented_loop_instructions": len(new),
                "loop_identical": index is None,
                "first_difference": index,
                "original_instruction": expected,
                "instrumented_instruction": actual,
            }
        )
    return results


def lb_matches(pairs):
    return (
        len(pairs) == 3
        and {pair["frame_bytes_per_thread"] for pair in pairs} == set(spill_l1.FRAMES)
        and all(pair["resources_identical"] and pair["loop_identical"] for pair in pairs)
    )


def backwards_edges(instructions):
    return [
        (int(match[1], 16), address)
        for address, opcode, operands, _ in instructions
        if opcode.startswith("BRA")
        and (match := re.search(r"0x([0-9a-f]+)\b", operands))
        and int(match[1], 16) < address
    ]


def sass_instances(text):
    architecture(text)
    rows = {}
    for name, instructions in barrier_step.functions(text).items():
        if (key := function_key(name)) is not None:
            if key in rows or not instructions:
                raise ValueError(f"Duplicate or empty SASS function {key}")
            rows[key] = instructions
    return rows


def ptx_entries(text):
    architecture(text)
    rows = {}
    for entry in re.split(r"(?m)^\s*\.visible\s+\.entry\s+", text)[1:]:
        name = entry.split("(", 1)[0].strip()
        if (key := function_key(name)) is not None:
            if key in rows:
                raise ValueError(f"Duplicate PTX function {key}")
            rows[key] = entry.split("\n}", 1)[0]
    return rows


def scalar_load(opcode, local):
    expected = "LDL" if local else "LDG"
    return opcode.split(".")[0] == expected and not set(opcode.split(".")) & {
        "64",
        "128",
        "U8",
        "U16",
        "S8",
        "S16",
    }


def extract_rows(sass, ptx, usage):
    reg = resources(usage)
    instructions = sass_instances(sass)
    entries = ptx_entries(ptx)
    if set(reg) != set(instructions) or set(reg) != set(entries):
        raise ValueError(
            f"PTX, SASS and resources do not bind the same 13 functions: "
            f"SASS missing {set(reg) - set(instructions)}, PTX missing {set(reg) - set(entries)}"
        )
    rows = []
    for (arm, frame), resource in sorted(reg.items()):
        key = arm, frame
        local = arm.startswith("L")
        ops = instructions[key]
        pt = entries[key]
        loads = [addr for addr, op, _, _ in ops if scalar_load(op, local)]
        if not loads or not backwards_edges(ops):
            raise ValueError(f"{arm}/{frame}: no scalar load or loop found")
        if any(op.startswith(("LDL", "LDG")) and not scalar_load(op, local) for _, op, _, _ in ops):
            raise ValueError(f"{arm}/{frame}: unexpected address space or non-scalar load")
        if arm != "S" and any(op.startswith(("LDS", "STS")) for _, op, _, _ in ops):
            raise ValueError(f"{arm}/{frame}: reload performs explicit shared-memory work")
        if arm != "S" and not any(op.startswith("SHFL") for _, op, _, _ in ops):
            raise ValueError(f"{arm}/{frame}: warp-uniform boundary shuffle missing")
        if not local and (
            ".local" in pt or any(op.startswith(("LDL", "STL")) for _, op, _, _ in ops)
        ):
            raise ValueError(f"{arm}/{frame}: unexpected local-memory instructions")
        memory = re.findall(r"\bld\.global(?:\.[a-z0-9]+)+", pt)
        if not local and (not memory or set(memory) != {"ld.global.ca.u32"}):
            raise ValueError(f"{arm}/{frame}: global loads do not use ld.global.ca.u32")
        rows.append(
            {
                "arm": arm,
                "frame_bytes_per_thread": frame,
                "resources": resource,
                "scalar_load_addresses": loads,
                "backwards_edges": backwards_edges(ops),
                "sass": ops,
            }
        )
    return rows


def static(binary, tool, output):
    """Archive the exact binary's outputs before instruction-by-instruction review."""
    output.mkdir()
    args = {
        "tool-version.txt": ["--version"],
        "ptx.txt": ["-ptx", str(binary)],
        "sass.txt": ["-sass", str(binary)],
        "resources.txt": ["-res-usage", str(binary)],
    }
    for name, command in args.items():
        with (output / name).open("xb") as stream:
            subprocess.run([tool, *command], stdout=stream, check=True)
    return static_receipt(binary, output)


def static_receipt(binary, output):
    """Apply the static checks to the binary's existing disassembly artifacts."""
    sass, ptx, usage = (
        (output / name).read_text() for name in ("sass.txt", "ptx.txt", "resources.txt")
    )
    static_rows = extract_rows(sass, ptx, usage)
    legacy = legacy_checks()
    old, new = lb_source_pair()
    with (output / "lb-source.diff").open("x") as stream:
        stream.writelines(
            difflib.unified_diff(
                old.splitlines(keepends=True),
                new.splitlines(keepends=True),
                fromfile=LB_REFERENCE,
                tofile=LB_INSTRUMENTED,
            )
        )
    return {
        "schema": 1,
        "binary_sha256": sha(binary),
        "legacy": legacy,
        "artifacts": {name: sha(output / name) for name in ARTIFACTS},
        "instances": static_rows,
        "lb_comparison": compare_lb(sass, usage),
    }


def traversal_reference(frame, warps):
    words = frame // 4
    steps = spill_l1.step_multiple(frame)
    seeds = [(warp * 7) % words for warp in range(warps)]
    for seed in seeds:
        indices = [(seed + i) % words for i in range(steps * spill_l1.LOADS)]
        if set(indices) != set(range(words)) or (indices[-1] + 1) % words != seed:
            raise ValueError("Reference does not complete the traversal")
    return steps, seeds


def coverage(record):
    if record["global_base_alignment_bytes"] != 128 or record["grid"] != 48:
        raise ValueError("Global mirror alignment or grid differs")
    rows = record["points"]
    if len(rows) != 60 or {spill_l1.reload_key(row) for row in rows} != set(spill_l1.RELOAD_KEYS):
        raise ValueError("Expected all 60 coverage rows")
    for row in rows:
        arm, warps, frame = spill_l1.reload_key(row)
        steps, seeds = traversal_reference(frame, warps)
        if (row["steps"], row["threads_checked"], row["mismatches"], row["final_indices"]) != (
            steps,
            48 * warps * 32,
            0,
            seeds,
        ):
            raise ValueError(f"Coverage or final index differs for {arm}/{warps}/{frame}")
    return {"points": 60, "passed": True}


def reviewed_instances(review, static_record):
    """Bind reviewed control-flow and data-flow assertions to the exact archived SASS."""
    rows = {(r["arm"], r["frame_bytes_per_thread"]): r for r in static_record["instances"]}
    supplied = {(r["arm"], r["frame_bytes_per_thread"]): r for r in review["instances"]}
    if supplied.keys() != rows.keys() or len(review["instances"]) != len(rows):
        raise ValueError("Instruction review must cover each of the exact instances")
    for key, row in supplied.items():
        raw = rows[key]
        addresses = {i[0] for i in raw["sass"]}
        ranges = row["load_loop_back_edges"]
        loops = {tuple(pair) for pair in raw["backwards_edges"]}
        if not ranges or any(tuple(edge) not in loops for edge in ranges):
            raise ValueError(f"{key}: instruction review must identify actual load-loop back edges")
        listed_loads = {
            addr
            for addr in raw["scalar_load_addresses"]
            if any(lo <= addr <= hi for lo, hi in ranges)
        }
        if not listed_loads or listed_loads != set(row["body_scalar_load_addresses"]):
            raise ValueError(
                f"{key}: review must account for all scalar load instructions in the body"
            )
        if row["loads_per_step"] != (1 if key[0] == "S" else 128):
            raise ValueError(f"{key}: dynamic load count differs")
        if key[0] != "S":
            if listed_loads != set(raw["scalar_load_addresses"]):
                raise ValueError(f"{key}: scalar load outside the reviewed reload loop")
            if any(
                opcode.startswith(("STL", "STG", "STS"))
                and any(lo <= addr <= hi for lo, hi in ranges)
                for addr, opcode, _, _ in raw["sass"]
            ):
                raise ValueError(f"{key}: initialization or sink store in the repeated body")
            terms = row["load_terms"]
            loads = [addr for term in terms for addr in term["addresses"]]
            if len(loads) != len(listed_loads) or set(loads) != listed_loads:
                raise ValueError(f"{key}: load terms do not partition the body")
            if any(
                type(t["executions_per_step"]) is not int or t["executions_per_step"] < 0
                for t in terms
            ):
                raise ValueError(f"{key}: invalid load-loop execution count")
            dynamic = sum(len(t["addresses"]) * t["executions_per_step"] for t in terms)
            if dynamic != 128:
                raise ValueError(f"{key}: instruction counts yield {dynamic} dynamic loads")
        for field in (
            "loop_trip_count",
            "dependency_and_warp_offsets",
            "init_and_sink_outside_body",
        ):
            explanation = row[field]
            if (
                not explanation["detail"].strip()
                or not set(explanation["addresses"]) <= addresses
                or not explanation["addresses"]
            ):
                raise ValueError(f"{key}: incomplete instruction proof for {field}")
    return {"instances": len(supplied), "passed": True}


def require_preflight(path, binary):
    """Recheck an existing static, reviewed and device-coverage receipt before pilot."""
    evidence = path.parent
    packet = json.loads(path.read_text())
    if packet["binary_sha256"] != sha(binary):
        raise ValueError("Preflight used a different measurement binary")
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]+", packet["device_uuid"]):
        raise ValueError("Preflight must bind the coverage device")
    for name, path_key in (
        ("static.json", "static_sha256"),
        ("instruction-review.json", "review_sha256"),
        ("coverage.json", "coverage_sha256"),
    ):
        if sha(evidence / name) != packet[path_key]:
            raise ValueError(f"Preflight evidence digest differs: {name}")
    static_record = json.loads((evidence / "static.json").read_text())
    if static_record["binary_sha256"] != packet["binary_sha256"]:
        raise ValueError("Static check used a different measurement binary")
    if static_record.get("legacy") != legacy_checks():
        raise ValueError("Static check must record the current historical source pins")
    if not lb_matches(static_record["lb_comparison"]):
        raise ValueError(
            "The instrumented LB does not match the uninstrumented LB loop and resources"
        )
    review = json.loads((evidence / "instruction-review.json").read_text())
    if review["static_sha256"] != packet["static_sha256"]:
        raise ValueError("Instruction review used a different static record")
    record = json.loads((evidence / "coverage.json").read_text())
    if (
        record["binary_sha256"] != packet["binary_sha256"]
        or record["device_uuid"] != packet["device_uuid"]
    ):
        raise ValueError("Coverage used a different measurement binary or device")
    for name in ARTIFACTS:
        if sha(evidence / name) != static_record["artifacts"][name]:
            raise ValueError(f"Disassembly artifact digest differs: {name}")
    reviewed_instances(review, static_record)
    coverage(record["raw"])
    return packet


def capture_coverage(binary, evidence_dir):
    from microbench.spill_l1_capture import device_identity

    identity = device_identity(binary)
    output = evidence_dir / "coverage.stdout"
    with output.open("xb") as stdout, (evidence_dir / "coverage.stderr").open("xb") as stderr:
        subprocess.run(
            [str(binary), "--mode", "spill-l1-coverage"], stdout=stdout, stderr=stderr, check=True
        )
    raw = json.loads(output.read_text())
    coverage(raw)
    return {"binary_sha256": identity["binary_sha256"], "device_uuid": identity["uuid"], "raw": raw}


def seal(binary, evidence_dir):
    record = json.loads((evidence_dir / "coverage.json").read_text())
    return {
        "binary_sha256": sha(binary),
        "device_uuid": record["device_uuid"],
        "static_sha256": sha(evidence_dir / "static.json"),
        "review_sha256": sha(evidence_dir / "instruction-review.json"),
        "coverage_sha256": sha(evidence_dir / "coverage.json"),
    }


def write_json(path, receipt):
    with path.open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    extract = modes.add_parser("static")
    extract.add_argument("binary", type=Path)
    extract.add_argument("directory", type=Path)
    extract.add_argument("--cuobjdump", default="cuobjdump")
    collect = modes.add_parser("coverage")
    collect.add_argument("binary", type=Path)
    collect.add_argument("directory", type=Path)
    packet = modes.add_parser("seal")
    packet.add_argument("binary", type=Path)
    packet.add_argument("directory", type=Path)
    verify = modes.add_parser("preflight")
    verify.add_argument("binary", type=Path)
    verify.add_argument("receipt", type=Path)
    args = parser.parse_args()
    if args.action == "static":
        result = static(args.binary.resolve(), args.cuobjdump, args.directory)
        write_json(args.directory / "static.json", result)
        if not lb_matches(result["lb_comparison"]):
            raise SystemExit("LB equivalence failed. See the archived static.json.")
    elif args.action == "coverage":
        write_json(
            args.directory / "coverage.json",
            capture_coverage(args.binary.resolve(), args.directory),
        )
    elif args.action == "seal":
        path = args.directory / "preflight.json"
        write_json(path, seal(args.binary, args.directory))
        require_preflight(path, args.binary)
    else:
        print(json.dumps(require_preflight(args.receipt, args.binary), indent=2))


if __name__ == "__main__":
    main()
