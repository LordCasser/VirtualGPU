"""Offline SASS qualification for the balanced-chain mix issue study."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from microbench.mix_issue_kernel import CUDA_HEADER, emit_kernel
from microbench.mix_issue_semantics import effect
from microbench.mix_issue_static import static_matrix
from microbench.mix_issue_terminal import prove_terminal

TARGETS = ("sm_89", "sm_121")
RAW_OPS = {"FFMA": 3, "FMUL": 2, "FADD": 2, "IADD3": 3, "LOP3.LUT": 3}
REG = re.compile(r"U?R\d+")
ROTATION_PTX = "shf.l.wrap.b32 hash, hash, hash, 5;"
CHECKS = (
    "resources",
    "loop",
    "control",
    "call",
    "operands",
    "counts",
    "local_ratio",
    "raw",
    "terminal",
    "terminal_pair",
)

INSTRUCTION = re.compile(
    r"^\s*/\*([0-9a-f]+)\*/\s+(?:(@!?U?P\d+)\s+)?"
    r"([A-Z][A-Z0-9._]*)\s*([^;\n]*);\s*/\*\s*(0x[0-9a-f]+)\s*\*/\s*\n"
    r"\s*/\*\s*(0x[0-9a-f]+)\s*\*/",
    re.M,
)


@dataclass(frozen=True)
class Insn:
    pc: int
    pred: str
    op: str
    args: str
    lo: str
    hi: str

    @property
    def operands(self):
        return self.args.replace(".reuse", "").split(", ")

    def report(self):
        return [f"{self.pc:04x}", self.pred, self.op, self.args, self.lo, self.hi]


def parse(text):
    header = re.split(r"^\s*Function : (\w+)\s*$", text, flags=re.M)
    result = {}
    malformed = set()
    for name, body in zip(header[1::2], header[2::2], strict=True):
        parsed = [
            Insn(int(pc, 16), pred, op, args.strip(), lo, hi)
            for pc, pred, op, args, lo, hi in INSTRUCTION.findall(body)
        ]
        expected = len(re.findall(r"^\s*/\*[0-9a-f]+\*/", body, flags=re.M))
        addresses = [row.pc for row in parsed]
        if (
            name in result
            or len(parsed) != expected
            or addresses != sorted(set(addresses))
            or any(row.pc % 16 or len(row.lo) != 18 or len(row.hi) != 18 for row in parsed)
        ):
            malformed.add(name)
        result[name] = parsed
    resources = dict(re.findall(r"^\s*Function (\w+):\s*\n\s*(REG:[^\n]+)$", text, flags=re.M))
    return result, resources, malformed


def branch_target(insn):
    if insn.op not in ("BRA", "BRA.U", "CALL.REL.NOINC"):
        return None
    last = insn.operands[-1]
    if insn.op == "CALL.REL.NOINC" and len(insn.operands) != 1:
        return None
    return int(last, 16) if re.fullmatch(r"0x[0-9a-f]+", last) else None


def guard(insn):
    if insn.op in ("BRA", "BRA.U"):
        reads = effect(insn).reads
        return reads[0] if reads else ""
    return insn.pred.removeprefix("@")


def is_counter(insn):
    if insn.pred:
        return False
    if insn.op == "IADD":
        args = insn.operands
        return (
            len(args) == 3
            and REG.fullmatch(args[0]) is not None
            and args[0] == args[1]
            and args[2] in {"0x1", "-0x1"}
        )
    if insn.op not in {"IADD3", "UIADD3"}:
        return False
    try:
        decoded = effect(insn)
    except ValueError:
        return False
    value, delta, zero = decoded.reads
    return decoded.writes == (value,) and delta in {"0x1", "-0x1"} and zero in {"RZ", "URZ"}


def parse_payload(insn):
    arity = RAW_OPS[insn.op]
    args = insn.operands
    if insn.pred:
        return None
    if insn.op == "IADD3" and len(args) == 6 and args[1:3] == ["PT", "PT"]:
        args = args[:1] + args[3:]
    if insn.op == "LOP3.LUT":
        if args[arity + 1 :] != ["0x96", "!PT"]:
            return None
        args = args[: arity + 1]
    if len(args) != arity + 1 or any(not re.fullmatch(r"R\d+", x) for x in args):
        return None
    return args[0], args[1:]


def condition_matches(compare, counter, branch_condition, *, exit_if_taken):
    """Check comparison polarity using signed compare and the decoded counter."""
    parts = compare.operands
    negated = branch_condition.startswith("!")
    if (
        not re.fullmatch(r"!?U?P\d+", branch_condition)
        or len(parts) != 5
        or parts[0] != branch_condition.lstrip("!")
        or parts[1] not in ("PT", "UPT")
        or parts[4] not in ("PT", "UPT")
        or compare.pred
    ):
        return False
    lhs, rhs = parts[2:4]
    op = compare.op.split(".")
    reg = counter.operands[0]
    down = "-0x1" in counter.operands
    zero = ("RZ", "URZ")
    # Positive trip counts and unit decrements reach zero exactly.
    continuation = (op[1] in ("GT", "NE") and lhs == reg and rhs in zero) or (
        op[1] == "LT" and lhs in zero and rhs == reg
    )
    completion = (op[1] in ("LE", "EQ") and lhs == reg and rhs in zero) or (
        op[1] == "GE" and lhs in zero and rhs == reg
    )
    return down and (continuation or completion) and (negated != completion) == exit_if_taken


def prove_chains(payload, spec):
    operands = [parse_payload(insn) for insn in payload]
    if not operands or any(decoded is None for decoded in operands):
        raise ValueError("invalid payload operands")
    writes = {dst for dst, _ in operands}
    last = {dst: i for i, (dst, _) in enumerate(operands)}
    parents = []
    recurrence_registers = []
    for i, (dest, sources) in enumerate(operands):
        state = [r for r in sources if r in writes]
        if len(state) != 1 or len(set(sources)) != len(sources):
            raise ValueError("payload must read exactly one recurrence and distinct GPR operands")
        if payload[i].op == "FFMA" and sources.index(state[0]) == 2:
            raise ValueError("FFMA accumulator is not a multiplicand")
        parent = last[state[0]]
        if payload[i].op != payload[parent].op:
            raise ValueError("cross-opcode RAW edge")
        parents.append(parent)
        recurrence_registers.append(state[0])
        last[dest] = i
    if len(set(parents)) != len(payload):
        raise ValueError("recurrences fork or overwrite another live chain")

    missing = set(range(len(payload)))
    expected_length = spec["body"] // spec["chains"]
    finals = {}
    chains = []
    while missing:
        i = min(missing)
        chain = []
        while i in missing:
            chain.append(i)
            missing.remove(i)
            i = parents[i]
        wraps = [parents[j] for j in chain if parents[j] >= j]
        if len(chain) != expected_length or len(wraps) != 1 or i != chain[0]:
            raise ValueError("wrong chain length or not exactly one loop-carried edge")
        op = payload[i].op.split(".")[0]
        final_register = operands[wraps[0]][0]
        if final_register in finals:
            raise ValueError("two final accumulators share a register")
        finals[final_register] = f"chain:{len(chains)}"
        chains.append(
            {
                "opcode": op,
                "final": final_register,
                "initial": recurrence_registers[min(chain)],
                "indices": chain,
            }
        )
    if Counter(c["opcode"] for c in chains) != Counter(
        {
            op: spec["chains"] * part // sum(spec["ratio"])
            for op, part in zip(spec["opcodes"], spec["ratio"], strict=True)
        }
    ):
        raise ValueError("wrong number of chains per opcode")
    return finals, chains


def prove_local_ratio(payload, spec):
    expected = Counter(op for op, _ in spec["recipe"])
    native = [r.op.split(".")[0] for r in payload]
    if Counter(native) != expected:
        raise ValueError("wrong total opcode counts")
    actual = [dict(Counter(native[i : i + 8])) for i in range(0, len(native), 8)]
    expected_block = {
        op: 8 * part // sum(spec["ratio"])
        for op, part in zip(spec["opcodes"], spec["ratio"], strict=True)
    }
    return actual, [i for i, block in enumerate(actual) if block != expected_block]


def inspect_body(rows, resources, spec, arch, parameters):
    errors = []
    ratio_failures = []
    receipt = {
        "errors": errors,
        "bad_blocks": ratio_failures,
        "resources": resources,
        "opcodes": spec["opcodes"],
        "ratio": spec["ratio"],
        "chains": spec["chains"],
        "body": spec["body"],
        "native_loop": [],
        "checks": dict.fromkeys(CHECKS, "unverified"),
    }
    checks = receipt["checks"]
    if any(not re.search(rf"\b{field}:0\b", resources) for field in ("STACK", "LOCAL")):
        errors.append("nonzero or unverified STACK/LOCAL")
    else:
        checks["resources"] = "passed"
    calls = [r for r in rows if r.op.startswith("CALL")]
    has_ret = any(r.op.startswith("RET") for r in rows)
    if has_ret:
        errors.append("RET is forbidden")
    elif not calls:
        checks["call"] = "passed"
    if calls and (arch != "sm_89" or len(calls) != 1):
        errors.append("CALL outside the single sm_89 loop-exit exception")

    edges = [
        r
        for r in rows
        if r.op in ("BRA", "BRA.U") and (target := branch_target(r)) is not None and target < r.pc
    ]
    if not edges:
        errors.append("not exactly one loop back edge")
        return receipt
    # A proved, contiguous payload loop must precede both marker paths.
    # Any later backward branch is accounted for separately by those paths.
    back = edges[0]
    start = branch_target(back)
    loop = [r for r in rows if start <= r.pc <= back.pc]
    receipt["native_loop"] = [r.report() for r in loop]
    if (
        not loop
        or loop[0].pc != start
        or [r.pc for r in loop] != list(range(start, back.pc + 1, 16))
    ):
        errors.append("loop listing does not cover its contiguous instruction addresses")
        return receipt

    checks["loop"] = "passed"
    counters = [r for r in loop if is_counter(r)]
    compares = [r for r in loop if re.fullmatch(r"U?ISETP\.(LT|GT|NE|GE|LE|EQ)\.AND", r.op)]
    handled = {r.pc for r in [*counters, *compares, back, *calls]}
    payload = [r for r in loop if r.pc not in handled]
    if any(r.op not in RAW_OPS for r in payload):
        errors.append("a repeated non-payload operation is not permitted")
    elif any(parse_payload(r) is None for r in payload):
        errors.append("a payload operation has unverified operands")
    else:
        checks["operands"] = "passed"
    try:
        back_guard = guard(back)
    except ValueError:
        back_guard = None
    if back_guard is None:
        errors.append("unverified loop branch operands")
    elif len(counters) != 1 or len(compares) != 1 or counters[0].pc >= compares[0].pc:
        errors.append("unverified loop counter and compare")
    elif calls:
        call = calls[0]
        idx = rows.index(back)
        if not (
            arch == "sm_89"
            and len(calls) == 1
            and not has_ret
            and call.op == "CALL.REL.NOINC"
            and rows[idx - 1] == call
            and call.pc + 16 == back.pc
            and back.op == "BRA"
            and not back_guard
            and idx + 1 < len(rows)
            and branch_target(call) == rows[idx + 1].pc == back.pc + 16
            and compares[0].pc < call.pc
            and condition_matches(compares[0], counters[0], guard(call), exit_if_taken=True)
        ):
            errors.append("unverified sm_89 CALL exit structure or predicate")
        else:
            checks["call"] = checks["control"] = "passed"
    elif not back_guard or not condition_matches(
        compares[0], counters[0], back_guard, exit_if_taken=False
    ):
        errors.append("unverified ordinary loop branch predicate")
    else:
        checks["control"] = "passed"

    try:
        receipt["blocks"], flags = prove_local_ratio(payload, spec)
        ratio_failures.extend(flags)
        checks["counts"] = "passed"
        checks["local_ratio"] = "failed" if flags else "passed"
    except ValueError as error:
        errors.append(str(error))

    if checks["operands"] != "passed":
        return receipt
    try:
        currents, receipt["raw_chains"] = prove_chains(payload, spec)
        written = {r.operands[0] for r in payload}
        written.update(r.operands[0] for r in counters)
        if any(r.operands[0] in {src for p in payload for src in p.operands[1:]} for r in counters):
            raise ValueError("loop counter overwrites a payload operand")
        checks["raw"] = "passed"
    except ValueError as error:
        errors.append(str(error))
        return receipt
    try:
        if parameters is None:
            raise ValueError("unverified runtime kernel parameter locations")
        terminal = prove_terminal(
            rows,
            start,
            back,
            currents,
            written,
            parameters,
            receipt["raw_chains"],
            spec["opcodes"],
            counters[0].operands[0] if len(counters) == 1 else None,
        )
        receipt["terminal"] = terminal
        if {(row.pc, branch_target(row)) for row in edges[1:]} != set(
            terminal["post_marker_back_jumps"]
        ):
            raise ValueError("additional backward branch lacks post-marker path proof")
        checks["terminal"] = "passed"
    except ValueError as error:
        errors.append(str(error))
    return receipt


def validate_pair_terminals(variants, results):
    for name, spec in variants.items():
        if spec["body"] != 256:
            continue
        partner = name.removesuffix("_b256") + "_b512"
        a, b = (results[key].get("terminal") for key in (name, partner))
        if a is None or b is None:
            continue
        keys = (
            "fold",
            "comparison",
            "branch",
            "taken",
            "fallthrough",
            "convergence",
            "output",
            "native_prefix",
        )
        same = all(a[key] == b[key] for key in keys)
        for key in (name, partner):
            results[key]["checks"]["terminal_pair"] = "passed" if same else "failed"
            if not same:
                results[key]["errors"].append("256/512 terminal structures differ")


def select_inventory(architectures):
    if set(architectures) != set(TARGETS):
        raise ValueError("static selection requires both architectures")
    unequal_failures = False
    expected = static_matrix()
    expected_names = expected.keys()
    if any(receipts.keys() != expected_names for receipts in architectures.values()):
        raise ValueError("static selection requires the complete checked matrix")
    for receipts in architectures.values():
        for name, row in receipts.items():
            if row["errors"]:
                return {"decision": "stop", "reason": "non-ratio or unverified requirement"}
            checks = dict.fromkeys(CHECKS, "passed")
            if row["bad_blocks"]:
                checks["local_ratio"] = "failed"
            if row.get("checks") != checks or tuple(row["ratio"]) != expected[name]["ratio"]:
                return {"decision": "stop", "reason": "incomplete or unverified requirements"}
            if row["bad_blocks"]:
                if list(row["ratio"]) not in ([1, 3], [3, 1]):
                    return {"decision": "stop", "reason": "pure or 1:1 requirement failed"}
                unequal_failures = True
    return {"decision": "1:1-only" if unequal_failures else "full"}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def parameter_locations(text):
    """Resolve public CUDA ELF parameter ordinals using the constant-section size."""
    constant_sizes = {
        name: int(size, 16)
        for size, name in re.findall(
            r"^\s*[0-9a-f]+\s+[0-9a-f]+\s+([0-9a-f]+)\b[^\n]*?\.nv\.constant0\.(\w+)\s*$",
            text,
            flags=re.M,
        )
    }
    headers = re.split(r"^\s*\.nv\.info\.(\w+)\s*$", text, flags=re.M)
    result = {}
    for name, info in zip(headers[1::2], headers[2::2], strict=True):
        # End at the next bare ELF section header, including non-info sections.
        info = re.split(r"^\s*\.[^\s]+\s*$", info, maxsplit=1, flags=re.M)[0]
        area = re.findall(
            r"Attribute:\s+EIATTR_CBANK_PARAM_SIZE\s+Format:[^\n]+\n\s*Value:\s*(0x[0-9a-f]+)",
            info,
        )
        entries = re.findall(
            r"Ordinal\s*:\s*(0x[0-9a-f]+)\s+Offset\s*:\s*(0x[0-9a-f]+)\s+Size\s*:\s*(0x[0-9a-f]+)",
            info,
        )
        offsets = {int(i, 16): (int(off, 16), int(size, 16)) for i, off, size in entries}
        if len(area) != 1 or len(entries) != 3 or offsets != {0: (0, 8), 1: (8, 8), 2: (16, 4)}:
            continue
        area_bytes = int(area[0], 16)
        base = constant_sizes.get(name, 0) - area_bytes
        if area_bytes < 20 or base <= 0 or base % 8:
            continue
        result[name] = {
            root: tuple(f"c[0x0][0x{base + off + word:x}]" for word in (0, 4))
            for root, off in (("input", 0), ("output", 8))
        }
        result[name]["trip"] = f"c[0x0][0x{base + 16:x}]"
    return result


def source_rotation_sites(source, variants):
    """Bind each native fold step to its registered PTX line in exact generated bytes."""
    blocks = [CUDA_HEADER]
    sites = {}
    first_line = CUDA_HEADER.count("\n") + 2
    for name, spec in variants.items():
        kernel = emit_kernel(name, spec["recipe"])
        lines = [
            first_line + i
            for i, line in enumerate(kernel.splitlines())
            if line.strip() == f'"{ROTATION_PTX}\\n\\t"'
        ]
        if len(lines) != spec["chains"]:
            raise ValueError(f"{name}: source does not have one PTX rotate-left-5 per chain")
        sites[name] = lines
        blocks.append(kernel)
        first_line += kernel.count("\n") + 1
    if source != "\n".join(blocks).encode():
        raise ValueError("source differs from the registered generated kernel bytes")
    return sites


def inspect_target(inputs, arch, expected, source_sites):
    directory = inputs / arch
    text = (directory / "sass.txt").read_bytes()
    elf = (directory / "elf.txt").read_bytes()
    if set(re.findall(rb"\bcode for (sm_\d+[a-z]?)\b", text)) != {arch.encode()}:
        raise ValueError(f"{arch}: disassembly has the wrong target")
    rows, resources, malformed = parse(text.decode())
    parameters = parameter_locations(elf.decode())
    result = {}
    for name, spec in expected.items():
        try:
            receipt = inspect_body(
                rows.get(name, []), resources.get(name, ""), spec, arch, parameters.get(name)
            )
        except (IndexError, TypeError, ValueError) as error:
            receipt = {
                "errors": [f"unverifiable decoded function: {error}"],
                "checks": dict.fromkeys(CHECKS, "unverified"),
                "bad_blocks": [],
                "ratio": spec["ratio"],
            }
        if name not in rows or name in malformed:
            receipt["errors"].append("missing function or incomplete SASS encoding")
        if "terminal" in receipt:
            terminal = receipt["terminal"]
            rotations = terminal["rotations"]
            if len(rotations) != len(source_sites[name]):
                receipt["checks"]["terminal"] = "failed"
                receipt["errors"].append("native fold does not match the bound PTX rotation count")
            else:
                # This correspondence depends on correct PTX lowering. A matching
                # mnemonic does not independently establish the instruction semantics.
                for rotation, line in zip(rotations, source_sites[name], strict=True):
                    rotation["source_line"] = line
        result[name] = receipt
    validate_pair_terminals(expected, result)
    unexpected = sorted(rows.keys() - expected.keys())
    if unexpected:
        raise ValueError(f"{arch}: unexpected disassembly functions: {unexpected}")
    return result, {
        "binary_sha256": _digest((directory / "mix_issue.cubin").read_bytes()),
        "sass_sha256": _digest(text),
        "elf_sha256": _digest(elf),
    }


def check_matrix(inputs, output):
    matrix_bytes = (inputs / "matrix.json").read_bytes()
    matrix = json.loads(matrix_bytes)
    source = (inputs / "mix_issue.cu").read_bytes()
    source_sha256 = _digest(source)
    registered = static_matrix()
    expected = json.loads(json.dumps(registered))
    if (
        matrix["type"] != "mix-issue-static-matrix-v1"
        or matrix["variants"] != expected
        or matrix["source_sha256"] != source_sha256
    ):
        raise ValueError("matrix or generated source differs from the registered static inventory")
    source_sites = source_rotation_sites(source, registered)
    all_rows = {}
    bindings = {}
    failures = {}
    for arch in TARGETS:
        try:
            all_rows[arch], bindings[arch] = inspect_target(inputs, arch, expected, source_sites)
        except (OSError, UnicodeError, ValueError) as error:
            failures[arch] = str(error)
    selection = (
        {"decision": "stop", "reason": "one or more target artifacts could not be qualified"}
        if failures
        else select_inventory(all_rows)
    )
    receipt = {
        "type": "mix-issue-static-qualification-v1",
        "matrix_sha256": _digest(matrix_bytes),
        "source_sha256": source_sha256,
        "rotation_ptx": ROTATION_PTX,
        "rotation_assumption": "The compiler correctly lowers the bound PTX rotation semantics.",
        "targets": bindings,
        "target_failures": failures,
        "functions": all_rows,
        **selection,
    }
    with output.open("x", encoding="utf-8") as file:
        json.dump(receipt, file, sort_keys=True, indent=2, allow_nan=False)
        file.write("\n")
    print(selection["decision"])
    return 1 if selection["decision"] == "stop" else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    return check_matrix(args.inputs, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
