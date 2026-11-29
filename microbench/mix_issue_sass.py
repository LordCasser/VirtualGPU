"""Offline SASS qualification for the balanced-chain mix issue study."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from microbench.mix_issue_static import static_matrix

TARGETS = ("sm_89", "sm_121")
RAW_OPS = {"FFMA": 3, "FMUL": 2, "FADD": 2, "IADD3": 3, "LOP3.LUT": 3}
REG = re.compile(r"U?R\d+")
TIMER = {"SR_CLOCKLO", "SR_GLOBALTIMERLO"}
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
    r"([A-Z][A-Z0-9.]*)\s*([^;\n]*);\s*/\*\s*(0x[0-9a-f]+)\s*\*/\s*\n"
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
        if len(parsed) != expected:
            malformed.add(name)
        result[name] = parsed
    resources = dict(re.findall(r"^\s*Function (\w+):\s*\n\s*(REG:[^\n]+)$", text, flags=re.M))
    return result, resources, malformed


def branch_target(insn):
    if insn.op not in ("BRA", "BRA.U", "CALL.REL.NOINC"):
        return None
    last = insn.operands[-1]
    return int(last, 16) if re.fullmatch(r"0x[0-9a-f]+", last) else None


def guard(insn):
    if insn.op == "BRA.U" and len(insn.operands) == 2:
        return insn.operands[0]
    return insn.pred.removeprefix("@")


def is_counter(insn):
    args = [s for s in insn.operands if s not in ("PT", "UPT")]
    return (
        insn.op in ("IADD3", "UIADD3", "IADD")
        and not insn.pred
        and len(args) >= 3
        and re.fullmatch(r"U?R\d+", args[0])
        and args[0] == args[1]
        and args[2] in ("0x1", "-0x1")
        and (len(args) == 3 or args[3] in ("RZ", "URZ"))
    )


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
        chains.append({"opcode": op, "final": final_register, "indices": chain})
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


def clock(insn):
    return insn.op == "CS2R" and insn.operands[-1] in TIMER


def constant(operand):
    if operand in ("RZ", "URZ"):
        return (0,)
    if re.fullmatch(r"0x[0-9a-f]+", operand):
        return (int(operand, 16),)
    return ()


def move_source(insn):
    args = insn.operands
    if insn.op in ("MOV", "UMOV", "LDC", "LDCU") and len(args) == 2:
        return args[1]
    if insn.op == "IMAD.MOV.U32" and len(args) == 4 and args[1:3] == ["RZ", "RZ"]:
        return args[3]
    return None


def preloop_inputs(rows, written, salt, threshold):
    """Track the two independently identified kernel-parameter locations."""
    known = {salt: ("salt",), threshold: ("threshold",)}
    started = False
    for row in rows:
        args = row.operands
        if not REG.fullmatch(args[0]):
            continue
        if row.pred:
            known.pop(args[0], None)
        elif (source := move_source(row)) is not None:
            value = known.get(source, constant(source))
            if started and source in (salt, threshold):
                value = ()
            known[args[0]] = value
        elif clock(row):
            started = True
            pair = int(args[0][1:])
            marker = "start_ns" if args[-1] == "SR_GLOBALTIMERLO" else "start_cycles"
            known[args[0]] = (marker,)
            known[f"R{pair + 1}"] = (marker + "_hi",)
        else:
            known.pop(args[0], None)
    return {reg: value for reg, value in known.items() if REG.fullmatch(reg) and reg not in written}


def fold_step(insn, data):
    args = insn.operands
    if insn.pred or not REG.fullmatch(args[0]):
        raise ValueError("unexpected predicate or write in terminal fold")
    if (src := move_source(insn)) is not None:
        data[args[0]] = data.get(src, constant(src))
        return
    if insn.op.startswith(("SHF.L.W", "SHF.R.W")) and len(args) == 4:
        _, src, shift, high = args
        expected = "0x5" if insn.op.startswith("SHF.L") else "0x1b"
        value = data.get(src, ())
        if src != high or shift != expected or not value or value[0] != "salt":
            raise ValueError("terminal hash must rotate its live state by five")
        data[args[0]] = (*value, "rotate")
        return
    if insn.op == "LOP3.LUT" and len(args) == 6 and args[-1] == "!PT":
        # The public LUT truth table defines 0x3c/0x5a/0x66 as two-input XOR.
        indices = {"0x3c": (1, 2), "0x5a": (1, 3), "0x66": (2, 3)}.get(args[-2])
        if indices is not None:
            left, right = (data.get(args[i], ()) for i in indices)
            if right and right[0] == "salt":
                left, right = right, left
            if left and left[-1] == "rotate" and len(right) == 1 and isinstance(right[0], str):
                if right[0].startswith("chain:") and right[0] not in left:
                    data[args[0]] = (*left[:-1], right[0])
                    return
    raise ValueError("unverified terminal fold instruction")


def marker_path(rows, first, data, checksum, label):
    markers = []
    marker_addresses = []
    observed = {}
    record_base = None
    trace = []
    seen = set()
    pc = first
    while pc in rows and pc not in seen:
        insn = rows[pc]
        seen.add(pc)
        args = insn.operands
        trace.append(insn.op)
        if insn.pred:
            raise ValueError("predicated instruction obscures terminal marker path")
        if insn.op == "BRA":
            pc = branch_target(insn)
            continue
        if insn.op == "EXIT":
            break
        if clock(insn):
            timer = "ns" if args[-1] == "SR_GLOBALTIMERLO" else "cycles"
            markers.append(timer)
            marker_addresses.append(insn.pc)
            register = int(args[0][1:])
            data[args[0]] = (timer,)
            data[f"R{register + 1}"] = (timer + "_hi",)
        elif (source := move_source(insn)) is not None:
            data[args[0]] = data.get(source, constant(source))
        elif insn.op.startswith("STG.E"):
            if markers != ["ns", "cycles"]:
                raise ValueError("store before the path-specific end markers")
            address = re.fullmatch(
                r"((?:desc\[UR\d+\])?\[R\d+(?:\.64)?)(?:\+(0x[0-9a-f]+))?\]", args[0]
            )
            if address is None or not re.fullmatch(r"R(?:Z|\d+)", args[1]):
                raise ValueError("unverified terminal output store")
            if record_base is None:
                record_base = address[1]
            elif record_base != address[1]:
                raise ValueError("terminal stores use multiple record bases")
            offset = int(address[2], 16) if address[2] else 0
            count = {"STG.E": 1, "STG.E.64": 2, "STG.E.128": 4}.get(insn.op)
            if count is None:
                raise ValueError("unsupported output store width")
            for word in range(count):
                value = (0,) if args[1] == "RZ" else data.get(f"R{int(args[1][1:]) + word}", ())
                observed[offset + word * 4] = value
        elif insn.op in ("S2R", "NOP"):
            if REG.fullmatch(args[0]):
                data.pop(args[0], None)
        elif len(markers) == 2 and REG.fullmatch(args[0]) and insn.op == "IADD3":
            data.pop(args[0], None)
        elif (
            len(markers) == 2 and re.fullmatch(r"R\d+", args[0]) and insn.op.startswith("IMAD.WIDE")
        ):
            data.pop(args[0], None)
            data.pop(f"R{int(args[0][1:]) + 1}", None)
        else:
            raise ValueError("unknown instruction on an end-marker path")
        pc += 16
    else:
        raise ValueError("terminal path does not reach EXIT")
    if markers != ["ns", "cycles"] or any(
        observed.get(offset) != value
        for offset, value in {
            0x00: ("start_cycles",),
            0x04: ("start_cycles_hi",),
            0x08: ("cycles",),
            0x0C: ("cycles_hi",),
            0x18: ("ns",),
            0x1C: ("ns_hi",),
            0x10: ("start_ns",),
            0x14: ("start_ns_hi",),
            0x24: checksum,
            0x28: (label,),
        }.items()
    ):
        raise ValueError("terminal path does not publish its own clocks, checksum and tag")
    return trace, marker_addresses


def prove_terminal(rows, start, back, currents, written, parameters):
    before = [r for r in rows if r.pc < start]
    starts = [r for r in before if clock(r)]
    if [r.operands[-1] for r in starts] != ["SR_CLOCKLO", "SR_GLOBALTIMERLO"] or not any(
        r.op.startswith("BAR.SYNC") and r.pc < starts[0].pc for r in before
    ):
        raise ValueError("start timers do not bracket the payload")
    if any(r.op.startswith(("BRA", "CALL", "EXIT")) for r in before):
        raise ValueError("unverified path into the repeated body")
    data = preloop_inputs(before, written, parameters["salt"], parameters["threshold"])
    data.update({reg: (chain,) for reg, chain in currents.items()})
    terminal = {r.pc: r for r in rows if r.pc > back.pc}
    prefix = []
    compare = None
    branch = None
    for r in terminal.values():
        if r.op == "NOP":
            prefix.append(r.op)
        elif re.fullmatch(r"U?ISETP\.(LT|GE)\.U32\.AND", r.op):
            if compare is not None or r.pred:
                raise ValueError("multiple or predicated terminal comparisons")
            compare = r
        elif r.op in ("BRA", "BRA.U"):
            branch = r
            break
        elif compare is None:
            fold_step(r, data)
            prefix.append(r.op)
        else:
            raise ValueError("unverified work between predicate and terminal branch")
    if compare is None or branch is None:
        raise ValueError("missing real terminal conditional branch")
    p, unused, left, right, carry = compare.operands
    if (unused, carry) not in (("PT", "PT"), ("UPT", "UPT")):
        raise ValueError("terminal predicate has an extra carry or condition")
    checksum = data.get(left, ())
    if (
        not checksum
        or checksum[0] != "salt"
        or set(checksum[1:]) != set(currents.values())
        or not REG.fullmatch(right)
        or data.get(right) != ("threshold",)
    ):
        raise ValueError("predicate does not depend on every final chain and independent threshold")
    choice = guard(branch)
    if choice.lstrip("!") != p or not re.fullmatch(r"!?U?P\d+", choice):
        raise ValueError("terminal branch uses the wrong predicate")
    taken = branch_target(branch)
    if taken not in terminal or taken <= branch.pc or taken == branch.pc + 16:
        raise ValueError("no two distinct real end-marker paths")
    taken_tag = int((".LT." in compare.op) != choice.startswith("!"))
    taken_ops, taken_markers = marker_path(terminal, taken, data.copy(), checksum, taken_tag)
    fallthrough_ops, fallthrough_markers = marker_path(
        terminal, branch.pc + 16, data.copy(), checksum, 1 - taken_tag
    )
    if set(taken_markers) & set(fallthrough_markers):
        raise ValueError("the two branches share a native end marker")
    return {
        "fold": prefix,
        "comparison": compare.op,
        "branch": branch.op,
        "taken": taken_ops,
        "taken_markers": taken_markers,
        "fallthrough": fallthrough_ops,
        "fallthrough_markers": fallthrough_markers,
    }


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
    if len(edges) != 1:
        errors.append("not exactly one loop back edge")
        return receipt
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
    if len(counters) != 1 or len(compares) != 1 or counters[0].pc >= compares[0].pc:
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
            and not guard(back)
            and idx + 1 < len(rows)
            and branch_target(call) == rows[idx + 1].pc == back.pc + 16
            and compares[0].pc < call.pc
            and condition_matches(compares[0], counters[0], guard(call), exit_if_taken=True)
        ):
            errors.append("unverified sm_89 CALL exit structure or predicate")
        else:
            checks["call"] = checks["control"] = "passed"
    elif not condition_matches(compares[0], counters[0], guard(back), exit_if_taken=False):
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
        receipt["terminal"] = prove_terminal(rows, start, back, currents, written, parameters)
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
        keys = ("fold", "comparison", "branch", "taken", "fallthrough")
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
        if (
            len(area) != 1
            or len(entries) != 5
            or offsets != {0: (0, 8), 1: (8, 8), 2: (16, 4), 3: (20, 4), 4: (24, 4)}
        ):
            continue
        area_bytes = int(area[0], 16)
        base = constant_sizes.get(name, 0) - area_bytes
        if area_bytes < 28 or base <= 0 or base % 8:
            continue
        result[name] = {
            "salt": f"c[0x0][0x{base + offsets[3][0]:x}]",
            "threshold": f"c[0x0][0x{base + offsets[4][0]:x}]",
        }
    return result


def inspect_target(inputs, arch, expected):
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
    expected = json.loads(json.dumps(static_matrix()))
    if (
        matrix["type"] != "mix-issue-static-matrix-v1"
        or matrix["variants"] != expected
        or matrix["source_sha256"] != _digest((inputs / "mix_issue.cu").read_bytes())
    ):
        raise ValueError("matrix or generated source differs from the registered static inventory")
    all_rows = {}
    bindings = {}
    failures = {}
    for arch in TARGETS:
        try:
            all_rows[arch], bindings[arch] = inspect_target(inputs, arch, expected)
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
