"""Check the B=2 and reference hot-L2 steps in one cuobjdump listing."""

import re
from difflib import unified_diff

KERNEL = re.compile(
    r"barrier_pipeline_kernelILi(\d+)ELi(\d+)ELi(\d+)E"
    r"|sync_stage_loop_kernelILi(4096|16384)ELi([48])ELb1E"
)
DEMANGLED = re.compile(
    r"barrier_pipeline_kernel<\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*>"
    r"|sync_stage_loop_kernel<\s*(4096|16384)\s*,\s*([48])\s*,\s*true\s*>"
)
OP = re.compile(r"(?:(@!?\w+)\s+)?([\w.]+)(?:\s+(.*))?")
TARGET = re.compile(r"(?:!?U?P\d+,\s*)?(0x[\da-f]+)", re.I)
WORD = re.compile(r"/\* (0x[\da-f]{16}) \*/", re.I)
SHARED = re.compile(r"\[(R\d+)(?:\+(0x[\da-f]+))?\]", re.I)
REGISTER = re.compile(r"R(\d+)(?:\.reuse)?$")


def kernel_key(match):
    b, size, warps, reference_size, reference_warps = match.groups()
    return (int(b), int(size), int(warps)) if b is not None else (
        "reference", int(reference_size), int(reference_warps)
    )


def parse_sass(text, encodings=None):
    bodies = {}
    body, words = None, None
    for line in text.splitlines():
        header = re.match(r"\s*Function\s*:\s*(\S+)", line)
        if header:
            match = KERNEL.search(header[1])
            body, words = None, None
            if match:
                key = kernel_key(match)
                if key in bodies:
                    raise ValueError("pass SASS from one binary architecture")
                body = bodies[key] = []
                if encodings is not None:
                    words = encodings[key] = []
            continue
        if body is not None:
            if words is not None:
                words.extend(WORD.findall(line))
            insn = re.match(r"\s*/\*([\da-f]+)\*/\s*([^;]+);", line, re.I)
            if insn:
                decoded = OP.fullmatch(insn[2].strip())
                if not decoded:
                    raise ValueError(f"unrecognized instruction: {insn[2]}")
                pred, op, operands = decoded.groups()
                body.append((int(insn[1], 16), pred, op, operands or ""))
    return bodies


def parse_resources(text):
    usage = {}
    key = None
    for line in text.splitlines():
        if re.match(r"\s*Function\b", line):
            match = DEMANGLED.search(line)
            key = kernel_key(match) if match else None
            continue
        if key is not None and "STACK:" in line and "LOCAL:" in line:
            if key in usage:
                raise ValueError("pass resource usage from one binary architecture")
            usage[key] = tuple(int(re.search(fr"{field}:\s*(\d+)", line)[1])
                               for field in ("STACK", "LOCAL"))
            key = None
    return usage


def branches(body):
    for pc, _, op, operands in body:
        if op.split(".")[0] == "BRA":
            target = TARGET.fullmatch(operands)
            if not target:
                raise ValueError(f"unrecognized branch target at {pc:#x}: {operands}")
            yield pc, int(target[1], 16)


def operation(op):
    return "BAR.SYNC" if op.startswith("BAR.SYNC") else op.split(".")[0]


def register(operand):
    match = REGISTER.fullmatch(operand)
    if not match:
        raise ValueError(f"unrecognized register operand: {operand}")
    return int(match[1])


def destinations(op, operands):
    """Conservatively invalidate up to four lanes for an ordinary register write."""
    if operation(op) in {"BAR.SYNC", "LDGSTS", "LDGDEPBAR", "DEPBAR", "BRA",
                         "BSSY", "BSYNC", "NOP", "EXIT", "ISETP", "UISETP", "PLOP3"}:
        return ()
    dest = REGISTER.fullmatch(operands.split(",", 1)[0].strip())
    if dest:
        start = int(dest[1])
        base = op.split(".")[0]
        lanes = 1 if base in {"MOV", "LOP3", "IADD3", "LEA", "SHF", "SEL"} else 4
        if base == "IMAD":
            lanes = 2 if ".WIDE" in op else 1
        return range(start, start + lanes)
    if operands and not operands.startswith(("RZ", "UR", "[")):
        return tuple(int(reg) for reg in re.findall(r"\bR(\d+)\b", operands))
    return ()


def mma_chains(body, loads, mmas, stride):
    """Trace operands to shared offsets and check each group of four accumulate operations."""
    load_regs = {}
    for pc, pred, op, operands in loads:
        dest, address = operands.split(", ", 1)
        shared = SHARED.fullmatch(address)
        if op != "LDSM.16.M88.4" or pred or not shared:
            raise ValueError("unrecognized ldmatrix lowering")
        offset = int(shared[2] or "0", 0)
        load_regs[pc] = (register(dest), shared[1], offset)
    offsets = [offset for _, _, offset in load_regs.values()]
    if len({base for _, base, _ in load_regs.values()}) != 1 or sorted(offsets) != [
        n * stride for n in range(len(loads))
    ]:
        raise ValueError("cannot prove the registered ldmatrix addresses")

    expected_a = [(max(offsets), lane) for lane in range(4)]
    expected_b = [(max(len(loads) - 2, 0) * stride, lane) for lane in range(2)]
    mma_positions = {insn[0] for insn in mmas}
    origins, chains = {}, []
    writes = set()
    for pc, pred, op, operands in body:
        args = [part.strip() for part in operands.split(",")]
        if pc in load_regs:
            start, _, offset = load_regs[pc]
            origins.update({start + lane: (offset, lane) for lane in range(4)})
            continue
        if pc in mma_positions:
            if op != "HMMA.16816.F32" or len(args) != 4:
                raise ValueError("unrecognized mma.sync lowering")
            dest, a, b, acc = map(register, args)
            if dest != acc or any(lane in writes for lane in range(dest, dest + 4)):
                raise ValueError("MMA accumulator is changed by a non-MMA instruction")
            if [origins.get(a + lane) for lane in range(4)] != expected_a:
                raise ValueError("MMA A does not trace to the registered ldmatrix address")
            if [origins.get(b + lane) for lane in range(2)] != expected_b:
                raise ValueError("MMA B does not trace to the registered ldmatrix address")
            chains.append(dest)
            for lane in range(dest, dest + 4):
                origins.pop(lane, None)
            continue

        changed = destinations(op, operands)
        if pc >= mmas[0][0]:
            writes.update(changed)
        src = None
        if not pred and op == "MOV" and len(args) == 2:
            src = REGISTER.fullmatch(args[1])
        if (not pred and op == "IMAD.MOV.U32" and len(args) == 4
                and args[1:3] == ["RZ", "RZ"]):
            src = REGISTER.fullmatch(args[3])
        origin = origins.get(int(src[1])) if src else None
        for reg in changed:
            origins.pop(reg, None)
        dest = REGISTER.fullmatch(args[0])
        if origin is not None and dest:
            origins[int(dest[1])] = origin

    first = sorted(chains[:4])
    if (len(first) != 4 or any(b - a < 4 for a, b in zip(first, first[1:]))
            or any(sorted(chains[i:i + 4]) != first for i in range(0, len(chains), 4))):
        raise ValueError("cannot prove four independent in-place MMA chains")
    return first, offsets


WORK = {"LDGSTS", "LDGDEPBAR", "DEPBAR", "BAR.SYNC", "LDSM", "HMMA"}


def normalized_steps(body, size, warps):
    """Find complete emitted steps and verify the copy, barrier and MMA work for each."""
    if not body:
        raise ValueError("kernel missing from disassembly")
    work = [insn for insn in body if operation(insn[2]) in WORK]
    if any(pred and operation(op) != "HMMA" for _, pred, op, _ in work):
        raise ValueError("cannot prove predicated copy, barrier or ldmatrix executes")
    if any(op.split(".")[0] in {"BRX", "JMP", "CALL", "RET", "JMX"}
           for _, _, op, _ in body):
        raise ValueError("unsupported indirect control flow")
    copies, loads = size // (warps * 32 * 16), size // (warps * 512)
    copy_op = "LDGSTS.E.BYPASS.128"
    prefix = [copy_op] * copies + ["LDGDEPBAR", "DEPBAR.LE", "BAR.SYNC.DEFER_BLOCKING"]
    prefix += ["LDSM.16.M88.4"] * loads
    groups = []
    while work:
        kinds = [op for _, _, op, _ in work]
        if kinds[:len(prefix)] != prefix:
            raise ValueError("unexpected copy, commit, wait, barrier or ldmatrix sequence")
        try:
            end = kinds.index("BAR.SYNC.DEFER_BLOCKING", len(prefix))
        except ValueError:
            raise ValueError("step is missing the trailing BAR.SYNC") from None
        mmas = work[len(prefix):end]
        if (not mmas or len(mmas) % 4 or set(kinds[len(prefix):end]) != {"HMMA.16816.F32"}
                or work[copies + 1][3] != "SB0, 0x0"
                or work[copies + 2][3] != "0x0" or work[end][3] != "0x0"):
            raise ValueError("unexpected wait, barrier or MMA operands")
        if any(len({insn[1] for insn in mmas[i:i + 4]}) != 1 for i in range(0, len(mmas), 4)):
            raise ValueError("MMA predicate is not uniform across the four chains")
        groups.append(work[:end + 1])
        work = work[end + 1:]
    if not groups:
        raise ValueError("no step work in disassembly")

    edges = list(branches(body))
    outer = []
    for branch, target in edges:
        lo, hi = sorted((branch, target))
        whole = 0
        for group in groups:
            in_range = [insn for insn in group if lo <= insn[0] < hi]
            if not in_range:
                continue
            if in_range == group:
                whole += 1
                continue
            mmas = group[len(prefix):-1]
            positions = {pc: i for i, (pc, _, _, _) in enumerate(mmas)}
            if (in_range[0][0] not in positions or in_range[-1][0] not in positions
                    or positions[in_range[0][0]] % 4 or len(in_range) % 4):
                raise ValueError(f"branch {branch:#x} -> {target:#x} cuts through step work")
        if whole and target < branch:
            outer.append({"pc": branch, "target": target, "steps": whole})
    if not outer:
        raise ValueError("no step-loop back edge")

    phases = []
    for group in groups:
        mmas = group[len(prefix):-1]
        matrix = group[len(prefix)-loads:len(prefix)]
        chains, offsets = mma_chains(
            [insn for insn in body if matrix[0][0] <= insn[0] <= mmas[-1][0]],
            matrix, mmas, warps * 512,
        )
        phases.append({
            "pc": [group[0][0], group[-1][0]],
            "copy_commit_wait_barrier_matrix_order": prefix,
            "matrix_offsets_in_sass_order": offsets,
            "mma_accumulators": chains,
            "emitted_mma_instructions": len(mmas),
            "trailing_barrier": group[-1][2],
        })
    return {"emitted_steps": phases, "outer_back_edges": outer}


def listing(body, words):
    return [f"{pc:04x} {' '.join(part for part in (pred, op, operands) if part)}"
            f" | {' '.join(words[2*i:2*i+2])}"
            for i, (pc, pred, op, operands) in enumerate(body)]


def compare_pair(bodies, usage, encodings, size, warps):
    paired = {"reference": ("reference", size, warps), "barrier_pipeline": (2, size, warps)}
    result = {}
    for name, key in paired.items():
        result[name] = entry = {"stack_local_bytes": usage.get(key)}
        try:
            entry.update(normalized_steps(bodies.get(key, []), size, warps))
        except ValueError as exc:
            entry["error"] = str(exc)
    result["instruction_diff"] = list(unified_diff(
        *(listing(bodies.get(key, []), encodings.get(key, [])) for key in paired.values()),
        fromfile="reference", tofile="barrier_pipeline", n=0, lineterm="",
    ))
    complete = all(len(encodings.get(key, [])) == 2 * len(bodies.get(key, []))
                   for key in paired.values())
    identical = complete and not result["instruction_diff"]
    result["identical_instructions"] = identical
    # Identical instruction words include every branch predicate, target and
    # scheduling-control word. This proves the same executed path with the
    # same arguments without assuming all statically emitted HMMAs execute.
    # With differing instruction words the structural report is descriptive.
    result["status"] = "passed" if (
        identical and all(usage.get(key) == (0, 0) for key in paired.values())
        and all("error" not in result[name] for name in paired)
    ) else "failed"
    if result["status"] == "passed":
        result["mma_per_step_by_chain_len_from_launch_arguments"] = {
            "0": 0, "16": 16,
        }
    return result
