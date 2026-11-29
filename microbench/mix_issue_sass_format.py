"""Read old whole_default listings for operand-format compatibility only."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from microbench.mix_issue_sass import (
    RAW_OPS,
    TARGETS,
    branch_target,
    condition_matches,
    guard,
    is_counter,
    parse,
    parse_payload,
)
from microbench.mix_issue_semantics import effect


def format_receipt(data, arch):
    text = data.decode()
    rows, resources, malformed = parse(text)
    if (
        set(re.findall(r"\bcode for (sm_\d+[a-z]?)\b", text)) != {arch}
        or len(rows) != 100
        or rows.keys() != resources.keys()
        or malformed
    ):
        raise ValueError("architecture, function, resource or instruction listing mismatch")
    counts = Counter()
    formats = Counter()
    for name, body in rows.items():
        if not all(
            re.search(rf"\b{field}:\d+\b", resources[name]) for field in ("REG", "STACK", "LOCAL")
        ):
            raise ValueError(f"{name}: unparsed resource line")
        (exit_pc,) = (r.pc for r in body if r.op == "EXIT")
        listing = [r for r in body if r.pc < exit_pc]
        (back,) = (
            r
            for r in listing
            if r.op in {"BRA", "BRA.U"}
            and (branch_target(r) or 0) < r.pc
            and branch_target(r) is not None
        )
        loop = [r for r in listing if branch_target(back) <= r.pc <= back.pc]
        (counter,) = (r for r in loop if is_counter(r))
        (compare,) = (r for r in loop if re.fullmatch(r"U?ISETP\.(LT|GT|NE|GE|LE|EQ)\.AND", r.op))
        controls = {counter.pc, compare.pc, back.pc}
        calls = [r for r in listing if r.op.startswith("CALL")]
        if calls:
            (call,) = calls
            if not (
                call.op == "CALL.REL.NOINC"
                and call.pc == back.pc - 16
                and branch_target(call) == back.pc + 16
                and back.op == "BRA"
                and not guard(back)
                and condition_matches(compare, counter, guard(call), exit_if_taken=True)
            ):
                raise ValueError(f"{name}: unsupported CALL syntax or control form")
            controls.add(call.pc)
        elif not condition_matches(compare, counter, guard(back), exit_if_taken=False):
            raise ValueError(f"{name}: unsupported ordinary loop control form")
        payload = [r for r in loop if r.pc not in controls]
        body_size = int(re.search(r"_b(256|512)$", name)[1])
        if len(payload) != body_size or any(
            r.op not in RAW_OPS or parse_payload(r) is None for r in payload
        ):
            raise ValueError(f"{name}: unparsed payload instruction or size")
        clocks = [(r, effect(r)) for r in listing if r.op == "CS2R"]
        if tuple(d.reads[0] for _, d in clocks) != (
            "SR_CLOCKLO",
            "SR_GLOBALTIMERLO",
            "SR_GLOBALTIMERLO",
            "SR_CLOCKLO",
        ):
            raise ValueError(f"{name}: unsupported old clock format")
        for row in listing:
            if row.pc > clocks[-1][0].pc:
                try:
                    effect(row)
                except ValueError as error:
                    raise ValueError(f"{name}: {error}") from error
                formats[row.op] += 1
        counts.update(
            functions=1,
            instructions=len(body),
            payload_instructions=len(payload),
            clocks=4,
            resources=1,
            back_edges=1,
            call_exits=len(calls),
        )
    return {
        "type": "old-sass-format-only",
        "arch": arch,
        "input_sha256": hashlib.sha256(data).hexdigest(),
        "parsed": dict(counts),
        "post_end_opcode_formats": dict(formats),
    }


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("arch", choices=TARGETS)
    args.add_argument("old_listing", type=Path)
    parsed = args.parse_args()
    print(
        json.dumps(
            format_receipt(parsed.old_listing.read_bytes(), parsed.arch), indent=2, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
