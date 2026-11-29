"""Synthetic proof and selection checks. No compiled fixtures or device required."""

from collections import Counter
from dataclasses import replace

import pytest

from microbench.mix_issue_kernel import emit_kernel
from microbench.mix_issue_sass import (
    CHECKS,
    Insn,
    condition_matches,
    inspect_body,
    parameter_locations,
    parse,
    prove_chains,
    prove_local_ratio,
    prove_terminal,
    select_inventory,
    validate_pair_terminals,
)
from microbench.mix_issue_static import static_matrix


def instruction(pc, op, operands, pred=""):
    return Insn(pc, pred, op, operands, "0x0", "0x0")


def test_static_source_matrix_has_registered_sizes_and_balanced_chains():
    matrix = static_matrix()
    assert len(matrix) == 100
    assert sum(len(spec["opcodes"]) == 1 for spec in matrix.values()) == 40
    for name, spec in matrix.items():
        counts = Counter(spec["recipe"])
        assert len(counts) == spec["chains"]
        assert set(counts.values()) == {spec["body"] // spec["chains"]}
        assert name.endswith(f"_b{spec['body']}")
    source = emit_kernel("mix_test", tuple(("FFMA", 0) for _ in range(256)))
    assert source.count("shf.l.wrap.b32 hash, hash, hash, 5;") == 1
    assert source.count("xor.b32 hash, hash, %0;") == 1
    assert source.count("%%globaltimer;") == 3
    assert source.count("%%clock64;") == 3
    assert "@upper bra mix_end_upper;" in source


def test_local_ratio_accepts_different_order_within_blocks_only():
    spec = {
        "recipe": [("FADD", 0)] * 4 + [("IADD3", 0)] * 12,
        "opcodes": ("FADD", "IADD3"),
        "ratio": (1, 3),
    }

    def payload(sequence):
        return [instruction(i * 16, op, "") for i, op in enumerate(sequence)]

    even = payload((["IADD3"] * 6 + ["FADD"] * 2) * 2)
    assert prove_local_ratio(even, spec)[1] == []
    shifted = payload(["IADD3"] * 8 + ["FADD"] * 4 + ["IADD3"] * 4)
    assert prove_local_ratio(shifted, spec)[1] == [0, 1]
    with pytest.raises(ValueError, match="total"):
        prove_local_ratio(shifted[1:], spec)


def test_chain_graph_may_reorder_peers_but_rejects_cross_opcode_dependencies():
    spec = {"body": 8, "chains": 2, "opcodes": ("FADD", "IADD3"), "ratio": (1, 1)}
    payload = [
        instruction(i * 16, op, "R2, R2, R4" if op == "FADD" else "R3, R3, R5, R6")
        for i, op in enumerate(("FADD", "IADD3", "IADD3", "FADD") * 2)
    ]
    finals, chains = prove_chains(payload, spec)
    assert set(finals) == {"R2", "R3"}
    assert [len(chain["indices"]) for chain in chains] == [4, 4]
    payload[1] = replace(payload[1], args="R3, R2, R5, R6")
    with pytest.raises(ValueError, match="cross-opcode"):
        prove_chains(payload, spec)


def test_loop_compare_accepts_both_real_polarities_only():
    counter = instruction(0, "UIADD3", "UR4, UR4, -0x1, URZ")
    continue_when_true = instruction(16, "ISETP.LT.AND", "P3, PT, RZ, UR4, PT")
    finish_when_true = replace(continue_when_true, op="ISETP.GE.AND")
    assert condition_matches(continue_when_true, counter, "!P3", exit_if_taken=True)
    assert condition_matches(finish_when_true, counter, "P3", exit_if_taken=True)
    assert not condition_matches(continue_when_true, counter, "P3", exit_if_taken=True)
    assert not condition_matches(finish_when_true, counter, "P0", exit_if_taken=True)


def terminal_rows():
    return [
        instruction(0x00, "MOV", "R2, c[0x0][0x174]"),
        instruction(0x10, "MOV", "R3, c[0x0][0x178]"),
        instruction(0x20, "BAR.SYNC.DEFER_BLOCKING", "0x0"),
        instruction(0x30, "CS2R", "R10, SR_CLOCKLO"),
        instruction(0x40, "CS2R", "R12, SR_GLOBALTIMERLO"),
        instruction(0x50, "FADD", "R4, R4, R41"),
        instruction(0x60, "BRA", "0x50", "@P0"),
        instruction(0x70, "SHF.L.W.U32", "R8, R2, 0x5, R2"),
        instruction(0x80, "LOP3.LUT", "R8, R8, R4, RZ, 0x3c, !PT"),
        instruction(0x90, "ISETP.LT.U32.AND", "P2, PT, R8, R3, PT"),
        instruction(0xA0, "BRA", "0x100", "@P2"),
        instruction(0xB0, "CS2R", "R16, SR_GLOBALTIMERLO"),
        instruction(0xC0, "CS2R", "R18, SR_CLOCKLO"),
        instruction(0xD0, "MOV", "R20, 0x0"),
        instruction(0xE0, "BRA", "0x130"),
        instruction(0xF0, "NOP", ""),
        instruction(0x100, "CS2R", "R16, SR_GLOBALTIMERLO"),
        instruction(0x110, "CS2R", "R18, SR_CLOCKLO"),
        instruction(0x120, "MOV", "R20, 0x1"),
        instruction(0x130, "STG.E.64", "[R40.64], R10"),
        instruction(0x140, "STG.E.64", "[R40.64+0x08], R18"),
        instruction(0x150, "STG.E.64", "[R40.64+0x10], R12"),
        instruction(0x160, "STG.E.64", "[R40.64+0x18], R16"),
        instruction(0x170, "STG.E", "[R40.64+0x24], R8"),
        instruction(0x180, "STG.E", "[R40.64+0x28], R20"),
        instruction(0x190, "EXIT", ""),
    ]


def terminal(rows):
    return prove_terminal(
        rows,
        0x50,
        rows[6],
        {"R4": "chain:0"},
        {"R4"},
        {"salt": "c[0x0][0x174]", "threshold": "c[0x0][0x178]"},
    )


def test_single_chain_determines_real_branch_and_separate_markers():
    proof = terminal(terminal_rows())
    assert proof["taken_markers"] == [0x100, 0x110]
    assert proof["fallthrough_markers"] == [0xB0, 0xC0]


@pytest.mark.parametrize(
    ("index", "changes", "message"),
    [
        (8, {"args": "R8, R8, R5, RZ, 0x3c, !PT"}, "unverified terminal fold"),
        (9, {"args": "P2, PT, R3, R3, PT"}, "every final chain"),
        (10, {"pred": ""}, "wrong predicate"),
        (10, {"args": "0xb0"}, "two distinct"),
        (11, {"args": "R16, SR_CLOCKLO"}, "store before the path-specific end markers"),
        (13, {"args": "R20, 0x1"}, "publish its own clocks"),
    ],
)
def test_wrong_terminal_dataflow_branch_and_clocks_are_rejected(index, changes, message):
    rows = terminal_rows()
    rows[index] = replace(rows[index], **changes)
    with pytest.raises(ValueError, match=message):
        terminal(rows)


def test_early_join_cannot_share_native_marker_sites():
    rows = terminal_rows()
    # Resolve the tag differently on each arm, then join before the clocks.
    rows[11] = instruction(0xB0, "MOV", "R20, 0x0")
    rows[12] = instruction(0xC0, "BRA", "0x110")
    rows[16] = instruction(0x100, "MOV", "R20, 0x1")
    rows[17] = instruction(0x110, "CS2R", "R16, SR_GLOBALTIMERLO")
    rows[18] = instruction(0x120, "CS2R", "R18, SR_CLOCKLO")
    with pytest.raises(ValueError, match="share a native end marker"):
        terminal(rows)


def test_only_unequal_local_ratio_failures_allow_the_fallback():
    variants = static_matrix()
    records = {
        arch: {
            name: {
                "ratio": spec["ratio"],
                "errors": [],
                "bad_blocks": [],
                "checks": dict.fromkeys(CHECKS, "passed"),
            }
            for name, spec in variants.items()
        }
        for arch in ("sm_89", "sm_121")
    }
    unequal = "mix_ffma_lop3_r13_c4_b256"
    balanced = "mix_ffma_lop3_r11_c4_b256"
    assert select_inventory(records)["decision"] == "full"
    records["sm_121"][unequal]["bad_blocks"] = [0]
    records["sm_121"][unequal]["checks"]["local_ratio"] = "failed"
    assert select_inventory(records)["decision"] == "1:1-only"
    records["sm_89"][unequal]["errors"] = ["cross-opcode RAW edge"]
    blocked = select_inventory(records)
    assert blocked["decision"] == "stop"
    assert "mode" not in blocked
    records["sm_89"][unequal]["errors"] = []
    records["sm_89"][balanced]["bad_blocks"] = [1]
    records["sm_89"][balanced]["checks"]["local_ratio"] = "failed"
    assert select_inventory(records)["decision"] == "stop"
    records["sm_121"].pop(unequal)
    with pytest.raises(ValueError, match="complete"):
        select_inventory(records)


def test_static_selection_stops_for_pure_or_unverifiable_even_after_an_unequal_flag():
    variants = static_matrix()
    records = {
        arch: {
            name: {
                "ratio": spec["ratio"],
                "errors": [],
                "bad_blocks": [],
                "checks": dict.fromkeys(CHECKS, "passed"),
            }
            for name, spec in variants.items()
        }
        for arch in ("sm_89", "sm_121")
    }
    unequal = records["sm_121"]["mix_ffma_lop3_r13_c4_b256"]
    unequal["bad_blocks"] = [1]
    unequal["checks"]["local_ratio"] = "failed"
    pure = records["sm_89"]["mix_ffma_r1_c1_b256"]
    pure["bad_blocks"] = [1]
    assert select_inventory(records)["decision"] == "stop"
    pure["bad_blocks"] = []
    pure["checks"] = {"terminal": "unverified"}
    assert select_inventory(records)["decision"] == "stop"


def synthetic_body(*, call=False):
    rows = terminal_rows()
    prelude, tail = rows[:5], rows[7:]
    body = [instruction(0x50 + 16 * i, "FADD", "R4, R4, R41") for i in range(8)]
    pc = 0xD0
    body += [
        instruction(pc, "IADD3", "R42, R42, -0x1, RZ"),
        instruction(pc + 16, "ISETP.LT.AND", "P0, PT, RZ, R42, PT"),
    ]
    if call:
        body += [
            instruction(pc + 32, "CALL.REL.NOINC", f"{pc + 64:#x}", "@!P0"),
            instruction(pc + 48, "BRA", "0x50"),
        ]
    else:
        body.append(instruction(pc + 32, "BRA", "0x50", "@P0"))
    shift = body[-1].pc + 16 - tail[0].pc
    shifted = [
        replace(
            r,
            pc=r.pc + shift,
            args=f"{int(r.args, 16) + shift:#x}" if r.op == "BRA" else r.args,
        )
        for r in tail
    ]
    return prelude + body + shifted


def printable(rows, resources):
    body = "\n".join(
        f"/*{r.pc:04x}*/ {r.pred} {r.op} {r.args} ; /* 0x1234 */\n/* 0x5678 */" for r in rows
    )
    return f"Function synthetic:\n  {resources}\n\tFunction : synthetic\n{body}\n"


def inspect_fixture(rows, arch, resources="REG:40 STACK:0 LOCAL:0"):
    parsed, usage, malformed = parse(printable(rows, resources))
    assert not malformed
    spec = {"opcodes": ["FADD"], "ratio": [1], "body": 8, "chains": 1, "recipe": [("FADD", 0)] * 8}
    return inspect_body(
        parsed["synthetic"],
        usage["synthetic"],
        spec,
        arch,
        {"salt": "c[0x0][0x174]", "threshold": "c[0x0][0x178]"},
    )


@pytest.mark.parametrize(("arch", "call"), [("sm_89", True), ("sm_121", False)])
def test_handwritten_disassembly_checks_every_requirement(arch, call):
    result = inspect_fixture(synthetic_body(call=call), arch)
    assert not result["errors"]
    assert result["checks"]["terminal_pair"] == "unverified"
    assert all(
        value == "passed" for key, value in result["checks"].items() if key != "terminal_pair"
    )


def test_disassembly_preserves_separate_errors_and_unverified_checks():
    rows = synthetic_body(call=True)
    call_index = next(i for i, r in enumerate(rows) if r.op.startswith("CALL"))
    rows[call_index] = replace(rows[call_index], pred="@P0")
    rows[7] = replace(rows[7], args="R4, R4, RZ")
    result = inspect_fixture(rows, "sm_121", resources="REG:40 STACK:16 LOCAL:4")
    assert len(result["errors"]) >= 4
    assert result["checks"]["counts"] == "passed"
    assert result["checks"]["operands"] == "unverified"
    assert result["checks"]["terminal"] == "unverified"


def test_missing_back_edge_does_not_admit_other_checks():
    rows = synthetic_body()
    index = next(i for i, r in enumerate(rows) if r.op == "BRA")
    rows[index] = replace(rows[index], args=f"{rows[index].pc + 16:#x}")
    result = inspect_fixture(rows, "sm_121")
    assert "not exactly one loop back edge" in result["errors"]
    assert result["checks"]["resources"] == "passed"
    assert result["checks"]["raw"] == "unverified"


def test_public_parameter_layout_requires_both_distinct_32_bit_ordinals():
    fake = """  2 100 17c 0 4 PROGBITS 42 0 d3 .nv.constant0.synthetic

.nv.info.synthetic
    Attribute: EIATTR_CBANK_PARAM_SIZE
    Format: EIFMT_HVAL
    Value: 0x1c
    Value: Index : 0x0 Ordinal : 0x0 Offset : 0x0 Size : 0x8
    Value: Index : 0x0 Ordinal : 0x1 Offset : 0x8 Size : 0x8
    Value: Index : 0x0 Ordinal : 0x2 Offset : 0x10 Size : 0x4
    Value: Index : 0x0 Ordinal : 0x3 Offset : 0x14 Size : 0x4
    Value: Index : 0x0 Ordinal : 0x4 Offset : 0x18 Size : 0x4
"""
    assert parameter_locations(fake) == {
        "synthetic": {"salt": "c[0x0][0x174]", "threshold": "c[0x0][0x178]"},
    }
    assert not parameter_locations(fake.replace("Offset : 0x18", "Offset : 0x14"))


def test_mismatching_terminal_bodies_fail_both_variants():
    variants = {"point_b256": {"body": 256}, "point_b512": {"body": 512}}
    before = terminal(terminal_rows())
    results = {
        name: {"errors": [], "checks": {"terminal_pair": "unverified"}, "terminal": before.copy()}
        for name in variants
    }
    validate_pair_terminals(variants, results)
    assert all(row["checks"]["terminal_pair"] == "passed" for row in results.values())
    results["point_b512"]["terminal"]["fold"] = ["MOV"]
    validate_pair_terminals(variants, results)
    assert all(row["checks"]["terminal_pair"] == "failed" for row in results.values())
