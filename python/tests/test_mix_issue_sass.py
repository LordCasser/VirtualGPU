"""Synthetic proof and selection checks. No compiled fixtures or device required."""

from collections import Counter
from dataclasses import replace

import pytest

from microbench.mix_issue_kernel import emit_kernel
from microbench.mix_issue_sass import (
    Insn,
    condition_matches,
    prove_chains,
    prove_local_ratio,
    prove_terminal,
    select_inventory,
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
            name: {"ratio": spec["ratio"], "errors": [], "bad_blocks": []}
            for name, spec in variants.items()
        }
        for arch in ("sm_89", "sm_121")
    }
    unequal = "mix_ffma_lop3_r13_c4_b256"
    balanced = "mix_ffma_lop3_r11_c4_b256"
    assert select_inventory(records)["mode"] == "full"
    records["sm_121"][unequal]["bad_blocks"] = [0]
    assert select_inventory(records)["mode"] == "one_to_one"
    records["sm_89"][unequal]["errors"] = ["cross-opcode RAW edge"]
    blocked = select_inventory(records)
    assert blocked["status"] == "blocked"
    assert "mode" not in blocked
    records["sm_89"][unequal]["errors"] = []
    records["sm_89"][balanced]["bad_blocks"] = [1]
    assert select_inventory(records)["status"] == "blocked"
    records["sm_121"].pop(unequal)
    with pytest.raises(ValueError, match="complete"):
        select_inventory(records)
