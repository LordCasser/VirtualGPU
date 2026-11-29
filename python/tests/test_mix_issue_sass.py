"""Synthetic proof and selection checks. No compiled fixtures or device required."""

import hashlib
import json
from collections import Counter
from dataclasses import replace

import pytest

from microbench.mix_issue_kernel import emit_kernel, pack_warp_inputs
from microbench.mix_issue_sass import (
    CHECKS,
    ROTATION_PTX,
    Insn,
    branch_target,
    check_matrix,
    condition_matches,
    inspect_body,
    parameter_locations,
    parse,
    prove_chains,
    prove_local_ratio,
    prove_terminal,
    select_inventory,
    source_rotation_sites,
    validate_pair_terminals,
)
from microbench.mix_issue_semantics import LOADS, STORES, effect
from microbench.mix_issue_static import generate, static_matrix
from microbench.mix_issue_terminal import chain_order, prove_entry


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


PARAMS = {
    "sm_89": {
        "input": ("c[0x0][0x160]", "c[0x0][0x164]"),
        "output": ("c[0x0][0x168]", "c[0x0][0x16c]"),
        "trip": "c[0x0][0x170]",
    },
    "sm_121": {
        "input": ("c[0x0][0x380]", "c[0x0][0x384]"),
        "output": ("c[0x0][0x388]", "c[0x0][0x38c]"),
        "trip": "c[0x0][0x390]",
    },
}


def terminal_rows(
    arch="sm_89", *, swapped=False, convergence=False, copy_op=None, call=False, rotations=1
):
    modern = arch == "sm_121"
    input_slot = PARAMS[arch]["input"][0]
    output_slot = PARAMS[arch]["output"][0]
    descriptor = "desc[UR6]" if modern else ""
    rows = []

    def append(op, operand="", pred=""):
        rows.append(instruction(len(rows) * 16, op, operand, pred))
        return rows[-1].pc

    append("S2R", "R60, SR_TID.X")
    append("LDC.64" if modern else "ULDC.64", f"{'R46' if modern else 'UR46'}, {input_slot}")
    append("IMAD.WIDE.U32", f"R46, R60, 0x30, {'R46' if modern else 'UR46'}")
    append("LDG.E.64", f"R2, {descriptor}[R46.64+0x28]")
    append("LDG.E", f"R4, {descriptor}[R46.64]")
    append("MOV", f"R42, {PARAMS[arch]['trip']}")
    append("BAR.SYNC.DEFER_BLOCKING", "0x0")
    append("CS2R", "R10, SR_CLOCKLO")
    append("CS2R", "R12, SR_GLOBALTIMERLO")
    start = len(rows) * 16
    for _ in range(8):
        append("FADD", "R4, R4, R60")
    append("IADD3", "R42, R42, -0x1, RZ")
    append("ISETP.LT.AND", "P0, PT, RZ, R42, PT")
    if call:
        append("CALL.REL.NOINC", f"{(len(rows) + 2) * 16:#x}", "@!P0")
    back = append("BRA", f"{start:#x}", "" if call else "@P0")
    for _ in range(rotations):
        append("SHF.L.W.U32.HI", "R8, R2, 0x5, R2")
    append("LOP3.LUT", "R8, R8, R4, RZ, 0x3c, !PT")
    append(
        "ISETP.GT.U32.AND" if swapped else "ISETP.LT.U32.AND",
        "P2, PT, R3, R8, PT" if swapped else "P2, PT, R8, R3, PT",
    )
    if convergence:
        setup = append("BSSY.RECONVERGENT", "B0, 0x0") // 16
    split = append("BRA", f"{(len(rows) + 5) * 16:#x}", "@P2")
    append("CS2R", "R16, SR_GLOBALTIMERLO")
    append("CS2R", "R18, SR_CLOCKLO")
    append("MOV", "R20, 0x0")
    append("BRA", f"{(len(rows) + 4) * 16:#x}")
    append("CS2R", "R16, SR_GLOBALTIMERLO")
    append("CS2R", "R18, SR_CLOCKLO")
    append("MOV", "R20, 0x1")
    if convergence:
        here = append("BSYNC.RECONVERGENT", "B0")
        rows[setup] = replace(rows[setup], args=f"B0, {here:#x}")
    copy_op = copy_op or ("LDC.64" if modern else "ULDC.64")
    pair = "R40" if copy_op == "LDC.64" else "UR40"
    append(copy_op, f"{pair}, {output_slot}")
    append("IMAD.WIDE.U32", f"R40, R60, 0x30, {pair}")
    append("S2R", "R22, SR_VIRTUALSMID" if modern else "R22, SR_SMID")
    append("STG.E.64", f"{descriptor}[R40.64], R10")
    for offset, reg in [(8, 18), (16, 12), (24, 16)]:
        append("STG.E.64", f"{descriptor}[R40.64+{offset:#x}], R{reg}")
    for offset, reg in [(32, 22), (36, 8), (40, 20)]:
        append("STG.E", f"{descriptor}[R40.64+{offset:#x}], R{reg}")
    append("EXIT")
    return rows, start, rows[back // 16], split


def terminal(fixture, arch="sm_89"):
    rows, start, back, _ = fixture
    return prove_terminal(
        rows,
        start,
        back,
        {"R4": "chain:0"},
        {"R4", "R42"},
        PARAMS[arch],
        [{"opcode": "FADD", "initial": "R4", "final": "R4"}],
        ["FADD"],
        "R42",
    )


@pytest.mark.parametrize(
    "arch,copy", [("sm_89", "ULDC.64"), ("sm_121", "LDC.64"), ("sm_121", "LDCU.64")]
)
@pytest.mark.parametrize("swapped", [False, True])
def test_terminal_semantic_forms_preserve_control_and_values(arch, copy, swapped):
    proof = terminal(terminal_rows(arch, swapped=swapped, convergence=True, copy_op=copy), arch)
    assert not set(proof["taken_markers"]) & set(proof["fallthrough_markers"])
    assert proof["native_taken_tag"] == 1
    assert proof["convergence"] is True


def test_all_lanes_in_a_warp_receive_the_same_distinct_input_fields():
    records = (range(12), range(12, 24))
    data = pack_warp_inputs(records)
    assert len(data) == 64 * 48
    for warp, words in enumerate(records):
        for lane in range(32):
            left = (warp * 32 + lane) * 48
            assert (
                tuple(
                    int.from_bytes(data[left + off : left + off + 4], "little") for off in (40, 44)
                )
                == tuple(words)[-2:]
            )


@pytest.mark.parametrize("arch", ["sm_89", "sm_121"])
@pytest.mark.parametrize(
    "match,updates,reason",
    [
        ("R8, R8, R4", {"args": "R8, R8, R4, RZ, 0xf0, !PT"}, "omits, cancels"),
        ("R8, R8, R4", {"args": "R8, R8, R4, R4, 0x96, !PT"}, "omits, cancels"),
        ("R8, R8, R4", {"args": "R8, R8, R4, 0xffffffff, 0x96, !PT"}, "omits, cancels"),
        ("R8, R8, R4", {"pred": "@P5"}, "predicated"),
        ("P2, PT, R8", {"args": "P2, PT, R8, c[0x0][0x178], PT"}, "independent same-record"),
        ("P2, PT, R8", {"op": "ISETP.LE.U32.AND"}, "independent same-record"),
        ("+0x28]", {"args": "R2, [R46.64+0x24]"}, "terminal rotate"),
        ("B0, 0x", {"args": "B0, 0x20"}, "wrong convergence"),
        ("R40.64+0x18", {"args": "[R40.64+0x10], R16"}, "overlapping output"),
        ("R40.64+0x18", {"args": "[R40.64+0x18], R12"}, "stored offsets or values"),
        ("R40.64+0x18", {"args": "[R46.64+0x18], R16"}, "output parameter"),
        ("R20, 0x0", {"args": "R20, 0x1"}, "stored offsets or values"),
    ],
)
def test_terminal_mutation_rejects_unproved_behavior(arch, match, updates, reason):
    fixture = terminal_rows(arch, convergence=True)
    rows = fixture[0]
    idx = next(i for i, row in enumerate(rows) if match in row.args)
    rows[idx] = replace(rows[idx], **updates)
    with pytest.raises(ValueError, match=reason):
        terminal(fixture, arch)


@pytest.mark.parametrize("arch", ["sm_89", "sm_121"])
def test_moving_clock_before_split_or_merging_both_markers_is_rejected(arch):
    fixture = terminal_rows(arch)
    rows, _, _, split = fixture
    prefix = split // 16 - 2
    old = rows[prefix]
    rows[prefix] = replace(old, op="CS2R", args="R16, SR_GLOBALTIMERLO")
    with pytest.raises(ValueError, match="before the real terminal"):
        terminal(fixture, arch)
    rows[prefix] = old
    first = split // 16 + 1
    rows[first] = instruction(rows[first].pc, "MOV", "R20, 0x0")
    rows[first + 1] = instruction(rows[first + 1].pc, "BRA", rows[split // 16].args)
    rows[first + 6] = replace(rows[first + 6], op="NOP", args="")
    with pytest.raises(ValueError, match="share a native end marker|stored offsets or values"):
        terminal(fixture, arch)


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
    return terminal_rows("sm_89" if call else "sm_121", call=call)[0]


def printable(rows, resources):
    body = "\n".join(
        f"/*{r.pc:04x}*/ {r.pred} {r.op} {r.args} ; /* 0x0000000000001234 */\n/* 0x0000000000005678 */"
        for r in rows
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
        PARAMS["sm_89" if any(row.op.startswith("CALL") for row in rows) else arch],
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
    payload_index = next(i for i, r in enumerate(rows) if r.op == "FADD")
    rows[payload_index] = replace(rows[payload_index], args="R4, R4, RZ")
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


def test_public_parameter_layout_binds_both_pointer_ordinals():
    fake = """  2 100 174 0 4 PROGBITS 42 0 d3 .nv.constant0.synthetic

.nv.info.synthetic
    Attribute: EIATTR_CBANK_PARAM_SIZE
    Format: EIFMT_HVAL
    Value: 0x14
    Value: Index : 0x0 Ordinal : 0x0 Offset : 0x0 Size : 0x8
    Value: Index : 0x0 Ordinal : 0x1 Offset : 0x8 Size : 0x8
    Value: Index : 0x0 Ordinal : 0x2 Offset : 0x10 Size : 0x4
"""
    assert parameter_locations(fake) == {
        "synthetic": PARAMS["sm_89"],
    }
    assert not parameter_locations(fake.replace("Offset : 0x8", "Offset : 0x0"))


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


@pytest.mark.parametrize("arch", ["sm_89", "sm_121"])
@pytest.mark.parametrize("swapped", [False, True])
def test_inverse_unsigned_compare_retains_registered_tag(arch, swapped):
    fixture = terminal_rows(arch, swapped=swapped)
    rows, _, _, split = fixture
    cmp_idx = split // 16 - 1
    rows[cmp_idx] = replace(rows[cmp_idx], op="ISETP.LE.U32.AND" if swapped else "ISETP.GE.U32.AND")
    rows[split // 16] = replace(rows[split // 16], pred="@!P2")
    assert terminal(fixture, arch)["native_taken_tag"] == 1


@pytest.mark.parametrize("arch", ["sm_89", "sm_121"])
@pytest.mark.parametrize(
    "original,replacement,reason",
    [
        ("BAR.SYNC.DEFER_BLOCKING", ("MOV", "R3, 0x2"), "start markers"),
        ("R42, c", ("MOV", "R42, 0x2"), "trip-count parameter"),
        ("BAR.SYNC.DEFER_BLOCKING", ("STG.E", "[R46.64], R2"), "unsupported entry"),
        ("R20, 0x0", ("MOV", "R17, 0x0"), "stored offsets or values"),
        ("BSYNC.RECONVERGENT", ("BSYNC", "B1"), "wrong convergence"),
        ("R20, 0x0", ("BSYNC", "B0"), "premature synchronization"),
        ("P2, PT, R8", ("ISETP.LT.AND", "P2, PT, R8, R3, PT"), "unsupported instruction form"),
    ],
)
def test_terminal_additional_storage_and_predicate_failures(arch, original, replacement, reason):
    fixture = terminal_rows(arch, convergence=True)
    rows = fixture[0]
    i = next(i for i, row in enumerate(rows) if original == row.op or row.args.startswith(original))
    rows[i] = replace(rows[i], op=replacement[0], args=replacement[1])
    with pytest.raises(ValueError, match=reason):
        terminal(fixture, arch)


@pytest.mark.parametrize("arch", ["sm_89", "sm_121"])
def test_threshold_clobbered_after_load_does_not_pass(arch):
    fixture = terminal_rows(arch)
    rows = fixture[0]
    seed = next(i for i, row in enumerate(rows) if row.op == "LDG.E")
    rows[seed] = replace(rows[seed], op="LDG.E.64", args=rows[seed].args.replace("R4,", "R3,"))
    with pytest.raises(ValueError, match="unverified source-order|independent same-record"):
        terminal(fixture, arch)


@pytest.mark.parametrize("arch", ["sm_89", "sm_121"])
def test_chain_order_uses_seed_ids_instead_of_native_schedule_order(arch):
    rows, start, _, _ = terminal_rows(arch)
    prelude = [row for row in rows if row.pc < start]
    before_sync = next(i for i, row in enumerate(prelude) if row.op.startswith("BAR.SYNC"))
    prelude.insert(before_sync, instruction(0, "LOP3.LUT", "R5, R4, 0x1, RZ, 0x3c, !PT"))
    state, _, _ = prove_entry(prelude, PARAMS[arch])
    chains = [
        {"opcode": "FADD", "initial": "R5", "final": "R5"},
        {"opcode": "FADD", "initial": "R4", "final": "R4"},
    ]
    finals = {"R5": "native-first", "R4": "native-second"}
    assert chain_order(state, finals, chains, ["FADD"])[0] == ("native-second", "native-first")
    prelude[before_sync] = replace(prelude[before_sync], args="R5, R4, 0x2, RZ, 0x3c, !PT")
    state, _, _ = prove_entry(prelude, PARAMS[arch])
    with pytest.raises(ValueError, match="registered contiguous"):
        chain_order(state, finals, chains, ["FADD"])


@pytest.mark.parametrize("arch", ["sm_89", "sm_121"])
def test_loading_threshold_after_first_start_marker_is_rejected(arch):
    fixture = terminal_rows(arch)
    rows = fixture[0]
    load = next(i for i, row in enumerate(rows) if row.op == "LDG.E.64")
    clock = next(i for i, row in enumerate(rows) if row.op == "CS2R")
    late, moved = rows[load], rows[clock]
    rows[load] = instruction(late.pc, "NOP", "")
    rows[clock] = replace(late, pc=moved.pc)
    rows.insert(clock, moved)
    with pytest.raises(ValueError, match="unsupported entry instruction"):
        terminal(fixture, arch)


@pytest.mark.parametrize("arch", ["sm_89", "sm_121"])
@pytest.mark.parametrize(
    "opcode,shift",
    [
        ("SHF.L.W.U32.HI", "0x5"),
        ("SHF.R.W.U32", "0x1b"),
    ],
)
def test_registered_rotation_native_forms(arch, opcode, shift):
    fixture = terminal_rows(arch)
    rows = fixture[0]
    i = next(i for i, row in enumerate(rows) if row.op.startswith("SHF."))
    rows[i] = replace(rows[i], op=opcode, args=f"R8, R2, {shift}, R2")
    (decoded,) = terminal(fixture, arch)["rotations"]
    assert decoded == {"pc": f"{rows[i].pc:04x}", "opcode": opcode, "shift": shift}


@pytest.mark.parametrize(
    "opcode,operands,predicate",
    [
        ("SHF.L.W.U32", "R8, R2, 0x5, R2", ""),
        ("SHF.R.W.U32.HI", "R8, R2, 0x1b, R2", ""),
        ("SHF.R.W.U32", "R8, R2, 0x5, R2", ""),
        ("SHF.L.W.U32.HI", "R8, R2, 0x1b, R2", ""),
        ("SHF.L.W.U32.HI", "R8, R2, 0x6, R2", ""),
        ("SHF.L.W.U32.HI", "R8, R2, 0x100000005, R2", ""),
        ("SHF.L.W.U32.HI", "R8, R2, 0x5, R3", ""),
        ("SHF.L.W.U32.HI", "R8, 0x2, 0x5, 0x2", ""),
        ("SHF.L.W.U32.EXTRA", "R8, R2, 0x5, R2", ""),
        ("SHF.L.W.S32.HI", "R8, R2, 0x5, R2", ""),
        ("SHF.L.W.U64", "R8, R2, 0x5, R2", ""),
        ("SHF.L.W.U32.HI", "R8, R2, 0x5, R2", "@P4"),
    ],
)
def test_unproved_rotation_native_forms_fail(opcode, operands, predicate):
    fixture = terminal_rows()
    rows = fixture[0]
    i = next(i for i, row in enumerate(rows) if row.op.startswith("SHF."))
    rows[i] = replace(rows[i], op=opcode, args=operands, pred=predicate)
    with pytest.raises(ValueError, match="unsupported instruction form|predicated write"):
        terminal(fixture)


@pytest.mark.parametrize(
    "rotations,message", [(0, "fold LUT"), (2, "precisely one rotate/XOR step per chain")]
)
def test_missing_or_redundant_rotation_fails(rotations, message):
    with pytest.raises(ValueError, match=message):
        terminal(terminal_rows(rotations=rotations))


def test_bound_source_rotation_sites_and_rehashed_source_mutation(tmp_path):
    bundle = tmp_path / "bundle"
    generate(bundle)
    source_file = bundle / "mix_issue.cu"
    original = source_file.read_bytes()
    variants = static_matrix()
    sites = source_rotation_sites(original, variants)
    source_lines = original.decode().splitlines()
    for name, lines in sites.items():
        assert len(lines) == variants[name]["chains"]
        assert all(ROTATION_PTX in source_lines[line - 1] for line in lines)
        first = max(i for i in range(lines[0]) if 'extern "C"' in source_lines[i])
        assert name in source_lines[first]
    receipt_path = tmp_path / "uncompiled-receipt.json"
    assert check_matrix(bundle, receipt_path) == 1
    receipt = json.loads(receipt_path.read_text())
    assert receipt["decision"] == "stop"
    assert receipt["source_sha256"] == hashlib.sha256(original).hexdigest()
    assert receipt["rotation_ptx"] == ROTATION_PTX
    changed = original.replace(ROTATION_PTX.encode(), b"shf.l.wrap.b32 hash, hash, hash, 6;", 1)
    source_file.write_bytes(changed)
    matrix_path = bundle / "matrix.json"
    matrix = json.loads(matrix_path.read_text())
    matrix["source_sha256"] = hashlib.sha256(changed).hexdigest()
    matrix_path.write_text(json.dumps(matrix))
    result = tmp_path / "receipt.json"
    with pytest.raises(
        ValueError, match="source differs from the registered generated kernel bytes"
    ):
        check_matrix(bundle, result)
    assert not result.exists()


@pytest.mark.parametrize("opcode,words", sorted(LOADS.items()))
def test_exact_global_load_variants_keep_descriptor_address_and_register_width(opcode, words):
    row = instruction(0, opcode, "R2, desc[UR6][R46.64+0x28]")
    decoded = effect(row)
    assert decoded.kind == "load"
    assert decoded.reads == ("R46", "R47", "UR6")
    assert decoded.writes == tuple(f"R{i + 2}" for i in range(words))


@pytest.mark.parametrize("opcode,words", sorted(STORES.items()))
def test_exact_global_store_variants_keep_descriptor_address_and_register_width(opcode, words):
    row = instruction(0, opcode, "desc[UR6][R46.64+0x28], R2")
    decoded = effect(row)
    assert decoded.kind == "store"
    assert decoded.reads == ("R46", "R47", "UR6", *(f"R{i + 2}" for i in range(words)))
    assert decoded.writes == ()


@pytest.mark.parametrize(
    "opcode,predicate",
    [
        ("LDG.E.U8", ""),
        ("LDG.E.S8", ""),
        ("LDG.E.U16", ""),
        ("LDG.E.S16", ""),
        ("LDG.E.256", ""),
        ("LDG.E.64.STRONG.CTA", ""),
        ("LDG.E.CONSTANT.64", ""),
        ("LDG.E.64.CONSTANT.STRONG.SM", ""),
        ("LDG.E.64.STRONG.SM", "@P0"),
        ("STG.E.64.CONSTANT", ""),
        ("STG.E.U16", ""),
        ("STG.E.STRONG.GPU", "@P0"),
    ],
)
def test_unknown_narrow_or_predicated_global_memory_form_fails(opcode, predicate):
    args = "[R46.64], R2" if opcode.startswith("STG") else "R2, [R46.64]"
    with pytest.raises(ValueError, match="unsupported instruction form|predicated write"):
        effect(instruction(0, opcode, args, predicate))


@pytest.mark.parametrize("arch", ["sm_89", "sm_121"])
def test_qualified_memory_suffixes_are_reported_without_changing_values(arch):
    fixture = terminal_rows(arch)
    rows = fixture[0]
    load = next(i for i, row in enumerate(rows) if row.op == "LDG.E.64")
    write = next(i for i, row in enumerate(rows) if row.op == "STG.E")
    rows[load] = replace(rows[load], op="LDG.E.64.STRONG.SM")
    rows[write] = replace(rows[write], op="STG.E.STRONG.GPU")
    report = terminal(fixture, arch)
    assert "LDG.E.64.STRONG.SM" in {row[2] for row in report["input_loads"]}
    assert all("STG.E.STRONG.GPU" in {row[2] for row in path} for path in report["stores_by_tag"])


@pytest.mark.parametrize(
    "before,after,message",
    [
        ("LDG.E.64", "LDG.E.CONSTANT", "independent same-record"),
        ("LDG.E.64", "LDG.E.128.STRONG.SM", "outside the record"),
        ("STG.E.64", "STG.E.SYS", "stored offsets or values"),
        ("STG.E.64", "STG.E.128", "overlapping output stores"),
    ],
)
def test_wrong_vector_width_cannot_pass_value_proof(before, after, message):
    fixture = terminal_rows("sm_121")
    rows = fixture[0]
    i = next(i for i, row in enumerate(rows) if row.op == before)
    rows[i] = replace(rows[i], op=after)
    with pytest.raises(ValueError, match=message):
        terminal(fixture, "sm_121")


def body_with_backward_epilogue(arch):
    rows, start, back, split = terminal_rows(arch, call=arch == "sm_89")
    branch = split // 16
    upper = branch_target(rows[branch]) // 16
    epilogue = upper * 16
    arm = rows[upper : upper + 3]
    rearranged = rows[:upper] + rows[upper + 3 :] + arm
    upper_pc = (len(rearranged) - len(arm)) * 16
    rearranged[branch] = replace(rows[branch], args=f"{upper_pc:#x}")
    rearranged[upper - 1] = replace(rows[upper - 1], args=f"{epilogue:#x}")
    rearranged.append(instruction(len(rearranged) * 16, "BRA", f"{epilogue:#x}"))
    return (
        [replace(row, pc=i * 16) for i, row in enumerate(rearranged)],
        start,
        back.pc,
        upper_pc,
        epilogue,
    )


@pytest.mark.parametrize("arch", ["sm_89", "sm_121"])
def test_whole_function_accepts_proved_backward_epilogue(arch):
    rows, start, back, _, epilogue = body_with_backward_epilogue(arch)
    result = inspect_fixture(rows, arch)
    assert result["errors"] == []
    assert result["checks"]["loop"] == result["checks"]["terminal"] == "passed"
    assert result["native_loop"][0][0] == f"{start:04x}"
    assert result["native_loop"][-1][0] == f"{back:04x}"
    assert result["terminal"]["post_marker_back_jumps"] == [(rows[-1].pc, epilogue)]


@pytest.mark.parametrize("arch", ["sm_89", "sm_121"])
@pytest.mark.parametrize(
    "mutation", ["early", "conditional", "loop", "pre-loop", "cycle", "uncovered", "inside"]
)
def test_whole_function_rejects_unproved_backward_branch(arch, mutation):
    rows, start, back, upper, epilogue = body_with_backward_epilogue(arch)
    if mutation == "early":
        rows[upper // 16 + 1] = instruction(upper + 16, "BRA", f"{epilogue:#x}")
    elif mutation == "conditional":
        rows[-1] = replace(rows[-1], pred="@P0")
    elif mutation == "loop":
        rows[-1] = replace(rows[-1], args=f"{start:#x}")
    elif mutation == "pre-loop":
        rows[-1] = replace(rows[-1], args="0x0")
    elif mutation == "cycle":
        rows[-1] = replace(rows[-1], args=f"{upper:#x}")
    elif mutation == "uncovered":
        rows.append(instruction(rows[-1].pc + 16, "BRA", f"{epilogue:#x}"))
    elif mutation == "inside":
        rows[back // 16 - 3] = instruction(back - 48, "BRA", f"{start:#x}")
    result = inspect_fixture(rows, arch)
    assert result["errors"]
    assert result["checks"]["terminal"] != "passed"


def test_malformed_ada_back_edge_does_not_look_unconditional_to_call_check():
    rows = synthetic_body(call=True)
    i = next(i for i, row in enumerate(rows) if row.op == "BRA")
    rows[i] = replace(rows[i], args=f"P0, {rows[i].args}")
    result = inspect_fixture(rows, "sm_89")
    assert "unverified loop branch operands" in result["errors"]
    assert result["checks"]["call"] != "passed"


def test_loop_counter_cannot_discard_unmodeled_operands():
    rows = synthetic_body()
    i = next(i for i, row in enumerate(rows) if row.op == "IADD3")
    rows[i] = replace(rows[i], args=f"{rows[i].args}, RZ")
    result = inspect_fixture(rows, "sm_121")
    assert "unverified loop counter and compare" in result["errors"]
    assert result["checks"]["control"] != "passed"
