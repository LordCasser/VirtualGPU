"""Restore the registered pre-correction byte count on one modeled operand load."""

import json
from copy import deepcopy
from pathlib import Path

from validation.holdout import sha256

OPERAND_LOADS = {"gemm": "smem_load_AB", "attention": "smem_load_QKV"}
FRONTENDS = {"gemm": "triton", "attention": "triton-aot"}
DIAGNOSTICS = ("ptx_ldmatrix_bytes_per_cta", "ttgir_tile_bytes_per_cta")
U64_MAX = (1 << 64) - 1


def transform_sha256():
    return sha256(Path(__file__).read_bytes())


def canonical_ir(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def unsigned_bytes(op, field):
    value = op.get(field)
    if type(value) is not int or not 0 <= value <= U64_MAX:
        raise ValueError(f"{op['op_id']}: missing or invalid {field}")
    return value


def restore_operand_bytes(ir, family):
    operand_id = OPERAND_LOADS.get(family)
    metadata = ir["metadata"]
    if (
        operand_id is None
        or metadata["frontend"] != FRONTENDS[family]
        or metadata["target_vendor"] != "nvidia"
        or metadata["target_arch"] not in ("sm_89", "sm_121")
    ):
        raise ValueError("The registered comparison requires an NVIDIA Triton workload IR")

    result = deepcopy(ir)
    ops = [
        (phase, op)
        for phase in ("prologue", "pipeline_loop", "epilogue")
        for op in result["body"][phase]["ops"]
        if op["kind"] == "smem_load"
    ]
    if len(ops) != 1 or ops[0][0] != "pipeline_loop" or ops[0][1]["op_id"] != operand_id:
        raise ValueError(
            "The registered comparison requires exactly one modeled operand shared load"
        )
    _, op = ops[0]
    total = unsigned_bytes(op, "bytes_per_cta")
    ptx, tile = (unsigned_bytes(op, field) for field in DIAGNOSTICS)
    if ptx > total or (ptx == 0 and tile > total):
        raise ValueError(f"{operand_id}: diagnostics exceed the charged shared bytes")
    old = total - ptx + tile if ptx else total
    if old > U64_MAX:
        raise ValueError(f"{operand_id}: restored shared bytes exceed u64")
    op["bytes_per_cta"] = old
    changes = [] if old == total else [{"op_id": operand_id, "before": total, "after": old}]
    return result, {
        "original_ir_sha256": sha256(canonical_ir(ir)),
        "legacy_ir_sha256": sha256(canonical_ir(result)),
        "modified_ops": changes,
    }
