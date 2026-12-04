"""Compare the registered transform with both pinned pre-correction formulas."""

import inspect
import json
from copy import deepcopy
from hashlib import sha256
from itertools import product
from pathlib import Path

import pytest

from validation.v03_ldmatrix import OPERAND_LOADS, U64_MAX, canonical_ir, restore_operand_bytes

EXAMPLES = Path(__file__).resolve().parents[2] / "schemas/examples"
# Source provenance verified offline. The runtime check pins only the function below.
LEGACY_COMMIT = "120724401a721cc5fe4f1b090278e98029e07aa6"
LEGACY_SOURCE_SHA256 = {
    "triton_gemm.py": "e7b30ed62fb04add612e08defb18acdbc4ff13b20cf269972c25b3d190d1449b",
    "triton_attention.py": "773420a13c53439c767968e6473deec87100bbf9b3f5cc6c09139d20c5d1d86f",
}
LEGACY_FORMULA_SHA256 = "e03384d91d56e9571078c37b07e6821bb6d8b6678c5923732644240144edbf3e"


def legacy_operand_bytes(ttgir, tile, shared):
    return (ttgir or tile) + shared


def test_legacy_operand_formula_source_is_pinned():
    # Hash the full inspect block, including its terminal LF, as UTF-8.
    source = inspect.getsource(legacy_operand_bytes).replace("\r\n", "\n").replace("\r", "\n")
    assert sha256(source.encode("utf-8")).hexdigest() == LEGACY_FORMULA_SHA256


def fixture(family, arch, stage, causal, ttgir, tile, ptx, shared):
    name = "gemm_sm89.json" if family == "gemm" else "flash_attention_causal_gqa_sm89.json"
    ir = json.loads((EXAMPLES / name).read_bytes())
    frontend = "triton" if family == "gemm" else "triton-aot"
    ir["metadata"].update(frontend=frontend, target_arch=arch)
    ir["metadata"]["config"] = {"causal": causal, "num_stages": stage}
    ops = ir["body"]["pipeline_loop"]["ops"]
    (op,) = [op for op in ops if op["kind"] == "smem_load"]
    op.update(
        op_id=OPERAND_LOADS[family],
        bytes_per_cta=(ptx or ttgir or tile) + shared,
        ptx_ldmatrix_bytes_per_cta=ptx,
        ttgir_tile_bytes_per_cta=ttgir or tile,
    )
    return ir, op


@pytest.mark.parametrize(
    ("family", "arch", "stage", "causal", "ttgir", "ptx", "shared"),
    list(
        product(
            ("gemm", "attention"),
            ("sm_89", "sm_121"),
            (1, 2, 3, 4),
            (False, True),
            (0, 128),
            (0, 384),
            (0, 32),
        )
    ),
)
def test_restore_matches_pinned_frontend_accounting(
    family, arch, stage, causal, ttgir, ptx, shared
):
    tile = 256
    ir, op = fixture(family, arch, stage, causal, ttgir, tile, ptx, shared)
    current = canonical_ir(ir)
    result, receipt = restore_operand_bytes(ir, family)
    expected = deepcopy(ir)
    operand = next(
        row for row in expected["body"]["pipeline_loop"]["ops"] if row["op_id"] == op["op_id"]
    )
    operand["bytes_per_cta"] = legacy_operand_bytes(ttgir, tile, shared)
    assert canonical_ir(ir) == current
    assert canonical_ir(result) == canonical_ir(expected)
    assert len(receipt["modified_ops"]) == int(operand["bytes_per_cta"] != op["bytes_per_cta"])


@pytest.mark.parametrize(
    "mutation", ("missing", "partial", "negative", "bad-total", "overflow", "unknown", "ambiguous")
)
def test_invalid_or_ambiguous_operand_load_is_rejected(mutation):
    ir, op = fixture("gemm", "sm_89", 2, False, 256, 512, 1024, 128)
    if mutation == "missing":
        op.pop("ptx_ldmatrix_bytes_per_cta")
        op.pop("ttgir_tile_bytes_per_cta")
    if mutation == "partial":
        op.pop("ptx_ldmatrix_bytes_per_cta")
    if mutation == "negative":
        op["bytes_per_cta"] = -1
    if mutation == "bad-total":
        op["bytes_per_cta"] = 1
    if mutation == "overflow":
        op["bytes_per_cta"] = U64_MAX
        op["ttgir_tile_bytes_per_cta"] = op["ptx_ldmatrix_bytes_per_cta"] + 1
    if mutation == "unknown":
        op["op_id"] = "other_shared_load"
    if mutation == "ambiguous":
        ir["body"]["pipeline_loop"]["ops"].append(deepcopy(op))
    with pytest.raises(ValueError):
        restore_operand_bytes(ir, "gemm")


def test_other_frontend_and_extra_prologue_load_are_rejected():
    ir, _ = fixture("gemm", "sm_121", 2, False, 256, 512, 1024, 128)
    wrong_frontend = deepcopy(ir)
    wrong_frontend["metadata"]["frontend"] = "triton-aot"
    with pytest.raises(ValueError, match="NVIDIA Triton workload IR"):
        restore_operand_bytes(wrong_frontend, "gemm")

    ir["body"]["prologue"]["ops"].append({"kind": "smem_load", "op_id": "smem_load_prologue"})
    with pytest.raises(ValueError, match="exactly one"):
        restore_operand_bytes(ir, "gemm")
