#!/usr/bin/env python3
"""Independent stdlib-only checker for v0.3 historical baseline fits.

Strictly stdlib-only: NO numpy, NO imports from solver or baseline modules.
Design principle: validate complete structure and exact types FIRST, then extract,
convert, index, or compute. Training rows, epsilon, and penalty are bound/fixed by
the checker and cannot be overridden by callers. Never use `except Exception` /
`except BaseException`.

Numerical rules (registered in validation/v03-training-execution-amendment.md):
  1. Class A (bit-exact binary64 via struct.pack(">d", x); -0.0 != +0.0):
     exact schema (stage 1 omits `target`; stage 2 requires `target`), exact types
     (floats strictly `type(x) is float` & finite; ints strictly `type(x) is int`;
     strings strictly `type(x) is str`), row count, str-lex order (source, case_id,
     config_id, cache), 9 canonical sources, original_split in {"development", "holdout"},
     GEMM (13-d) / attention (14-d) features, waves, wave_floor_ns, launch_ns, target.
  2. Pre-solve finite & numerical constant-column check:
     validate full row structure/types and target computability; reject any NaN/Inf;
     halt if min(col) == max(col) numerically (+0.0 == -0.0). Reference Decimal solver
     also halts if scale <= 0 (no scale == 0 -> 1 fallback).
  3. Class B (5-part candidate precision requirement, shared epsilon = Decimal("1e-6"),
     evaluated in 50-digit Decimal without binary64 rounding before acceptance):
       (a) |center_off[j] - center_ref[j]| / scale_ref[j] <= 1e-6
       (b) |scale_off[j]  - scale_ref[j]|  / scale_ref[j] <= 1e-6
       (c) |intercept_off - intercept_ref| <= 1e-6
       (d) |w_off[j]      - w_ref[j]|      <= 1e-6
       (e) |pred_off[i]   - pred_ref[i]|   / pred_ref[i]  <= 1e-6
     Candidate fit must have exact keys {"center", "scale", "weights", "intercept"},
     all finite `float` (no int/bool/str/None/10**400), scale > 0.
  4. All Decimal-derived output metrics are serialized as decimal strings (never
     converted to float), guaranteeing canonical JSON (allow_nan=False) for all
     pass and fail results. No "strict error bound"; 80-digit residual is descriptive only.
"""

from __future__ import annotations

import copy
from decimal import Decimal, InvalidOperation, Overflow as DecOverflow, localcontext
import json
import math
import struct
from typing import Any

DECIMAL_PREC = 50
RESIDUAL_PREC = 80
RIDGE_PENALTY = 1.0
RIDGE_PENALTY_STR = "1.0"
CANDIDATE_EPS_DEC = Decimal("1e-6")
CANDIDATE_EPS_STR = "0.000001"

ALLOWED_FAMILIES = frozenset({"gemm", "attention"})
FAMILY_DIM = {"gemm": 13, "attention": 14}
ALLOWED_DIMS = frozenset({13, 14})
ALLOWED_SPLITS = frozenset({"development", "holdout"})
ALLOWED_SOURCES_BY_FAMILY = {
    "gemm": frozenset({
        "rtx4070-m2-development",
        "rtx4070-phase1-workload",
        "gb10-phase2-primary",
        "gb10-phase2-secondary",
        "rtx4070-v02-gemm",
        "gb10-v02-gemm",
    }),
    "attention": frozenset({
        "rtx4070-attention-development",
        "rtx4070-attention-holdout",
        "gb10-v02-attention",
    }),
}
ALL_ALLOWED_SOURCES = ALLOWED_SOURCES_BY_FAMILY["gemm"] | ALLOWED_SOURCES_BY_FAMILY["attention"]

SORT_KEY_FIELDS = ("source", "case_id", "config_id", "cache")
STR_ROW_FIELDS = ("source", "device", "original_split", "case_id", "config_id", "cache")
ROW_KEYS_STAGE1 = frozenset({"source", "device", "original_split", "case_id", "config_id", "cache", "sample_count", "measured_ns", "tile"})
ROW_KEYS_STAGE2 = ROW_KEYS_STAGE1 | {"target"}
TILE_KEYS = frozenset({"values", "wave_floor_ns", "waves", "launch_ns"})
CAND_FIT_KEYS = frozenset({"center", "scale", "weights", "intercept"})


def _is_finite_float(x: Any) -> bool:
    return type(x) is float and math.isfinite(x)


def _is_pos_finite_float(x: Any) -> bool:
    return type(x) is float and math.isfinite(x) and x > 0.0


def _is_pos_int(x: Any) -> bool:
    return type(x) is int and x > 0


def float_bits(x: float) -> bytes:
    if type(x) is not float:
        raise ValueError(f"Expected float, got {type(x).__name__}")
    return struct.pack(">d", x)


def _dec(x: float) -> Decimal:
    return Decimal.from_float(x)


def _dec_str(d: Decimal) -> str:
    return str(d)


def canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def verify_json_float_roundtrip(obj: Any) -> int:
    raw = canonical_json_bytes(obj)
    reloaded = json.loads(raw.decode("utf-8"))
    count = 0

    def walk(a: Any, b: Any, path: str) -> None:
        nonlocal count
        if type(a) is float:
            if type(b) is not float or float_bits(a) != float_bits(b):
                raise ValueError(f"JSON float round-trip bit mismatch at {path}")
            count += 1
        elif isinstance(a, dict):
            if not isinstance(b, dict) or set(a.keys()) != set(b.keys()):
                raise ValueError(f"JSON dict key mismatch at {path}")
            for k in a:
                walk(a[k], b[k], f"{path}.{k}")
        elif isinstance(a, list):
            if not isinstance(b, list) or len(a) != len(b):
                raise ValueError(f"JSON list len mismatch at {path}")
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{i}]")
        else:
            if a != b or type(a) is not type(b):
                raise ValueError(f"JSON scalar mismatch at {path}")

    walk(obj, reloaded, "$")
    return count


# ---------------------------------------------------------------------------
# 1. Pure-stdlib feature builders (GEMM 13-d & Attention 14-d) & target
# ---------------------------------------------------------------------------

def residency(num_warps: int, registers_per_thread: int, shared_bytes: int, specs: dict) -> int:
    threads = num_warps * specs["warp_size"]
    limit = min(
        specs["max_blocks_per_sm"],
        specs["max_threads_per_sm"] // threads,
        specs["max_warps_per_sm"] // num_warps,
    )
    units = specs["register_alloc_unit_regs"]
    if specs["register_alloc_granularity"] == "warp":
        regs = math.ceil(registers_per_thread * specs["warp_size"] / units) * units * num_warps
    else:
        regs = math.ceil(registers_per_thread * threads / units) * units
    if regs:
        limit = min(limit, specs["registers_per_sm"] // regs)
    shared = shared_bytes + specs["reserved_shared_mem_per_cta_bytes"]
    shared_unit = specs["shared_mem_alloc_granularity_bytes"]
    if shared:
        full_shared = math.ceil(shared / shared_unit) * shared_unit
        limit = min(limit, specs["shared_mem_per_sm_bytes"] // full_shared)
    return limit


def gemm_tile_features(shape: list[int], cfg: dict, profile: dict, cache: str) -> dict:
    specs, measured = profile["specs"], profile["measured"]
    mma_shapes = cfg["mma_shapes"]
    rates = measured["compute"]["mma_tflops_per_sm_by_warps"]
    curve = rates.get(f"mma.sync:f16:f16:f32:{mma_shapes[0]}") if len(mma_shapes) == 1 else None
    resident = residency(cfg["num_warps"], cfg["registers_per_thread"], cfg["shared_bytes"], specs)
    capacity = specs["sm_count"] * resident
    if not curve or capacity <= 0:
        raise ValueError("Missing MMA rate or residency")
    m, n, k = shape
    bm, bn, bk = cfg["tile"]
    gm, gn, gk = math.ceil(m / bm), math.ceil(n / bn), math.ceil(k / bk)
    count = gm * gn
    flops = 2 * bm * bn * bk * gk
    requested = 2 * (m * k * gn + k * n * gm + m * n) / count
    waves = math.ceil(count / capacity)
    memory = measured["memory"]
    dram_bw = memory["dram_bw_read_gbps"]["value"] * 1e9
    l2_bw = memory["l2_bw_read_gbps"]["value"] * 1e9
    l2_capacity = specs["l2_size_bytes"]
    fp_rate = specs["sm_count"] * max(row["tflops_per_sm"]["value"] for row in curve) * 1e12
    working_set = 2 * (m * k + k * n + m * n)
    warm = cache == "warm"
    compulsory = max(working_set - l2_capacity, 0) if warm else working_set
    compute_ns = count * flops / fp_rate * 1e9
    l2_ns = count * requested / l2_bw * 1e9
    dram_ns = compulsory / dram_bw * 1e9
    wave_floor_ns = max(compute_ns, l2_ns, dram_ns) / waves
    values = [
        math.log2(flops / 1024), math.log2(requested / 1024),
        math.log2(working_set / l2_capacity), count / (waves * capacity),
        math.log2(capacity / specs["sm_count"]), math.log2(compute_ns / l2_ns),
        math.log2(bm), math.log2(bn), math.log2(bk),
        math.log2(cfg["num_warps"]), math.log2(cfg["num_stages"]), math.log2(cfg["group_m"]),
        float(warm),
    ]
    launch_ns = measured["overhead"]["launch_overhead_us"]["value"] * 1e3
    return {"values": values, "wave_floor_ns": wave_floor_ns, "waves": waves, "launch_ns": launch_ns}


def attention_tile_features(case: dict, cfg: dict, profile: dict, cache: str) -> dict:
    batch = case["batch"]
    query_heads, kv_heads = case["query_heads"], case["kv_heads"]
    seq, dim = case["seq_len"], case["head_dim"]
    bm, bn = cfg["block_m"], cfg["block_n"]
    query_tiles = math.ceil(seq / bm)
    prefixes = [min(seq, (t + 1) * bm) if case["causal"] else seq for t in range(query_tiles)]
    key_tiles = sum(math.ceil(p / bn) for p in prefixes)
    ctas = batch * query_heads * query_tiles
    query_bytes = seq * (4 * dim + 4)
    kv_bytes = 4 * dim * sum(prefixes)
    working_set = batch * (query_heads * query_bytes + kv_heads * seq * 4 * dim)
    flops_per_cta = 4 * bm * bn * dim * key_tiles / query_tiles
    bytes_per_cta = (query_bytes + kv_bytes) / query_tiles

    specs, measured = profile["specs"], profile["measured"]
    mma_shapes = cfg["mma_shapes"]
    rates = measured["compute"]["mma_tflops_per_sm_by_warps"]
    curve = rates.get(f"mma.sync:f16:f16:f32:{mma_shapes[0]}") if len(mma_shapes) == 1 else None
    resident = residency(cfg["num_warps"], cfg["registers_per_thread"], cfg["shared_bytes"], specs)
    if not curve or resident <= 0:
        raise ValueError("Missing FP16 MMA rate or residency")
    flops_rate = specs["sm_count"] * max(row["tflops_per_sm"]["value"] for row in curve) * 1e12
    dram_bw = measured["memory"]["dram_bw_read_gbps"]["value"] * 1e9
    l2_bw = measured["memory"]["l2_bw_read_gbps"]["value"] * 1e9
    launch_ns = measured["overhead"]["launch_overhead_us"]["value"] * 1e3
    capacity = specs["sm_count"] * resident
    waves = math.ceil(ctas / capacity)
    warm = cache == "warm"
    l2_capacity = specs["l2_size_bytes"]
    compulsory = max(working_set - l2_capacity, 0) if warm else working_set
    compute_ns = ctas * flops_per_cta / flops_rate * 1e9
    l2_ns = ctas * bytes_per_cta / l2_bw * 1e9
    dram_ns = compulsory / dram_bw * 1e9
    wave_floor_ns = max(compute_ns, l2_ns, dram_ns) / waves
    values = [
        math.log2(flops_per_cta), math.log2(bytes_per_cta),
        math.log2(working_set / l2_capacity), ctas / (waves * capacity),
        math.log2(resident), math.log2(compute_ns / l2_ns),
        math.log2(bm), math.log2(bn), math.log2(dim),
        math.log2(query_heads / kv_heads), math.log2(cfg["num_warps"]),
        math.log2(cfg["num_stages"]), float(case["causal"]), float(warm),
    ]
    return {"values": values, "wave_floor_ns": wave_floor_ns, "waves": waves, "launch_ns": launch_ns}


def compute_target(measured_ns: float, tile: dict) -> float:
    try:
        wave_ns = (measured_ns - tile["launch_ns"]) / tile["waves"]
        ratio = wave_ns / tile["wave_floor_ns"]
        val = math.log(max(ratio, 1.0))
    except (OverflowError, ZeroDivisionError, ValueError) as exc:
        raise ValueError(f"Target computation overflow/domain error: {exc}") from exc
    if not math.isfinite(val):
        raise ValueError("Computed target is non-finite")
    return val


def predict_ns_f64(tile: dict, fit_params: dict) -> float:
    dot = 0.0
    for x, c, s, w in zip(tile["values"], fit_params["center"], fit_params["scale"], fit_params["weights"]):
        dot += ((x - c) / s) * w
    log_slowdown = max(0.0, fit_params["intercept"] + dot)
    return tile["launch_ns"] + tile["waves"] * tile["wave_floor_ns"] * math.exp(log_slowdown)


def predict_ns_dec(tile: dict, center_d: list[Decimal], scale_d: list[Decimal], intercept_d: Decimal, weights_d: list[Decimal]) -> Decimal:
    dot = Decimal(0)
    for x, c, s, w in zip(tile["values"], center_d, scale_d, weights_d):
        dot += ((_dec(x) - c) / s) * w
    log_slowdown = intercept_d + dot
    if log_slowdown < 0:
        log_slowdown = Decimal(0)
    return _dec(tile["launch_ns"]) + Decimal(tile["waves"]) * _dec(tile["wave_floor_ns"]) * log_slowdown.exp()


# ---------------------------------------------------------------------------
# 2. Strict upfront structure & type validators (NO coercion, NO try-masking)
# ---------------------------------------------------------------------------

def validate_rows_structure(
    rows: Any,
    *,
    label: str,
    family: str | None = None,
    require_target: bool | None = None,
    expected_dim: int | None = None,
    check_target_computable: bool = False,
) -> tuple[list[str], int | None]:
    """Validate full list/row/tile structure and exact types before any computation."""
    errors: list[str] = []
    if family is not None:
        if type(family) is not str:
            return [f"{label}: invalid family type {type(family).__name__}; expected 'gemm' or 'attention'"], None
        if family not in ALLOWED_FAMILIES:
            return [f"{label}: invalid family {family!r}; expected 'gemm' or 'attention'"], None
        expected_dim = FAMILY_DIM[family]
        allowed_sources = ALLOWED_SOURCES_BY_FAMILY[family]
    else:
        allowed_sources = ALL_ALLOWED_SOURCES

    if type(rows) is not list:
        return [f"{label}: expected list of rows, got {type(rows).__name__}"], None
    if len(rows) == 0:
        return [f"{label}: empty row list"], None

    inferred_dim = expected_dim
    for idx, row in enumerate(rows):
        if len(errors) >= 20:
            break
        row_err_start = len(errors)
        if type(row) is not dict:
            errors.append(f"{label}[{idx}]: expected dict, got {type(row).__name__}")
            continue
        rkeys = set(row.keys())
        if require_target is True:
            if rkeys != ROW_KEYS_STAGE2:
                errors.append(f"{label}[{idx}]: exact key set mismatch for stage 2")
                continue
        elif require_target is False:
            if rkeys != ROW_KEYS_STAGE1:
                errors.append(f"{label}[{idx}]: exact key set mismatch for stage 1")
                continue
        else:
            if rkeys not in (ROW_KEYS_STAGE1, ROW_KEYS_STAGE2):
                errors.append(f"{label}[{idx}]: exact key set mismatch")
                continue

        # Strict str checks BEFORE membership/keying/sorting
        str_bad = False
        for sf in STR_ROW_FIELDS:
            if type(row[sf]) is not str:
                errors.append(f"{label}[{idx}].{sf}: expected str, got {type(row[sf]).__name__}")
                str_bad = True
        if not str_bad:
            if row["source"] not in allowed_sources:
                errors.append(f"{label}[{idx}].source: unregistered source {row['source']!r}")
            if row["original_split"] not in ALLOWED_SPLITS:
                errors.append(f"{label}[{idx}].original_split: invalid split {row['original_split']!r}")

        if not _is_pos_int(row["sample_count"]):
            errors.append(f"{label}[{idx}].sample_count: expected positive int")
        if not _is_pos_finite_float(row["measured_ns"]):
            errors.append(f"{label}[{idx}].measured_ns: expected positive finite float")
        if "target" in row and not _is_finite_float(row["target"]):
            errors.append(f"{label}[{idx}].target: expected finite float")

        tile = row["tile"]
        if type(tile) is not dict or set(tile.keys()) != TILE_KEYS:
            errors.append(f"{label}[{idx}].tile: expected dict with exact keys {sorted(TILE_KEYS)}")
            continue
        if not _is_pos_int(tile["waves"]):
            errors.append(f"{label}[{idx}].tile.waves: expected positive int")
        if not _is_finite_float(tile["launch_ns"]):
            errors.append(f"{label}[{idx}].tile.launch_ns: expected finite float")
        if not _is_pos_finite_float(tile["wave_floor_ns"]):
            errors.append(f"{label}[{idx}].tile.wave_floor_ns: expected positive finite float")

        vals = tile["values"]
        if type(vals) is not list:
            errors.append(f"{label}[{idx}].tile.values: expected list, got {type(vals).__name__}")
            continue
        if inferred_dim is None:
            if len(vals) not in ALLOWED_DIMS:
                errors.append(f"{label}[{idx}].tile.values: dim {len(vals)} not in {sorted(ALLOWED_DIMS)}")
                continue
            inferred_dim = len(vals)
        elif len(vals) != inferred_dim:
            errors.append(f"{label}[{idx}].tile.values: dim {len(vals)} != expected {inferred_dim}")
            continue
        for j, v in enumerate(vals):
            if not _is_finite_float(v):
                errors.append(f"{label}[{idx}].tile.values[{j}]: expected finite float")
                if len(errors) >= 20:
                    break

        if check_target_computable and len(errors) == row_err_start:
            try:
                compute_target(row["measured_ns"], tile)
            except ValueError as exc:
                errors.append(f"{label}[{idx}]: {exc}")

    return errors, inferred_dim


def validate_candidate_fit(cand_fit: Any, expected_dim: int) -> list[str]:
    """Validate cand_fit has exact keys {'center','scale','weights','intercept'}, finite floats, scale > 0."""
    if type(cand_fit) is not dict:
        return [f"cand_fit: expected dict, got {type(cand_fit).__name__}"]
    if set(cand_fit.keys()) != CAND_FIT_KEYS:
        return [f"cand_fit: exact key set mismatch; expected {sorted(CAND_FIT_KEYS)}"]
    errors: list[str] = []
    if not _is_finite_float(cand_fit["intercept"]):
        errors.append("cand_fit.intercept: expected finite float")
    for fld in ("center", "scale", "weights"):
        vec = cand_fit[fld]
        if type(vec) is not list or len(vec) != expected_dim:
            errors.append(f"cand_fit.{fld}: expected list of len {expected_dim}")
            continue
        for j, x in enumerate(vec):
            if fld == "scale":
                if not _is_pos_finite_float(x):
                    errors.append(f"cand_fit.scale[{j}]: expected positive finite float")
            else:
                if not _is_finite_float(x):
                    errors.append(f"cand_fit.{fld}[{j}]: expected finite float")
            if len(errors) >= 20:
                break
    return errors


# ---------------------------------------------------------------------------
# 3. Class A: bit-exact binary64 comparator
# ---------------------------------------------------------------------------

def compare_feature_matrices(cand_rows: Any, ref_rows: Any, *, family: Any, require_target: Any) -> dict:
    if type(require_target) is not bool:
        return {"pass": False, "checked_rows": 0, "errors": ["require_target must be bool"]}
    if type(family) is not str:
        return {"pass": False, "checked_rows": 0, "errors": [f"Invalid family type {type(family).__name__}; expected 'gemm' or 'attention'"]}
    if family not in ALLOWED_FAMILIES:
        return {"pass": False, "checked_rows": 0, "errors": [f"Invalid family {family!r}; expected 'gemm' or 'attention'"]}

    cand_errs, _ = validate_rows_structure(
        cand_rows, label="cand_rows", family=family, require_target=require_target, check_target_computable=True
    )
    ref_errs, _ = validate_rows_structure(
        ref_rows, label="ref_rows", family=family, require_target=require_target, check_target_computable=True
    )
    if cand_errs or ref_errs:
        return {"pass": False, "checked_rows": 0, "errors": (cand_errs + ref_errs)[:20]}

    if len(cand_rows) != len(ref_rows):
        return {"pass": False, "checked_rows": 0, "errors": [f"Row count mismatch: {len(cand_rows)} vs {len(ref_rows)}"]}

    errors: list[str] = []
    seen_keys: set[tuple[str, str, str, str]] = set()
    prev_key: tuple[str, str, str, str] | None = None
    for idx, (cr, rr) in enumerate(zip(cand_rows, ref_rows)):
        ck = (cr["source"], cr["case_id"], cr["config_id"], cr["cache"])
        rk = (rr["source"], rr["case_id"], rr["config_id"], rr["cache"])
        if ck in seen_keys:
            errors.append(f"Row {idx}: duplicate key {ck}")
        seen_keys.add(ck)
        if prev_key is not None and ck < prev_key:
            errors.append(f"Row {idx}: out of str-lex order ({ck} < {prev_key})")
        prev_key = ck
        if ck != rk:
            errors.append(f"Row {idx}: key/order mismatch cand={ck} ref={rk}")
            continue
        for fld in ("device", "original_split", "sample_count"):
            if cr[fld] != rr[fld]:
                errors.append(f"Row {idx} {ck}.{fld} mismatch")
        if float_bits(cr["measured_ns"]) != float_bits(rr["measured_ns"]):
            errors.append(f"Row {idx} {ck}.measured_ns bit mismatch")
        ct, rt = cr["tile"], rr["tile"]
        if ct["waves"] != rt["waves"]:
            errors.append(f"Row {idx} {ck}.tile.waves mismatch")
        for fld in ("launch_ns", "wave_floor_ns"):
            if float_bits(ct[fld]) != float_bits(rt[fld]):
                errors.append(f"Row {idx} {ck}.tile.{fld} bit mismatch")
        for j, (a, b) in enumerate(zip(ct["values"], rt["values"])):
            if float_bits(a) != float_bits(b):
                errors.append(f"Row {idx} {ck}.tile.values[{j}] bit mismatch")
        if require_target and float_bits(cr["target"]) != float_bits(rr["target"]):
            errors.append(f"Row {idx} {ck}.target bit mismatch")
        if len(errors) >= 20:
            break

    return {"pass": len(errors) == 0, "checked_rows": len(ref_rows), "errors": errors}


# ---------------------------------------------------------------------------
# 4. Pre-solve finite & numerical constant-column check + 50-digit Decimal solver
# ---------------------------------------------------------------------------

def check_finite_and_non_constant(rows: Any) -> None:
    """Validate full structure/types/finiteness, then halt if min(col) == max(col) (+0 == -0)."""
    errs, dim = validate_rows_structure(rows, label="rows", family=None, require_target=None, check_target_computable=True)
    if errs or dim is None:
        raise ValueError("; ".join(errs) if errs else "Invalid rows")
    const_cols = []
    for j in range(dim):
        col = [r["tile"]["values"][j] for r in rows]
        if min(col) == max(col):
            const_cols.append(j)
    if const_cols:
        raise ValueError(f"Constant feature column(s) detected (numerical min == max): {const_cols}")


def _cholesky_solve_dec(A: list[list[Decimal]], b: list[Decimal]) -> tuple[list[Decimal], list[list[Decimal]]]:
    p = len(A)
    L = [[Decimal(0) for _ in range(p)] for _ in range(p)]
    for i in range(p):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                diag = A[i][i] - s
                if diag <= 0:
                    raise ValueError(f"Non-SPD diagonal at {i}")
                L[i][j] = diag.sqrt()
            else:
                L[i][j] = (A[i][j] - s) / L[j][j]
    u = [Decimal(0) for _ in range(p)]
    for i in range(p):
        u[i] = (b[i] - sum(L[i][k] * u[k] for k in range(i))) / L[i][i]
    w = [Decimal(0) for _ in range(p)]
    for i in range(p - 1, -1, -1):
        w[i] = (u[i] - sum(L[k][i] * w[k] for k in range(i + 1, p))) / L[i][i]
    return w, L


def solve_reference_decimal(rows: Any) -> dict:
    if type(rows) is not list:
        raise ValueError(f"rows: expected list of rows, got {type(rows).__name__}")
    rows_snapshot = copy.deepcopy(rows)
    check_finite_and_non_constant(rows_snapshot)
    try:
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            n, p = len(rows_snapshot), len(rows_snapshot[0]["tile"]["values"])
            dn, dpen = Decimal(n), _dec(RIDGE_PENALTY)
            X = [[_dec(v) for v in r["tile"]["values"]] for r in rows_snapshot]
            y = [_dec(compute_target(r["measured_ns"], r["tile"])) for r in rows_snapshot]

            center = [sum(X[i][j] for i in range(n)) / dn for j in range(p)]
            scale = [(sum((X[i][j] - center[j]) ** 2 for i in range(n)) / dn).sqrt() for j in range(p)]
            bad_scales = [j for j, s in enumerate(scale) if s <= 0]
            if bad_scales:
                raise ValueError(f"Reference Decimal solver encountered scale <= 0 at columns {bad_scales}")
            Z = [[(X[i][j] - center[j]) / scale[j] for j in range(p)] for i in range(n)]
            intercept = sum(y) / dn
            yc = [yi - intercept for yi in y]

            A = [[Decimal(0) for _ in range(p)] for _ in range(p)]
            b = [Decimal(0) for _ in range(p)]
            for j in range(p):
                b[j] = sum(Z[i][j] * yc[i] for i in range(n))
                for k in range(j, p):
                    val = sum(Z[i][j] * Z[i][k] for i in range(n)) + (dpen if j == k else Decimal(0))
                    A[j][k] = A[k][j] = val

            w, L = _cholesky_solve_dec(A, b)
            a_inf = max(sum(abs(A[i][j]) for j in range(p)) for i in range(p))
            inv_cols = []
            for j in range(p):
                ej = [Decimal(1) if i == j else Decimal(0) for i in range(p)]
                u = [Decimal(0) for _ in range(p)]
                for i in range(p):
                    u[i] = (ej[i] - sum(L[i][k] * u[k] for k in range(i))) / L[i][i]
                col = [Decimal(0) for _ in range(p)]
                for i in range(p - 1, -1, -1):
                    col[i] = (u[i] - sum(L[k][i] * col[k] for k in range(i + 1, p))) / L[i][i]
                inv_cols.append(col)
            inv_inf = max(sum(abs(inv_cols[j][i]) for j in range(p)) for i in range(p))
            kappa_inf = a_inf * inv_inf
    except (DecOverflow, InvalidOperation, ZeroDivisionError) as exc:
        raise ValueError(f"Decimal reference solver arithmetic error: {exc}") from exc

    return {
        "center": [_dec_str(c) for c in center],
        "scale": [_dec_str(s) for s in scale],
        "intercept": _dec_str(intercept),
        "weights": [_dec_str(wi) for wi in w],
        "kappa_inf": _dec_str(kappa_inf),
        "penalty": RIDGE_PENALTY,
        "n_rows": n,
        "n_features": p,
        "_dec": {
            "center": center,
            "scale": scale,
            "intercept": intercept,
            "weights": w,
            "kappa_inf": kappa_inf,
            "rows": rows_snapshot,
        },
    }


def exact_equation_residual_l2_approx(cand_fit: dict, ref_rows: list[dict]) -> dict:
    """80-digit Decimal descriptive approximation of ||A_off w_off - b_off||_2 as decimal string."""
    try:
        with localcontext() as ctx:
            ctx.prec = RESIDUAL_PREC
            n, p = len(ref_rows), len(ref_rows[0]["tile"]["values"])
            c_off = [_dec(x) for x in cand_fit["center"]]
            s_off = [_dec(x) for x in cand_fit["scale"]]
            i_off = _dec(cand_fit["intercept"])
            w_off = [_dec(x) for x in cand_fit["weights"]]
            dpen = _dec(RIDGE_PENALTY)
            X = [[_dec(v) for v in r["tile"]["values"]] for r in ref_rows]
            y = [_dec(compute_target(r["measured_ns"], r["tile"])) for r in ref_rows]
            Z = [[(X[i][j] - c_off[j]) / s_off[j] for j in range(p)] for i in range(n)]
            yc = [yi - i_off for yi in y]
            zw_minus_yc = [sum(Z[i][j] * w_off[j] for j in range(p)) - yc[i] for i in range(n)]
            r_vec = [sum(Z[i][j] * zw_minus_yc[i] for i in range(n)) + dpen * w_off[j] for j in range(p)]
            r_l2 = sum(ri * ri for ri in r_vec).sqrt()
    except (DecOverflow, InvalidOperation, ZeroDivisionError, ValueError) as exc:
        return {"l2_residual_80digit_approx": None, "status": f"residual_arithmetic_error: {exc}"}

    return {
        "l2_residual_80digit_approx": _dec_str(r_l2),
        "decimal_precision_digits": RESIDUAL_PREC,
        "note": "Descriptive 80-digit Decimal approximation only; not a hard gate and not a strict error bound.",
    }


# ---------------------------------------------------------------------------
# 5. Class B evaluation: upfront validation + 5-part Decimal check (a-e)
# ---------------------------------------------------------------------------

def evaluate_candidate_fit(cand_fit: Any, ref_fit: dict) -> dict:
    p = ref_fit["n_features"]
    bound_rows = ref_fit["_dec"]["rows"]
    param_errs = validate_candidate_fit(cand_fit, p)
    if param_errs:
        return {
            "pass": False,
            "failed_checks": ["param_validity"],
            "errors": param_errs[:20],
            "epsilon": CANDIDATE_EPS_STR,
            "penalty": RIDGE_PENALTY_STR,
            "metrics_a_to_e": None,
            "descriptive_parameters": {"status": "invalid_input"},
        }

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        dref = ref_fit["_dec"]
        c_ref, s_ref, i_ref, w_ref = dref["center"], dref["scale"], dref["intercept"], dref["weights"]
        c_off = [_dec(x) for x in cand_fit["center"]]
        s_off = [_dec(x) for x in cand_fit["scale"]]
        i_off = _dec(cand_fit["intercept"])
        w_off = [_dec(x) for x in cand_fit["weights"]]

        failed_checks: list[str] = []
        errors: list[str] = []

        # (a) |center_off[j] - center_ref[j]| / scale_ref[j] <= eps
        a_vals = [abs(c_off[j] - c_ref[j]) / s_ref[j] for j in range(p)]
        a_max = max(a_vals)
        if a_max > CANDIDATE_EPS_DEC:
            failed_checks.append("B_a_center")
            errors.append(f"B(a) center max={_dec_str(a_max)} > eps={CANDIDATE_EPS_STR}")

        # (b) |scale_off[j] - scale_ref[j]| / scale_ref[j] <= eps
        b_vals = [abs(s_off[j] - s_ref[j]) / s_ref[j] for j in range(p)]
        b_max = max(b_vals)
        if b_max > CANDIDATE_EPS_DEC:
            failed_checks.append("B_b_scale")
            errors.append(f"B(b) scale max={_dec_str(b_max)} > eps={CANDIDATE_EPS_STR}")

        # (c) |intercept_off - intercept_ref| <= eps
        c_val = abs(i_off - i_ref)
        if c_val > CANDIDATE_EPS_DEC:
            failed_checks.append("B_c_intercept")
            errors.append(f"B(c) intercept={_dec_str(c_val)} > eps={CANDIDATE_EPS_STR}")

        # (d) |w_off[j] - w_ref[j]| <= eps
        d_vals = [abs(w_off[j] - w_ref[j]) for j in range(p)]
        d_max = max(d_vals)
        if d_max > CANDIDATE_EPS_DEC:
            failed_checks.append("B_d_weights")
            errors.append(f"B(d) weights max={_dec_str(d_max)} > eps={CANDIDATE_EPS_STR}")

        # (e) |pred_off[i] - pred_ref[i]| / pred_ref[i] <= eps (50-digit Decimal + binary64 finiteness guard)
        e_max = Decimal(0)
        e_failed = False
        worst_row = None
        for idx, r in enumerate(bound_rows):
            try:
                p_f64 = predict_ns_f64(r["tile"], cand_fit)
            except (OverflowError, ZeroDivisionError, ValueError):
                p_f64 = float("inf")
            if not (math.isfinite(p_f64) and p_f64 > 0.0):
                e_failed = True
                if len(errors) < 20:
                    errors.append(f"B(e) row {idx}: binary64 official predict_ns non-finite or non-positive")
                continue
            try:
                po_d = predict_ns_dec(r["tile"], c_off, s_off, i_off, w_off)
                pr_d = predict_ns_dec(r["tile"], c_ref, s_ref, i_ref, w_ref)
            except (DecOverflow, InvalidOperation, ZeroDivisionError):
                e_failed = True
                if len(errors) < 20:
                    errors.append(f"B(e) row {idx}: Decimal predict_ns overflow or invalid")
                continue
            if not (po_d.is_finite() and po_d > 0 and pr_d.is_finite() and pr_d > 0):
                e_failed = True
                if len(errors) < 20:
                    errors.append(f"B(e) row {idx}: Decimal predict_ns non-finite or non-positive")
                continue
            rel = abs(po_d - pr_d) / pr_d
            if rel > e_max:
                e_max = rel
                worst_row = {
                    "row_idx": idx, "source": r["source"], "case_id": r["case_id"],
                    "config_id": r["config_id"], "cache": r["cache"], "rel_diff": _dec_str(rel),
                }
            if rel > CANDIDATE_EPS_DEC:
                e_failed = True
                if len(errors) < 20:
                    errors.append(f"B(e) row {idx}: rel_diff={_dec_str(rel)} > eps={CANDIDATE_EPS_STR}")
        if e_failed:
            failed_checks.append("B_e_predict_ns")

        eq_approx = exact_equation_residual_l2_approx(cand_fit, bound_rows)
        return {
            "pass": len(failed_checks) == 0,
            "failed_checks": failed_checks,
            "errors": errors,
            "epsilon": CANDIDATE_EPS_STR,
            "penalty": RIDGE_PENALTY_STR,
            "metrics_a_to_e": {
                "a_center_max_over_scale": _dec_str(a_max),
                "b_scale_max_rel": _dec_str(b_max),
                "c_intercept_abs": _dec_str(c_val),
                "d_weights_max_abs": _dec_str(d_max),
                "e_predict_max_rel": _dec_str(e_max),
                "e_rows_checked": len(bound_rows),
                "e_worst_row": worst_row,
            },
            "descriptive_parameters": {
                "kappa_inf_ref": _dec_str(dref["kappa_inf"]),
                "exact_official_equation_residual": eq_approx,
                "center_over_scale_by_col": [_dec_str(x) for x in a_vals],
                "scale_rel_by_col": [_dec_str(x) for x in b_vals],
                "weights_abs_by_col": [_dec_str(x) for x in d_vals],
            },
        }
