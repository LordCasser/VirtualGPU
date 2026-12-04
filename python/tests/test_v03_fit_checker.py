"""Repository unit tests for the independent stdlib-only v0.3 fit checker core."""

from __future__ import annotations

import ast
import copy
import inspect
import math
import random
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest

from validation import v03_fit_checker as chk

SYNTHETIC_PROFILE = {
    "specs": {
        "sm_count": 48,
        "warp_size": 32,
        "max_blocks_per_sm": 24,
        "max_threads_per_sm": 1536,
        "max_warps_per_sm": 48,
        "register_alloc_granularity": "warp",
        "register_alloc_unit_regs": 256,
        "registers_per_sm": 65536,
        "reserved_shared_mem_per_cta_bytes": 1024,
        "shared_mem_alloc_granularity_bytes": 128,
        "shared_mem_per_sm_bytes": 102400,
        "l2_size_bytes": 24 * 1024 * 1024,
    },
    "measured": {
        "compute": {
            "mma_tflops_per_sm_by_warps": {
                "mma.sync:f16:f16:f32:16x8x16": [{"warps": 4, "tflops_per_sm": {"value": 2.5}}]
            }
        },
        "memory": {
            "dram_bw_read_gbps": {"value": 220.0},
            "l2_bw_read_gbps": {"value": 1600.0},
        },
        "overhead": {"launch_overhead_us": {"value": 4.5}},
    },
}


def official_numpy_fit(
    rows: list[dict],
    *,
    penalty: float = 1.0,
    ddof: int = 0,
    intercept_offset: float = 0.0,
    perturb_w: list[tuple[int, float]] | None = None,
) -> dict:
    matrix = np.asarray([r["tile"]["values"] for r in rows], dtype=np.float64)
    center = matrix.mean(axis=0)
    scale = matrix.std(axis=0, ddof=ddof)
    scale[scale == 0] = 1.0
    normalized = (matrix - center) / scale
    target = np.asarray(
        [
            math.log(
                max(
                    ((r["measured_ns"] - r["tile"]["launch_ns"]) / r["tile"]["waves"])
                    / r["tile"]["wave_floor_ns"],
                    1.0,
                )
            )
            for r in rows
        ],
        dtype=np.float64,
    )
    intercept = float(target.mean()) + intercept_offset
    a_mat = normalized.T @ normalized + penalty * np.eye(matrix.shape[1], dtype=np.float64)
    b_vec = normalized.T @ (target - intercept)
    weights = np.linalg.solve(a_mat, b_vec)
    if perturb_w:
        for idx, dv in perturb_w:
            weights[idx] += dv
    return {
        "center": center.tolist(),
        "scale": scale.tolist(),
        "intercept": intercept,
        "weights": weights.tolist(),
    }


def make_rows(
    n: int,
    family: str,
    seed: int,
    *,
    mode: str = "normal",
    with_target: bool = True,
) -> list[dict]:
    rng = random.Random(seed)
    p = 13 if family == "gemm" else 14
    rows = []
    for i in range(n):
        cache = "warm" if i % 2 else "cold"
        if mode == "builders":
            if family == "gemm":
                shape = [
                    rng.choice([256, 512, 1024]),
                    rng.choice([256, 512]),
                    rng.choice([256, 512]),
                ]
                bm, bn, bk = rng.choice([32, 64, 128]), rng.choice([32, 64]), rng.choice([32, 64])
                w, st, gm = rng.choice([4, 8]), rng.choice([2, 3, 4]), rng.choice([1, 4, 8])
                cfg = {
                    "tile": [bm, bn, bk],
                    "num_warps": w,
                    "num_stages": st,
                    "group_m": gm,
                    "registers_per_thread": 64,
                    "shared_bytes": 16384,
                    "mma_shapes": ["16x8x16"],
                }
                tile = chk.gemm_tile_features(shape, cfg, SYNTHETIC_PROFILE, cache)
                cfg_id = f"m{bm}n{bn}k{bk}-w{w}-s{st}-g{gm}"
            else:
                case = {
                    "batch": rng.choice([1, 2]),
                    "query_heads": rng.choice([16, 32]),
                    "kv_heads": rng.choice([4, 8, 16]),
                    "seq_len": rng.choice([512, 1024]),
                    "head_dim": rng.choice([64, 128]),
                    "causal": bool(i % 3 == 0),
                }
                bm, bn = rng.choice([64, 128]), rng.choice([32, 64])
                w, st = rng.choice([4, 8]), rng.choice([2, 3, 4])
                cfg = {
                    "block_m": bm,
                    "block_n": bn,
                    "num_warps": w,
                    "num_stages": st,
                    "registers_per_thread": 96,
                    "shared_bytes": 24576,
                    "mma_shapes": ["16x8x16"],
                }
                tile = chk.attention_tile_features(case, cfg, SYNTHETIC_PROFILE, cache)
                cfg_id = f"m{bm}n{bn}-w{w}-s{st}"
            meas = tile["launch_ns"] + tile["waves"] * tile["wave_floor_ns"] * rng.uniform(
                0.92, 2.4
            )
        else:
            if mode == "exact_collinear":
                vals = [rng.uniform(-2.0, 10.0) for _ in range(p - 2)]
                vals.append(vals[0])
                vals.append(float(i % 2))
            else:
                vals = [rng.uniform(-2.0, 10.0) for _ in range(p - 1)] + [float(i % 2)]
            wf, waves, launch = rng.uniform(500.0, 5000.0), rng.randint(1, 8), 4500.0
            slow = (
                rng.uniform(0.5, 0.99)
                if (mode == "mostly_clamped" and i % 10 != 0)
                else rng.uniform(0.92, 2.4)
            )
            meas = launch + waves * wf * slow
            tile = {"values": vals, "wave_floor_ns": wf, "waves": waves, "launch_ns": launch}
            cfg_id = "m64n64k32-w4-s2-g1" if family == "gemm" else "m64n64-w4-s2"

        row = {
            "source": "gb10-v02-gemm" if family == "gemm" else "gb10-v02-attention",
            "device": "gb10",
            "original_split": "holdout",
            "case_id": f"case-{i:04d}",
            "config_id": cfg_id,
            "cache": cache,
            "sample_count": 30,
            "measured_ns": meas,
            "tile": tile,
        }
        if with_target:
            row["target"] = chk.compute_target(meas, tile)
        rows.append(row)
    rows.sort(key=lambda r: tuple(r[k] for k in chk.SORT_KEY_FIELDS))
    return rows


def test_checker_stdlib_only_and_no_broad_except():
    tree = ast.parse(Path(chk.__file__).read_text(encoding="utf-8"))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module.split(".")[0])
        elif isinstance(node, ast.ExceptHandler):
            assert node.type is not None
            exc_text = ast.unparse(node.type)
            assert "Exception" not in exc_text and "BaseException" not in exc_text
    assert all(mod in sys.stdlib_module_names for mod in imports)


def test_fixed_constants_signatures_and_snapshot_isolation():
    assert chk.CANDIDATE_EPS_DEC == Decimal(chk.CANDIDATE_EPS_STR)
    assert list(inspect.signature(chk.solve_reference_decimal).parameters.keys()) == ["rows"]
    assert list(inspect.signature(chk.exact_equation_residual_l2_approx).parameters.keys()) == [
        "cand_fit",
        "ref_rows",
    ]
    assert list(inspect.signature(chk.evaluate_candidate_fit).parameters.keys()) == [
        "cand_fit",
        "ref_fit",
    ]

    rows = make_rows(40, "gemm", 101)
    fit = official_numpy_fit(rows)
    ref = chk.solve_reference_decimal(rows)
    ev1 = chk.evaluate_candidate_fit(fit, ref)
    assert ev1["pass"] is True
    assert ev1["epsilon"] == "0.000001"
    assert ev1["penalty"] == "1.0"
    assert ev1["metrics_a_to_e"]["e_rows_checked"] == 40

    rows[0]["tile"]["values"][0] += 100.0
    rows.pop()
    ev2 = chk.evaluate_candidate_fit(fit, ref)
    assert ev2 == ev1

    with pytest.raises(TypeError):
        chk.evaluate_candidate_fit(fit, ref, rows)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        chk.evaluate_candidate_fit(fit, ref, eps=Decimal("1e-2"))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        chk.solve_reference_decimal(rows, penalty=2.0)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        chk.solve_reference_decimal("not_a_list")


def test_class_a_negatives_and_both_sides_huge_waves():
    s2 = make_rows(32, "gemm", 201, with_target=True)
    s1 = [{k: v for k, v in r.items() if k != "target"} for r in s2]
    assert (
        chk.compare_feature_matrices(s2, copy.deepcopy(s2), family="gemm", require_target=True)[
            "pass"
        ]
        is True
    )
    assert (
        chk.compare_feature_matrices(s1, copy.deepcopy(s1), family="gemm", require_target=False)[
            "pass"
        ]
        is True
    )

    # Signed zero, missing/unexpected target, int vs str coercion, bad family, invalid require_target
    m_sz = copy.deepcopy(s2)
    iz = next(i for i, r in enumerate(m_sz) if r["tile"]["values"][12] == 0.0)
    m_sz[iz]["tile"]["values"][12] = -0.0
    assert (
        chk.compare_feature_matrices(m_sz, s2, family="gemm", require_target=True)["pass"] is False
    )

    m_no_t = copy.deepcopy(s2)
    del m_no_t[0]["target"]
    assert (
        chk.compare_feature_matrices(m_no_t, s2, family="gemm", require_target=True)["pass"]
        is False
    )

    m_ext_t = copy.deepcopy(s1)
    m_ext_t[0]["target"] = 0.0
    assert (
        chk.compare_feature_matrices(m_ext_t, s1, family="gemm", require_target=False)["pass"]
        is False
    )

    m_int_id = copy.deepcopy(s2)
    m_str_id = copy.deepcopy(s2)
    m_int_id[0]["case_id"] = 0
    m_str_id[0]["case_id"] = "0"
    assert (
        chk.compare_feature_matrices(m_int_id, m_str_id, family="gemm", require_target=True)["pass"]
        is False
    )

    for bad_fam in ("unknown", None, 10**5000):
        res = chk.compare_feature_matrices(s2, s2, family=bad_fam, require_target=True)
        assert res["pass"] is False
        chk.canonical_json_bytes(res)

    for bad_stage in (1, 0, None, "stage2", []):
        res = chk.compare_feature_matrices(s2, s2, family="gemm", require_target=bad_stage)
        assert res["pass"] is False
        chk.canonical_json_bytes(res)

    for w_val in (10**400, 10**5000):
        for rows_src, req_t in ((s1, False), (s2, True)):
            rw = copy.deepcopy(rows_src)
            rw[0]["tile"]["waves"] = w_val
            res = chk.compare_feature_matrices(
                rw, copy.deepcopy(rw), family="gemm", require_target=req_t
            )
            assert res["pass"] is False
            chk.canonical_json_bytes(res)


@pytest.mark.parametrize(("family", "seed"), [("gemm", 20261), ("attention", 20262)])
def test_target_division_order_bit_difference(family: str, seed: int):
    rows_ref = make_rows(64, family, seed, with_target=True)
    diff_idx = None
    for idx, r in enumerate(rows_ref):
        t_wrong = math.log(
            max(
                ((r["measured_ns"] - r["tile"]["launch_ns"]) / r["tile"]["wave_floor_ns"])
                / r["tile"]["waves"],
                1.0,
            )
        )
        if chk.float_bits(t_wrong) != chk.float_bits(r["target"]):
            diff_idx = idx
            break
    assert diff_idx is not None
    rows_bad = copy.deepcopy(rows_ref)
    rd = rows_bad[diff_idx]
    rd["target"] = math.log(
        max(
            ((rd["measured_ns"] - rd["tile"]["launch_ns"]) / rd["tile"]["wave_floor_ns"])
            / rd["tile"]["waves"],
            1.0,
        )
    )
    res = chk.compare_feature_matrices(rows_bad, rows_ref, family=family, require_target=True)
    assert res["pass"] is False


def test_presolve_constant_columns_and_finiteness_precedence():
    base = make_rows(32, "gemm", 301)
    # Mixed +0.0 / -0.0 constant column halts
    mixed = copy.deepcopy(base)
    for i, r in enumerate(mixed):
        r["tile"]["values"][11] = -0.0 if i % 2 else 0.0
    with pytest.raises(ValueError, match="Constant feature column"):
        chk.check_finite_and_non_constant(mixed)

    # 1-ULP difference passes
    one_ulp = copy.deepcopy(base)
    for i, r in enumerate(one_ulp):
        r["tile"]["values"][11] = math.nextafter(1.0, math.inf) if i == 0 else 1.0
    chk.check_finite_and_non_constant(one_ulp)

    # Non-finite + constant column MUST report finiteness first
    for nf in (float("nan"), float("inf"), float("-inf")):
        rs = copy.deepcopy(base)
        for r in rs:
            r["tile"]["values"][11] = 4.0
        rs[0]["tile"]["values"][0] = nf
        with pytest.raises(ValueError) as ei:
            chk.check_finite_and_non_constant(rs)
        assert "expected finite float" in str(ei.value)
        assert "Constant feature column" not in str(ei.value)


@pytest.mark.parametrize("family", ["gemm", "attention"])
def test_qualified_builders_and_fault_detection(family: str):
    rows = make_rows(48, family, 401 if family == "gemm" else 402, mode="builders")
    ref = chk.solve_reference_decimal(rows)
    fit = official_numpy_fit(rows)
    ev = chk.evaluate_candidate_fit(fit, ref)
    assert ev["pass"] is True
    chk.canonical_json_bytes(ev)

    # Wrong penalty, ddof=1, extra key, 10**400 param
    ev_pen = chk.evaluate_candidate_fit(official_numpy_fit(rows, penalty=2.0), ref)
    assert ev_pen["pass"] is False

    ev_ddof = chk.evaluate_candidate_fit(official_numpy_fit(rows, ddof=1), ref)
    assert "B_b_scale" in ev_ddof["failed_checks"]

    ev_ext = chk.evaluate_candidate_fit(dict(fit, extra=1.0), ref)
    assert ev_ext["pass"] is False and ev_ext["failed_checks"] == ["param_validity"]
    assert ev_ext["penalty"] == "1.0" and ev_ext["epsilon"] == "0.000001"

    fit_big = copy.deepcopy(fit)
    fit_big["center"][0] = 10**400
    ev_big = chk.evaluate_candidate_fit(fit_big, ref)
    assert ev_big["pass"] is False and ev_big["failed_checks"] == ["param_validity"]
    chk.canonical_json_bytes(ev_big)


def test_collinear_clamped_extreme_json_and_1ulp_boundary():
    r_col = make_rows(48, "gemm", 501, mode="exact_collinear")
    ref_col = chk.solve_reference_decimal(r_col)
    ev_col = chk.evaluate_candidate_fit(
        official_numpy_fit(r_col, perturb_w=[(0, 1.0), (11, -1.0)]), ref_col
    )
    assert "B_d_weights" in ev_col["failed_checks"]

    r_clmp = make_rows(48, "gemm", 502, mode="mostly_clamped")
    ref_clmp = chk.solve_reference_decimal(r_clmp)
    ev_clmp = chk.evaluate_candidate_fit(
        official_numpy_fit(r_clmp, intercept_offset=-1e-4), ref_clmp
    )
    assert "B_c_intercept" in ev_clmp["failed_checks"]

    # Extreme legal binary64 candidate -> valid canonical JSON with no 'inf'
    r_sub = make_rows(16, "gemm", 503)
    ref_sub = chk.solve_reference_decimal(r_sub)
    cf_ext = official_numpy_fit(r_sub)
    cf_ext["scale"] = [5e-324] * 13
    cf_ext["weights"] = [1e308] * 13
    ev_ext = chk.evaluate_candidate_fit(cf_ext, ref_sub)
    assert ev_ext["pass"] is False
    raw = chk.canonical_json_bytes(ev_ext)
    assert b"Infinity" not in raw and b"NaN" not in raw
    res80 = ev_ext["descriptive_parameters"]["exact_official_equation_residual"][
        "l2_residual_80digit_approx"
    ]
    assert Decimal(res80).is_finite()

    # 1-ULP boundary on intercept (c)
    dref = ref_sub["_dec"]
    base_cand = {
        "center": [float(x) for x in dref["center"]],
        "scale": [float(x) for x in dref["scale"]],
        "intercept": float(dref["intercept"]),
        "weights": [float(x) for x in dref["weights"]],
    }
    with localcontext() as ctx:
        ctx.prec = chk.DECIMAL_PREC
        f = float(dref["intercept"] + chk.CANDIDATE_EPS_DEC)
        while abs(Decimal.from_float(f) - dref["intercept"]) > chk.CANDIDATE_EPS_DEC:
            f = math.nextafter(f, -math.inf)
        while (
            abs(Decimal.from_float(math.nextafter(f, math.inf)) - dref["intercept"])
            <= chk.CANDIDATE_EPS_DEC
        ):
            f = math.nextafter(f, math.inf)
    c_pass = copy.deepcopy(base_cand)
    c_fail = copy.deepcopy(base_cand)
    c_pass["intercept"] = f
    c_fail["intercept"] = math.nextafter(f, math.inf)
    assert "B_c_intercept" not in chk.evaluate_candidate_fit(c_pass, ref_sub)["failed_checks"]
    assert "B_c_intercept" in chk.evaluate_candidate_fit(c_fail, ref_sub)["failed_checks"]
