"""CPU-only tests for order-invariant config IDs and tie-breaking in autotune."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from virtualgpu import _core
from virtualgpu.autotune import _config_to_dict, _rank_configs

AUTOTUNE_MOD = sys.modules["virtualgpu.autotune"]

ROOT = Path(__file__).resolve().parents[2]
PROFILE_TEXT = (ROOT / "schemas/examples/profile_example.json").read_text(encoding="utf-8")
PROFILE_DATA = json.loads(PROFILE_TEXT)


class _FakeTritonConfig:
    """Minimal stand-in matching triton.Config.all_kwargs() without importing triton."""

    def __init__(
        self,
        kwargs: dict[str, int],
        *,
        num_warps: int = 4,
        num_stages: int = 3,
        num_ctas: int = 1,
    ) -> None:
        self.kwargs = dict(kwargs)
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.num_ctas = num_ctas

    def all_kwargs(self) -> dict[str, Any]:
        return {
            **self.kwargs,
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
            "num_ctas": self.num_ctas,
        }


class _DummyFn:
    __name__ = "dummy_gemm"
    src = "def dummy_gemm(): pass"


class _TiedCore:
    __version__ = "0.2.0-test"

    @staticmethod
    def build_info() -> dict[str, Any]:
        return {"commit": "deadbeef", "dirty": False, "result_class": "formal"}

    @staticmethod
    def predict_batch(
        kernel_ir_jsons: list[str],
        profile_json: str,
        l2_state: str = "cold",
        draws: int = 32,
        seed: int = 17,
    ) -> list[dict[str, Any]]:
        del profile_json, seed
        out: list[dict[str, Any]] = []
        for ir_json in kernel_ir_jsons:
            ir = json.loads(ir_json)
            if ir["resources"]["static_smem_bytes"] > 100_000:
                out.append(
                    {
                        "status": "unsupported",
                        "l2_state": l2_state,
                        "dispatch_policy": "round_robin",
                        "reason": "TooMuchSharedMemory",
                    }
                )
                continue
            base = 10000.0
            by_draw = {str(i): base * (1.0 + 0.001 * i) for i in range(draws + 1)}
            out.append(
                {
                    "status": "ok",
                    "l2_state": l2_state,
                    "dispatch_policy": "round_robin",
                    "time_ns": base,
                    "draws": by_draw,
                    "makespan_ns": 9000.0,
                    "ctas_per_sm": 1,
                    "occupancy_limiter": "Registers",
                    "waves": 2,
                    "tail_efficiency": 1.0,
                    "load_bytes": 4096,
                    "l2_hit_bytes": 2048,
                    "dram_bytes": 2048,
                    "bound_fraction": {"mma": 0.75, "dram": 0.25},
                    "flags": [],
                    "diagnostics": [],
                }
            )
        return out

    pair_verdict = staticmethod(_core.pair_verdict)


def _fake_extract_batch(
    fn: Any,
    *,
    M: int,
    N: int,
    K: int,
    configs: list[dict[str, int]],
    target_arch: str,
    dtype: str = "f16",
    call_args: tuple[Any, ...] | None = None,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
) -> list[tuple[dict[str, Any], str] | Exception]:
    del fn, M, N, K, target_arch, dtype, call_args, cache_dir, use_cache
    out: list[tuple[dict[str, Any], str] | Exception] = []
    for cfg in configs:
        ns = cfg.get("num_stages", 3)
        if ns >= 6:
            out.append(RuntimeError(f"compile failed for stages={ns}"))
            continue
        smem = 131072 if ns == 5 else 32768
        ir = {
            "metadata": {
                "config": dict(cfg),
                "toolchain": {
                    "compiler_version": "3.9.0",
                    "assembler": "ptxas",
                    "assembler_version": "12.9",
                },
            },
            "resources": {
                "registers_per_thread": 64,
                "static_smem_bytes": smem,
                "spill_stores_bytes": 0,
                "spill_loads_bytes": 0,
            },
            "diagnostics": [],
            "unsupported_features": [],
        }
        out.append((ir, json.dumps(ir)))
    return out


def _strip_timestamp(report_dict: dict[str, Any]) -> dict[str, Any]:
    copied = json.loads(json.dumps(report_dict))
    copied["provenance"].pop("timestamp_utc", None)
    return copied


def test_canonical_config_ids_distinguish_group_size_and_ignore_index() -> None:
    c_g1 = _FakeTritonConfig(
        {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 1}
    )
    c_g8 = _FakeTritonConfig(
        {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}
    )
    id_g1_0, _ = _config_to_dict(c_g1, 0)
    id_g1_9, _ = _config_to_dict(c_g1, 9)
    id_g8_0, _ = _config_to_dict(c_g8, 0)
    assert id_g1_0 == id_g1_9 == "cfg_m128n128k32_w4s3_g1"
    assert id_g8_0 == "cfg_m128n128k32_w4s3_g8"
    assert id_g1_0 != id_g8_0


@pytest.mark.parametrize("top_k", [1, 2])
def test_rank_configs_is_invariant_to_candidate_order_under_exact_ties(
    monkeypatch: pytest.MonkeyPatch, top_k: int
) -> None:
    monkeypatch.setattr(AUTOTUNE_MOD, "extract_gemm_kernel_ir_batch", _fake_extract_batch)
    candidates = [
        _FakeTritonConfig(
            {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}
        ),
        _FakeTritonConfig(
            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}
        ),
        _FakeTritonConfig(
            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 1}
        ),
        _FakeTritonConfig(
            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8},
            num_stages=5,
        ),
        _FakeTritonConfig(
            {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8},
            num_stages=6,
        ),
    ]

    baseline = None
    # Check forward, reversed, and cyclic rotations across ok, unsupported, and compile-error items.
    orders = [
        candidates,
        list(reversed(candidates)),
        candidates[1:] + candidates[:1],
        candidates[2:] + candidates[:2],
    ]
    for ordered in orders:
        report = _rank_configs(
            _DummyFn(),
            ordered,
            M=1024,
            N=1024,
            K=512,
            call_args=(),
            profile_text=PROFILE_TEXT,
            profile_data=PROFILE_DATA,
            dtype="f16",
            l2_state="cold",
            draws=32,
            seed=17,
            top_k=top_k,
            cache_dir=None,
            use_cache=False,
            core_module=_TiedCore,
        )
        normalized = _strip_timestamp(report.to_dict())
        if baseline is None:
            baseline = normalized
        else:
            assert normalized == baseline


def test_rank_configs_deduplicates_colliding_ids_independent_of_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(AUTOTUNE_MOD, "extract_gemm_kernel_ir_batch", _fake_extract_batch)
    # Two dict configs without explicit config_id whose alias keys produce the same base ID,
    # plus a literal duplicate config.
    items = [
        {"BM": 128, "BN": 128, "BK": 32, "num_warps": 4, "num_stages": 3},
        {"BLOCK_M": 128, "BN": 128, "BK": 32, "num_warps": 4, "num_stages": 3},
        {"BM": 128, "BN": 128, "BK": 32, "num_warps": 4, "num_stages": 3},
    ]
    baseline = None
    for perm in itertools.permutations(items):
        report = _rank_configs(
            _DummyFn(),
            list(perm),
            M=512,
            N=512,
            K=256,
            call_args=(),
            profile_text=PROFILE_TEXT,
            profile_data=PROFILE_DATA,
            dtype="f16",
            l2_state="cold",
            draws=4,
            seed=17,
            top_k=2,
            cache_dir=None,
            use_cache=False,
            core_module=_TiedCore,
        )
        normalized = _strip_timestamp(report.to_dict())
        assert len(report.ranking) == 3
        assert len({r["config_id"] for r in report.ranking}) == 3
        if baseline is None:
            baseline = normalized
        else:
            assert normalized == baseline
