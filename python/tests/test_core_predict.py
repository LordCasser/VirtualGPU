import json
from pathlib import Path

import pytest
from virtualgpu import _core

ROOT = Path(__file__).resolve().parents[2]
IR = (ROOT / "schemas/examples/gemm_sm89.json").read_text()
PROFILE = (ROOT / "profiles/rtx4070.json").read_text()


def test_predict_example_gemm_on_rtx4070():
    r = _core.predict(IR, PROFILE)
    assert r["status"] == "ok"
    assert r["time_ns"] > r["makespan_ns"] > 0
    assert r["ctas_per_sm"] >= 1
    assert 0 < r["tail_efficiency"] <= 1


def test_predict_rejects_bad_l2_state():
    with pytest.raises(ValueError):
        _core.predict(IR, PROFILE, l2_state="lukewarm")


def test_predict_reports_cta_that_does_not_fit_as_unsupported():
    ir = json.loads(IR)
    ir["resources"]["static_smem_bytes"] = 131 * 1024
    r = _core.predict(json.dumps(ir), PROFILE)
    assert r["status"] == "unsupported"
    assert "TooMuchSharedMemory" in r["reason"]
    assert "time_ns" not in r


def test_schemas_are_embedded():
    for name in ("kernel_ir", "gpu_profile"):
        assert json.loads(_core.schema(name))["$schema"]


def test_draws_are_shared_and_include_the_nominal_draw():
    a = _core.predict(IR, PROFILE, draws=8, seed=3)
    b = _core.predict(IR, PROFILE, draws=8, seed=3)
    assert list(a["draws"]) == [str(i) for i in range(9)]
    assert a["draws"]["0"] == a["time_ns"]
    assert a["draws"] == b["draws"]
    assert len(set(a["draws"].values())) > 1
    c = _core.predict(IR, PROFILE, draws=8, seed=4)
    assert c["draws"]["0"] == a["draws"]["0"]
    assert c["draws"] != a["draws"]


def test_pair_verdict_uses_the_five_percent_band():
    assert _core.pair_verdict([90.0, 94.0], [100.0, 100.0]) == "a_faster"
    assert _core.pair_verdict([90.0, 96.0], [100.0, 100.0]) == "indistinguishable"
    assert _core.pair_verdict([100.0], [105.0]) == "a_faster"
    assert _core.pair_verdict([105.0], [100.0]) == "b_faster"
    assert _core.pair_verdict([3.0], [3.15]) == "indistinguishable"
    assert _core.pair_verdict([3.15], [3.0]) == "indistinguishable"
    with pytest.raises(ValueError):
        _core.pair_verdict([1.0], [1.0, 2.0])


def test_predictions_carry_the_build():
    info = _core.build_info()
    assert set(info) == {"commit", "dirty", "result_class"}
    assert info["result_class"] == ("diagnostic" if info["dirty"] else "formal")
    assert _core.predict(IR, PROFILE, draws=0)["build"] == info


def test_predict_batch_matches_predict_exactly():
    too_big = json.loads(IR)
    too_big["resources"]["static_smem_bytes"] = 131 * 1024
    irs = [IR, json.dumps(too_big), IR]
    batch = _core.predict_batch(irs, PROFILE, l2_state="warm", draws=4, seed=5)
    assert batch == [_core.predict(ir, PROFILE, l2_state="warm", draws=4, seed=5) for ir in irs]
    assert [r["status"] for r in batch] == ["ok", "unsupported", "ok"]


def test_predict_batch_names_a_malformed_variant():
    with pytest.raises(ValueError, match="variant 1"):
        _core.predict_batch([IR, "{}"], PROFILE)


def test_causal_attention_is_unvalidated_only_without_measured_pipes():
    attn = (ROOT / "schemas/examples/flash_attention_causal_gqa_sm89.json").read_text()
    r = _core.predict(attn, PROFILE, draws=2)
    assert r["status"] == "ok"
    assert "unvalidated_feature" not in r["flags"]
    profile = json.loads(PROFILE)
    del profile["measured"]["compute"]["shfl_issue_rate_per_sm_gips"]
    unmeasured = _core.predict(attn, json.dumps(profile), draws=2)
    assert "unvalidated_feature" in unmeasured["flags"]
    assert set(r["bound_fraction"]) >= {"sfu", "shfl"}


def _co_resident_sync_gemm():
    ir = json.loads(IR)
    ir["launch"]["grid"] = [4, 1, 1]
    ir["resources"]["static_smem_bytes"] = 32 * 1024
    loop = ir["body"]["pipeline_loop"]
    loop.update(async_copy="none", num_stages=1, prefetch_distance=0, trip_counts=2)
    for access in ir["access_map"].values():
        access["entries"] = access["entries"][:4]
    a = ir["access_map"]["acc_A"]["entries"]
    for entry in a[1:]:
        entry[2:] = a[0][2:]
    b = ir["access_map"]["acc_B"]["entries"]
    for cta, entry in enumerate(b):
        entry[2] += 16384 * cta
    profile = json.loads(PROFILE)
    profile["specs"]["sm_count"] = 2
    return ir, profile


def test_sync_l1_reuse_python_option_conserves_cross_sm_dram_and_reduces_l2_reads():
    ir, profile = _co_resident_sync_gemm()
    spec, gpu = json.dumps(ir), json.dumps(profile)
    default = _core.predict(spec, gpu, draws=2)
    off = _core.predict(spec, gpu, draws=2, sync_l1_reuse=False)
    on = _core.predict(spec, gpu, draws=2, sync_l1_reuse=True)
    assert default == off
    assert _core.predict_batch([spec], gpu, draws=2, sync_l1_reuse=True) == [on]
    assert on["status"] == "ok"
    assert on["ctas_per_sm"] >= 2

    # On two SMs, two readers per SM need one A request at each of two
    # steps. B is private. The cold cross-SM merge still fetches one A.
    stage = 8192
    assert off["load_bytes"] == 16 * stage
    assert on["load_bytes"] == 12 * stage
    assert on["dram_bytes"] == off["dram_bytes"] == 10 * stage + 4 * 32768
    assert on["merged_bytes"] == 2 * stage


@pytest.mark.parametrize("phase", ["prologue", "epilogue"])
def test_sync_l1_reuse_does_not_change_loads_outside_the_main_loop(phase):
    ir, profile = _co_resident_sync_gemm()
    a = next(op for op in ir["body"]["pipeline_loop"]["ops"] if op["op_id"] == "load_A")
    ir["body"][phase]["ops"].append(dict(a, op_id="outside_A"))
    spec, gpu = json.dumps(ir), json.dumps(profile)
    off = _core.predict(spec, gpu, draws=0)
    on = _core.predict(spec, gpu, draws=0, sync_l1_reuse=True)
    # All four outside loads still count, although they match main-loop A.
    assert off["load_bytes"] == 20 * 8192
    assert on["load_bytes"] == 16 * 8192


@pytest.mark.parametrize("count", [0, 1])
def test_barrier_profile_preserves_predictions_with_at_most_one_barrier(count):
    ir, profile = _co_resident_sync_gemm()
    loop = ir["body"]["pipeline_loop"]
    loop["ops"] = [op for op in loop["ops"] if op["kind"] != "barrier"]
    if count:
        loop["ops"].append(
            {
                "kind": "barrier",
                "op_id": "barrier_control",
                "count": count,
                "stage_offset": 0,
                "warp_group_id": 0,
            }
        )
    spec = json.dumps(ir)
    base = _core.predict(spec, json.dumps(profile), draws=8, seed=17)
    profile["measured"]["pipeline"]["barrier_step_ns"] = [
        {"num_warps": 4, "overhead_ns": {"value": 7.8, "rel_uncertainty": 0.2}},
        {"num_warps": 8, "overhead_ns": {"value": 10.92, "rel_uncertainty": 0.2}},
    ]
    assert _core.predict(spec, json.dumps(profile), draws=8, seed=17) == base


def test_two_loop_barriers_charge_the_profile_term():
    ir, profile = _co_resident_sync_gemm()
    barrier = next(op for op in ir["body"]["pipeline_loop"]["ops"] if op["kind"] == "barrier")
    barrier["count"] = 2
    spec = json.dumps(ir)
    base = _core.predict(spec, json.dumps(profile), draws=0)
    profile["measured"]["pipeline"]["barrier_step_ns"] = [
        {"num_warps": 4, "overhead_ns": {"value": 10000.0, "rel_uncertainty": 0.0}},
    ]
    charged = _core.predict(spec, json.dumps(profile), draws=0)
    assert charged["time_ns"] > base["time_ns"]
