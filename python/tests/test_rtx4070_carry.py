"""CPU-only checks with synthetic campaign inputs and the public GB10 profile."""

import copy
import json
from pathlib import Path

import pytest

from microbench import rtx4070_carry as carry

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def archive(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    binary = tmp_path / "binary"
    binary.write_bytes(b"synthetic binary")
    source_path = tmp_path / "profiles/rtx4070.json"
    source_path.parent.mkdir()
    source = json.loads((ROOT / "profiles/gb10.json").read_text())
    source["identity"].update(sku=carry.DEVICE["name"], arch="sm_89", memory_type="discrete")
    source["provenance"].update(profile_revision=carry.SOURCE_REVISION, is_wsl=True)
    source["specs"].update(sm_count=46, l2_size_bytes=37748736)
    memory = source["measured"]["memory"]
    for field in ("dram_bw_by_active_sms", "l2_bw_by_active_sms"):
        for point in memory[field]:
            point["active_sms"] = min(point["active_sms"], 46)
    for point in memory["dram_closed_loop_mma"]:
        point["active_ctas"] = point["ctas_per_sm"] * 46
    carry.write(source_path, source)
    manifest = {
        "binary_sha256": carry.digest(binary),
        "device": carry.DEVICE,
        "modes": {m: {} for m in carry.lc.MODES},
        "rounds": 5,
        "extra_rounds": 2,
        "samples": 15,
        "warmup": 3,
    }
    state = {"status": "failed", "modes": list(carry.lc.MODES), "rounds": []}
    for n in range(1, 8):
        modes = carry.lc.MODES if n < 6 else carry.FAILED
        results = {}
        for mode in modes:
            valid = mode in carry.MODES or (mode == "launch" and n == 2)
            results[mode] = {
                "status": "valid" if valid else "void",
                "rules_one_two": {"status": "passed" if valid else "failed"},
                "reason": None if valid else "rules 1 and 2",
                "raw": f"round{n}-{mode}.json",
                "gpu": {
                    "driver_version": carry.DRIVER if mode in carry.MODES else "foreign",
                    "mem_clock_mhz": 1000 if mode in carry.MODES else 999999,
                    "sm_clock_mhz": 12345,
                },
            }
        state["rounds"].append({"round": n, "modes": list(modes), "results": results})
    paths = {
        "freeze_manifest_sha256": run / "freeze-manifest.json",
        "capture_state_sha256": run / "capture-state.json",
        "binary_sha256": binary,
        "from_profile_sha256": source_path,
    }
    carry.write(paths["freeze_manifest_sha256"], manifest)
    carry.write(paths["capture_state_sha256"], state)
    monkeypatch.setattr(carry, "PINS", {key: carry.digest(p) for key, p in paths.items()})
    monkeypatch.setattr(carry, "ROOT", tmp_path)
    return carry.Campaign(run, binary, tmp_path / "output"), paths, state, source


@pytest.fixture
def synthetic_raws(monkeypatch):
    seen = []

    def load(self, mode, entry, expected=None):
        assert mode in carry.MODES
        seen.append(mode)
        raws = [
            {
                "samples": 15,
                "points": [
                    {
                        "steps": 64,
                        "launch_ns_samples": [1200000] * 15,
                        "sm_mhz_before": 2000,
                        "sm_mhz_after": 2100,
                    },
                    {
                        "steps": 64,
                        "launch_ns_samples": [1250000] * 15,
                        "sm_mhz_before": 2001,
                        "sm_mhz_after": 2101,
                    },
                ],
            }
            for _ in range(5)
        ]
        return raws, {f"round{n}-{mode}.json": "0" * 64 for n in range(1, 6)}

    monkeypatch.setattr(carry.Campaign, "raw", load)
    return seen


@pytest.mark.parametrize("key", carry.PINS)
def test_pins_are_checked_before_evaluation(archive, key):
    campaign, paths, _, _ = archive
    with paths[key].open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="differs"):
        campaign.evaluate()
    assert not campaign.output.exists()


@pytest.mark.parametrize("change", ("missing", "third_failure", "stacked", "wrong_count"))
def test_state_refuses_unregistered_rounds(archive, change):
    _, _, state, _ = archive
    if change == "missing":
        state["rounds"][1]["results"].pop("mma")
    elif change == "third_failure":
        state["rounds"][3]["results"]["mma"]["status"] = "void"
    elif change == "stacked":
        state["rule_three"] = {"spill-latency": {"status": "failed"}}
    else:
        state["rounds"].pop()
    with pytest.raises(ValueError):
        carry.check_state(state)


def test_once_and_reduce_only_the_admitted_modes(archive, synthetic_raws):
    campaign, _, state, _ = archive
    assert campaign.evaluate()
    assert synthetic_raws == list(carry.MODES)
    with pytest.raises(FileExistsError):
        campaign.evaluate()
    assert synthetic_raws == list(carry.MODES)
    campaign.reduce()
    assert synthetic_raws == list(carry.MODES) * 2
    receipt, sha = campaign.receipt()
    assert all(v["runs"] == 5 for v in receipt["rule_three"].values())
    merged, _ = campaign.reduction(sha)
    assert set(merged) == set(carry.MODES)
    samples = carry.profile_telemetry(state, merged)
    assert len(samples) == 120 + 24 * 20
    assert {s.get("sm_clock_mhz") for s in samples} == {None, 2000, 2001, 2100, 2101}
    assert all(s.get("mem_clock_mhz") != 999999 for s in samples)
    with pytest.raises(ValueError, match="unexpected mode"):
        carry.profile_telemetry(state, merged | {"launch": merged["mma"]})
    carry.write(campaign.output / "reduced/merged-spill-latency.json", merged["mma"])
    with pytest.raises(ValueError, match="registered modes"):
        campaign.reduction(sha)


def test_rule_three_failure_is_terminal(archive, synthetic_raws, monkeypatch):
    campaign, _, _, _ = archive
    original = carry.lc.rule_three

    def fail_one(mode, raws, device, l2_size):
        if mode == "mma":
            for point in raws[-1]["points"]:
                point["launch_ns_samples"] = [1500000] * 15
        return original(mode, raws, device, l2_size)

    monkeypatch.setattr(carry.lc, "rule_three", fail_one)
    assert not campaign.evaluate()
    assert synthetic_raws == list(carry.MODES)
    receipt = json.loads((campaign.output / "rule-three.json").read_text())
    assert receipt["rule_three"]["mma"]["failing"] == 2
    with pytest.raises(ValueError, match="no passing Rule 3"):
        campaign.reduce()
    with pytest.raises(FileExistsError):
        campaign.evaluate()


def test_copied_values_and_old_paths(archive):
    _, _, state, source = archive
    records, values = carry.carried(source, carry.PINS["from_profile_sha256"])
    assert {r["mode"] for r in records} == set(carry.FAILED)
    assert len(values) == 4
    for path, node in values.items():
        unmarked = copy.deepcopy(node)
        for leaf in carry.cp.measured_values(unmarked):
            mark = leaf.pop("provisional")
            assert mark["failed_rules"] == [1, 2]
            assert mark["from_profile_sha256"] == carry.PINS["from_profile_sha256"]
        assert unmarked == source["measured"][path[0]][path[1]]
    assert carry.cp.carried_mode({"status": "passed"}) is None
    gb10 = json.loads((ROOT / "profiles/gb10-0.23.0.json").read_text())
    carry.cp.validate_profile(gb10)
    protocol = gb10["provenance"]["capture_protocol"]
    assert (
        carry.cp.carried_mode(
            {**protocol, "status": "rule_three_failed", "modes": list(protocol["rule_three"])}
        )
        == "spill-latency"
    )
    with pytest.raises(SystemExit):
        carry.cp.carried_mode(state)


def test_profile_checks_source_values_and_new_qualification(archive):
    _, _, _, source = archive
    profile = copy.deepcopy(source)
    profile["provenance"].update(profile_revision="0.23.0", driver_version=carry.DRIVER)
    records, values = carry.carried(source, carry.PINS["from_profile_sha256"])
    for (section, name), node in values.items():
        profile["measured"][section][name] = node
    profile["provenance"]["capture_protocol"] = {
        "minimum_launch_ns": 1e6,
        "freeze_manifest_sha256": carry.PINS["freeze_manifest_sha256"],
        "rounds": carry.selected_rounds({"rounds": [{"round": n} for n in range(1, 6)]}),
        "rule_three": {m: {"status": "passed", "runs": 5} for m in carry.MODES},
        "carried_over": records,
        "rtx4070_carry": {
            "measurement_commit": carry.REVISION,
            **carry.PINS,
            "rule_three_sha256": "a" * 64,
            "reduction_sha256": "b" * 64,
        },
    }
    carry.cp.validate_profile(profile)
    carry.verify_profile(profile)
    changed = copy.deepcopy(profile)
    changed["measured"]["overhead"]["launch_overhead_us"]["value"] *= 0.25
    with pytest.raises(ValueError, match="carry-over source"):
        carry.verify_profile(changed)
    records[0]["from_profile_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="carry-over records"):
        carry.verify_profile(profile)


@pytest.mark.parametrize("mode", carry.FAILED)
def test_mixing_raw_with_carry_is_rejected_by_collector(mode):
    raws = {m: None if m in carry.FAILED else {} for m in carry.cp.BUILD_MODES}
    raws[mode] = {"should_never_be_read": 1}
    with pytest.raises(ValueError, match=f"one source for {mode}"):
        carry.cp.build_profile(
            {},
            raws["dram-bw"],
            {},
            *[raws[m] for m in carry.cp.BUILD_MODES[1:]],
            [],
            carried_launch={},
            carried_spill=[],
        )


def test_only_the_four_registered_fields_depend_on_failed_raws(archive, monkeypatch):
    _, _, _, source = archive
    # Minimal geometry for the collector's reductions. Schema validation of a
    # fully shaped profile is tested separately on the public GB10 fixture.
    monkeypatch.setattr(carry.cp, "validate_profile", lambda profile: None)
    s = [100.0] * 5
    sm = carry.DEVICE["sm_count"]
    read = {"target_sms": sm, "gbps_samples": s}
    mlp = {
        "issue_mode": "cp_async",
        "bytes_in_flight": 4096,
        "active_ctas": 1,
        "bytes_per_cta": 4096,
        "gbps_samples": s,
    }
    warp_rate = [{"warps_per_sm": 4, "rate_gwarp_inst_per_sm_samples": s}]
    query = carry.DEVICE | {
        "major": 8,
        "minor": 9,
        "clock_khz": 2000000,
        "mem_clock_khz": 1000000,
        "driver_version": 13000,
        "runtime_version": 13000,
        "warp_size": 32,
        "max_threads_per_sm": 1536,
        "max_warps_per_sm": 48,
        "max_blocks_per_sm": 24,
        "max_threads_per_block": 1024,
        "registers_per_sm": 65536,
        "shared_mem_per_sm_bytes": 102400,
        "shared_mem_per_block_bytes": 49152,
        "max_shared_mem_per_block_optin_bytes": 101376,
        "reserved_shared_mem_per_cta_bytes": 1024,
    }
    raws = {
        "dram-bw": {"read_curve": [read], "write_full": [{"gbps_samples": s}]},
        "mma": {"mma": {}, "fp32_fma_tflops_samples": s},
        "l2": {"read_curve": [read], "write_full_gbps_samples": s, "capacity_sweep": []},
        "cp-async": {"cp_async_bw_per_sm_gbps_samples": s, "smem_bw_per_sm_gbps_samples": s},
        "latency": dict.fromkeys(
            [
                "smem_latency_ns_samples",
                "l2_latency_ns_samples",
                "l2_latency_loaded_ns_samples",
                "dram_latency_ns_samples",
                "dram_latency_loaded_ns_samples",
            ],
            s,
        ),
        "latency-curve": {"dram_latency_by_bw": [], "l2_latency_by_bw": []},
        "l2-rescan": {
            "points": [
                {
                    "working_set_bytes": 65536,
                    "ratio_to_l2": 0.5,
                    "pass1_bw_gbps_samples": s,
                    "pass2_bw_gbps_samples": s,
                }
            ]
        },
        "mlp": {"dram_bw_by_bytes_in_flight": [mlp], "l2_bw_by_bytes_in_flight": [mlp]},
        "closed-loop": {"dram_closed_loop": [], "l2_closed_loop": []},
        "l2-merge": {"l2_merge_by_sharing": []},
        "stage-overhead": {
            "stage_sync_overhead_ns": [],
            "fixed_sync_ns": [],
            "min_async_roundtrip_ns_samples": s,
        },
        "closed-loop-mma": {"dram_closed_loop_mma": []},
        "mma-chain": {"mma_chain_latency": []},
        "serial-fill": {"serial_stage_fill": []},
        "sync-loop": {"sync_stage_loop": []},
        "gmem-issue": {"gmem_load_issue_per_sm": []},
        "strided-mlp": {"dram_bw_by_bytes_in_flight_strided": []},
        "sfu-shfl": {
            "sfu_issue_rate_per_sm_gips": warp_rate,
            "sfu_rcp_issue_rate_per_sm_gips": warp_rate,
            "shfl_issue_rate_per_sm_gips": warp_rate,
            "shfl_idx_issue_rate_per_sm_gips": warp_rate,
            "shfl_latency_ns_samples": s,
        },
        "mma-softmax-chain": {"mma_softmax_chain": []},
        "sync-loop-ablation": {"sync_stage_loop_ablation": []},
        "gmem-issue-controlled": {"gmem_load_issue_controlled": []},
        "l1-carveout": {
            "l1_carveout_sweep": [
                {
                    "smem_carveout_bytes": 0,
                    "points": [{"ws_bytes": 4096, "latency_ns_samples": s}],
                }
            ]
        },
        "sync-loop-multicta": {"sync_stage_loop": []},
        "sync-loop-reconcile": {"sync_stage_loop": []},
    }

    def build(raws, **kwargs):
        return carry.cp.build_profile(
            query,
            raws["dram-bw"],
            {"sm_count": sm, "probes": []},
            *[raws.get(m) for m in carry.cp.BUILD_MODES[1:]],
            [{"sm_clock_mhz": 2000, "mem_clock_mhz": 1000}],
            **kwargs,
        )

    def failed_raws(value):
        return {
            "launch": dict.fromkeys(
                [
                    "device_launch_overhead_us_samples",
                    "host_launch_overhead_us_samples",
                    "per_cta_launch_latency_ns_samples",
                ],
                [value] * 5,
            ),
            "spill-latency": {
                "launch_cost_by_frame": [
                    {
                        "frame_bytes_per_thread": 1024,
                        "dependency_mode": "serial_chain",
                        "launch_cost_ns_samples": [value] * 5,
                    }
                ],
                "reload_latency_by_count": [
                    {
                        "frame_bytes_per_thread": 1024,
                        "dependency_mode": "serial_chain",
                        "regime": "l1_boundary",
                        "num_warps": 4,
                        "reload_count": 8,
                        "steps": 10,
                        "iter_time_ns_samples": [value] * 5,
                    }
                ],
            },
        }

    a, b = [build(raws | failed_raws(v)) for v in (10, 100)]
    c = build(
        raws,
        carried_launch=copy.deepcopy(source["measured"]["overhead"]),
        carried_spill=source["measured"]["memory"]["spill_reload_latency_by_count"],
    )
    for fields in carry.FIELDS.values():
        for section, name in fields:
            assert a["measured"][section].pop(name) != b["measured"][section].pop(name)
            assert c["measured"][section].pop(name) == source["measured"][section][name]
    for profile in (a, b, c):
        del profile["provenance"]["timestamp_utc"]
        del profile["provenance"]["calibration_run_id"]
    assert a == b == c


def test_profile_query_and_dispatch_require_matching_device_and_lock(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    calls = []
    monkeypatch.setattr(carry.cp, "is_wsl", lambda: True)
    monkeypatch.setattr(carry.cp, "find_nvidia_smi", lambda: "synthetic-smi")
    monkeypatch.setattr(carry.lc.dram_reference, "require_lock", lambda: calls.append("lock"))
    monkeypatch.setattr(
        carry.subprocess, "check_output", lambda *a, **kw: f"{carry.UUID}, {carry.DRIVER}"
    )

    def query(binary):
        assert calls == ["lock"]
        calls.append("query")
        return carry.DEVICE | {"device": 0, "major": 8, "minor": 9}

    def dispatch(binary, mode, index, args):
        assert calls == ["lock", "query"]
        assert (mode, index, args) == ("cta-dispatch", 0, ["--repeats", "5"])
        calls.append("dispatch")
        return {"sm_count": 46, "repeats": 5, "probes": [{}] * 5}, [{"sm_clock_mhz": 99999}]

    monkeypatch.setattr(carry.lc, "query", query)
    monkeypatch.setattr(carry.cp, "run_bench_with_clock_polling", dispatch)
    assert set(carry.device_inputs(Path("synthetic"))) == {
        "uuid",
        "driver",
        "query",
        "cta_dispatch",
    }
    assert calls == ["lock", "query", "dispatch"]
    calls.clear()
    monkeypatch.setattr(carry.subprocess, "check_output", lambda *a, **kw: f"{carry.UUID}, other")
    with pytest.raises(ValueError, match="GPU UUID or driver"):
        carry.device_inputs(Path("synthetic"))
    assert calls == ["lock"]
