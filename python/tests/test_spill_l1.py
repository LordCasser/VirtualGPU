"""CPU-only tests of the GB10 spill L1 registration."""

from copy import deepcopy

import pytest

from microbench import spill_l1 as spill
from microbench.spill_l1_cliff import cliff


def raw(s=2_500_000):
    return {
        "samples": 15,
        "s": [
            {
                "ws_bytes": ws,
                "steps": 10000,
                "launch_ns_samples": [s] * 15,
                "window_ns_samples": [s] * 15,
                "latency_ns_samples": [s / 10000] * 15,
            }
            for ws in spill.WORKING_SETS
        ],
        "reload": [
            {
                "context": context,
                "arm": arm,
                "warps": warps,
                "frame_bytes_per_thread": frame,
                "steps": 128,
                "kernel_steps": 128,
                "launch_ns_samples": [s] * 15,
            }
            for context in range(1, 6)
            for arm, warps, frame in spill.RELOAD_KEYS
        ],
    }


def test_grid_rotation_and_budgets():
    assert len(spill.RELOAD_KEYS) == 60
    assert spill.WORKING_SETS == tuple(
        k * 1024
        for k in (
            16,
            32,
            64,
            96,
            100,
            104,
            108,
            112,
            116,
            120,
            124,
            128,
            132,
            136,
            140,
            144,
            148,
            152,
            156,
            160,
            192,
            224,
            256,
            320,
        )
    )
    assert [spill.arm_order(i) for i in range(1, 6)] == [
        ("LB", "GD", "LD", "GB"),
        ("GD", "LD", "GB", "LB"),
        ("LD", "GB", "LB", "GD"),
        ("GB", "LB", "GD", "LD"),
        ("LB", "GD", "LD", "GB"),
    ]
    assert (spill.PROCESSES, spill.REPLACEMENTS, spill.CONTEXTS) == (3, 2, 5)
    assert (spill.PILOT_NS, spill.FORMAL_NS) == (2_500_000, 1_000_000)
    assert len(spill.COUNTER_KEYS) == 18


def test_cycle_multiple():
    assert {frame: spill.step_multiple(frame) for frame in spill.FRAMES} == {
        128: 1,
        512: 1,
        4096: 8,
    }


def test_process_median_uses_context_medians_and_s_windows():
    process = raw()
    key = ("LB", 6, 4096)
    durations = [
        [1] * 8 + [100] * 7,
        [2] * 8 + [200] * 7,
        [3] * 8 + [300] * 7,
        [400] * 15,
        [500] * 15,
    ]
    for point in process["reload"]:
        if spill.reload_key(point) == key:
            point["launch_ns_samples"] = durations[point["context"] - 1]
    process["s"][0]["window_ns_samples"] = [11] * 15
    values = spill.process_values(process)
    assert values["reload"][key] == 3
    assert values["s"][16384] == 11


def test_rule_one_two_groups_and_inclusive_allowances():
    point = raw()
    rules = spill.process_rules(point)
    assert [
        (rules[g]["rule1"]["allowed"], rules[g]["rule2"]["allowed"]) for g in ("reload", "s")
    ] == [
        (15, 45),
        (2, 7),
    ]
    iqr = [2] * 4 + [3] * 11  # IQR fails, max/min exactly 1.5
    for p in point["reload"][:15]:
        p["launch_ns_samples"] = iqr
    assert spill.process_rules(point)["reload"]["rule1"]["passed"]
    point["reload"][15]["launch_ns_samples"] = iqr
    assert not spill.process_rules(point)["reload"]["rule1"]["passed"]
    for p in point["s"][:7]:
        p["window_ns_samples"] = [2] + [4] * 14
    assert spill.process_rules(point)["s"]["rule2"]["passed"]
    point["s"][7]["launch_ns_samples"] = [2] + [4] * 14
    assert not spill.process_rules(point)["s"]["rule2"]["passed"]
    assert spill.process_rules(point)["reload"]["rule2"]["flagged"] == []


def test_rule_three_counts_groups_and_flags_only_over_ten_percent():
    raws = [raw(100), raw(100), raw(100)]
    for context_point in raws[2]["reload"]:
        if spill.reload_key(context_point) in spill.RELOAD_KEYS[:4]:
            context_point["launch_ns_samples"] = [
                110 if spill.reload_key(context_point) == spill.RELOAD_KEYS[3] else 111
            ] * 15
    raws[2]["s"][0]["window_ns_samples"] = [111] * 15
    verdict = spill.rule_three(raws)
    assert verdict["reload"] == {
        "flagged": list(spill.RELOAD_KEYS[:3]),
        "allowed": 3,
        "passed": True,
    }
    assert verdict["s"] == {"flagged": [16384], "allowed": 1, "passed": True}
    raws[2]["s"][1]["window_ns_samples"] = [111] * 15
    assert not spill.rule_three(raws)["s"]["passed"]


def test_references_and_twelve_of_fifteen():
    assert spill.reference_ratio(100, 80, 110) == -2
    assert spill.reference_ratio(100, 120, 110) == 2
    assert spill.reference_ratio(100, 100, 109.99) is None
    assert spill.timing_reading([0.20] * 12 + [0.21] * 3) == "near low"
    assert spill.timing_reading([0.20] * 11 + [0.21] * 4) == "unresolved"
    assert spill.timing_reading([0.50] * 12 + [0.49] * 3) == "toward high"
    assert spill.timing_reading([0.50] * 11 + [0.49] * 4) == "unresolved"
    assert spill.timing_reading([0.20] * 14 + [None]) == "unresolved"


def test_flagged_references_propagate_only_to_their_readings():
    process = raw()
    for p in process["reload"]:
        time = {128: 100, 512: 104, 4096: 120}[p["frame_bytes_per_thread"]]
        p["launch_ns_samples"] = [time] * 15
    for frame in spill.FRAMES:
        points = spill.arm_readings([process] * 3, {("LD", 8, frame)})
        reading = spill.aggregate_arms(points)
        assert reading["LD", 8] == "unresolved"
        assert reading["LB", 8] == "near low"
        assert reading["LD", 9] == "near low"
    readings = spill.joint_readings(reading, points, {"passed": False}, {"points": []})
    assert all(not row["controls_passed"] for row in readings)
    assert all(c["reading"] == "unresolved" for row in readings for c in row["address_spaces"])


def test_s_cliff_first_crossing_and_inclusive_eight_kib():
    rows = [
        {"ws_bytes": ws, "latency_ns_samples": [10 if ws < 104 * 1024 else 30] * 15}
        for ws in spill.WORKING_SETS
    ]
    assert cliff(rows) == 102 * 1024
    center = spill.S_CLIFF_BYTES
    assert spill.s_control([center, center + 8192, center + 8193], [])["passed"]
    assert not spill.s_control([center, center + 8193, center + 8194], [])["passed"]
    assert not spill.s_control([center] * 3, [16384])["passed"]


def counter_receipt():
    return {
        "binary_sha256": "binary",
        "scope": "timed_local_load_loop",
        "includes_initialization_or_stores": False,
        "replay_settings": {"mode": "recorded"},
        "metric_names": {"hits": "local hit sectors", "requests": "local requested sectors"},
        "points": [
            {
                "arm": arm,
                "warps": warps,
                "frame_bytes_per_thread": frame,
                "hits": {128: 80, 512: 50 if arm == "LB" else 80, 4096: 50}[frame],
                "requests": 100,
            }
            for arm, warps, frame in sorted(spill.COUNTER_KEYS)
        ],
    }


def test_counter_boundaries_and_missing_or_wrong_scope():
    assert spill.counter_readings(None, "binary")["points"] == []
    before = counter_receipt()
    readings = spill.counter_readings(before, "binary")["points"]
    assert {r["reading"] for r in readings if r["arm"] == "LB"} == {"low"}
    assert {r["reading"] for r in readings if r["arm"] == "LD"} == {"high"}
    assert spill.hit_band(0.51) == spill.hit_band(0.79) == "undetermined"
    after = deepcopy(before)
    after["points"][0]["hits"] = 79
    assert not spill.counter_readings(after, "binary")["points"][0]["eligible"]
    after = deepcopy(before)
    after["scope"] = "whole_kernel"
    with pytest.raises(ValueError, match="timed body"):
        spill.counter_readings(after, "binary")
    with pytest.raises(ValueError, match="different binary"):
        spill.counter_readings(before, "other")


def capture_raw():
    from microbench import spill_l1_capture as capture

    process = raw()
    for point in process["s"]:
        point.update(config="S", threads=128, grid=1, smem_request_bytes=0, stride_words=32)
    keys = {(p["context"], *spill.reload_key(p)): p for p in process["reload"]}
    process["reload"] = [keys[key] for key in capture.reload_order()]
    for point in process["reload"]:
        steps_per_unit = spill.step_multiple(point["frame_bytes_per_thread"])
        point.update(
            grid=48,
            threads=32 * point["warps"],
            smem_request_bytes=0,
            reload_count=128,
            stride_words=1,
            steps_per_schedule_unit=steps_per_unit,
            kernel_steps=point["steps"] * steps_per_unit,
            sm_ids=[list(range(48)) for _ in range(15)],
            active_ctas_per_sm=2,
            registers_per_thread=32,
            local_bytes=0,
            static_shared_bytes=0,
            max_threads_per_block=1024,
        )
        if point["arm"] == "LB":
            point["original_lb_active_ctas_per_sm"] = 2
    for point in process["s"] + process["reload"]:
        point.update(sm_mhz_before=2000, sm_mhz_after=2000)
    process.update(warmup=3, stack_limits=[1024] * 5)
    return process


def test_formal_floor_placement_and_host_void():
    from microbench import spill_l1_capture as capture

    process = capture_raw()
    freeze = {
        "lengths": capture.lengths(process),
        "stack_limit": 1024,
        "resources": capture.runtime_resources(process),
    }
    host = {"status": "passed"}
    assert capture.formal_rules(process, freeze, host)[0] == []
    process["s"][0]["window_ns_samples"][0] = 999_999
    process["s"][0]["latency_ns_samples"][0] = 99.9999
    assert any("below 1.0 ms" in r for r in capture.formal_rules(process, freeze, host)[0])
    process["reload"][0]["sm_ids"][0][-1] = 0
    reasons, _ = capture.formal_rules(process, freeze, {"status": "failed"})
    assert any("48 SMs" in r for r in reasons) and "formal host check" in reasons
    for point in process["reload"]:
        for mapping in point["sm_ids"]:
            mapping[-1] = 0xFFFFFFFF
    reasons, _ = capture.formal_rules(process, freeze, host)
    assert any("48 SMs" in reason for reason in reasons)
    process["reload"][0]["steps"] += 1
    with pytest.raises(ValueError, match="traversal length"):
        capture.formal_rules(process, freeze, host)


def test_pilot_freezes_maximum_length_across_contexts():
    from microbench import spill_l1_capture as capture

    pilot = capture_raw()
    pilot.update(samples=3, warmup=1)
    target = spill.reload_key(pilot["reload"][0])
    for p in pilot["reload"]:
        p["launch_ns_samples"] = p["launch_ns_samples"][:3]
        p["sm_ids"] = p["sm_ids"][:6]
        if spill.reload_key(p) == target:
            p["steps"] += p["context"]
            p["kernel_steps"] = p["steps"] * spill.step_multiple(p["frame_bytes_per_thread"])
        p["sizing_trials"] = [
            {"steps": p["steps"] - 1, "launch_ns_samples": [2_400_000] * 3},
            {"steps": p["steps"], "launch_ns_samples": p["launch_ns_samples"]},
        ]
    for p in pilot["s"]:
        for field in ("launch_ns_samples", "window_ns_samples", "latency_ns_samples"):
            p[field] = p[field][:3]
        p["sizing_trials"] = [
            {field: p[field] for field in ("steps", "launch_ns_samples", "window_ns_samples")}
        ]
    schedule, freeze = capture.make_freeze(pilot)
    positions = [i for i, p in enumerate(pilot["reload"], 24) if spill.reload_key(p) == target]
    assert all(freeze["lengths"][i] == 133 for i in positions)
    assert [int(line) for line in schedule.splitlines()] == freeze["lengths"]
    selected = next(row for row in freeze["reload_sizing"] if spill.reload_key(row) == target)
    assert selected["selected_kernel_steps"] == 1064
    assert selected["selected_contexts"] == [5]
    assert selected["contexts"][0]["candidate_kernel_steps"] == [1024, 1032]
    assert selected["contexts"][0]["fastest_final_ns"] == 2_500_000
    pilot["reload"][0]["launch_ns_samples"][0] -= 1
    with pytest.raises(ValueError, match="below 2.5 ms"):
        capture.make_freeze(pilot)


def test_replacements_are_first_three_valid_and_startup_aborts():
    from microbench import spill_l1_capture as capture

    values = iter([False, True, False, True, True])
    runs = capture.select_processes(lambda i: {"ordinal": i, "valid": next(values)})
    assert [r["ordinal"] for r in runs if r["valid"]] == [2, 4, 5]
    assert len(capture.select_processes(lambda _: {"valid": False})) == 3
    attempted = []

    def fail_startup(index):
        attempted.append(index)
        raise RuntimeError("startup gate failed")

    with pytest.raises(RuntimeError, match="startup gate"):
        capture.select_processes(fail_startup)
    assert attempted == [1]


def test_untimed_coverage_checks_all_arms_geometry_and_return():
    from microbench import spill_l1_checks as checks

    points = []
    for arm, warps, frame in spill.RELOAD_KEYS:
        points.append(
            {
                "arm": arm,
                "warps": warps,
                "frame_bytes_per_thread": frame,
                "steps": 8 if frame == 4096 else 1,
                "threads_checked": 48 * 32 * warps,
                "mismatches": 0,
                "final_indices": [(w * 7) % (frame // 4) for w in range(warps)],
            }
        )
    receipt = {"global_base_alignment_bytes": 128, "grid": 48, "points": points}
    assert checks.coverage(receipt) == {"passed": True, "points": 60}
    for field, mutant in (("mismatches", 1), ("final_indices", [0] * 6), ("steps", 2)):
        wrong = deepcopy(receipt)
        wrong["points"][0][field] = mutant
        with pytest.raises(ValueError, match="Coverage"):
            checks.coverage(wrong)


def test_static_resources_and_old_kernels(monkeypatch):
    from microbench import spill_l1_checks as checks

    lines = ["arch = sm_121"]
    for arm in spill.ARMS:
        for frame in spill.FRAMES:
            symbol = f"spill_l1_{'local' if arm.startswith('L') else 'global'}_kernel"
            suffix = "true" if arm.endswith("D") else "false"
            lines += [
                f"Function {symbol}<{frame // 4}, {suffix}>:",
                f"REG:32 STACK:{frame if arm.startswith('L') else 0} SHARED:1024 LOCAL:0",
            ]
    lines += ["Function carveout_probe_chase_kernel<3>:", "REG:26 STACK:0 SHARED:1024 LOCAL:0"]
    report = "\n".join(lines)
    assert len(checks.resources(report)) == 13
    with pytest.raises(ValueError, match="STACK/LOCAL"):
        checks.resources(report.replace("STACK:4096", "STACK:4100", 1))

    def unexpected_process(*args, **kwargs):
        pytest.fail("Historical source checks must run without starting a process")

    monkeypatch.setattr(checks.subprocess, "Popen", unexpected_process)
    record = checks.legacy_checks()
    assert record["s_kernel"] == "identical"
    assert record["source_sha256"] == checks.LEGACY_SOURCE_SHA256


@pytest.mark.parametrize(
    ("path", "before", "after", "pin"),
    [
        ("microbench/src/m2_kernels.cuh", b"to 128 B/warp", b"to 129 B/warp", "lb_kernel"),
        ("microbench/src/spill_l1_local.cuh", b"to 128 B/warp", b"to 129 B/warp", "lb_kernel"),
        ("microbench/src/spill_l1_chase.cuh", b"smem_touch = 0u", b"smem_touch = 1u", "s_kernel"),
        ("microbench/spill_l1_cliff.py", b"median(lats[:3])", b"median(lats[:4])", "cliff"),
    ],
)
def test_static_source_pins_reject_one_changed_byte(
    monkeypatch, tmp_path, path, before, after, pin
):
    from microbench import spill_l1_checks as checks

    assert len(before) == len(after)
    assert sum(a != b for a, b in zip(before, after, strict=True)) == 1
    for source in (
        "microbench/src/m2_kernels.cuh",
        "microbench/src/spill_l1_local.cuh",
        "microbench/src/spill_l1_chase.cuh",
        "microbench/spill_l1_cliff.py",
    ):
        data = (checks.ROOT / source).read_bytes()
        if source == path:
            assert data.count(before) == 1
            data = data.replace(before, after, 1)
        target = tmp_path / source
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    monkeypatch.setattr(checks, "ROOT", tmp_path)
    with pytest.raises(ValueError, match=rf"{path} differs from the registered {pin}"):
        checks.legacy_checks()


def test_static_source_checks_reject_a_duplicate_cliff(monkeypatch):
    from microbench import spill_l1_checks as checks

    source_text = checks.source_text

    def duplicated(path):
        text = source_text(path)
        return (
            text + "\nasync def cliff(points):\n    pass\n" if path.endswith("_cliff.py") else text
        )

    monkeypatch.setattr(checks, "source_text", duplicated)
    with pytest.raises(ValueError, match="exactly one cliff function"):
        checks.legacy_checks()


def test_static_instruction_proof_is_bound_to_actual_back_edge():
    from microbench import spill_l1_checks as checks

    artifact = {
        "arm": "LB",
        "frame_bytes_per_thread": 512,
        "backwards_edges": [(16, 32)],
        "scalar_load_addresses": [16],
        "sass": [(16, "LDL", "R1,[R2]", None), (32, "BRA", "0x10", "@P1")],
    }
    explanation = {"addresses": [16, 32], "detail": "explanation in reviewed receipt"}
    proof = {
        "arm": "LB",
        "frame_bytes_per_thread": 512,
        "load_loop_back_edges": [[16, 32]],
        "body_scalar_load_addresses": [16],
        "loads_per_step": 128,
        "load_terms": [{"addresses": [16], "executions_per_step": 128}],
        "loop_trip_count": explanation,
        "dependency_and_warp_offsets": explanation,
        "init_and_sink_outside_body": explanation,
    }
    assert checks.reviewed_instances({"instances": [proof]}, {"instances": [artifact]})["passed"]
    proof["load_loop_back_edges"] = [[0, 32]]
    with pytest.raises(ValueError, match="actual load-loop back edges"):
        checks.reviewed_instances({"instances": [proof]}, {"instances": [artifact]})


def test_judge_keeps_replacement_process_ids_and_separate_joint_controls():
    process = raw()
    for point in process["s"]:
        duration = 100 if point["ws_bytes"] < 104 * 1024 else 300
        point["window_ns_samples"] = [duration] * 15
        point["latency_ns_samples"] = [duration / point["steps"]] * 15
    for point in process["reload"]:
        frame = point["frame_bytes_per_thread"]
        high = point["arm"] in {"LD", "GB"}
        time = {128: 100, 512: 116 if high else 102, 4096: 120}[frame]
        point["launch_ns_samples"] = [time] * 15

    record = {
        "binary_sha256": "binary",
        "runs": [{"process": i, "raw": process, "valid": i in {1, 3, 5}} for i in range(1, 6)],
    }
    result = spill.judge(record, counter_receipt())
    assert result["status"] == "reported"
    scope = result["timing_scope"]
    assert scope["interval"] == "complete CUDA launch"
    assert scope["logical_initialization_words_written_per_lane"] == {128: 32, 512: 128, 4096: 1024}
    assert scope["logical_words_loaded_per_lane_per_step"] == 128
    assert {r["process"] for r in result["s_control"]["process_cliffs"]} == {1, 3, 5}
    row = result["joint"][0]
    assert row["footprint_kib"] == 128 and row["controls_passed"]
    assert row["load_pattern"] == row["latency_hiding"] == "supported"
    assert "prefetching" in row["load_pattern_limitation"]
    assert row["address_spaces"][0]["contexts_in_direction_by_process"] == [
        {"process": i, "contexts_in_direction": 5} for i in (1, 3, 5)
    ]


def test_instruction_proof_rejects_wrong_unrolled_count_and_in_loop_store():
    from microbench import spill_l1_checks as checks

    artifact = {
        "arm": "LD",
        "frame_bytes_per_thread": 512,
        "backwards_edges": [(16, 48)],
        "scalar_load_addresses": [16, 32],
        "sass": [
            (16, "LDL", "R1,[R2]", None),
            (32, "LDL", "R2,[R1]", None),
            (48, "BRA", "0x10", "@P1"),
        ],
    }
    explanation = {"addresses": [16, 32], "detail": "explanation in reviewed receipt"}
    proof = {
        "arm": "LD",
        "frame_bytes_per_thread": 512,
        "load_loop_back_edges": [[16, 48]],
        "body_scalar_load_addresses": [16, 32],
        "loads_per_step": 128,
        "load_terms": [{"addresses": [16, 32], "executions_per_step": 64}],
        "loop_trip_count": explanation,
        "dependency_and_warp_offsets": explanation,
        "init_and_sink_outside_body": explanation,
    }
    assert checks.reviewed_instances({"instances": [proof]}, {"instances": [artifact]})["passed"]
    proof["load_terms"][0]["executions_per_step"] = 63
    with pytest.raises(ValueError, match="126 dynamic loads"):
        checks.reviewed_instances({"instances": [proof]}, {"instances": [artifact]})
    proof["load_terms"][0]["executions_per_step"] = 64
    artifact["sass"].append((40, "STL", "[R1],R2", None))
    with pytest.raises(ValueError, match="store in the repeated body"):
        checks.reviewed_instances({"instances": [proof]}, {"instances": [artifact]})


def test_matched_pairs_require_same_residency_and_stable_attributes():
    from microbench import spill_l1_capture as capture

    process = capture_raw()
    mirror = next(p for p in process["reload"] if p["arm"] == "GB")
    mirror["active_ctas_per_sm"] += 1
    with pytest.raises(capture.VoidProcess, match="residency"):
        capture.validate_placement(process)
    process["reload"][0]["registers_per_thread"] += 1
    with pytest.raises(ValueError, match="changed between contexts"):
        capture.runtime_resources(process)


def test_lb_loop_compares_encoding_and_relative_targets():
    from microbench import spill_l1_checks as checks

    original = [
        [0x10, "LDL R1, [R2]", "0x" + "1" * 16, "0x" + "2" * 16],
        [0x20, "@P0 BRA 0x10", "0x" + "3" * 16, "0x" + "4" * 16],
    ]
    moved = deepcopy(original)
    moved[0][0] += 0x40
    moved[1][0] += 0x40
    moved[1][1] = "@P0 BRA 0x50"
    assert checks.normalized_lb_loop(original) == checks.normalized_lb_loop(moved)
    moved[1][3] = "0x" + "5" * 16
    assert checks.normalized_lb_loop(original) != checks.normalized_lb_loop(moved)
    moved[1].pop()
    with pytest.raises(ValueError, match="control word"):
        checks.normalized_lb_loop(moved)


def test_reduction_records_receipts_and_ignores_void_processes():
    record = {
        "binary_sha256": "binary",
        "freeze_sha256": "freeze",
        "runs": [
            {"process": 1, "valid": False},
            {"process": 2, "valid": True, "raw": raw()},
        ],
    }
    reduced = spill.reduce_capture(record)
    assert reduced["binary_sha256"] == "binary" and reduced["freeze_sha256"] == "freeze"
    (run,) = reduced["processes"]
    assert run["process"] == 2
    assert len(run["reload"]) == 60 and len(run["s"]) == 24
    assert run["reload"][0]["median_context_launch_ns"] == run["s"][0]["median_window_ns"]


def test_static_lb_proof_requires_all_three_exact_matches():
    from microbench import spill_l1_checks as checks

    proofs = [
        {"frame_bytes_per_thread": frame, "resources_identical": True, "loop_identical": True}
        for frame in spill.FRAMES
    ]
    assert checks.lb_matches(proofs)
    assert not checks.lb_matches(proofs[:2])
    proofs[0]["loop_identical"] = False
    assert not checks.lb_matches(proofs)
