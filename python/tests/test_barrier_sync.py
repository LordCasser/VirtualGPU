"""CPU-only checks of the per-barrier sync charge's test
(docs/results/analysis/v0.3-barrier-sync-form-registration.md)."""

import json

import jsonschema
import pytest

from microbench import long_capture, long_launch
from validation import barrier_sass
from validation import barrier_sync as bs


def sass_text(counts, outside=None):
    lines = []
    for (b, stage, warps), bars in counts.items():
        lines.append(
            f"\t\tFunction : _Z23barrier_pipeline_kernelILi{b}ELi{stage}ELi{warps}EEvPK5uint4Pfmii"
        )
        lines.append("        /*0010*/                   LDGSTS.E.BYPASS.128 [R0], [R2.64] ;")
        for i in range(bars):
            pc = 0x20 + i * 0x10
            if (b, stage, warps) == outside and i == 0:
                pc = 0
            lines.append(f"        /*{pc:04x}*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;")
        lines.append("        /*0120*/                   @P0 BRA 0x10 ;")
    return "\n".join(lines) + "\n"


def resources_text(keys, stack=0, local=0):
    return "".join(
        f" Function void barrier_pipeline_kernel<{b}, {s}, {w}>(uint4 const*, float*, unsigned long, int, int):\n"
        f"  REG:40 STACK:{stack} SHARED:0 LOCAL:{local} CONSTANT[0]:400\n"
        for b, s, w in keys
    )


ALL = [(b, s, w) for b in bs.BARRIERS for s in (4096, 16384) for w in (4, 8)]


def test_mode_is_opt_in_and_identified_by_its_design_fields():
    assert "barrier-pipeline" in long_capture.OPT_IN_MODES
    assert "barrier-pipeline" not in long_capture.MODES
    row = {
        "barriers_per_step": 4,
        "num_warps": 8,
        "stage_bytes": 4096,
        "mma_chain_len": 16,
        "ctas_per_sm": 2,
    }
    assert (
        long_launch.identity("barrier-pipeline", ("barrier_pipeline",), row)["barriers_per_step"]
        == 4
    )
    assert long_launch.pilot_target("barrier-pipeline", row) == long_launch.PILOT_MIN_NS


def test_sass_check_needs_b_barriers_and_no_local_memory_in_every_instance():
    def check(sass, resources):
        return bs.sass_instances(
            barrier_sass.parse_sass(sass), barrier_sass.parse_resources(resources)
        )

    good = {k: k[0] for k in ALL}
    key = "B4_S4096_W8"
    report = check(sass_text(good), resources_text(ALL))
    assert len(report) == 24 and all(row["status"] == "passed" for row in report.values())
    bad = {**good, (4, 4096, 8): 3}
    out = check(sass_text(bad), resources_text(ALL))[key]
    assert out["status"] == "failed" and out["bar_sync"] == 3
    assert check(sass_text(good), resources_text(ALL, local=8))[key]["status"] == "failed"
    assert check(sass_text(good), resources_text(ALL, stack=8))[key]["status"] == "failed"
    assert check(sass_text(good), resources_text(ALL[1:]))["B0_S4096_W4"]["status"] == "failed"
    assert (
        check(sass_text(good, outside=(4, 4096, 8)), resources_text(ALL))[key]["status"] == "failed"
    )
    no_copy = sass_text(good).replace("LDGSTS.E.BYPASS.128", "NOP")
    assert check(no_copy, resources_text(ALL))[key]["status"] == "failed"


def test_the_form_constant_is_the_barrier_step_empty_step_slope():
    m = {e["num_warps"]: e["overhead_ns"]["value"] for e in bs.barrier_step_ns()}
    assert m[4] == pytest.approx(7.80, abs=0.01) and m[8] == pytest.approx(10.92, abs=0.01)


def comparison_body(steps, *, b_register=20, fourth_accumulator=60):
    body = []

    def add(op, operands="", pred=None):
        body.append((len(body) * 16, pred, op, operands))

    for _ in range(steps):
        for lane in range(2):
            add("LDGSTS.E.BYPASS.128", f"[R{lane}], [R8.64]")
        add("LDGDEPBAR")
        add("DEPBAR.LE", "SB0, 0x0")
        add("BAR.SYNC.DEFER_BLOCKING", "0x0")
        add("LDSM.16.M88.4", "R20, [R0]")
        add("LDSM.16.M88.4", "R30, [R0+0x800]")
        target = (len(body) + 1) * 16
        skip = target + 5 * 16
        add("BRA", hex(skip), "@P1")
        for acc in (40, 44, 48, fourth_accumulator):
            add("HMMA.16816.F32", f"R{acc}, R30, R{b_register}, R{acc}")
        add("BRA", hex(target), "@P2")
        add("BAR.SYNC.DEFER_BLOCKING", "0x0")
    add("IADD3", "R5, R5, 0x1, RZ")
    add("BRA.U", "UP0, 0x0")
    return body


def test_sass_comparison_reports_reference_unrolling_and_lists_code_changes():
    reference, candidate = ("reference", 4096, 4), (2, 4096, 4)
    usage = {reference: (0, 0), candidate: (0, 0)}
    bodies = {reference: comparison_body(2), candidate: comparison_body(1)}
    encodings = {key: ["0x0000000000000000"] * (2 * len(body)) for key, body in bodies.items()}
    report = barrier_sass.compare_pair(bodies, usage, encodings, 4096, 4)
    assert report["status"] == "failed"
    assert report["reference"]["outer_back_edges"][0]["steps"] == 2
    assert report["barrier_pipeline"]["outer_back_edges"][0]["steps"] == 1
    assert any("IADD3" in line for line in report["instruction_diff"])
    bodies[reference] = bodies[candidate]
    encodings[reference] = encodings[candidate]
    assert barrier_sass.compare_pair(bodies, usage, encodings, 4096, 4)["status"] == "passed"
    encodings[reference] = [*encodings[candidate][:-1], "0x0000000000000001"]
    report = barrier_sass.compare_pair(bodies, usage, encodings, 4096, 4)
    assert report["status"] == "failed" and report["instruction_diff"]


@pytest.mark.parametrize(
    ("changes", "reason"),
    [({"b_register": 30}, "MMA B"), ({"fourth_accumulator": 40}, "independent")],
)
def test_sass_comparison_rejects_wrong_mma_sources_or_chains(changes, reason):
    with pytest.raises(ValueError, match=reason):
        barrier_sass.normalized_steps(comparison_body(1, **changes), 4096, 4)


def test_form_adds_only_the_schema_field():
    baseline, form = map(json.loads, bs.profile_pair(bs.PROFILE.read_bytes()))
    schema = json.loads((bs.ROOT / "schemas/gpu_profile.schema.json").read_text())
    jsonschema.Draft202012Validator(schema).validate(form)
    assert form["measured"]["pipeline"].pop("barrier_step_ns") == bs.barrier_step_ns()
    assert form == baseline


@pytest.mark.parametrize(("stage", "warps", "count"), [(4096, 8, 0), (16384, 4, 16)])
def test_point_ir_counts_the_registered_work(stage, warps, count):
    row = dict(
        num_warps=warps,
        stage_bytes=stage,
        mma_chain_len=count,
        ctas_per_sm=2,
        barriers_per_step=2,
    )
    irs, cache = bs.point_irs(bs.recheck(), row, 48)
    assert cache == "warm"
    for ir in irs:
        assert ir["launch"]["grid"] == [96, 1, 1]
        assert ir["resources"]["static_smem_bytes"] == stage
        loop = ir["body"]["pipeline_loop"]
        assert loop["async_copy"] == "async_element"
        assert loop["num_stages"] == 1 and loop["prefetch_distance"] == 0
        ops = {op["kind"]: op for op in loop["ops"]}
        assert ops["gmem_load"]["nominal_bytes_per_cta"] == stage
        assert ops["gmem_load"]["transfer_width_bytes"] == 16
        assert ops["smem_load"]["bytes_per_cta"] == stage
        assert "smem_store" not in ops
        assert ops["barrier"]["count"] == 2
        if count:
            assert ops["mma"]["count"] == count * warps
        else:
            assert "mma" not in ops


@pytest.mark.parametrize("warps", [4, 8])
def test_form_reads_the_loop_barrier_count(warps):
    rm = bs.recheck()
    current, form = bs.profile_pair(bs.PROFILE.read_bytes())
    slope = next(p["overhead_ns"]["value"] for p in bs.barrier_step_ns() if p["num_warps"] == warps)
    row = dict(num_warps=warps, stage_bytes=4096, mma_chain_len=0, ctas_per_sm=1)
    for count in bs.BARRIERS:
        row["barriers_per_step"] = count
        before = bs.per_step_ns(rm, row, current, 1)
        after = bs.per_step_ns(rm, row, form, 1)
        if count <= 1:
            assert bs.same_bits(before, after)
        else:
            assert after - before == pytest.approx((count - 1) * slope, abs=1e-8)


def test_freeze_rejects_a_run_that_started_capture(tmp_path):
    (tmp_path / "capture-state.json").write_text("{}")
    with pytest.raises(ValueError, match="before formal capture"):
        bs.freeze(tmp_path, tmp_path / "sass-check.json", tmp_path / "frozen.json")


def frozen_and_run(tmp_path, base_error=0.05, form_error=0.05, valid=5):
    points, merged = {}, []
    for warps in (4, 8):
        for stage in (4096, 16384):
            for mma in (0, 16):
                for cps in (1, 2):
                    for b in bs.BARRIERS:
                        row = {
                            "barriers_per_step": b,
                            "num_warps": warps,
                            "stage_bytes": stage,
                            "mma_chain_len": mma,
                            "ctas_per_sm": cps,
                        }
                        measured = 100.0 + 10.0 * b
                        current = 100.0 * (1 + base_error)
                        form = current if b <= 1 else measured * (1 + form_error)
                        points[bs.point_key(row)] = {"current_ns": current, "form_ns": form}
                        merged.append({**row, "ns_per_step_samples": [measured] * 5})
    rounds = [{"results": {"barrier-pipeline": {"status": "valid"}}}] * valid
    state = {"rounds": rounds, "rule_three": {"barrier-pipeline": {"status": "passed"}}}
    (tmp_path / "capture-state.json").write_text(json.dumps(state))
    (tmp_path / "merged-barrier-pipeline.json").write_text(json.dumps({"barrier_pipeline": merged}))
    return {"points": points, "excluded": {}, "fixed_sync_ns_8_warps_one_buffer": 29.2}


def test_score_applies_the_gate_and_the_pass_rule(tmp_path):
    out = bs.score(frozen_and_run(tmp_path), tmp_path)
    assert out["judged_configurations"] == 16 and out["test_points"] == 64
    assert out["verdict"] == "passed"
    assert out["fixed_sync_ns_8_warps_one_buffer"] == 29.2
    assert set(out["first_barrier_ns_8_warps"].values()) == {10.0}
    assert bs.score(frozen_and_run(tmp_path, form_error=0.12), tmp_path)["verdict"] == "not passed"
    # The base step missed by more than 10%: no configuration is judged.
    out = bs.score(frozen_and_run(tmp_path, base_error=0.3), tmp_path)
    assert out["verdict"].startswith("not judged (fewer than 8")
    out = bs.score(frozen_and_run(tmp_path, valid=4), tmp_path)
    assert out["verdict"] == "not judged (capture not qualified)"
