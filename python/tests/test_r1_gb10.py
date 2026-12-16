"""Synthetic checks for the offline GB10 R1 preparation."""

import json
import math
import shutil
import subprocess
from fractions import Fraction
from hashlib import sha256
from types import SimpleNamespace

import pytest

from microbench import long_launch, r1_gb10_capture, sync_load_share
from validation import r1_gb10 as r1
from validation import r1_gb10_sources


def test_prediction_uses_the_same_ir_and_profile_for_both_forms(monkeypatch):
    profile = b"{}"
    monkeypatch.setattr(r1, "PROFILE_SHA256", sha256(profile).hexdigest())

    def ir(steps):
        return json.dumps({"body": {"pipeline_loop": {"trip_counts": steps}}}).encode()

    pairs = {key: (ir(5), ir(11)) for key in r1.POINTS}
    settings = []

    def predict(irs, profile_text, **kwargs):
        assert profile_text == "{}"
        assert irs == [raw.decode() for pair in pairs.values() for raw in pair]
        settings.append(kwargs)
        return [{"status": "ok", "makespan_ns": ns} for ns in [11, 23] * len(pairs)]

    assert len(pairs) == 24
    assert len(r1.JUDGED_DEFAULT) == 9
    result = r1.prediction_slopes(profile, pairs, predict)
    assert all(
        row["base"]["ns_per_step"] == row["r1"]["ns_per_step"] == 2 for row in result.values()
    )
    assert settings == [
        {"l2_state": "warm", "draws": 0, "seed": 17, "sync_l1_reuse": enabled}
        for enabled in (False, True)
    ]
    with pytest.raises(ValueError, match="profile or prediction inventory"):
        r1.prediction_slopes(b"[]", pairs, predict)
    with pytest.raises(ValueError, match="output"):
        r1.prediction_slopes(profile, pairs, lambda *_args, **_kwargs: [])


@pytest.fixture
def captures():
    points = []
    for level, ctas, sharing, load in r1.POINTS.values():
        points.append(
            {
                "level": level,
                "ctas_per_sm": ctas,
                "sharing": sharing,
                "load": load,
                "region_bytes": (64 << 10) if level == "l2" else (4 << 20),
                "dynamic_smem_bytes": {1: 101376, 2: 50176, 3: 33024, 4: 24576}[ctas],
                "ctas_per_sm_fit": ctas,
                "steps": 1500,
                "launch_ns_samples": [1_500_000] * 15,
                "smids_by_launch": [list(range(48)) * ctas for _ in range(18)],
                "sm_mhz_before": 1000,
                "sm_mhz_after": 1000,
            }
        )
    raw = {
        "compute_capability": 121,
        "sm_count": 48,
        "smid_slots": 48,
        "samples": 15,
        "warmup": 3,
        "shared_mem_per_sm_bytes": 102400,
        "reserved_shared_mem_per_cta_bytes": 1024,
        "points": points,
    }
    _, schedule = long_launch.freeze(sync_load_share.MODE, raw)
    return schedule, [
        {"host_check": {"status": "passed"}, "raw": json.loads(json.dumps(raw))} for _ in range(3)
    ]


def test_one_host_void_is_replaced_but_two_are_not(captures):
    schedule, runs = captures
    void = {"host_check": {"status": "failed"}, "raw": {}}
    report = r1.reduce_processes(schedule, [void, *runs])
    assert report["status"] == "qualified"
    assert report["host_voids"] == [0]
    assert set(report["measured"].values()) == {1000}
    assert r1.reduce_processes(schedule, [void, void, *runs])["status"] == "not decided"
    assert r1.reduce_processes(schedule, [*runs, void])["status"] == "not decided"


@pytest.mark.parametrize("level, status", [("dram", "qualified"), ("l2", "not decided")])
def test_any_launch_placement_violation_is_retained(captures, level, status):
    schedule, runs = captures
    row = next(p for p in runs[1]["raw"]["points"] if p["level"] == level)
    row["smids_by_launch"][0][0] = 1
    report = r1.reduce_processes(schedule, runs)
    assert report["status"] == status
    key = "/".join(str(row[field]) for field in sync_load_share.KEY_FIELDS)
    assert report["flags"][key] == [
        {"process": 1, "reason": "observed placement does not match the requested CTA count"}
    ]


def test_incomplete_dram_trace_does_not_void_l2(captures):
    schedule, runs = captures
    row = next(p for p in runs[1]["raw"]["points"] if p["level"] == "dram")
    del row["launch_ns_samples"]
    report = r1.reduce_processes(schedule, runs)
    key = "/".join(str(row[field]) for field in sync_load_share.KEY_FIELDS)
    assert report["status"] == "qualified"
    assert key not in report["measured"]
    assert {"process": 1, "reason": "incomplete launch trace"} in report["flags"][key]


def test_strict_capture_thresholds(captures):
    schedule, runs = captures
    row = next(p for p in runs[2]["raw"]["points"] if p["level"] == "l2")
    row["launch_ns_samples"] = [1_500_000] * 7 + [1_650_000] * 7 + [2_250_000]
    assert r1.reduce_processes(schedule, runs)["status"] == "qualified"
    row["launch_ns_samples"][-1] += 1
    report = r1.reduce_processes(schedule, runs)
    assert report["status"] == "not decided"
    key = "/".join(str(row[field]) for field in sync_load_share.KEY_FIELDS)
    assert {"process": 2, "reason": "rule 2"} in report["flags"][key]
    row["launch_ns_samples"] = [1_650_000] * 15
    assert r1.reduce_processes(schedule, runs)["status"] == "qualified"
    row["launch_ns_samples"] = [1_650_001] * 15
    report = r1.reduce_processes(schedule, runs)
    assert {"process": None, "reason": "rule 3"} in report["flags"][key]


def test_exclusive_rule1_flags_are_reported_without_voiding_l2(captures):
    schedule, runs = captures
    row = next(p for p in runs[0]["raw"]["points"] if p["level"] == "l2")
    row["launch_ns_samples"] = [1_320_000] * 4 + [1_500_000] * 11
    report = r1.reduce_processes(schedule, runs)
    assert report["status"] == "qualified"
    assert report["rule1_counts"][0]["l2"] == {"evaluated": 20, "inclusive": 0, "exclusive": 1}
    row["launch_ns_samples"] = [1_320_000] * 5 + [1_500_000] * 10
    report = r1.reduce_processes(schedule, runs)
    assert report["status"] == "not decided"
    assert report["rule1_counts"][0]["l2"] == {"evaluated": 20, "inclusive": 1, "exclusive": 1}


@pytest.fixture
def pilot_raw(captures):
    _, runs = captures
    pilot = runs[0]["raw"]
    pilot.update(samples=3, warmup=1)
    for point in pilot["points"]:
        point["launch_ns_samples"] = point["launch_ns_samples"][:3]
        point["smids_by_launch"] = point["smids_by_launch"][:4]
        point["sizing_trials"] = [{"launch_ns_samples": point["launch_ns_samples"]}]
    return pilot


def test_export_is_timing_free_and_rejects_leaked_fields(pilot_raw):
    pilot = pilot_raw
    original = json.dumps(pilot).encode()
    export, receipt = r1.export_pilot(original)
    design = json.loads(export)
    assert len(design) == 24
    assert receipt["pilot_sha256"] == sha256(original).hexdigest()
    assert receipt["design_sha256"] == sha256(export).hexdigest()
    assert b"launch_ns_samples" not in export and b"1500000" not in export
    design[0]["launch_ns_samples"] = [1_500_000] * 3
    with pytest.raises(ValueError, match="timing-free allowlist"):
        r1.validate_pilot_design(design)
    del design[0]["launch_ns_samples"]
    design[0]["steps"] = {"launch_ns_samples": [1_500_000]}
    with pytest.raises(ValueError, match="integer length"):
        r1.validate_pilot_design(design)


def test_freeze_checks_receipts_and_exact_barrier_control(pilot_raw, monkeypatch):
    import virtualgpu

    from validation.barrier_sync import recheck

    monkeypatch.setattr(virtualgpu, "_core", SimpleNamespace(), raising=False)
    builder = recheck()
    design, receipt = r1.export_pilot(r1.json_bytes(pilot_raw))
    schedule, record = r1.frozen_schedule(pilot_raw)
    inputs = {
        "binary": b"binary",
        "sass": b"sass",
        "resources": b"resources",
        "schedule": schedule,
        "schedule_record": r1.json_bytes(record),
    }
    receipt["binary_sha256"] = sha256(inputs["binary"]).hexdigest()
    inputs["sass_receipt"] = r1.json_bytes(
        {
            "mode": sync_load_share.MODE,
            "architecture": "sm_121",
            "status": "passed",
            **{
                f"{name}_sha256": sha256(inputs[name]).hexdigest()
                for name in ("binary", "sass", "resources")
            },
        }
    )
    profile = b"{}"
    monkeypatch.setattr(r1, "PROFILE_SHA256", sha256(profile).hexdigest())

    registrations = {"registration.md": "a" * 64}
    sources = {"workflow.py": "b" * 64}
    receipt.update(
        pilot_release_sha256="c" * 64,
        device_record_sha256="d" * 64,
        registrations=registrations,
        sources=sources,
        static_inputs={name: sha256(inputs[name]).hexdigest() for name in r1.STATIC_INPUTS},
    )
    r1.check_pilot_provenance(r1.json_bytes(receipt), registrations, sources, inputs)
    with pytest.raises(ValueError, match="released registration"):
        r1.check_pilot_provenance(
            r1.json_bytes(receipt), registrations, sources, {**inputs, "resources": b"changed"}
        )
    with pytest.raises(ValueError, match="released registration"):
        r1.check_pilot_provenance(
            r1.json_bytes({**receipt, "run_dir": "/private"}), registrations, sources, inputs
        )

    def predictor(irs, _profile, **_options):
        steps = [json.loads(ir)["body"]["pipeline_loop"] for ir in irs]
        return [{"status": "ok", "makespan_ns": 20 + 2 * row["trip_counts"]} for row in steps]

    core = SimpleNamespace(predict_batch=predictor)
    predictions, irs, hashes = r1.freeze_predictions(
        design, r1.json_bytes(receipt), inputs, profile, builder, core
    )
    assert len(predictions) == len(irs) == 24
    assert all(row["base"]["ns_per_step"] == 2 for row in predictions.values())
    assert hashes["binary"] == receipt["binary_sha256"]
    with pytest.raises(ValueError, match="pilot export receipt"):
        r1.freeze_predictions(
            design,
            r1.json_bytes({**receipt, "binary_sha256": "0" * 64}),
            inputs,
            profile,
            builder,
            core,
        )

    def changed_control(irs, _profile, **_options):
        rows = [json.loads(ir)["body"]["pipeline_loop"] for ir in irs]
        return [
            {"status": "ok", "makespan_ns": 20 + row["ops"][-1]["count"] * row["trip_counts"]}
            for row in rows
        ]

    core.predict_batch = changed_control
    with pytest.raises(ValueError, match="two barriers"):
        r1.freeze_predictions(design, r1.json_bytes(receipt), inputs, profile, builder, core)


def test_registered_ir_geometry_and_barrier_control(captures, monkeypatch):
    import virtualgpu

    from validation.barrier_sync import recheck

    monkeypatch.setattr(virtualgpu, "_core", SimpleNamespace(), raising=False)
    builder = recheck()

    _, runs = captures
    design = [
        {
            name: point[name]
            for name in (*long_launch.DESIGN_FIELDS[sync_load_share.MODE]["points"], "steps")
        }
        for point in runs[0]["raw"]["points"]
    ]
    pairs = r1.point_irs(design, builder)
    assert set(pairs) == r1.POINTS.keys()
    for key in ("l2/3/a_only/default", "l2/4/none/cg", "dram/2/full/default"):
        short, full = map(json.loads, pairs[key])
        level, ctas, sharing, load = r1.POINTS[key]
        assert full["launch"]["grid"] == [48 * ctas, 1, 1]
        pipe = full["body"]["pipeline_loop"]
        assert pipe["trip_counts"] == 1500
        assert short["body"]["pipeline_loop"]["trip_counts"] == 750
        assert pipe["num_stages"] == 1 and pipe["async_copy"] == "none"
        assert [op["kind"] for op in pipe["ops"]] == [
            "gmem_load",
            "gmem_load",
            "smem_load",
            "smem_store",
            "mma",
            "barrier",
        ]
        assert [op["nominal_bytes_per_cta"] for op in pipe["ops"][:2]] == [8192, 8192]
        assert pipe["ops"][-2]["count"] == 32 and pipe["ops"][-1]["count"] == 1
        for tensor in full["tensors"]:
            operand = tensor["id"]
            shared = sharing == "full" or (sharing == "a_only" and operand == "a")
            rows = full["access_map"][operand]["entries"]
            assert rows[49][2] == (1 if shared else 49) * 8192
            assert rows[49][6] == (0 if level == "l2" else 48 * ctas * 8192)
            assert tensor["cache_policy"] == ("default" if load == "default" else "bypass_l1")
    control = r1.point_irs(design, builder, barriers=2)
    assert json.loads(control[key][1])["body"]["pipeline_loop"]["ops"][-1]["count"] == 2


def test_startup_requires_integrated_gb10_and_propagates_gate_failure(tmp_path, monkeypatch):
    def thermal(binary, report, warmup):
        assert binary == tmp_path / "binary"
        assert report == tmp_path / "thermal-timeout.json"
        assert warmup == r1_gb10_capture.long_capture.WARMUP_SECONDS
        raise RuntimeError("thermal gate did not pass")

    def unexpected_host(*_args):
        pytest.fail("host gate must follow a passed thermal gate")

    monkeypatch.setattr(r1_gb10_capture.long_capture, "thermal_gate", thermal)
    monkeypatch.setattr(
        r1_gb10_capture.long_capture.host_quiet, "wait_for_quiet_host", unexpected_host
    )
    with pytest.raises(ValueError, match="integrated"):
        r1_gb10_capture.startup_gates(tmp_path / "binary", tmp_path, {"sm_count": 48})
    with pytest.raises(RuntimeError, match="thermal gate"):
        r1_gb10_capture.startup_gates(
            tmp_path / "binary", tmp_path, {"sm_count": 48, "integrated": True}
        )


def test_wsl_cannot_skip_the_desktop_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(r1_gb10_capture.platform, "release", lambda: "Microsoft WSL2")
    monkeypatch.setattr(
        r1_gb10_capture.long_capture,
        "round_gates",
        lambda *_args: lambda: {"desktop_quiet": {"status": "not_applicable"}},
    )
    with pytest.raises(RuntimeError, match="desktop gate"):
        r1_gb10_capture.startup_gates(
            tmp_path / "binary", tmp_path, {"sm_count": 48, "integrated": True}
        )


def test_decision_order_and_all_cg_controls():
    def pred(base, fitted):
        return {"base": {"ns_per_step": base}, "r1": {"ns_per_step": fitted}}

    predictions = {key: pred(100, 100) for key in r1.POINTS}
    measured = {key: 100 for key, point in r1.POINTS.items() if point[0] == "l2"}
    judged = sorted(r1.JUDGED_DEFAULT)
    for key in judged[:3]:
        predictions[key] = pred(120, 102)
    predictions[judged[3]] = pred(100, 102)
    cg = next(key for key in r1.POINTS if key.startswith("dram/") and key.endswith("/cg"))
    predictions[cg] = pred(100, math.nextafter(100, math.inf))
    assert r1.score_predictions(predictions, measured, "qualified")["verdict"] == "not decided"

    predictions[judged[3]] = pred(120, 102)
    assert r1.score_predictions(predictions, measured, "qualified")["verdict"] == "reject on GB10"
    predictions[cg] = pred(100, 100)
    assert r1.score_predictions(predictions, measured, "not decided")["verdict"] == "not decided"
    assert r1.score_predictions(predictions, measured, "qualified")["verdict"] == "adopt on GB10"

    for key in judged[:4]:
        predictions[key] = pred(120, 110)
    assert r1.score_predictions(predictions, measured, "qualified")["verdict"] == "reject on GB10"
    for key in judged[:4]:
        predictions[key] = pred(160, 125)
    assert not r1.score_predictions(predictions, measured, "qualified")["both_wrong"]
    for key in judged[:4]:
        predictions[key] = pred(160, 126)
    assert r1.score_predictions(predictions, measured, "qualified")["both_wrong"]


def test_approval_checks_published_sha_and_actual_input_bytes(tmp_path, monkeypatch, pilot_raw):
    files = {"pilot-design.json": b"design", "pilot-export-receipt.json": b"receipt"}
    for key in r1.POINTS:
        for length in ("short", "long"):
            files[f"ir/{key.replace('/', '-')}-{length}.json"] = b"ir"
    (tmp_path / "ir").mkdir()
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    profile = b"{}"
    (tmp_path / "profiles").mkdir()
    (tmp_path / r1.PROFILE_PATH).write_bytes(profile)
    monkeypatch.setattr(r1, "ROOT", tmp_path)
    monkeypatch.setattr(r1, "PROFILE_SHA256", sha256(profile).hexdigest())
    monkeypatch.setattr(r1, "registration_bindings", lambda: {"a.md": "sha"})
    monkeypatch.setattr(r1, "published_source_bindings", lambda: {"a.py": "sha"})
    monkeypatch.setattr(r1, "schema_bindings", lambda: {})
    monkeypatch.setattr(r1, "sha256_checked_published", lambda _name: r1.PROFILE_SHA256)
    schedule, record = r1.frozen_schedule(pilot_raw)
    bindings = {
        "binary": b"synthetic binary",
        "schedule": schedule,
        "schedule_record": r1.json_bytes(record),
        "sass": b"synthetic sass",
        "resources": b"synthetic resources",
    }
    bindings["sass_receipt"] = json.dumps(
        {
            "status": "passed",
            "mode": sync_load_share.MODE,
            "architecture": "sm_121",
            **{
                f"{name}_sha256": sha256(bindings[name]).hexdigest()
                for name in ("binary", "sass", "resources")
            },
        }
    ).encode()
    raw = json.dumps(
        {
            "device": "gb10",
            "profile": r1.PROFILE_PATH,
            "profile_sha256": r1.PROFILE_SHA256,
            "registrations": {"a.md": "sha"},
            "sources": {"a.py": "sha"},
            "schemas": {},
            "core": {
                "build": {"commit": "a" * 40, "dirty": False, "result_class": "formal"},
                "compiled_source_sha256": "b" * 64,
                "wheel_sha256": "c" * 64,
            },
            "one_and_two_barriers_bit_identical": True,
            "prediction_settings": {"l2_state": "warm", "draws": 0, "seed": 17},
            "predictions": dict.fromkeys(r1.POINTS),
            "public_artifacts": {name: sha256(value).hexdigest() for name, value in files.items()},
            "capture_inputs": {name: sha256(value).hexdigest() for name, value in bindings.items()},
        }
    ).encode()
    digest = sha256(raw).hexdigest()
    bundle = tmp_path / "freeze.json"
    bundle.write_bytes(raw)

    def published(command, **_kwargs):
        if command[-1] == f"refs/remotes/origin/main:{r1.APPROVAL_PATH}":
            return json.dumps(
                {"status": "approved", "manifest": r1.MANIFEST_PATH, "freeze_sha256": digest}
            ).encode()
        assert command[-1] == f"refs/remotes/origin/main:{r1.MANIFEST_PATH}"
        return main_manifest

    main_manifest = raw

    monkeypatch.setattr(r1.subprocess, "check_output", published)
    assert r1.approved_freeze(bundle, digest, bindings) == json.loads(raw)
    bad_record = {**record, "points": []}
    with pytest.raises(ValueError, match="full pilot design inventory"):
        r1.capture_input_bindings({**bindings, "schedule_record": r1.json_bytes(bad_record)})
    with pytest.raises(ValueError, match="not approved"):
        r1.approved_freeze(bundle, "0" * 64, bindings)
    main_manifest += b"\n"
    with pytest.raises(ValueError, match="freeze SHA"):
        r1.approved_freeze(bundle, digest, bindings)
    main_manifest = raw
    with pytest.raises(ValueError, match="GB10 binary"):
        r1.approved_freeze(bundle, digest, {**bindings, "binary": b"changed"})
    (tmp_path / "pilot-design.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Public artifacts"):
        r1.approved_freeze(bundle, digest, bindings)
    bundle.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="freeze SHA"):
        r1.approved_freeze(bundle, digest, bindings)


def test_exact_measurement_does_not_round_the_half_error_boundary():
    measured = {key: Fraction(100, 3) for key in r1.POINTS}
    predictions = {
        key: {
            "base": {"ns_per_step": 30},
            "r1": {"ns_per_step": 35 if key in r1.JUDGED_DEFAULT else 30},
        }
        for key in r1.POINTS
    }
    report = r1.score_predictions(predictions, measured, "qualified")
    assert report["verdict"] == "reject on GB10"
    assert report["closer"] == len(r1.JUDGED_DEFAULT)


def test_closer_share_requires_at_least_two_thirds():
    measured = {key: 100 for key in r1.POINTS}
    judged = sorted(r1.JUDGED_DEFAULT)
    predictions = {
        key: {"base": {"ns_per_step": 100}, "r1": {"ns_per_step": 100}} for key in r1.POINTS
    }
    for index, key in enumerate(judged[:5]):
        predictions[key] = {
            "base": {"ns_per_step": 140},
            "r1": {"ns_per_step": 102 if index < 3 else 150},
        }
    assert r1.score_predictions(predictions, measured, "qualified")["verdict"] == "reject on GB10"
    predictions[judged[5]] = {"base": {"ns_per_step": 140}, "r1": {"ns_per_step": 102}}
    assert r1.score_predictions(predictions, measured, "qualified")["verdict"] == "adopt on GB10"


def test_formal_rejects_unapproved_freeze_before_any_device_operation(tmp_path, monkeypatch):
    def unapproved(*_args):
        raise ValueError("Freeze not approved")

    def unexpected(*_args):
        pytest.fail("Device operation before approval")

    monkeypatch.setattr(r1, "capture_files", lambda _args: {})
    monkeypatch.setattr(r1, "approved_freeze", unapproved)
    monkeypatch.setattr(r1_gb10_capture, "_device_check", unexpected)
    monkeypatch.setattr(r1_gb10_capture, "startup_gates", unexpected)
    args = SimpleNamespace(manifest=None, freeze_sha256="0" * 64, pilot_dir=tmp_path / "pilot")
    with pytest.raises(ValueError, match="Freeze not approved"):
        r1_gb10_capture.formal(args)
    assert not (args.pilot_dir / "formal").exists()


@pytest.mark.parametrize(
    "fault", ["digest", "registration", "code", "binary", "assembly", "run_dir", None]
)
def test_pilot_requires_bound_release_before_query(tmp_path, monkeypatch, fault):
    files = {
        "binary": b"binary",
        "sass": b"sass",
        "resources": b"resources",
    }
    files["sass_receipt"] = r1.json_bytes(
        {
            "status": "passed",
            "mode": sync_load_share.MODE,
            "architecture": "sm_121",
            **{f"{name}_sha256": sha256(raw).hexdigest() for name, raw in files.items()},
        }
    )
    args = SimpleNamespace(run_dir=tmp_path / "pilot", release=tmp_path / "release.json")
    for name, raw in files.items():
        path = tmp_path / name
        path.write_bytes(raw)
        setattr(args, name, path)
    registrations = {"registration.md": "a" * 64}
    sources = {"workflow.py": "b" * 64}
    release = {
        "status": "approved",
        "phase": "pilot",
        "device": "gb10",
        "run_dir": str(args.run_dir.resolve()),
        "registrations": registrations,
        "sources": sources,
        "static_inputs": {name: sha256(raw).hexdigest() for name, raw in files.items()},
    }
    args.release.write_bytes(r1.json_bytes(release))
    args.release_sha256 = sha256(args.release.read_bytes()).hexdigest()

    if fault == "digest":
        args.release.write_bytes(args.release.read_bytes() + b"\n")
    if fault == "registration":
        registrations = {"registration.md": "0" * 64}
    if fault == "code":
        sources = {"workflow.py": "0" * 64}
    if fault == "binary":
        args.binary.write_bytes(b"other binary")
    if fault == "assembly":
        args.sass.write_bytes(b"other sass")
    if fault == "run_dir":
        args.run_dir = tmp_path / "other pilot"
    monkeypatch.setattr(r1, "registration_bindings", lambda: registrations)
    monkeypatch.setattr(r1, "published_source_bindings", lambda: sources)

    class QueryReached(Exception):
        pass

    def query(*_args):
        if fault is not None:
            pytest.fail("Pilot used the device despite a binding failure")
        raise QueryReached

    monkeypatch.setattr(r1_gb10_capture.long_capture.dram_reference, "require_lock", lambda: None)
    monkeypatch.setattr(r1_gb10_capture, "_device_check", query)
    if fault is None:
        with pytest.raises(QueryReached):
            r1_gb10_capture.pilot(args)
        assert (args.run_dir / "pilot-release.json").read_bytes() == args.release.read_bytes()
    else:
        with pytest.raises(ValueError, match="Pilot release"):
            r1_gb10_capture.pilot(args)
        assert not args.run_dir.exists()


def valid_device():
    return {
        "device": 0,
        "visible_devices": 1,
        "uuid": "ab" * 16,
        "major": 12,
        "minor": 1,
        "integrated": True,
        "sm_count": 48,
        "l2_size_bytes": 24 << 20,
        "warp_size": 32,
        "shared_mem_per_sm_bytes": 102400,
        "reserved_shared_mem_per_cta_bytes": 1024,
        "max_shared_mem_per_block_optin_bytes": 101376,
    }


def test_pilot_host_check_is_telemetry_and_uuid_stays_private(tmp_path, monkeypatch, pilot_raw):
    directory = tmp_path / "pilot"
    binary = tmp_path / "binary"
    binary.write_bytes(b"binary")
    monkeypatch.setattr(
        r1_gb10_capture,
        "verify_pilot_release",
        lambda _args: (
            {
                "static_inputs": {"binary": sha256(binary.read_bytes()).hexdigest()},
                "registrations": {},
                "sources": {},
            },
            b"release",
        ),
    )
    monkeypatch.setattr(r1_gb10_capture.long_capture.dram_reference, "require_lock", lambda: None)
    monkeypatch.setattr(r1_gb10_capture, "_device_check", lambda *_args: valid_device())
    monkeypatch.setattr(r1_gb10_capture, "startup_gates", lambda *_args: {})
    monkeypatch.setattr(
        r1_gb10_capture.long_capture.host_quiet,
        "run_traced",
        lambda _cmd: {"stdout": json.dumps(pilot_raw), "host_check": {"status": "failed"}},
    )
    r1_gb10_capture.pilot(
        SimpleNamespace(run_dir=directory, binary=binary, release_sha256="b" * 64)
    )
    receipt = (directory / "export-receipt.json").read_bytes()
    device = (directory / "device.json").read_bytes()
    uuid = valid_device()["uuid"].encode()
    assert uuid in device and uuid not in receipt
    assert sha256(uuid).hexdigest().encode() not in receipt
    assert json.loads(receipt)["device_record_sha256"] == sha256(device).hexdigest()
    trace = json.loads((directory / "pilot" / "trace.json").read_bytes())
    assert trace["host_check"]["status"] == "failed"


@pytest.mark.parametrize("fault", ["uuid", "missing", "device", "visible", "geometry", None])
def test_private_query_binds_the_actual_binary_and_device(tmp_path, monkeypatch, fault):
    for key in r1_gb10_capture.DEVICE_ENV:
        monkeypatch.delenv(key, raising=False)
    device = valid_device()
    if fault == "uuid":
        device["uuid"] = "ac" * 16
    elif fault == "missing":
        del device["uuid"]
    elif fault == "device":
        device["device"] = 1
    elif fault == "visible":
        device["visible_devices"] = 2
    elif fault == "geometry":
        device["max_shared_mem_per_block_optin_bytes"] = 101375

    def query(command, **_kwargs):
        assert command == ["binary", "--mode", "r1-device-identity", "--device", "0"]
        return SimpleNamespace(stdout=json.dumps(device), stderr="", returncode=0)

    monkeypatch.setattr(r1_gb10_capture.subprocess, "run", query)
    receipt = tmp_path / "private-query.json"
    if fault:
        with pytest.raises(ValueError, match="UUID|registered GB10"):
            r1_gb10_capture._device_check("binary", receipt, "ab" * 16)
        assert json.loads(receipt.read_bytes())["status"] == "failed"
    else:
        assert r1_gb10_capture._device_check("binary", receipt, "ab" * 16) == device
        assert json.loads(receipt.read_bytes())["status"] == "passed"


@pytest.mark.parametrize("variable", r1_gb10_capture.DEVICE_ENV)
def test_device_environment_overrides_refuse_before_query(tmp_path, monkeypatch, variable):
    monkeypatch.setenv(variable, "")

    def unexpected(*_args, **_kwargs):
        pytest.fail("CUDA query ran despite an ambiguous environment")

    monkeypatch.setattr(r1_gb10_capture.subprocess, "run", unexpected)
    receipt = tmp_path / "private-query.json"
    with pytest.raises(ValueError, match="visibility or order"):
        r1_gb10_capture._device_check("binary", receipt)
    assert variable in json.loads(receipt.read_bytes())["environment"]


@pytest.fixture
def formal_inputs(tmp_path, monkeypatch):
    pilot_dir = tmp_path / "original-pilot"
    pilot_dir.mkdir()
    (pilot_dir / "pilot").mkdir()
    files = {
        "pilot-release.json": r1.json_bytes({"run_dir": str(pilot_dir)}),
        "pilot/raw.json": b"original",
        "design.json": b"design",
        "schedule": b"schedule",
        "schedule-record.json": b"schedule record",
        "device.json": r1.json_bytes(
            {
                "nonce": "c" * 64,
                "archive": r1_gb10_capture._directory_identity(pilot_dir),
                "device": valid_device(),
            }
        ),
    }
    for name, raw in files.items():
        (pilot_dir / name).write_bytes(raw)
    receipt = {
        key: sha256(files[name]).hexdigest()
        for key, name in (
            ("pilot_release_sha256", "pilot-release.json"),
            ("pilot_sha256", "pilot/raw.json"),
            ("device_record_sha256", "device.json"),
        )
    }
    receipt_bytes = r1.json_bytes(receipt)
    (pilot_dir / "export-receipt.json").write_bytes(receipt_bytes)
    binary = tmp_path / "binary"
    binary.write_bytes(b"binary")
    bundle = {
        "capture_inputs": {
            "binary": sha256(binary.read_bytes()).hexdigest(),
            "schedule": sha256(files["schedule"]).hexdigest(),
            "schedule_record": sha256(files["schedule-record.json"]).hexdigest(),
        },
        "public_artifacts": {
            "pilot-export-receipt.json": sha256(receipt_bytes).hexdigest(),
            "pilot-design.json": sha256(files["design.json"]).hexdigest(),
        },
        "predictions": {
            key: {
                "base": {"ns_per_step": 1200},
                "r1": {"ns_per_step": 1020 if key in r1.JUDGED_DEFAULT else 1200},
            }
            for key in r1.POINTS
        },
    }
    monkeypatch.setattr(r1, "capture_files", lambda _args: {})
    monkeypatch.setattr(r1, "approved_freeze", lambda *_args: bundle)
    monkeypatch.setattr(r1_gb10_capture.long_capture.dram_reference, "require_lock", lambda: None)
    args = SimpleNamespace(
        manifest=None,
        freeze_sha256="1" * 64,
        pilot_dir=pilot_dir,
        binary=binary,
        resume=False,
        resume_release=None,
        resume_sha256=None,
    )
    return args, bundle


def approve_resume(args, tmp_path):
    directory = args.pilot_dir / "formal"
    state_bytes = (directory / "state.json").read_bytes()
    attempt = json.loads(state_bytes)["attempt"]
    failure = (directory / attempt / "startup.json").read_bytes()
    release = {
        "status": "approved",
        "phase": "formal-resume",
        **json.loads((directory / "capture.json").read_bytes()),
        "state_sha256": sha256(state_bytes).hexdigest(),
        "failure_sha256": sha256(failure).hexdigest(),
    }
    args.resume_release = tmp_path / "resume.json"
    args.resume_release.write_bytes(r1.json_bytes(release))
    args.resume_sha256 = sha256(args.resume_release.read_bytes()).hexdigest()


@pytest.mark.parametrize("location", ["other directory", "recreated same path", "alias"])
def test_formal_rejects_other_copied_and_symlink_pilot_paths(
    tmp_path, formal_inputs, monkeypatch, location
):
    args, _ = formal_inputs
    original = args.pilot_dir
    if location == "alias":
        args.pilot_dir = tmp_path / "alias"
        args.pilot_dir.symlink_to(original, target_is_directory=True)
    elif location == "other directory":
        args.pilot_dir = tmp_path / "copy"
        shutil.copytree(original, args.pilot_dir)
    else:
        saved = original.rename(tmp_path / "renamed")
        shutil.copytree(saved, original)

    def unexpected(*_args):
        pytest.fail("Unbound pilot reached a device operation")

    monkeypatch.setattr(r1_gb10_capture, "_device_check", unexpected)
    with pytest.raises(ValueError, match="copy|aliases"):
        r1_gb10_capture.formal(args)
    assert not (args.pilot_dir / "formal").exists()


@pytest.mark.parametrize("at", ["device-before-gates.json", "device-before-timing.json"])
def test_formal_device_change_stops_before_timing_without_resume(
    tmp_path, formal_inputs, monkeypatch, at
):
    args, _ = formal_inputs

    def device_check(_binary, output, expected):
        assert expected == valid_device()["uuid"]
        r1.write_new(output, r1.json_bytes({"status": "failed" if output.name == at else "passed"}))
        if output.name == at:
            raise ValueError("changed UUID")
        return valid_device()

    def gates(*_args):
        assert at == "device-before-timing.json"
        return {}

    def unexpected(*_args):
        pytest.fail("Changed GPU reached timing")

    monkeypatch.setattr(r1_gb10_capture, "_device_check", device_check)
    monkeypatch.setattr(r1_gb10_capture, "startup_gates", gates)
    monkeypatch.setattr(r1_gb10_capture.long_capture.host_quiet, "run_traced", unexpected)
    with pytest.raises(ValueError, match="changed UUID"):
        r1_gb10_capture.formal(args)
    directory = args.pilot_dir / "formal"
    assert not list(directory.glob("attempt-*/started"))
    assert (directory / "attempt-00-00" / at).exists()
    args.resume = True
    args.resume_release = tmp_path / "unused"
    args.resume_sha256 = "0" * 64
    with pytest.raises(ValueError, match="startup failure"):
        r1_gb10_capture.formal(args)


def stable_device_check(_binary, output, expected):
    device = valid_device()
    assert expected == device["uuid"]
    r1.write_new(
        output,
        r1.json_bytes(
            {
                "status": "passed",
                "environment": {},
                "stdout": json.dumps(device),
                "returncode": 0,
            }
        ),
    )
    return device


def test_started_process_cannot_be_replaced(formal_inputs, monkeypatch):
    args, _ = formal_inputs
    monkeypatch.setattr(r1_gb10_capture, "_device_check", stable_device_check)
    monkeypatch.setattr(r1_gb10_capture, "startup_gates", lambda *_args: {})

    def interrupted(*_args):
        raise subprocess.CalledProcessError(1, "binary")

    monkeypatch.setattr(r1_gb10_capture.long_capture.host_quiet, "run_traced", interrupted)
    with pytest.raises(subprocess.CalledProcessError):
        r1_gb10_capture.formal(args)
    args.resume = True
    with pytest.raises(ValueError, match="unrecorded process"):
        r1_gb10_capture.formal(args)


@pytest.mark.parametrize("l2_failure", [False, True])
def test_formal_preserves_host_void_and_scores_three_processes(
    tmp_path, monkeypatch, captures, formal_inputs, l2_failure
):
    record, runs = captures
    args, bundle = formal_inputs
    directory = args.pilot_dir / "formal"
    monkeypatch.setattr(r1_gb10_capture, "_device_check", stable_device_check)
    gate_attempts = 0

    def gates(*_args):
        nonlocal gate_attempts
        gate_attempts += 1
        if gate_attempts == 1:
            raise RuntimeError("no thermal stability")
        return {"thermal_stability": {}, "host_quiet": {}}

    monkeypatch.setattr(r1_gb10_capture, "startup_gates", gates)
    first = {**runs[0], "host_check": {"status": "failed"}}
    if l2_failure:
        repeated_cg = next(
            point
            for point in runs[2]["raw"]["points"]
            if (point["level"], point["ctas_per_sm"], point["sharing"], point["load"])
            == ("l2", 2, "full", "cg")
        )
        repeated_cg["launch_ns_samples"][0] = 999_999

        def unexpected(*_args):
            pytest.fail("Unqualified L2 data entered accuracy scoring")

        monkeypatch.setattr(r1, "score_predictions", unexpected)
    processes = iter([first, *runs])

    def traced(cmd):
        assert cmd[-3:] == ["--clock-probe", "--device", "0"]
        run = next(processes)
        return {"stdout": json.dumps(run["raw"]), "host_check": run["host_check"]}

    monkeypatch.setattr(r1_gb10_capture.long_capture.host_quiet, "run_traced", traced)
    with pytest.raises(RuntimeError, match="no thermal stability"):
        r1_gb10_capture.formal(args)
    assert list(directory.glob("process-*.json")) == []
    with pytest.raises(FileExistsError):
        r1_gb10_capture.formal(args)
    args.resume = True
    with pytest.raises(ValueError, match="separately approved"):
        r1_gb10_capture.formal(args)
    approve_resume(args, tmp_path)
    approved = args.resume_sha256
    args.resume_sha256 = "0" * 64
    with pytest.raises(ValueError, match="exact failed startup"):
        r1_gb10_capture.formal(args)
    args.resume_sha256 = approved
    # A consumed release cannot replay, even if the failure state is unchanged.
    header = json.loads((directory / "capture.json").read_bytes())
    r1_gb10_capture._consume_resume(args, directory, header)
    with pytest.raises(FileExistsError):
        r1_gb10_capture.formal(args)
    used = directory / "attempt-00-00" / "resume-used.json"
    assert used.read_bytes() == args.resume_release.read_bytes()
    # The remainder of this synthetic case models an unused release.
    used.unlink()
    r1_gb10_capture.formal(args)
    assert used.is_file()
    report = r1.score_archive(bundle, directory, args.freeze_sha256, record)
    assert report["judgement"]["verdict"] == ("not decided" if l2_failure else "adopt on GB10")
    assert report["judgement"]["joint_verdict"] == "incomplete"
    assert report["reduction"]["host_voids"] == [0]
    assert gate_attempts == 5
    with pytest.raises(ValueError, match="already finished"):
        r1_gb10_capture.formal(args)
    extra_attempt = directory / "attempt-04-00"
    extra_attempt.mkdir()
    marker = extra_attempt / "started"
    marker.touch()
    with pytest.raises(ValueError, match="unrecorded process"):
        r1.score_archive(bundle, directory, args.freeze_sha256, record)
    marker.unlink()
    path = directory / "attempt-01-00" / "raw.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="raw timing or host evidence"):
        r1.score_archive(bundle, directory, args.freeze_sha256, record)


def test_every_dependency_is_bound_and_unrelated_main_changes_are_ignored(
    monkeypatch, r1_frozen_sources
):
    root, frozen = r1_frozen_sources
    monkeypatch.setattr(r1, "ROOT", root)
    inventory = r1.source_bindings()
    assert inventory == frozen
    assert inventory.keys() == set(r1.SOURCES)
    assert {
        "python/virtualgpu/__init__.py",
        "microbench/collect_profile.py",
        "python/virtualgpu/frontend/compiler.py",
        "microbench/src/spill_l1_local.cuh",
        "microbench/build.py",
        "pyproject.toml",
    } <= inventory.keys()
    contents = {name: (r1.ROOT / name).read_bytes() for name in inventory}
    monkeypatch.setattr(r1, "source_bindings", lambda: inventory)
    monkeypatch.setattr(r1, "published_bytes", contents.__getitem__)
    contents["unrelated.md"] = b"updated main"
    assert r1.published_source_bindings() == inventory
    for name, raw in tuple(contents.items()):
        if name not in inventory:
            continue
        contents[name] = raw + b"\n"
        with pytest.raises(ValueError, match="differs from published main"):
            r1.published_source_bindings()
        contents[name] = raw


@pytest.mark.parametrize("name", (*r1.SCHEMAS, *r1.REGISTRATIONS, r1.PROFILE_PATH))
def test_changed_public_schema_registration_and_profile_stop(monkeypatch, name):
    monkeypatch.setattr(r1, "published_bytes", lambda _path: b"different")
    with pytest.raises(ValueError, match="differs from published main"):
        r1.sha256_checked_published(name)


def test_ast_detects_packages_relative_lazy_imports_and_rejects_unknown_dynamics(
    tmp_path, monkeypatch
):
    package = tmp_path / "study"
    package.mkdir()
    (package / "__init__.py").write_text("from . import helpers\n")
    (package / "helpers.py").touch()
    (package / "extra.py").touch()
    entry = package / "entry.py"
    entry.write_text("def run():\n    from .extra import fn\n")
    monkeypatch.setattr(r1_gb10_sources, "PYTHON_ROOTS", ("study/entry.py",))
    assert r1_gb10_sources.python_sources(tmp_path) == {
        "study/__init__.py",
        "study/helpers.py",
        "study/entry.py",
        "study/extra.py",
    }
    entry.write_text("import importlib\ndef run(name):\n    return importlib.import_module(name)\n")
    with pytest.raises(ValueError, match="unmapped dynamic import"):
        r1_gb10_sources.python_sources(tmp_path)
    entry.write_text("import sys\nsys.path[:] = load_paths()\n")
    with pytest.raises(ValueError, match="unmapped sys.path"):
        r1_gb10_sources.python_sources(tmp_path)


def test_cuda_source_inventory_discovery_follows_nested_includes(tmp_path, monkeypatch):
    monkeypatch.setattr(r1_gb10_sources, "CUDA_ROOT", "bench.cu")
    (tmp_path / "bench.cu").write_text('#include "direct.cuh"\n')
    (tmp_path / "direct.cuh").write_text('#include "nested.cuh"\n')
    nested = tmp_path / "nested.cuh"
    nested.touch()
    assert r1_gb10_sources.cuda_sources(tmp_path) == {"bench.cu", "direct.cuh", "nested.cuh"}
    nested.write_text("#include MOVING_HEADER\n")
    with pytest.raises(ValueError, match="unmapped include"):
        r1_gb10_sources.cuda_sources(tmp_path)
    nested.write_text("#include <unexpected.cuh>\n")
    with pytest.raises(ValueError, match="unmapped external include"):
        r1_gb10_sources.cuda_sources(tmp_path)
