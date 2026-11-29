"""CPU-only gate and compatibility checks for the scheduled diagnostics."""

import json
from pathlib import Path

import pytest

from microbench import barrier_step, local_bw, sync_load_reuse

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(
    params=(barrier_step, local_bw, sync_load_reuse),
    ids=("barrier-step", "local-bw", "sync-load-reuse"),
)
def harness(request):
    return request.param


def stub_capture(
    monkeypatch, tmp_path, harness, integrated, *, wsl=True, host_results=None, formal_raws=None
):
    shared = harness.diagnostic_capture
    binary = tmp_path / "vgpu_bench"
    binary.write_bytes(b"test binary")
    target = tmp_path / "run"
    events = []
    host_status = iter(host_results or ("failed",) * 4)
    raws = iter(formal_raws or [])

    def query(path):
        assert path == binary
        return {"name": "Arbitrary device name", "integrated": integrated}

    def startup(roots):
        assert roots
        events.append("startup")
        return {"status": "passed"}

    def thermal(path, timeout_report):
        assert path == binary
        assert timeout_report.parent == target
        events.append("thermal")
        return [{"temperature": 45}], {"elapsed_seconds": 120}

    def desktop():
        events.append("desktop")
        return {"status": "passed", "trace": [{"gpu": 0}]}

    def traced(command):
        schedule = command[command.index("--launch-schedule") + 1]
        samples = command[command.index("--samples") + 1]
        warmup = command[command.index("--warmup") + 1]
        if schedule == "pilot":
            assert (samples, warmup, "--clock-probe" in command) == ("3", "1", False)
            events.append("pilot")
            raw = {"samples": 3}
        else:
            assert Path(schedule) == target / f"{harness.MODE}.schedule"
            assert (samples, warmup, "--clock-probe" in command) == ("15", "3", True)
            events.append("formal")
            raw = next(raws, {"samples": 15})
        return {"stdout": json.dumps(raw), "host_check": {"status": next(host_status)}}

    monkeypatch.setattr(shared.long_capture, "query", query)
    monkeypatch.setattr(shared.platform, "release", lambda: "WSL2" if wsl else "Linux")
    monkeypatch.setattr(shared.host_quiet, "wait_for_quiet_host", startup)
    monkeypatch.setattr(shared.long_capture, "thermal_gate", thermal)
    monkeypatch.setattr(shared.capture_posthoc, "wait_for_quiet_desktop", desktop)
    monkeypatch.setattr(shared.host_quiet, "run_traced", traced)
    monkeypatch.setattr(shared.long_launch, "freeze", lambda mode, raw: ("1\n", {"mode": mode}))
    monkeypatch.setattr(shared.long_launch, "verify", lambda record, raw: None)
    return binary, target, events


@pytest.mark.parametrize(
    ("host_results", "expected"),
    [
        (("failed", "failed", "passed", "passed", "passed"), [False, True, True, True]),
        (("passed", "failed", "failed"), [False, False]),
    ],
)
def test_integrated_preserves_the_startup_gate_and_one_host_replacement(
    monkeypatch, tmp_path, harness, host_results, expected
):
    binary, target, events = stub_capture(
        monkeypatch, tmp_path, harness, True, host_results=host_results
    )
    record = harness.capture(binary, target)
    assert events == ["startup", "pilot"] + ["formal"] * len(expected)
    assert [row["valid"] for row in record["runs"]] == expected
    assert record["host_quiet_gate"]["status"] == "passed"
    assert record["pilot_host_check"]["status"] == host_results[0]
    assert record["checks"]["formal_host_check"] == "required"
    assert record["pre_launch_gates"] == {}


@pytest.mark.parametrize("wsl", [True, False])
def test_discrete_keeps_host_telemetry_and_uses_no_replacement(monkeypatch, tmp_path, harness, wsl):
    binary, target, events = stub_capture(monkeypatch, tmp_path, harness, False, wsl=wsl)
    record = harness.capture(binary, target)
    assert record == json.loads((target / "capture.json").read_text())
    gate_events = ["thermal", "desktop"] if wsl else ["thermal"]
    assert events == [*gate_events, "pilot"] + [*gate_events, "formal"] * 3
    assert record["device"]["integrated"] is False
    assert record["is_wsl"] == wsl
    assert record["host_quiet_gate"] is None
    assert record["pilot_host_check"]["status"] == "failed"
    assert record["checks"]["formal_host_check"] == "telemetry_only"
    assert record["checks"]["desktop_quiet"] == ("required" if wsl else "not_applicable")
    assert all(row["valid"] and row["host_check"]["status"] == "failed" for row in record["runs"])
    assert set(record["pre_launch_gates"]) == {"pilot", "process-0", "process-1", "process-2"}
    for gates in record["pre_launch_gates"].values():
        assert gates["thermal_stability"] == {
            "status": "passed",
            "stability": {"elapsed_seconds": 120},
            "trace": [{"temperature": 45}],
        }
        assert gates["desktop_quiet"]["status"] == ("passed" if wsl else "not_applicable")
        if wsl:
            assert gates["desktop_quiet"]["trace"] == [{"gpu": 0}]


@pytest.mark.parametrize("failed_gate", ["thermal", "desktop"])
@pytest.mark.parametrize("phase", ["pilot", "process-0"])
def test_pre_launch_failure_records_the_gate_and_stops_before_the_process(
    monkeypatch, tmp_path, harness, failed_gate, phase
):
    binary, target, events = stub_capture(monkeypatch, tmp_path, harness, False)
    shared = harness.diagnostic_capture
    module, name, key = {
        "thermal": (shared.long_capture, "thermal_gate", "thermal_stability"),
        "desktop": (shared.capture_posthoc, "wait_for_quiet_desktop", "desktop_quiet"),
    }[failed_gate]
    passing = getattr(module, name)

    def gate(*args):
        if phase == "process-0" and "pilot" not in events:
            return passing(*args)
        raise RuntimeError("test gate did not pass")

    monkeypatch.setattr(module, name, gate)
    with pytest.raises(RuntimeError, match="test gate did not pass"):
        harness.capture(binary, target)
    assert events.count("pilot") == (0 if phase == "pilot" else 1)
    assert "formal" not in events
    record = json.loads((target / "capture.json").read_text())
    assert record["runs"] == []
    assert record["pre_launch_gates"][phase][key]["status"] == "failed"
    if failed_gate == "desktop":
        assert record["pre_launch_gates"][phase]["thermal_stability"]["status"] == "passed"


def archived_capture(harness):
    evidence = ROOT / f"docs/results/analysis/v0.3-{harness.MODE}"
    profile = json.loads((ROOT / "profiles/gb10-0.23.0.json").read_text())
    return (
        json.loads((evidence / "capture.json").read_text()),
        json.loads((evidence / "judge.json").read_text()),
        profile,
    )


def judge(harness, record, profile):
    if harness is sync_load_reuse:
        return harness.judge(record)
    return harness.judge(record, profile)


def test_old_gb10_judge_result_is_unchanged(harness):
    old, expected, profile = archived_capture(harness)
    assert json.loads(json.dumps(judge(harness, old, profile))) == expected


@pytest.mark.parametrize("rule", (1, 2, 3))
def test_discrete_rule_failure_is_still_judged_without_replacement(
    monkeypatch, tmp_path, harness, rule
):
    old, _, profile = archived_capture(harness)
    raws = [row["raw"] for row in old["runs"] if row["valid"]]
    point = raws[0]["points"][0]
    if harness is local_bw:
        allocations = point["allocation_launch_ns"]
    else:
        allocations = [point["launch_ns_samples"]]
    launches = allocations[0]
    if rule == 1:
        split = len(launches) // 2
        launches[:] = [1.2e6] * split + [1.5e6] * (len(launches) - split)
    elif rule == 2:
        launches[0] = 2 * max(launches)
    else:
        for samples in allocations:
            samples[:] = [2 * value for value in samples]
    binary, target, events = stub_capture(monkeypatch, tmp_path, harness, False, formal_raws=raws)
    record = harness.capture(binary, target)
    out = judge(harness, record, profile)
    assert events.count("formal") == 3
    assert out["status"] == "judged"
    if harness is barrier_step:
        work, warps, grid = harness.key(point)
        config = out["configurations"][f"W{work}_w{warps}_g{grid}"]
        assert point["barriers_per_step"] in config["failing_points"]
        assert config["count"].startswith("not resolved")
    elif harness is local_bw:
        key = "/".join(map(str, harness.key(point)))
        assert out["points"][key]["fails_a_rule"]
    else:
        key = "/".join(map(str, harness.key(point)))
        assert out["levels"][point["level"]]["failing_points"][key] == f"rule {rule}"
        assert out["levels"][point["level"]]["l1_reuse"] == "not resolved: a point fails a rule"


def test_discrete_launch_floor_failure_stops_without_replacement(monkeypatch, tmp_path, harness):
    binary, target, events = stub_capture(monkeypatch, tmp_path, harness, False)

    def verify(record, raw):
        raise ValueError("A launch took less than 1 ms")

    monkeypatch.setattr(harness.diagnostic_capture.long_launch, "verify", verify)
    with pytest.raises(ValueError, match="less than 1 ms"):
        harness.capture(binary, target)
    assert events.count("formal") == 1
    record = json.loads((target / "capture.json").read_text())
    assert [row["valid"] for row in record["runs"]] == [False]
