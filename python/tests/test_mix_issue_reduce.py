"""The phase reducers use immutable inputs and never mix phases."""

import json
from pathlib import Path

import pytest

from microbench.mix_issue_points import CALIBRATION, JUDGMENT, physical_inventory
from microbench.mix_issue_reduce import (
    artifact_type,
    canonical_bytes,
    digest,
    reduce_calibration,
    reduce_judgment,
    registration_manifest,
)

TOKEN = "a" * 64
STATIC = b'{"type": "mix-issue-static-qualification-v1", "decision": "full"}'
SELECTION = {"mode": "full", "static_qualification_sha256": digest(STATIC)}


def archive(tmp_path, phase, *, wrong_schedule=False, stopped=False, missing_amendment=False):
    device = "rtx4070"
    run_dir = tmp_path / phase / device
    run_dir.mkdir(parents=True)
    (run_dir / "static-qualification.json").write_bytes(STATIC)

    def write(name, data):
        (run_dir / name).write_bytes(content := json.dumps(data).encode())
        return digest(content)

    def header(role, stage=phase):
        return {"type": artifact_type(stage, role), "device": device}

    schedule = [
        {"point": key, "body": body, "trips": 2048}
        for key, body in sorted(physical_inventory(phase, selection=SELECTION))
    ]
    registration = registration_manifest()
    if missing_amendment:
        registration.pop()
    write("registration.json", registration)
    policy = {"construction": "test source", "codegen_argv": ["-O3", "-std=c++17"]}
    compiler_sha = write(
        "compiler.json",
        {
            **header("compiler"),
            "target": "sm_89",
            "version": "test compiler",
            "argv": ["nvcc", "-O3", "-arch=sm_89"],
            "compiler_binary_sha256": TOKEN,
            "binary_sha256": TOKEN,
            "source_sha256": TOKEN,
            "build_policy": policy,
        },
    )
    variants = [{key: item[key] for key in ("point", "body")} for item in schedule]
    allowlist_sha = write("allowlist.json", {**header("allowlist"), "variants": variants})
    sass_sha = write(
        "sass-check.json",
        {
            **header("sass-check"),
            "binary_sha256": TOKEN,
            "compiler_sha256": compiler_sha,
            "allowlist_sha256": allowlist_sha,
            "variants": [
                {**row, "status": "passed", "sass_sha256": TOKEN, "resources_sha256": TOKEN}
                for row in variants
            ],
        },
    )
    schedule_sha = write(
        "schedule.json",
        {
            **header("schedule", JUDGMENT if wrong_schedule else phase),
            "binary_sha256": TOKEN,
            "points": schedule,
        },
    )
    manifest = {
        **header("capture"),
        "inventory_selection": SELECTION,
        "schedule_sha256": schedule_sha,
        "binary_sha256": TOKEN,
        "code_sha256": TOKEN,
        "registration_sha256": digest(canonical_bytes(registration)),
        "sass_sha256": sass_sha,
        "compiler_sha256": compiler_sha,
        "allowlist_sha256": allowlist_sha,
        "build_policy_sha256": digest(canonical_bytes(policy)),
    }
    if phase == JUDGMENT:
        manifest["prediction_sha256"] = TOKEN
    manifest_sha = write("capture-manifest.json", manifest)
    entries = []
    for index in range(1 if stopped else 5):
        proc = {
            **header("process"),
            "capture_manifest_sha256": manifest_sha,
            "host_status": "failed",  # discrete telemetry
            "points": [
                {
                    **row,
                    "launch_ns_samples": [2_000_000] * 15,
                    "window_ns_samples": [1_900_000] * 15,
                    "cycles_per_instruction_samples": [1.0] * 15,
                }
                for row in schedule
            ],
        }
        if stopped:
            proc["error"] = "bad placement"
            del proc["points"][0]["window_ns_samples"]
            proc["points"].pop()
        entries.append(
            {
                "status": "stopped" if stopped else "valid",
                "sha256": write(f"process-{index:02d}.json", proc),
            }
        )
    write(
        "capture-state.json",
        {
            **header("state"),
            "status": "stopped" if stopped else "complete",
            "stop_reason": "bad placement" if stopped else None,
            "capture_manifest_sha256": manifest_sha,
            "processes": entries,
        },
    )
    return run_dir


@pytest.mark.parametrize(
    ("phase", "reducer"), [(CALIBRATION, reduce_calibration), (JUDGMENT, reduce_judgment)]
)
def test_reduction_is_typed_bound_and_never_reads_other_phase(
    tmp_path, monkeypatch, phase, reducer
):
    local = archive(tmp_path, phase)
    other = archive(tmp_path, JUDGMENT if phase == CALIBRATION else CALIBRATION)
    read = Path.read_bytes

    def checked(path):
        assert not path.is_relative_to(other), f"opened unrelated artifact {path}"
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", checked)
    result = reducer(local, "rtx4070")
    assert result["type"] == artifact_type(phase, "reduction")
    assert result["status"] == "qualified"
    assert result["inventory_selection"] == SELECTION
    assert result["bindings"]["prediction_sha256"] == (TOKEN if phase == JUDGMENT else None)
    assert result["bindings"]["binary_sha256"] == TOKEN
    assert len(result["bindings"]["raw_sha256"]) == 5
    assert len(result["rows"]) == len(physical_inventory(phase, selection=SELECTION)) // 2
    assert set(row["median"] for row in result["rows"].values()) == {1.0}
    assert all(row["short_process_medians"] == [1.0] * 5 for row in result["rows"].values())
    assert set(row["short_median"] for row in result["rows"].values()) == {1.0}
    with pytest.raises(ValueError, match="directory"):
        reducer(other, "rtx4070")


def test_calibration_rejects_typed_judgment_schedule_even_when_sha_is_bound(tmp_path):
    directory = archive(tmp_path, CALIBRATION, wrong_schedule=True)
    with pytest.raises(ValueError, match="wrong device or phase for schedule"):
        reduce_calibration(directory, "rtx4070")


def test_tampering_is_rejected_before_data_can_be_reduced(tmp_path):
    directory = archive(tmp_path, JUDGMENT)
    raw = directory / "process-04.json"
    raw.write_bytes(raw.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA mismatch: process-04.json"):
        reduce_judgment(directory, "rtx4070")


def test_self_consistent_registration_cannot_omit_amendment(tmp_path):
    directory = archive(tmp_path, CALIBRATION, missing_amendment=True)
    with pytest.raises(ValueError, match="omits, changes or reorders"):
        reduce_calibration(directory, "rtx4070")


def test_reduction_rejects_wrong_selection_even_with_a_matching_digest(tmp_path):
    directory = archive(tmp_path, CALIBRATION)
    manifest_path = directory / "capture-manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["inventory_selection"]["mode"] = "one_to_one"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="does not match the static qualification"):
        reduce_calibration(directory, "rtx4070")


def test_incomplete_judgment_does_not_release_samples(tmp_path):
    directory = archive(tmp_path, JUDGMENT, stopped=True)
    result = reduce_judgment(directory, "rtx4070")
    assert result["status"] == "not decided"
    assert result["reason"] == "bad placement"
    assert "rows" not in result
    assert len(result["bindings"]["raw_sha256"]) == 1
    process = result["descriptive"]["processes"][0]
    assert process["status"] == "stopped"
    assert process["points"][0]["launch_ns_samples"] == [2_000_000] * 15
    assert process["points"][0]["window_ns_samples"] is None
    assert process["points"][-1]["cycles_per_instruction_samples"] is None
