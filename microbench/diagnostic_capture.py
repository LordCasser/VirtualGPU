"""Shared pilot and process gates for the barrier-step and local-bw diagnostics."""

import hashlib
import json
import os
import platform
import subprocess

import capture_posthoc
import host_quiet
import long_capture
import long_launch


def bench(binary, mode, schedule, samples, warmup, probe):
    cmd = [str(binary), "--mode", mode, "--samples", str(samples), "--warmup", str(warmup)]
    return cmd + ["--launch-schedule", str(schedule)] + (["--clock-probe"] if probe else [])


def discrete_gates(binary, run_dir, phase, wsl, record):
    report = run_dir / f"{phase}-thermal-timeout.json"
    record["thermal_stability"] = {"status": "failed", "timeout_report": report.name}
    trace, stability = long_capture.thermal_gate(binary, report)
    record["thermal_stability"] = {"status": "passed", "stability": stability, "trace": trace}

    record["desktop_quiet"] = {"status": "not_applicable"}
    if wsl:
        record["desktop_quiet"] = {"status": "failed"}
        desktop = capture_posthoc.wait_for_quiet_desktop()
        record["desktop_quiet"] = desktop
        if desktop["status"] != "passed":
            raise RuntimeError("Windows desktop quiet gate did not pass")


def capture(binary, run_dir, mode, processes):
    run_dir.mkdir(parents=True, exist_ok=False)
    device = long_capture.query(binary)
    integrated = device["integrated"]
    if type(integrated) is not bool:
        raise ValueError("The device query must report a boolean integrated field.")
    release = platform.release().lower()
    wsl = "microsoft" in release or "wsl" in release

    runs = []
    out = {
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "device": device,
        "is_wsl": wsl,
        "checks": {
            "host_quiet_gate": "required" if integrated else "not_applied",
            "pilot_host_check": "telemetry_only",
            "formal_host_check": "required" if integrated else "telemetry_only",
            "thermal_stability": "not_applied" if integrated else "required",
            "desktop_quiet": "required" if not integrated and wsl else "not_applicable",
            "frozen_schedule_and_launch_floor": "required",
            "dispersion_rules": "judged",
        },
        "host_quiet_gate": None,
        "pilot_host_check": None,
        "pre_launch_gates": {},
        "runs": runs,
    }

    def run(phase, schedule, samples, warmup, probe):
        if not integrated:
            gates = out["pre_launch_gates"][phase] = {}
            discrete_gates(binary, run_dir, phase, wsl, gates)
        return host_quiet.run_traced(bench(binary, mode, schedule, samples, warmup, probe))

    try:
        if integrated:
            out["host_quiet_gate"] = host_quiet.wait_for_quiet_host([os.getpid()])
        pilot = run("pilot", "pilot", 3, 1, False)
        out["pilot_host_check"] = pilot["host_check"]
        pilot_raw = json.loads(pilot["stdout"])
        long_capture.write_new(run_dir / "pilot.json", pilot_raw)
        schedule, record = long_launch.freeze(mode, pilot_raw)
        schedule_path = run_dir / f"{mode}.schedule"
        schedule_path.write_text(schedule, newline="\n")
        long_capture.write_new(run_dir / f"{mode}.freeze.json", record)

        replaced = False
        while sum(r["valid"] for r in runs) < processes:
            process = len(runs)
            result = run(f"process-{process}", schedule_path, 15, 3, True)
            raw = json.loads(result["stdout"])
            row = {
                "process": process,
                "valid": False,
                "host_check": result["host_check"],
                "raw": raw,
            }
            runs.append(row)
            long_launch.verify(record, raw)
            row["valid"] = not integrated or result["host_check"]["status"] == "passed"
            if not row["valid"]:
                if replaced:
                    break
                replaced = True
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        out["error"] = str(exc)
        raise
    finally:
        long_capture.write_new(run_dir / "capture.json", out)
    return out
