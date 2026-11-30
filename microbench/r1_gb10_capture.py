"""Acquire the registered GB10 R1 pilot or formal processes under the GPU lock."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import secrets
import subprocess
from hashlib import sha256
from pathlib import Path

from microbench import long_capture
from microbench import sync_load_share as share
from microbench.diagnostic_capture import bench
from validation import r1_gb10 as r1

DEVICE_ENV = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "NVIDIA_VISIBLE_DEVICES")


def verify_pilot_release(args):
    """Check the coordinator's independent release before any device operation."""
    release_sha = args.release_sha256
    if re.fullmatch(r"[0-9a-f]{64}", release_sha) is None:
        raise ValueError("Expected an independently supplied pilot release SHA-256")
    raw = args.release.read_bytes()
    if sha256(raw).hexdigest() != release_sha:
        raise ValueError("Pilot release SHA-256 differs from the approved value")

    inputs = r1.capture_files(args, scheduled=False)
    bindings = {name: sha256(content).hexdigest() for name, content in inputs.items()}
    release = {
        "status": "approved",
        "phase": "pilot",
        "device": "gb10",
        "run_dir": str(args.run_dir.resolve()),
        "registrations": r1.registration_bindings(),
        "sources": r1.published_source_bindings(),
        "static_inputs": bindings,
    }
    if json.loads(raw) != release:
        raise ValueError(
            "Pilot release does not bind this run, registration, code or static evidence"
        )
    r1.check_binary_receipt(inputs, bindings)
    return release, raw


def startup_gates(binary, run_dir, device):
    """Require thermal stability followed by the integrated host-quiet gate."""
    if device.get("integrated") is not True or device.get("sm_count") != 48:
        raise ValueError("Expected the integrated GB10 device before startup gates")
    gates = long_capture.round_gates(
        binary, run_dir, {"device": device}, long_capture.WARMUP_SECONDS
    )()
    release = platform.release().lower()
    if ("microsoft" in release or "wsl" in release) and gates["desktop_quiet"][
        "status"
    ] != "passed":
        raise RuntimeError("The required WSL desktop gate did not pass")
    return gates


def _validate_device(device):
    if (
        device.get("device") != 0
        or device.get("visible_devices") != 1
        or device.get("integrated") is not True
        or (device.get("major"), device.get("minor")) != (12, 1)
        or device.get("sm_count") != 48
        or device.get("l2_size_bytes") != 24 << 20
        or device.get("warp_size") != 32
        or device.get("shared_mem_per_sm_bytes") != share.CARVEOUT
        or device.get("reserved_shared_mem_per_cta_bytes") != share.RESERVED
        or device.get("max_shared_mem_per_block_optin_bytes", 0) < share.CARVEOUT - share.RESERVED
    ):
        raise ValueError("Device query does not match the registered GB10 geometry")
    uuid = device.get("uuid", "")
    if not isinstance(uuid, str) or re.fullmatch(r"[0-9a-f]{32}", uuid) is None or uuid == "0" * 32:
        raise ValueError("The CUDA device UUID is absent or invalid")


def _device_check(binary, output, expected_uuid=None):
    """Query CUDA device zero with the same executable used for timing."""
    environment = {key: os.environ[key] for key in DEVICE_ENV if key in os.environ}
    receipt = {"environment": environment, "status": "failed"}
    try:
        if environment:
            raise ValueError("The CUDA device visibility or order is overridden")
        result = subprocess.run(
            [str(binary), "--mode", "r1-device-identity", "--device", "0"],
            capture_output=True,
            text=True,
            check=False,
        )
        receipt.update(stdout=result.stdout, stderr=result.stderr, returncode=result.returncode)
        if result.returncode:
            raise ValueError("The CUDA device identity query failed")
        device = json.loads(result.stdout)
        _validate_device(device)
        if expected_uuid is not None and device["uuid"] != expected_uuid:
            raise ValueError("The CUDA device UUID differs from the pilot")
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        receipt["reason"] = str(exc)
        r1.write_new(output, r1.json_bytes(receipt))
        raise
    receipt["status"] = "passed"
    r1.write_new(output, r1.json_bytes(receipt))
    return device


def _unaliased(path):
    absolute = path.absolute()
    if absolute != absolute.resolve():
        raise ValueError("Symlinks and path aliases are not allowed in the pilot archive")
    return absolute


def _private_bytes(path):
    _unaliased(path)
    if not path.is_file():
        raise ValueError("Expected a regular file in the pilot archive")
    return path.read_bytes()


def _directory_identity(path):
    stat = _unaliased(path).stat()
    if not path.is_dir():
        raise ValueError("Expected a pilot directory")
    return {"path": str(path.absolute()), "device": stat.st_dev, "inode": stat.st_ino}


def _checked_paths(args, bindings):
    for name in ("binary", "schedule") if "schedule" in bindings else ("binary",):
        if sha256(getattr(args, name).read_bytes()).hexdigest() != bindings[name]:
            raise ValueError(f"The local {name} changed after preflight")


def _reserve(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _launch(args, gate_dir, uuid, schedule, samples, warmup, probe, bindings):
    gate_dir.mkdir(exist_ok=False)
    _checked_paths(args, bindings)
    device = _device_check(args.binary, gate_dir / "device-before-gates.json", uuid)
    try:
        _checked_paths(args, bindings)
        gates = startup_gates(args.binary, gate_dir, device)
        _checked_paths(args, bindings)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        r1.write_new(
            gate_dir / "startup.json", r1.json_bytes({"status": "failed", "reason": str(exc)})
        )
        raise
    r1.write_new(gate_dir / "startup.json", r1.json_bytes({"status": "passed", "gates": gates}))
    _device_check(args.binary, gate_dir / "device-before-timing.json", uuid)
    # A marker separates a restartable startup failure from a possibly timed process.
    _reserve(gate_dir / "started", b"")
    try:
        result = long_capture.host_quiet.run_traced(
            bench(args.binary, share.MODE, schedule, samples, warmup, probe) + ["--device", "0"]
        )
    except subprocess.CalledProcessError as exc:
        r1.write_new(gate_dir / "stdout.txt", (exc.stdout or "").encode())
        r1.write_new(gate_dir / "stderr.txt", (exc.stderr or "").encode())
        r1.write_new(gate_dir / "returncode.json", r1.json_bytes(exc.returncode))
        raise
    raw = result.pop("stdout").encode()
    r1.write_new(gate_dir / "raw.json", raw)
    trace = r1.json_bytes(result)
    r1.write_new(gate_dir / "trace.json", trace)
    return {
        "raw": json.loads(raw),
        "host_check": result["host_check"],
        "attempt": gate_dir.name,
        "raw_sha256": sha256(raw).hexdigest(),
        "trace_sha256": sha256(trace).hexdigest(),
    }


def pilot(args):
    release, release_bytes = verify_pilot_release(args)
    bindings = release["static_inputs"]
    long_capture.dram_reference.require_lock()
    args.run_dir = _unaliased(args.run_dir)
    args.run_dir.mkdir(mode=0o700, exist_ok=False)
    r1.write_new(args.run_dir / "pilot-release.json", release_bytes)
    _checked_paths(args, bindings)
    device = _device_check(args.binary, args.run_dir / "device-query.json")
    device_bytes = r1.json_bytes(
        {
            "archive": _directory_identity(args.run_dir),
            "nonce": secrets.token_hex(32),
            "device": device,
        }
    )
    r1.write_new(args.run_dir / "device.json", device_bytes)
    launch_dir = args.run_dir / "pilot"
    result = _launch(args, launch_dir, device["uuid"], "pilot", 3, 1, False, bindings)
    raw = (launch_dir / "raw.json").read_bytes()
    design, receipt = r1.export_pilot(raw)
    schedule, record = r1.frozen_schedule(result["raw"])
    receipt.update(
        binary_sha256=bindings["binary"],
        static_inputs=bindings,
        pilot_release_sha256=args.release_sha256,
        device_record_sha256=sha256(device_bytes).hexdigest(),
        registrations=release["registrations"],
        sources=release["sources"],
    )
    r1.write_new(args.run_dir / "design.json", design)
    r1.write_new(args.run_dir / "export-receipt.json", r1.json_bytes(receipt))
    r1.write_new(args.run_dir / "schedule", schedule)
    r1.write_new(args.run_dir / "schedule-record.json", r1.json_bytes(record))


def verify_pilot_archive(directory, bundle):
    receipt_bytes = _private_bytes(directory / "export-receipt.json")
    if sha256(receipt_bytes).hexdigest() != bundle["public_artifacts"]["pilot-export-receipt.json"]:
        raise ValueError("Pilot receipt differs from the approved freeze")
    receipt = json.loads(receipt_bytes)
    for name, expected in (
        ("pilot-release.json", receipt["pilot_release_sha256"]),
        ("pilot/raw.json", receipt["pilot_sha256"]),
        ("device.json", receipt["device_record_sha256"]),
        ("design.json", bundle["public_artifacts"]["pilot-design.json"]),
        ("schedule", bundle["capture_inputs"]["schedule"]),
        ("schedule-record.json", bundle["capture_inputs"]["schedule_record"]),
    ):
        if sha256(_private_bytes(directory / name)).hexdigest() != expected:
            raise ValueError(f"Pilot artifact does not match the approved freeze: {name}")
    release = json.loads(_private_bytes(directory / "pilot-release.json"))
    record = json.loads(_private_bytes(directory / "device.json"))
    if (
        release["run_dir"] != str(directory)
        or record["archive"] != _directory_identity(directory)
        or re.fullmatch(r"[0-9a-f]{64}", record["nonce"]) is None
    ):
        raise ValueError("Pilot archive is a copy or differs from its released location")
    _validate_device(record["device"])
    return record["device"]["uuid"]


def _write_state(directory, state):
    path = directory / "state.json"
    pending = directory / f".state-{secrets.token_hex(12)}"
    r1.write_new(pending, r1.json_bytes(state))
    pending.replace(path)


def _consume_resume(args, directory, header):
    if args.resume_release is None or args.resume_sha256 is None:
        raise ValueError("Resume requires a separately approved release and its SHA-256")
    state_bytes = _private_bytes(directory / "state.json")
    state = json.loads(state_bytes)
    if state["status"] != "startup_failed":
        raise ValueError("Only a recorded startup failure can be resumed")
    if re.fullmatch(r"attempt-\d{2,}-\d{2,}", state["attempt"]) is None:
        raise ValueError("The failed startup is outside the reserved process sequence")
    failure_dir = directory / state["attempt"]
    failure_bytes = _private_bytes(failure_dir / "startup.json")
    if (failure_dir / "started").exists() or json.loads(failure_bytes)["status"] != "failed":
        raise ValueError("The interrupted process is not an unstarted gate failure")
    release = args.resume_release.read_bytes()
    digest = sha256(release).hexdigest()
    expected = {
        "status": "approved",
        "phase": "formal-resume",
        **header,
        "state_sha256": sha256(state_bytes).hexdigest(),
        "failure_sha256": sha256(failure_bytes).hexdigest(),
    }
    if digest != args.resume_sha256 or json.loads(release) != expected:
        raise ValueError("Resume release does not bind the exact failed startup and session")
    _reserve(failure_dir / "resume-used.json", release)


def formal(args):
    pilot_dir = _unaliased(args.pilot_dir)
    args.schedule = pilot_dir / "schedule"
    args.schedule_record = pilot_dir / "schedule-record.json"
    inputs = r1.capture_files(args)
    bundle = r1.approved_freeze(args.manifest, args.freeze_sha256, inputs)
    uuid = verify_pilot_archive(pilot_dir, bundle)
    long_capture.dram_reference.require_lock()
    directory = _unaliased(pilot_dir / "formal")
    marker = pilot_dir / "formal-reservation.json"
    header = {
        "freeze_sha256": args.freeze_sha256,
        "capture_inputs": bundle["capture_inputs"],
        "pilot": _directory_identity(pilot_dir),
    }
    if args.resume:
        if any(
            json.loads(_private_bytes(path)) != header
            for path in (marker, directory / "capture.json")
        ):
            raise ValueError("Existing capture is bound to a different freeze or pilot")
    else:
        if args.resume_release is not None or args.resume_sha256 is not None:
            raise ValueError("Resume authorization requires --resume")
        _reserve(marker, r1.json_bytes(header))
        directory.mkdir(mode=0o700, exist_ok=False)
        r1.write_new(directory / "capture.json", r1.json_bytes(header))
    prior, _ = r1.archive_runs(directory, uuid)
    statuses = [row["host_check"]["status"] for row in prior]
    if set(statuses) - {"passed", "failed"} or len(statuses) > 4:
        raise ValueError("Invalid archived capture status")
    if statuses.count("passed") >= 3 or statuses.count("failed") >= 2:
        raise ValueError("This formal session is already finished")
    if args.resume:
        _consume_resume(args, directory, header)
    while statuses.count("passed") < 3 and statuses.count("failed") < 2:
        index = len(statuses)
        attempts = len(list(directory.glob(f"attempt-{index:02d}-*")))
        gate_dir = directory / f"attempt-{index:02d}-{attempts:02d}"
        _write_state(directory, {"status": "running", "attempt": gate_dir.name})
        try:
            result = _launch(
                args, gate_dir, uuid, args.schedule, 15, 3, True, bundle["capture_inputs"]
            )
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            startup_path = gate_dir / "startup.json"
            if (
                startup_path.is_file()
                and not (gate_dir / "started").exists()
                and json.loads(startup_path.read_bytes())["status"] == "failed"
            ):
                _write_state(directory, {"status": "startup_failed", "attempt": gate_dir.name})
            raise
        r1.write_new(directory / f"process-{index:02d}.json", r1.json_bytes(result))
        status = result["host_check"]["status"]
        if status not in {"passed", "failed"}:
            raise ValueError("Missing required host check")
        statuses.append(status)
    _write_state(directory, {"status": "finished"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pilot_parser = commands.add_parser("pilot")
    r1.capture_arguments(pilot_parser, scheduled=False)
    pilot_parser.add_argument("--release", type=Path, required=True)
    pilot_parser.add_argument("--release-sha256", required=True)
    pilot_parser.add_argument("run_dir", type=Path)
    capture_parser = commands.add_parser("formal")
    r1.capture_arguments(capture_parser, scheduled=False)
    capture_parser.add_argument("--manifest", type=Path, required=True)
    capture_parser.add_argument("--freeze-sha256", required=True)
    capture_parser.add_argument("--resume", action="store_true")
    capture_parser.add_argument("--resume-release", type=Path)
    capture_parser.add_argument("--resume-sha256")
    capture_parser.add_argument("pilot_dir", type=Path)
    args = parser.parse_args()
    if args.command == "pilot":
        pilot(args)
    else:
        formal(args)


if __name__ == "__main__":
    main()
