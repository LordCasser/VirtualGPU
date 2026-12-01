"""Offline inputs and decision helpers for the GB10 R1 comparison."""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import subprocess
import zipfile
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import median, quantiles

from microbench import long_launch, sync_load_share
from validation.r1_gb10_sources import source_paths

ROOT = Path(__file__).resolve().parent.parent
PROFILE_SHA256 = "f5fa8ecccc7900bf409a2c06f6119fd57c1c915c5d97d537d152335612ab0006"
APPROVAL_PATH = "validation/r1-gb10-approval.json"
MANIFEST_PATH = "docs/results/analysis/v0.3-r1-gb10-freeze/manifest.json"
CAPTURE_INPUTS = {"binary", "schedule", "schedule_record", "sass_receipt", "sass", "resources"}
STATIC_INPUTS = CAPTURE_INPUTS - {"schedule", "schedule_record"}
PROFILE_PATH = "profiles/gb10-0.23.0.json"
ANALYSIS_DIR = "docs/results/analysis"
REGISTRATIONS = tuple(
    f"{ANALYSIS_DIR}/{name}.md"
    for name in (
        "v0.3-l1-reuse-model-registration",
        "v0.3-l1-reuse-model-amendment",
        "v0.3-sync-load-gemm-plan",
        "v0.3-r1-gb10-scoring-amendment",
    )
) + ("docs/components/long-launch-capture.md", f"{ANALYSIS_DIR}/v0.3-r1-speed-ir-sha256.tsv")
SCHEMAS = ("schemas/kernel_ir.schema.json", "schemas/gpu_profile.schema.json")
SOURCES = (
    "microbench/build.py",
    "microbench/capture_exceptions.py",
    "microbench/capture_posthoc.py",
    "microbench/collect_profile.py",
    "microbench/diagnostic_capture.py",
    "microbench/dram_reference.py",
    "microbench/host_quiet.py",
    "microbench/long_capture.py",
    "microbench/long_launch.py",
    "microbench/profile_launch.py",
    "microbench/r1_gb10_capture.py",
    "microbench/repeat_mlp.py",
    "microbench/src/barrier_pipeline.cuh",
    "microbench/src/barrier_step.cuh",
    "microbench/src/decode_closed_loop.cuh",
    "microbench/src/local_bw.cuh",
    "microbench/src/long_read.cuh",
    "microbench/src/m2_kernels.cuh",
    "microbench/src/narrow_kernels.cuh",
    "microbench/src/narrow_validate.cuh",
    "microbench/src/posthoc_gb10_kernels.cuh",
    "microbench/src/posthoc_gb10_probe.cuh",
    "microbench/src/spill_l1_chase.cuh",
    "microbench/src/spill_l1_diagnostic.cuh",
    "microbench/src/spill_l1_local.cuh",
    "microbench/src/sync_load_reuse.cuh",
    "microbench/src/sync_load_share.cuh",
    "microbench/src/vgpu_bench.cu",
    "microbench/sync_load_share.py",
    "pyproject.toml",
    "python/virtualgpu/__init__.py",
    "python/virtualgpu/api.py",
    "python/virtualgpu/autotune.py",
    "python/virtualgpu/frontend/__init__.py",
    "python/virtualgpu/frontend/ascend_compiler.py",
    "python/virtualgpu/frontend/compiler.py",
    "python/virtualgpu/frontend/gemm_layout.py",
    "python/virtualgpu/frontend/hivm.py",
    "python/virtualgpu/frontend/scalar_eval.py",
    "python/virtualgpu/frontend/triton_ascend_attention.py",
    "python/virtualgpu/frontend/triton_ascend_gemm.py",
    "python/virtualgpu/frontend/triton_attention.py",
    "python/virtualgpu/frontend/triton_gemm.py",
    "python/virtualgpu/frontend/ttgir.py",
    "python/virtualgpu/profile.py",
    "scripts/recheck_mechanisms.py",
    "validation/r1_gb10.py",
    "validation/r1_gb10_sources.py",
)
POINTS = {"/".join(map(str, key)): key for key in sorted(sync_load_share.POINTS_BY_TARGET[121])}
JUDGED_DEFAULT = {
    key
    for key, (tier, ctas, sharing, load) in POINTS.items()
    if tier == "l2" and load == "default" and (ctas, sharing) != (2, "full")
}


def _positive_number(value):
    if isinstance(value, Fraction) and value > 0:
        return value
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("Expected finite positive nanoseconds")
    return Fraction(str(value))


def validate_pilot_design(design):
    """Accept only the registered geometry and step counts, with no timings."""
    fields = set(long_launch.DESIGN_FIELDS[sync_load_share.MODE]["points"])
    if not isinstance(design, list) or len(design) != len(POINTS):
        raise ValueError("Expected the full pilot design inventory")
    actual = []
    for row in design:
        if not isinstance(row, dict) or row.keys() != fields | {"steps"}:
            raise ValueError("Pilot design contains fields outside the timing-free allowlist")
        if type(row["steps"]) is not int or row["steps"] < 2:
            raise ValueError("Expected an integer length for each pilot point")
        for field in ("ctas_per_sm", "dynamic_smem_bytes", "region_bytes"):
            if type(row[field]) is not int or row[field] <= 0:
                raise ValueError(f"Invalid pilot design field: {field}")
        key = _point_key(row)
        if key not in POINTS or any(
            row[field] != value
            for field, value in zip(sync_load_share.KEY_FIELDS, POINTS[key], strict=True)
        ):
            raise ValueError("Unexpected pilot design geometry")
        level, ctas, _, _ = POINTS[key]
        if row["region_bytes"] != (64 << 10 if level == "l2" else 4 << 20):
            raise ValueError("Unexpected pilot region size")
        if row["dynamic_smem_bytes"] != sync_load_share.smem_request(ctas):
            raise ValueError("Unexpected pilot carveout request")
        actual.append(key)
    if set(actual) != POINTS.keys():
        raise ValueError("Duplicate pilot design point")


def export_pilot(pilot_bytes):
    """Export design separately from the pilot original and its private checks."""
    pilot = json.loads(pilot_bytes)
    if (pilot["compute_capability"], pilot["sm_count"], pilot["samples"], pilot["warmup"]) != (
        121,
        48,
        3,
        1,
    ):
        raise ValueError("Unexpected pilot device or sample geometry")
    if any("sizing_trials" not in point for point in pilot["points"]):
        raise ValueError("The pilot is missing its sizing trials")
    placement = sync_load_share.point_checks(pilot)["points"]
    schedule, frozen = long_launch.freeze(sync_load_share.MODE, pilot)
    design = [
        {name: value for name, value in entry["point"].items() if name != "field"}
        | {"steps": entry["steps"]}
        for entry in frozen["points"]
    ]
    validate_pilot_design(design)
    exported = (json.dumps(design, sort_keys=True, indent=2) + "\n").encode()
    return exported, {
        "pilot_sha256": sha256(pilot_bytes).hexdigest(),
        "design_sha256": sha256(exported).hexdigest(),
        "schedule_sha256": sha256(schedule.encode()).hexdigest(),
        "placement": placement,
    }


def frozen_schedule(pilot):
    """Build the registered schedule while excluding observed timing fields."""
    mode = sync_load_share.MODE
    schedule, _ = long_launch.freeze(mode, pilot)
    return schedule.encode(), {
        "mode": mode,
        "schedule_sha256": sha256(schedule.encode()).hexdigest(),
        "points": [
            {"point": long_launch.identity(mode, ("points",), row), "steps": row["steps"]}
            for row in pilot["points"]
        ],
    }


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def point_irs(design, builder, *, barriers=1):
    """Use the registered synthetic builder for the two frozen lengths."""
    validate_pilot_design(design)
    result = {}
    nbytes, warps, sms = 8192, 4, 48
    for row in design:
        grid = sms * row["ctas_per_sm"]
        load = builder.resident(nbytes) if row["level"] == "l2" else builder.stream(grid, nbytes)
        short = []
        for steps in (row["steps"] // 2, row["steps"]):
            ir = builder.kernel(
                grid=grid,
                warps=warps,
                steps=steps,
                smem_bytes=row["dynamic_smem_bytes"],
                load=load,
                mma=warps * 8,
                smem_load=2 * warps * 32 * 16,
                smem_store=2 * nbytes,
                asynchronous=False,
            )
            pipeline = ir["body"]["pipeline_loop"]
            template = pipeline["ops"].pop(0)
            access = ir["access_map"].pop("acc")
            tensor = ir["tensors"].pop()
            for operand, shared in (
                ("a", row["sharing"] in {"full", "a_only"}),
                ("b", row["sharing"] == "full"),
            ):
                ir["tensors"].append(
                    {
                        **tensor,
                        "id": operand,
                        "cache_policy": "default" if row["load"] == "default" else "bypass_l1",
                    }
                )
                ir["access_map"][operand] = {
                    **access,
                    "entries": [
                        [*entry[:2], nbytes * (entry[1] % sms if shared else entry[1]), *entry[3:]]
                        for entry in access["entries"]
                    ],
                }
                pipeline["ops"].insert(
                    len(ir["tensors"]) - 1,
                    {
                        **template,
                        "op_id": f"load_{operand}",
                        "tensor_id": operand,
                        "access_ref": operand,
                    },
                )
            pipeline["ops"].append(
                {
                    "kind": "barrier",
                    "op_id": "barrier",
                    "count": barriers,
                    "stage_offset": 0,
                    "warp_group_id": 0,
                }
            )
            ir["metadata"]["target_arch"] = "sm_121"
            short.append(json_bytes(ir))
        result[_point_key(row)] = tuple(short)
    return result


def prediction_slopes(profile_bytes, point_irs, predict_batch):
    """Predict from caller-provided IR and profile bytes with no capture input."""
    if sha256(profile_bytes).hexdigest() != PROFILE_SHA256 or point_irs.keys() != POINTS.keys():
        raise ValueError("The profile or prediction inventory differs from the registration")
    pairs = []
    for key in POINTS:
        short, long = map(json.loads, point_irs[key])
        short_len, long_len = (
            ir["body"]["pipeline_loop"].pop("trip_counts") for ir in (short, long)
        )
        if (
            type(long_len) is not int
            or type(short_len) is not int
            or not (0 < short_len == long_len // 2 and short == long)
        ):
            raise ValueError(f"{key}: invalid frozen length pair")
        pairs.append((key, short_len, long_len))

    irs = [raw.decode() for key in POINTS for raw in point_irs[key]]
    predictions = {key: {} for key in POINTS}
    for name, enabled in (("base", False), ("r1", True)):
        batch = predict_batch(
            irs,
            profile_bytes.decode(),
            l2_state="warm",
            draws=0,
            seed=17,
            sync_l1_reuse=enabled,
        )
        if len(batch) != len(irs):
            raise ValueError("Prediction output differs from the frozen inventory")
        run = iter(batch)
        for key, short_len, long_len in pairs:
            short, long = next(run), next(run)
            if short["status"] != "ok" or long["status"] != "ok":
                raise ValueError(f"{key}: unsupported prediction")
            short_ns, long_ns = short["makespan_ns"], long["makespan_ns"]
            _positive_number(short_ns)
            _positive_number(long_ns)
            slope = (long_ns - short_ns) / (long_len - short_len)
            _positive_number(slope)
            predictions[key][name] = {
                "short_makespan_ns": short_ns,
                "long_makespan_ns": long_ns,
                "ns_per_step": slope,
            }
    return predictions


def reduce_processes(schedule_record, runs):
    """Use inclusive rule 1 for qualification and report both algorithms."""
    flags = {key: [] for key in POINTS}
    medians = {key: [] for key in POINTS}
    host_voids = []
    rule1_counts = {}
    try:
        if schedule_record["mode"] != sync_load_share.MODE:
            raise ValueError("Expected a sync-load-share schedule")
        frozen = schedule_record["points"]
        frozen_keys = [_point_key(entry["point"]) for entry in frozen]
        if len(frozen_keys) != len(POINTS) or set(frozen_keys) != POINTS.keys():
            raise ValueError("The schedule does not cover the full point inventory")
        accepted = 0
        for index, run in enumerate(runs):
            if accepted == 3:
                raise ValueError("Unexpected process after the third accepted process")
            host = run["host_check"]["status"]
            if host == "failed":
                host_voids.append(index)
                if len(host_voids) > 1:
                    raise ValueError("More than one host-void process")
                continue
            if host != "passed":
                raise ValueError("Missing required host check")
            accepted += 1
            raw = run["raw"]
            if (raw["compute_capability"], raw["sm_count"], raw["samples"], raw["warmup"]) != (
                121,
                48,
                15,
                3,
            ):
                raise ValueError("Unexpected device, sample count or warmup count")
            if any("sizing_trials" in point for point in raw["points"]):
                raise ValueError("Pilot trials cannot supply formal process data")
            placement = sync_load_share.point_checks(raw, strict_trace=False)["points"]
            counts = {
                tier: {"evaluated": 0, "inclusive": 0, "exclusive": 0} for tier in ("l2", "dram")
            }
            rule1_counts[index] = counts
            for key, expected, point, check in zip(
                frozen_keys, frozen, raw["points"], placement, strict=True
            ):
                point_flags, value = _process_point(expected, point, check, counts[POINTS[key][0]])
                flags[key].extend({"process": index, "reason": reason} for reason in point_flags)
                if value is not None:
                    medians[key].append(value)
        if accepted != 3:
            raise ValueError("Expected three accepted processes")
    except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
        return {
            "status": "not decided",
            "reason": str(exc),
            "flags": flags,
            "host_voids": host_voids,
            "rule1_counts": rule1_counts,
            "process_medians": {key: list(map(float, values)) for key, values in medians.items()},
        }
    measured = {}
    for key, values in medians.items():
        if len(values) == 3:
            center = median(values)
            if (max(values) - min(values)) / center > Fraction(1, 10):
                flags[key].append({"process": None, "reason": "rule 3"})
            measured[key] = center
    return {
        "status": "not decided"
        if any(flags[k] for k in POINTS if POINTS[k][0] == "l2")
        else "qualified",
        "flags": flags,
        "host_voids": host_voids,
        "rule1_counts": rule1_counts,
        "process_medians": {key: list(map(float, values)) for key, values in medians.items()},
        "measured": measured,
    }


def _point_key(point):
    return "/".join(str(point[name]) for name in sync_load_share.KEY_FIELDS)


def _process_point(expected, point, placement, counts):
    flags = list(placement["errors"])
    mode = sync_load_share.MODE
    if long_launch.identity(mode, ("points",), point) != expected["point"]:
        raise ValueError("Formal point order or geometry differs from the frozen schedule")
    if (
        type(point["steps"]) is not int
        or point["steps"] != expected["steps"]
        or point["steps"] <= 0
    ):
        raise ValueError("Formal step count differs from the frozen schedule")
    try:
        long_launch.check_samples(mode, point, 15)
        samples = list(map(_positive_number, point["launch_ns_samples"]))
    except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
        return [*flags, str(exc)], None
    for name in ("sm_mhz_before", "sm_mhz_after"):
        try:
            _positive_number(point.get(name))
        except ValueError:
            flags.append(f"invalid {name}")
    center = median(samples)
    counts["evaluated"] += 1
    for method in ("inclusive", "exclusive"):
        q1, _, q3 = quantiles(samples, n=4, method=method)
        if (q3 - q1) / center > Fraction(1, 10):
            counts[method] += 1
            if method == "inclusive":
                flags.append("rule 1")
    if min(samples) < long_launch.CAPTURE_MIN_NS:
        flags.append("below launch floor")
    if max(samples) / min(samples) > Fraction(3, 2):
        flags.append("rule 2")
    return flags, center / point["steps"]


def score_predictions(predictions, measured, capture_status):
    """Apply the GB10 decision to already verified and qualified inputs."""
    if capture_status != "qualified":
        return {"verdict": "not decided", "reason": "capture not qualified"}
    if predictions.keys() != POINTS.keys() or any(
        key not in measured for key, point in POINTS.items() if point[0] == "l2"
    ):
        return {"verdict": "not decided", "reason": "missing required points"}

    errors = {}
    changed_cg = []
    try:
        for key in POINTS:
            if POINTS[key][0] == "l2":
                _positive_number(measured[key])
        for key, point in POINTS.items():
            row = predictions[key]
            base, r1 = (row[name]["ns_per_step"] for name in ("base", "r1"))
            base_exact, r1_exact = map(_positive_number, (base, r1))
            if point[-1] == "cg" and struct.pack("!d", base) != struct.pack("!d", r1):
                changed_cg.append(key)
            if key in JUDGED_DEFAULT and abs(r1_exact - base_exact) / base_exact > Fraction(2, 100):
                truth = _positive_number(measured[key])
                errors[key] = abs(base_exact - truth) / truth, abs(r1_exact - truth) / truth
    except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
        return {"verdict": "not decided", "reason": f"invalid prediction or measurement: {exc}"}

    if len(errors) < 4:
        return {"verdict": "not decided", "reason": "fewer than four differing default points"}
    base_median = median([base for base, _ in errors.values()])
    r1_median = median([r1 for _, r1 in errors.values()])
    closer = sum(r1 < base for base, r1 in errors.values())
    adopt = 2 * r1_median < base_median and 3 * closer >= 2 * len(errors) and not changed_cg
    return {
        "verdict": "adopt on GB10" if adopt else "reject on GB10",
        "joint_verdict": "incomplete",
        "compared": sorted(errors),
        "base_median_absolute_relative_error": float(base_median),
        "r1_median_absolute_relative_error": float(r1_median),
        "closer": closer,
        "changed_cg": changed_cg,
        "both_wrong": min(base_median, r1_median) > Fraction(1, 4),
    }


def published_bytes(path):
    return subprocess.check_output(["git", "show", f"refs/remotes/origin/main:{path}"], cwd=ROOT)


def registration_bindings():
    result = {}
    for name in REGISTRATIONS:
        raw = (ROOT / name).read_bytes()
        if raw != published_bytes(name):
            raise ValueError(f"Registration differs from published main: {name}")
        result[name] = sha256(raw).hexdigest()
    return result


def source_bindings():
    discovered = source_paths(ROOT)
    if discovered != set(SOURCES):
        raise ValueError(f"Workflow source inventory changed: {sorted(discovered ^ set(SOURCES))}")
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES}


def published_source_bindings():
    sources = source_bindings()
    if any(sha256(published_bytes(name)).hexdigest() != digest for name, digest in sources.items()):
        raise ValueError("Local workflow code differs from published main")
    return sources


def schema_bindings():
    return {name: sha256_checked_published(name) for name in SCHEMAS}


def sha256_checked_published(name):
    raw = (ROOT / name).read_bytes()
    if raw != published_bytes(name):
        raise ValueError(f"Local input differs from published main: {name}")
    return sha256(raw).hexdigest()


def check_pilot_provenance(receipt, registrations, sources, capture_inputs):
    document = json.loads(receipt)
    fields = {
        "binary_sha256",
        "design_sha256",
        "device_record_sha256",
        "pilot_release_sha256",
        "pilot_sha256",
        "placement",
        "registrations",
        "schedule_sha256",
        "sources",
        "static_inputs",
    }
    if (
        document.keys() != fields
        or any(
            re.fullmatch(r"[0-9a-f]{64}", document[name]) is None
            for name in ("pilot_release_sha256", "device_record_sha256")
        )
        or document.get("registrations") != registrations
        or document.get("sources") != sources
        or document.get("static_inputs")
        != {name: sha256(capture_inputs[name]).hexdigest() for name in STATIC_INPUTS}
    ):
        raise ValueError(
            "The pilot export is not bound to the released registration, code and binary"
        )


def build_binding(core, builder, wheel):
    build = core.build_info()
    head = builder.git_output(ROOT, "rev-parse", "HEAD").decode().strip()
    if not builder.clean_build(build) or build["commit"] != head:
        raise ValueError("Expected a clean formal core built at this checkout")
    if builder.git_output(ROOT, "status", "--porcelain", "--", *builder.COMPILED_PATHS):
        raise ValueError("The compiled sources differ from the clean checkout")
    module = Path(core.__file__)
    with zipfile.ZipFile(wheel) as archive:
        if archive.read(f"virtualgpu/{module.name}") != module.read_bytes():
            raise ValueError("The loaded core does not match the frozen wheel")
        for source in SOURCES:
            if source.startswith("python/virtualgpu/"):
                relative = source.removeprefix("python/")
                loaded = module.parent.parent / relative
                if (
                    archive.read(relative) != loaded.read_bytes()
                    or loaded.read_bytes() != (ROOT / source).read_bytes()
                ):
                    raise ValueError(f"The loaded prediction dependency differs: {relative}")
    return {
        "build": build,
        "compiled_source_sha256": builder.compiled_source_sha(ROOT, head),
        "wheel_sha256": sha256(wheel.read_bytes()).hexdigest(),
    }


def freeze_predictions(design_bytes, export_receipt, capture_inputs, profile, builder, core):
    """Build predictions from the timing-free design and attest their inputs."""
    design = json.loads(design_bytes)
    validate_pilot_design(design)
    bindings = capture_input_bindings(capture_inputs)
    receipt = json.loads(export_receipt)
    if (
        receipt["design_sha256"] != sha256(design_bytes).hexdigest()
        or receipt["schedule_sha256"] != bindings["schedule"]
        or receipt["binary_sha256"] != bindings["binary"]
        or re.fullmatch(r"[0-9a-f]{64}", receipt["pilot_sha256"]) is None
    ):
        raise ValueError("The pilot export receipt does not match the frozen inputs")
    placements = receipt["placement"]
    if [_point_key(entry["point"]) for entry in placements] != list(map(_point_key, design)):
        raise ValueError("The pilot placement receipt does not match the design")
    if any(row["point"]["level"] == "l2" and row["status"] != "valid" for row in placements):
        raise ValueError("The pilot has an invalid L2 placement")
    mode = sync_load_share.MODE
    expected = [
        {"point": long_launch.identity(mode, ("points",), row), "steps": row["steps"]}
        for row in design
    ]
    frozen = json.loads(capture_inputs["schedule_record"])["points"]
    if [
        {"point": row["point"], "steps": row["steps"]} for row in frozen
    ] != expected or capture_inputs["schedule"] != "".join(
        f"{row['steps']}\n" for row in design
    ).encode():
        raise ValueError("The pilot design differs from the bound schedule")

    irs = point_irs(design, builder)
    primary = prediction_slopes(profile, irs, core.predict_batch)
    two_barriers = prediction_slopes(
        profile, point_irs(design, builder, barriers=2), core.predict_batch
    )
    if json_bytes(primary) != json_bytes(two_barriers):
        raise ValueError("Writing two barriers changes the frozen predictions")
    return primary, irs, bindings


def freeze_to_directory(design, receipt, capture_inputs, wheel, output):
    """Create a publishable prediction package, without opening capture data."""
    from virtualgpu import _core

    from scripts import recheck_mechanisms as builder

    registrations = registration_bindings()
    sources = published_source_bindings()
    check_pilot_provenance(receipt, registrations, sources, capture_inputs)
    core = build_binding(_core, builder, wheel)
    profile = (ROOT / PROFILE_PATH).read_bytes()
    predictions, irs, capture_hashes = freeze_predictions(
        design, receipt, capture_inputs, profile, builder, _core
    )
    files = {"pilot-design.json": design, "pilot-export-receipt.json": receipt}
    for key, (short, long) in irs.items():
        name = key.replace("/", "-")
        files[f"ir/{name}-short.json"] = short
        files[f"ir/{name}-long.json"] = long
    manifest = {
        "device": "gb10",
        "profile": PROFILE_PATH,
        "profile_sha256": sha256(profile).hexdigest(),
        "core": core,
        "registrations": registrations,
        "sources": sources,
        "schemas": schema_bindings(),
        "capture_inputs": capture_hashes,
        "pilot_sha256": json.loads(receipt)["pilot_sha256"],
        "public_artifacts": {name: sha256(raw).hexdigest() for name, raw in files.items()},
        "prediction_settings": {"l2_state": "warm", "draws": 0, "seed": 17},
        "one_and_two_barriers_bit_identical": True,
        "predictions": predictions,
    }
    output.mkdir(exist_ok=False)
    (output / "ir").mkdir()
    for name, raw in files.items():
        (output / name).write_bytes(raw)
    (output / "manifest.json").write_bytes(json_bytes(manifest))


def approved_freeze(frozen_path, expected_sha256, capture_inputs):
    """Read the exact approved bytes before any formal device operation."""
    if re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise ValueError("Expected an independently supplied freeze SHA-256")
    approval = json.loads(published_bytes(APPROVAL_PATH))
    if (
        approval.get("status") != "approved"
        or approval.get("manifest") != MANIFEST_PATH
        or approval.get("freeze_sha256") != expected_sha256
    ):
        raise ValueError("The prediction freeze is not approved on main")
    path = Path(frozen_path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular frozen prediction file")
    frozen = path.read_bytes()
    if sha256(frozen).hexdigest() != expected_sha256 or frozen != published_bytes(MANIFEST_PATH):
        raise ValueError("Published prediction freeze SHA-256 differs")
    bundle = json.loads(frozen)
    if bundle.get("device") != "gb10" or bundle.get("profile_sha256") != PROFILE_SHA256:
        raise ValueError("The frozen device or profile differs from the registration")
    if (
        bundle.get("one_and_two_barriers_bit_identical") is not True
        or bundle.get("prediction_settings") != {"l2_state": "warm", "draws": 0, "seed": 17}
        or bundle.get("predictions", {}).keys() != POINTS.keys()
    ):
        raise ValueError("The approved freeze lacks the registered prediction inventory or control")
    core = bundle.get("core", {})
    build = core.get("build", {})
    if (
        build.get("dirty") is not False
        or build.get("result_class") != "formal"
        or re.fullmatch(r"[0-9a-f]{40}", build.get("commit", "")) is None
        or any(
            re.fullmatch(r"[0-9a-f]{64}", core.get(name, "")) is None
            for name in ("compiled_source_sha256", "wheel_sha256")
        )
    ):
        raise ValueError("The approved freeze lacks the clean formal core identity")
    if (
        bundle.get("registrations") != registration_bindings()
        or bundle.get("sources") != published_source_bindings()
        or bundle.get("schemas") != schema_bindings()
    ):
        raise ValueError("Local registration or code differs from the approved freeze")
    if (
        bundle.get("profile") != PROFILE_PATH
        or sha256_checked_published(PROFILE_PATH) != PROFILE_SHA256
    ):
        raise ValueError("The local profile differs from the approved freeze")
    artifacts = bundle["public_artifacts"]
    expected = {"pilot-design.json", "pilot-export-receipt.json"} | {
        f"ir/{key.replace('/', '-')}-{length}.json"
        for key in POINTS
        for length in ("short", "long")
    }
    if artifacts.keys() != expected or any(
        sha256((path.parent / name).read_bytes()).hexdigest() != digest
        for name, digest in artifacts.items()
    ):
        raise ValueError("Public artifacts differ from the approved freeze")
    if capture_input_bindings(capture_inputs) != bundle.get("capture_inputs"):
        raise ValueError("The capture inputs differ from the approved freeze")
    return bundle


def capture_input_bindings(capture_inputs):
    if capture_inputs.keys() != CAPTURE_INPUTS:
        raise ValueError("Expected all frozen capture inputs")
    local_bindings = {name: sha256(raw).hexdigest() for name, raw in capture_inputs.items()}
    record = json.loads(capture_inputs["schedule_record"])
    if (
        record.keys() != {"mode", "schedule_sha256", "points"}
        or record["mode"] != sync_load_share.MODE
    ):
        raise ValueError("The schedule is not for sync-load-share")
    allowed_fields = set(long_launch.DESIGN_FIELDS[sync_load_share.MODE]["points"]) | {"field"}
    if any(
        row.keys() != {"point", "steps"} or row["point"].keys() != allowed_fields
        for row in record["points"]
    ):
        raise ValueError("Schedule record contains fields outside the timing-free design")
    design = [
        {key: value for key, value in row["point"].items() if key != "field"}
        | {"steps": row["steps"]}
        for row in record["points"]
    ]
    validate_pilot_design(design)
    if (
        any(row["point"]["field"] != "points" for row in record["points"])
        or capture_inputs["schedule"] != "".join(f"{row['steps']}\n" for row in design).encode()
    ):
        raise ValueError("Schedule bytes differ from the frozen lengths")
    long_launch.check_schedule(record, capture_inputs["schedule"])
    check_binary_receipt(capture_inputs, local_bindings)
    return local_bindings


def check_binary_receipt(capture_inputs, local_bindings):
    receipt = json.loads(capture_inputs["sass_receipt"])
    if (
        receipt.get("status") != "passed"
        or receipt.get("mode") != sync_load_share.MODE
        or receipt.get("architecture") not in {"sm_121", "sm_121a"}
        or any(
            receipt.get(f"{name}_sha256") != local_bindings[name]
            for name in ("binary", "sass", "resources")
        )
    ):
        raise ValueError("The SASS receipt does not qualify the bound GB10 binary")


def capture_arguments(parser, *, scheduled=True):
    names = CAPTURE_INPUTS if scheduled else STATIC_INPUTS
    for name in sorted(names):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)


def capture_files(args, *, scheduled=True):
    names = CAPTURE_INPUTS if scheduled else STATIC_INPUTS
    return {name: getattr(args, name).read_bytes() for name in names}


def write_new(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)


def export_command(args):
    if args.design == args.receipt or args.design.exists() or args.receipt.exists():
        raise ValueError("Use two different new output paths")
    design, receipt = export_pilot(args.pilot.read_bytes())
    write_new(args.design, design)
    write_new(args.receipt, json_bytes(receipt))


def archive_runs(run_dir, uuid):
    runs = []
    hashes = {}
    started = set(run_dir.glob("attempt-*/started"))
    for index, path in enumerate(sorted(run_dir.glob("process-*.json"))):
        if path.name != f"process-{index:02d}.json":
            raise ValueError("Capture processes are missing or out of sequence")
        raw = path.read_bytes()
        hashes[path.name] = sha256(raw).hexdigest()
        row = json.loads(raw)
        attempt = row["attempt"]
        if re.fullmatch(rf"attempt-{index:02d}-\d{{2,}}", attempt) is None:
            raise ValueError("The process is not bound to a registered attempt")
        attempt_dir = run_dir / attempt
        marker = attempt_dir / "started"
        if marker not in started:
            raise ValueError("The captured process is missing its start marker")
        started.remove(marker)
        startup = (attempt_dir / "startup.json").read_bytes()
        report = json.loads(startup)
        if (
            report.get("status") != "passed"
            or not {"thermal_stability", "host_quiet"} <= report["gates"].keys()
        ):
            raise ValueError("Missing passed startup gates for a measured process")
        for name in ("device-before-gates.json", "device-before-timing.json"):
            query = (attempt_dir / name).read_bytes()
            check = json.loads(query)
            if (
                check["status"] != "passed"
                or check["environment"]
                or check["returncode"] != 0
                or json.loads(check["stdout"])["uuid"] != uuid
            ):
                raise ValueError("A measured process lacks the pilot device identity")
        original = (attempt_dir / "raw.json").read_bytes()
        trace = (attempt_dir / "trace.json").read_bytes()
        if (
            sha256(original).hexdigest() != row["raw_sha256"]
            or sha256(trace).hexdigest() != row["trace_sha256"]
            or json.loads(original) != row["raw"]
            or json.loads(trace)["host_check"] != row["host_check"]
        ):
            raise ValueError("The process differs from its raw timing or host evidence")
        for name, content in (
            ("raw.json", original),
            ("trace.json", trace),
            ("startup.json", startup),
        ):
            hashes[f"{attempt}/{name}"] = sha256(content).hexdigest()
        runs.append(row)
    if started:
        raise ValueError("An unrecorded process may have started timing")
    return runs, hashes


def score_archive(bundle, run_dir, freeze_sha256, schedule_record):
    header = json.loads((run_dir / "capture.json").read_bytes())
    if (
        header.get("freeze_sha256") != freeze_sha256
        or header.get("capture_inputs") != bundle["capture_inputs"]
    ):
        raise ValueError("Capture archive is not bound to the approved freeze")
    receipt_bytes = (run_dir.parent / "export-receipt.json").read_bytes()
    if sha256(receipt_bytes).hexdigest() != bundle["public_artifacts"]["pilot-export-receipt.json"]:
        raise ValueError("The score archive is missing its approved pilot receipt")
    device_bytes = (run_dir.parent / "device.json").read_bytes()
    if sha256(device_bytes).hexdigest() != json.loads(receipt_bytes)["device_record_sha256"]:
        raise ValueError("The score archive is missing its approved private device record")
    runs, hashes = archive_runs(run_dir, json.loads(device_bytes)["device"]["uuid"])
    reduced = reduce_processes(schedule_record, runs)
    if reduced["status"] == "qualified":
        judgement = score_predictions(bundle["predictions"], reduced["measured"], reduced["status"])
    else:
        judgement = {"verdict": "not decided", "reason": "capture not qualified"}
    if "measured" in reduced:
        reduced["measured"] = {key: float(value) for key, value in reduced["measured"].items()}
    return {
        "freeze_sha256": freeze_sha256,
        "process_sha256": hashes,
        "reduction": reduced,
        "judgement": {"joint_verdict": "incomplete", **judgement},
        "predictions": bundle["predictions"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export-pilot")
    for name in ("pilot", "design", "receipt"):
        export.add_argument(name, type=Path)
    freeze = commands.add_parser("freeze")
    capture_arguments(freeze)
    for name in ("design", "receipt", "wheel"):
        freeze.add_argument("--" + name, type=Path, required=True)
    freeze.add_argument("output", type=Path)
    score = commands.add_parser("score")
    capture_arguments(score)
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--freeze-sha256", required=True)
    score.add_argument("run_dir", type=Path)
    score.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "export-pilot":
        export_command(args)
    elif args.command == "freeze":
        freeze_to_directory(
            args.design.read_bytes(),
            args.receipt.read_bytes(),
            capture_files(args),
            args.wheel,
            args.output,
        )
    else:
        try:
            bundle = approved_freeze(args.manifest, args.freeze_sha256, capture_files(args))
            result = score_archive(
                bundle,
                args.run_dir,
                args.freeze_sha256,
                json.loads(args.schedule_record.read_bytes()),
            )
        except (KeyError, OSError, TypeError, ValueError, subprocess.SubprocessError) as exc:
            result = {
                "judgement": {
                    "joint_verdict": "incomplete",
                    "verdict": "not decided",
                    "reason": str(exc),
                }
            }
        write_new(args.output, json_bytes(result))


if __name__ == "__main__":
    main()
