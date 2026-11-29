"""The per-barrier sync charge's test (docs/results/analysis/v0.3-barrier-sync-form-registration.md).

    python -m validation.barrier_sync sass-check BINARY OUT.json
    python -m validation.barrier_sync freeze RUN_DIR SASS_CHECK.json FROZEN.json
    python -m validation.barrier_sync score FROZEN.json RUN_DIR RESULT.json

`sass-check` dumps a single binary with `cuobjdump` and checks its 24
`barrier_pipeline_kernel` instances, alongside the four hot-L2 `sync_stage_loop_kernel`
reference instances for B=2. `freeze`, after the pilot of `long_capture.py ... --modes
barrier-pipeline` and before the capture, predicts every point's per-step time with the installed
core twice from profiles/gb10-0.23.0.json: as it is (the current core), and with
`pipeline.barrier_step_ns` added from the barrier-step capture (the form). `score` applies the
registered gate and pass rule to the merged raw.
"""

import argparse
import hashlib
import importlib.util
import itertools
import json
import statistics
import struct
import subprocess
from pathlib import Path

from validation import barrier_sass

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "profiles" / "gb10-0.23.0.json"
JUDGE = ROOT / "docs/results/analysis/v0.3-barrier-step/judge.json"
BARRIERS = (0, 1, 2, 4, 8, 14)
GATE = 0.10
PASS_MAPE = 0.15
PASS_MEDIAN = 0.10
MIN_JUDGED = 8
BASELINE = ROOT / "docs/results/analysis/v0.3-mechanism-recheck-baseline.json"


def recheck():
    spec = importlib.util.spec_from_file_location("recheck_mechanisms", ROOT / "scripts/recheck_mechanisms.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def same_bits(left, right):
    return struct.pack("!d", left) == struct.pack("!d", right)


def sass_instances(bodies, usage):
    instances = {}
    for b, stage, warps in itertools.product(BARRIERS, (4096, 16384), (4, 8)):
        key = (b, stage, warps)
        stack, local = usage.get(key, (None, None))
        body = bodies.get(key, [])
        bar_insns = [insn for insn in body if barrier_sass.operation(insn[2]) == "BAR.SYNC"]
        bars = [pc for pc, _, _, _ in bar_insns]
        copies = [pc for pc, _, op, _ in body if barrier_sass.operation(op) == "LDGSTS"]
        in_loop = any(any(target <= copy < pc for copy in copies)
                      and all(target <= bar < pc for bar in bars)
                      for pc, target in barrier_sass.branches(body))
        unconditional = all(not predicate for _, predicate, _, _ in bar_insns)
        ok = in_loop and len(bars) == b and unconditional and stack == 0 and local == 0
        instances[f"B{b}_S{stage}_W{warps}"] = {
            "status": "passed" if ok else "failed", "bar_sync": len(bars),
            "step_loop_found": in_loop, "barriers_unconditional": unconditional,
            "stack_bytes": stack, "local_bytes": local,
        }
    return instances


def sass_check(sass, resources):
    encodings = {}
    bodies = barrier_sass.parse_sass(sass, encodings)
    usage = barrier_sass.parse_resources(resources)
    instances = sass_instances(bodies, usage)
    pairs = {
        f"S{stage}_W{warps}": barrier_sass.compare_pair(bodies, usage, encodings, stage, warps)
        for stage, warps in itertools.product((4096, 16384), (4, 8))
    }
    passed = all(row["status"] == "passed" for row in (*instances.values(), *pairs.values()))
    return {"status": "passed" if passed else "failed", "instances": instances,
            "sync_loop_comparison": pairs}


def check_binary(binary, output):
    """Dump both kernel families together to bind the SASS and resources to the same binary."""
    binary_sha = sha256(binary.read_bytes())
    cuobjdump = ["cuobjdump", "-arch", "sm_121a"]
    symbols = subprocess.check_output([*cuobjdump, "-symbols", str(binary)], text=True)
    names = sorted({line.split()[-1] for line in symbols.splitlines()
                    if barrier_sass.KERNEL.search(line)})
    if not names:
        raise ValueError("the binary has no barrier comparison kernels")
    sass = subprocess.check_output(
        [*cuobjdump, "-sass", "-fun", ",".join(names), str(binary)], text=True
    )
    raw = subprocess.check_output([*cuobjdump, "-res-usage", str(binary)], text=True)
    resources = subprocess.check_output(["c++filt"], input=raw, text=True)
    if sha256(binary.read_bytes()) != binary_sha:
        raise ValueError("binary changed during disassembly")
    for suffix, value in (("sass.txt", sass), ("resources-raw.txt", raw),
                          ("resources.txt", resources)):
        with output.with_suffix(f".{suffix}").open("x") as stream:
            stream.write(value)
    try:
        result = sass_check(sass, resources)
    except ValueError as exc:
        result = {"status": "failed", "error": str(exc)}
    result |= {"binary_sha256": binary_sha, "sass_sha256": sha256(sass.encode()),
               "resources_sha256": sha256(resources.encode())}
    with output.open("x") as stream:
        stream.write(json.dumps(result, indent=1) + "\n")
    return result


def barrier_step_ns():
    """pipeline.barrier_step_ns from the barrier-step capture: the empty-step slope at all SMs,
    the median of its processes, per warp count."""
    configs = json.loads(JUDGE.read_text())["configurations"]
    out = []
    for warps in (4, 8):
        slopes = [p["slope"] for p in configs[f"W0_w{warps}_g48"]["processes"]]
        out.append({"num_warps": warps, "overhead_ns": {
            "value": statistics.median(slopes), "rel_uncertainty": 0.0, "unit": "ns",
            "method": "barrier_step_empty_step_slope", "source": "measured"}})
    return out


def profile_pair(raw):
    baseline = json.loads(raw)
    pipeline = baseline["measured"]["pipeline"]
    if "barrier_step_ns" in pipeline:
        raise ValueError("The baseline already has a per-barrier charge.")
    form = json.loads(raw)
    form["measured"]["pipeline"]["barrier_step_ns"] = barrier_step_ns()
    return raw.decode(), json.dumps(form)


def regression_check(rm, profile, current_text, form_text):
    """Replay the existing sync-loop IR and the one-barrier calibration loops."""
    pipeline = profile["measured"]["pipeline"]
    sms = profile["specs"]["sm_count"]
    results = {}
    for field in ("fixed_sync_ns", "stage_sync_overhead_ns", "sync_stage_loop"):
        by_cache = {}
        for row in pipeline[field]:
            if field == "sync_stage_loop":
                spec, cache = rm.sync_loop(profile, row)
            else:
                warps = row["num_warps"]
                tokens = row["tokens"]
                spec = dict(grid=sms, warps=warps, prefetch=max(tokens - 1, 0))
                if field == "stage_sync_overhead_ns":
                    size = warps * 32 * 16
                    spec.update(load=rm.resident(size), asynchronous=tokens > 0,
                                smem_bytes=size * tokens)
                cache = "warm"
            for steps in rm.LENGTHS:
                ir = rm.kernel(steps=steps, **spec)
                # The existing sync-loop builder has no loop barrier op (see amendment).
                if field != "sync_stage_loop":
                    ir["body"]["pipeline_loop"]["ops"].append(barrier_op(1))
                by_cache.setdefault(cache, []).append(ir)
        for cache, irs in by_cache.items():
            current = rm.per_step(irs, current_text, cache)
            form = rm.per_step(irs, form_text, cache)
            if not all(same_bits(a, b) for a, b in zip(current, form, strict=True)):
                raise RuntimeError(f"{field}: the form changes a registered regression point")
        results[field] = len(pipeline[field])
    return results


def point_key(row):
    return json.dumps({k: row[k] for k in ("barriers_per_step", "num_warps", "stage_bytes",
                                           "mma_chain_len", "ctas_per_sm")}, sort_keys=True)


def configuration(key):
    p = json.loads(key)
    return (p["num_warps"], p["stage_bytes"], p["mma_chain_len"], p["ctas_per_sm"])


def barrier_op(count):
    return {"op_id": "bar", "kind": "barrier", "warp_group_id": 0, "stage_offset": 0,
            "count": count}


def point_irs(rm, row, sm_count):
    # The existing warm sync-loop IR represents the rotating hot L2 window as resident
    # bytes per CTA. It counts the full stage transfer and ldmatrix traffic, and the
    # total MMA instructions across warps. It has no representation of the four chains.
    q = {"active_ctas": sm_count * row["ctas_per_sm"], "stage_bytes": row["stage_bytes"],
         "num_warps": row["num_warps"], "transfer_mode": "cp_async_s1", "mem_level": "l2",
         "mma_chain_len": row["mma_chain_len"]}
    spec, cache = rm.sync_loop(None, q)
    irs = []
    for n in rm.LENGTHS:
        ir = rm.kernel(steps=n, **spec)
        if row["barriers_per_step"]:
            ir["body"]["pipeline_loop"]["ops"].append(barrier_op(row["barriers_per_step"]))
        irs.append(ir)
    return irs, cache


def per_step_ns(rm, row, profile_text, sm_count):
    irs, cache = point_irs(rm, row, sm_count)
    return rm.per_step(irs, profile_text, cache)[0]


def freeze(run_dir, sass_check_path, output):
    if (run_dir / "capture-state.json").exists():
        raise ValueError("Predictions must be frozen before formal capture.")

    from virtualgpu import _core

    rm = recheck()
    build = _core.build_info()
    rm.check_core_revision(json.loads(BASELINE.read_text()), build)
    check = json.loads(sass_check_path.read_text())
    manifest = (run_dir / "freeze-manifest.json").read_bytes()
    if check["status"] != "passed" or check.get("binary_sha256") != json.loads(manifest)["binary_sha256"]:
        raise ValueError("The pilot binary must pass the assembler check.")
    raw = PROFILE.read_bytes()
    profile = json.loads(raw)
    current_text, form_text = profile_pair(raw)
    regressions = regression_check(rm, profile, current_text, form_text)
    pilot = json.loads((run_dir / "pilot-barrier-pipeline.json").read_bytes())
    sm_count = profile["specs"]["sm_count"]
    rows = pilot["barrier_pipeline"]
    expected = set(itertools.product(BARRIERS, (4, 8), (4096, 16384), (0, 16), (1, 2)))
    geometry = {
        (row["barriers_per_step"], *configuration(point_key(row))) for row in rows
    }
    if len(rows) != len(expected) or geometry != expected or pilot["sm_count"] != sm_count:
        raise ValueError("The pilot does not contain the registered GB10 point grid.")
    points, excluded = {}, {}
    for row in rows:
        key = point_key(row)
        if row["ctas_per_sm_fit"] < row["ctas_per_sm"]:
            excluded[key] = f"fits {row['ctas_per_sm_fit']} CTAs per SM, not {row['ctas_per_sm']}"
        current = per_step_ns(rm, row, current_text, sm_count)
        predicted = per_step_ns(rm, row, form_text, sm_count)
        if row["barriers_per_step"] <= 1 and not same_bits(predicted, current):
            raise RuntimeError(f"{key}: the form changes a point with at most one barrier")
        points[key] = {"current_ns": current, "form_ns": predicted, "launch_length": row["steps"]}
    frozen = {
        "status": "frozen before the capture",
        "registration": "docs/results/analysis/v0.3-barrier-sync-form-registration.md",
        "profile_sha256": sha256(raw), "core": build,
        "prediction_draws": 0,
        "fixed_sync_ns_8_warps_one_buffer": next(
            row["overhead_ns"]["value"] for row in profile["measured"]["pipeline"]["fixed_sync_ns"]
            if (row["num_warps"], row["tokens"]) == (8, 1)
        ),
        "barrier_step_ns": barrier_step_ns(),
        "unchanged_regression_points": regressions,
        "barrier_step_judge_sha256": sha256(JUDGE.read_bytes()),
        "freeze_manifest_sha256": sha256(manifest),
        "pilot_sha256": sha256((run_dir / "pilot-barrier-pipeline.json").read_bytes()),
        "sass_check_sha256": sha256(sass_check_path.read_bytes()),
        "points": points, "excluded": excluded,
    }
    with output.open("x") as stream:
        stream.write(json.dumps(frozen, indent=1) + "\n")


def errors(frozen, measured, keys, which):
    return {k: frozen["points"][k][which] / measured[k] - 1 for k in keys}


def score(frozen, run_dir):
    state = json.loads((run_dir / "capture-state.json").read_text())
    mode = "barrier-pipeline"
    valid = sum(r["results"].get(mode, {}).get("status") == "valid" for r in state["rounds"])
    rule_three = state.get("rule_three", {}).get(mode, {})
    out = {"valid_rounds": valid, "rule_three": rule_three}
    if valid < 5 or rule_three.get("status") != "passed":
        return {**out, "verdict": "not judged (capture not qualified)"}
    merged = json.loads((run_dir / f"merged-{mode}.json").read_text())
    measured = {point_key(r): statistics.median(r["ns_per_step_samples"])
                for r in merged["barrier_pipeline"] if point_key(r) not in frozen["excluded"]}
    current = errors(frozen, measured, measured, "current_ns")
    form = errors(frozen, measured, measured, "form_ns")
    by_config = {}
    for k in measured:
        by_config.setdefault(configuration(k), {})[json.loads(k)["barriers_per_step"]] = k
    judged = [c for c, ks in by_config.items() if 1 in ks and abs(current[ks[1]]) <= GATE]
    out.update({"configurations": len(by_config), "judged_configurations": len(judged),
                "points": {k: {"measured_ns": measured[k], **frozen["points"][k]} for k in measured},
                "excluded": frozen["excluded"], "current_errors": current, "form_errors": form,
                "fixed_sync_ns_8_warps_one_buffer": frozen["fixed_sync_ns_8_warps_one_buffer"],
                "step_loop_unrolling": {"barrier_pipeline": "disabled", "reference": "compiler default"},
                "first_barrier_ns_8_warps": {
                    ks[1]: measured[ks[1]] - measured[ks[0]]
                    for c, ks in by_config.items() if c[0] == 8 and 0 in ks and 1 in ks}})
    if len(judged) < MIN_JUDGED:
        return {**out, "verdict": "not judged (fewer than 8 configurations pass the gate)"}
    test = [k for c in judged for b, k in by_config[c].items() if b >= 2]
    per_b = {b: statistics.median(form[k] for k in test if json.loads(k)["barriers_per_step"] == b)
             for b in BARRIERS if b >= 2}
    form_mape = statistics.mean(abs(form[k]) for k in test)
    current_mape = statistics.mean(abs(current[k]) for k in test)
    unchanged = all(same_bits(frozen["points"][k]["form_ns"], frozen["points"][k]["current_ns"])
                    for k in frozen["points"] if json.loads(k)["barriers_per_step"] <= 1)
    passed = (form_mape < PASS_MAPE and form_mape < current_mape
              and all(abs(v) <= PASS_MEDIAN for v in per_b.values()) and unchanged)
    return {**out, "test_points": len(test), "form_mape": form_mape, "current_mape": current_mape,
            "form_median_by_barriers": per_b, "at_most_one_barrier_unchanged": unchanged,
            "verdict": "passed" if passed else "not passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("sass-check")
    c.add_argument("binary", type=Path)
    c.add_argument("output", type=Path)
    f = sub.add_parser("freeze")
    f.add_argument("run_dir", type=Path)
    f.add_argument("sass_check", type=Path)
    f.add_argument("output", type=Path)
    s = sub.add_parser("score")
    s.add_argument("frozen", type=Path)
    s.add_argument("run_dir", type=Path)
    s.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "sass-check":
        result = check_binary(args.binary, args.output)
        print(result["status"])
        if result["status"] != "passed":
            raise SystemExit(1)
    elif args.command == "freeze":
        freeze(args.run_dir, args.sass_check, args.output)
    else:
        raw = args.frozen.read_bytes()
        frozen = json.loads(raw)
        manifest = (args.run_dir / "freeze-manifest.json").read_bytes()
        if sha256(manifest) != frozen["freeze_manifest_sha256"]:
            raise ValueError("The capture manifest differs from the one used to freeze predictions.")
        result = {"frozen_sha256": sha256(raw), **score(frozen, args.run_dir)}
        args.output.write_text(json.dumps(result, indent=1) + "\n")
        print(result["verdict"])


if __name__ == "__main__":
    main()
