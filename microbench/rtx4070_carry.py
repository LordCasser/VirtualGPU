"""One-time RTX 4070 carry-over registered for the 005c64e capture."""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from microbench import collect_profile as cp
    from microbench import long_capture as lc
    from microbench import profile_launch
else:
    import collect_profile as cp
    import long_capture as lc
    import profile_launch

ROOT = Path(__file__).resolve().parents[1]
REVISION = "005c64ebad6fb20ec958b61e2c98cb630152ee25"
PROTOCOL = "rtx4070-carry-005c64e"
PINS = {
    "freeze_manifest_sha256": "83867556af602398ae93c6706b87463611272a40b6df10a45983c43c35967330",
    "capture_state_sha256": "d3323e54858c49d974484773f6a09ffafbbbbbef5c877f6b4d9a65934f236f48",
    "binary_sha256": "2474230bcdadb202d20ee0c01e5dfa5105ae5bb5f8e6708d69c350314ff5ffcf",
    "from_profile_sha256": "3bb13b7307eabb803465a05cbcd939b78a6252bb2c54f3dc761c069ac2a8ed91",
}
DEVICE = {
    "name": "NVIDIA GeForce RTX 4070",
    "integrated": False,
    "sm_count": 46,
    "l2_size_bytes": 37748736,
}
UUID = "GPU-43e5c8da-fcb2-9fc5-32e6-de7637959e82"
DRIVER = "610.88"
FAILED = ("spill-latency", "launch")
MODES = tuple(m for m in lc.MODES if m not in FAILED)
LAUNCH_FIELDS = ("launch_overhead_us", "host_launch_overhead_us", "per_cta_launch_latency_ns")
FIELDS = {
    "launch": tuple(("overhead", name) for name in LAUNCH_FIELDS),
    "spill-latency": (("memory", "spill_reload_latency_by_count"),),
}
FAILED_RULES = [1, 2]
SOURCE_REVISION = "0.21.0-posthoc"


def read(path, digest):
    data = path.read_bytes()
    if lc.sha256(data) != digest:
        raise ValueError(f"{path}: SHA-256 differs from the binding")
    return data


def digest(path):
    return lc.sha256(path.read_bytes())


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def check_state(state):
    if (
        state["status"] != "failed"
        or "rule_three" in state
        or state["modes"] != list(lc.MODES)
        or [r["round"] for r in state["rounds"]] != list(range(1, 8))
    ):
        raise ValueError("unexpected original capture state")
    for rnd in state["rounds"]:
        n = rnd["round"]
        expected = set(lc.MODES if n <= 5 else FAILED)
        if set(rnd["results"]) != expected or set(rnd["modes"]) != expected:
            raise ValueError(f"round {n} has a different mode set")
        for mode, result in rnd["results"].items():
            valid = mode not in FAILED or (mode == "launch" and n == 2)
            status, rules = ("valid", "passed") if valid else ("void", "failed")
            if (
                result["status"] != status
                or result["raw"] != f"round{n}-{mode}.json"
                or result["rules_one_two"]["status"] != rules
                or (not valid and result.get("reason") != "rules 1 and 2")
                or "dram_reference" in result
            ):
                raise ValueError(f"round {n}: unexpected disposition for {mode}")


def selected_rounds(state):
    return [
        {"round": r["round"], "results": {m: {"status": "valid", "reason": None} for m in MODES}}
        for r in state["rounds"][:5]
    ]


def rule_three_passed(rules):
    return set(rules) == set(MODES) and all(
        r["status"] == "passed" and r["runs"] == 5 for r in rules.values()
    )


def carried(source, source_sha):
    if (
        source["provenance"]["profile_revision"] != SOURCE_REVISION
        or source["identity"]["sku"] != DEVICE["name"]
    ):
        raise ValueError("unexpected carry-over source")
    records, values = [], {}
    for mode, fields in FIELDS.items():
        origin = {
            "mode": mode,
            "from_profile_revision": SOURCE_REVISION,
            "from_profile_sha256": source_sha,
            "failed_rules": FAILED_RULES,
        }
        marks = {"reason": "rules_one_two_failed", **origin}
        for section, name in fields:
            node = copy.deepcopy(source["measured"][section][name])
            leaves = cp.measured_values(node)
            if not leaves or any("provisional" in leaf for leaf in leaves):
                raise ValueError(f"unexpected source for {section}.{name}")
            for leaf in leaves:
                leaf["provisional"] = copy.deepcopy(marks)
            values[section, name] = node
        records.append({**origin, "fields": [".".join(f) for f in fields]})
    return records, values


def verify_profile(profile):
    protocol = profile["provenance"]["capture_protocol"]
    binding = protocol["rtx4070_carry"]
    expected = {"measurement_commit": REVISION, **PINS}
    if (
        profile["identity"]["sku"] != DEVICE["name"]
        or profile["identity"]["arch"] != "sm_89"
        or profile["identity"]["memory_type"] != "discrete"
        or profile["specs"]["sm_count"] != DEVICE["sm_count"]
        or profile["specs"]["l2_size_bytes"] != DEVICE["l2_size_bytes"]
        or protocol["minimum_launch_ns"] != 1e6
        or protocol["freeze_manifest_sha256"] != PINS["freeze_manifest_sha256"]
        or profile["provenance"]["profile_revision"] != cp.LONG_LAUNCH_REVISION
        or profile["provenance"]["driver_version"] != DRIVER
        or not profile["provenance"]["is_wsl"]
        or "dram_reference_protocol" in protocol
        or set(binding) != {*expected, "rule_three_sha256", "reduction_sha256"}
        or any(binding[k] != v for k, v in expected.items())
        or protocol["rounds"] != selected_rounds({"rounds": [{"round": n} for n in range(1, 6)]})
        or not rule_three_passed(protocol["rule_three"])
    ):
        raise ValueError("profile differs from the registered carry-over protocol")
    source = json.loads(read(ROOT / "profiles/rtx4070.json", PINS["from_profile_sha256"]))
    records, values = carried(source, PINS["from_profile_sha256"])
    if protocol["carried_over"] != records:
        raise ValueError("carry-over records differ from the registered fields and source")
    total = 0
    for (section, name), value in values.items():
        actual = profile["measured"][section][name]
        if json.dumps(actual, sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError(f"{section}.{name} differs from the carry-over source")
        total += len(cp.measured_values(value))
    if sum("provisional" in v for v in cp.measured_values(profile["measured"])) != total:
        raise ValueError("unexpected provisional field")


@dataclass(frozen=True)
class Campaign:
    run: Path
    binary: Path
    output: Path

    def inputs(self):
        manifest = json.loads(
            read(self.run / "freeze-manifest.json", PINS["freeze_manifest_sha256"])
        )
        state = json.loads(read(self.run / "capture-state.json", PINS["capture_state_sha256"]))
        if digest(self.binary) != PINS["binary_sha256"]:
            raise ValueError("binary differs from the registered capture")
        source = json.loads(read(ROOT / "profiles/rtx4070.json", PINS["from_profile_sha256"]))
        if (
            manifest["binary_sha256"] != PINS["binary_sha256"]
            or manifest["device"] != DEVICE
            or set(manifest["modes"]) != set(lc.MODES)
            or "dram_reference" in manifest
            or [manifest[k] for k in ("rounds", "extra_rounds", "samples", "warmup")]
            != [5, 2, 15, 3]
        ):
            raise ValueError("manifest differs from the registered capture")
        check_state(state)
        return manifest, state, source

    def raw(self, mode, entry, expected=None):
        record = json.loads(read(self.run / entry["record"], entry["record_sha256"]))
        schedule = read(self.run / entry["schedule"], entry["schedule_sha256"])
        lc.long_launch.check_schedule(record, schedule)
        if record["mode"] != mode or record["capture_min_ns"] != 1e6:
            raise ValueError(f"{mode}: unexpected freeze record")
        raws, hashes = [], {}
        for n in range(1, 6):
            name = f"round{n}-{mode}.json"
            data = (
                (self.run / name).read_bytes()
                if expected is None
                else read(self.run / name, expected[name])
            )
            hashes[name] = lc.sha256(data)
            raw = json.loads(data)
            if raw["samples"] != 15:
                raise ValueError(f"{name}: expected 15 samples")
            lc.long_launch.verify(record, raw)
            raws.append(raw)
        return raws, hashes

    def evaluate(self):
        manifest, _, _ = self.inputs()
        self.output.mkdir()
        write(self.output / "rule-three-started.json", PINS)
        hashes, rules = {}, {}
        for mode in MODES:
            raws, mode_hashes = self.raw(mode, manifest["modes"][mode])
            hashes.update(mode_hashes)
            rules[mode] = lc.rule_three(mode, raws, DEVICE["name"], DEVICE["l2_size_bytes"])
        passed = rule_three_passed(rules)
        write(
            self.output / "rule-three.json",
            {"inputs": PINS, "raw_sha256": hashes, "rule_three": rules, "passed": passed},
        )
        return passed

    def receipt(self):
        path = self.output / "rule-three.json"
        data = path.read_bytes()
        receipt = json.loads(data)
        names = {f"round{n}-{m}.json" for m in MODES for n in range(1, 6)}
        if (
            json.loads((self.output / "rule-three-started.json").read_text()) != PINS
            or receipt["inputs"] != PINS
            or receipt["passed"] is not True
            or not rule_three_passed(receipt["rule_three"])
            or set(receipt["raw_sha256"]) != names
        ):
            raise ValueError("no passing Rule 3 receipt for the registered raws")
        return receipt, lc.sha256(data)

    def reduce(self):
        manifest, _, _ = self.inputs()
        receipt, receipt_sha = self.receipt()
        out = self.output / "reduced"
        out.mkdir()
        hashes = {}
        for mode in MODES:
            raws, _ = self.raw(mode, manifest["modes"][mode], receipt["raw_sha256"])
            path = out / f"merged-{mode}.json"
            write(path, lc.merge(raws))
            hashes[mode] = digest(path)
        write(self.output / "reduction.json", {"rule_three_sha256": receipt_sha, "modes": hashes})

    def reduction(self, receipt_sha):
        data = (self.output / "reduction.json").read_bytes()
        reduced = json.loads(data)
        out = self.output / "reduced"
        modes = reduced["modes"]
        if (
            reduced["rule_three_sha256"] != receipt_sha
            or set(modes) != set(MODES)
            or {p.name for p in out.iterdir()} != {f"merged-{m}.json" for m in MODES}
        ):
            raise ValueError("reduction differs from the registered modes or Rule 3 receipt")
        merged = {m: json.loads(read(out / f"merged-{m}.json", modes[m])) for m in MODES}
        return merged, lc.sha256(data)

    def profile(self):
        _, state, source = self.inputs()
        receipt, receipt_sha = self.receipt()
        merged, reduction_sha = self.reduction(receipt_sha)
        path = self.output / "profile.json"
        inputs_path = self.output / "device-inputs.json"
        if path.exists() or inputs_path.exists():
            raise FileExistsError("the profile stage already recorded device inputs")
        samples = profile_telemetry(state, merged)
        inputs = device_inputs(self.binary)
        write(inputs_path, inputs)
        write(
            path,
            build(
                inputs["query"],
                inputs["cta_dispatch"],
                merged,
                source,
                samples,
                receipt,
                receipt_sha,
                reduction_sha,
            ),
        )
        write(
            self.output / "profile-build.json",
            {
                "profile_sha256": digest(path),
                "reduction_sha256": reduction_sha,
                "device_inputs_sha256": digest(inputs_path),
            },
        )


def profile_telemetry(state, merged):
    check_state(state)
    if set(merged) != set(MODES):
        raise ValueError("unexpected mode in the profile input")
    # Use only the per-process GPU samples and probes belonging to admitted rounds.
    gpu = [r["results"][mode]["gpu"] for r in state["rounds"][:5] for mode in MODES]
    if any(g.get("driver_version") != DRIVER for g in gpu if g.get("driver_version")) or not any(
        g.get("driver_version") == DRIVER for g in gpu
    ):
        raise ValueError("accepted processes did not record the registered driver")
    probes = [
        c
        for raw in merged.values()
        for _, p in lc.long_launch.points(raw)
        for c in p["launch"]["sm_mhz_before"] + p["launch"]["sm_mhz_after"]
    ]
    if not any(c and c > 0 for c in probes):
        raise ValueError("no SM clock probes from admitted processes")
    return [{**g, "sm_clock_mhz": None} for g in gpu] + [{"sm_clock_mhz": c} for c in probes]


def device_inputs(binary):
    if not cp.is_wsl() or os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0", UUID):
        raise ValueError(
            "device query and CTA dispatch require the original WSL device at CUDA index 0"
        )
    lc.dram_reference.require_lock()
    smi = cp.find_nvidia_smi()
    if smi is None:
        raise ValueError("nvidia-smi is required to verify device identity")
    identity = subprocess.check_output(
        [smi, "-i", "0", "--query-gpu=uuid,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    if [field.strip() for field in identity.split(",")] != [UUID, DRIVER]:
        raise ValueError("GPU UUID or driver differs from the registered capture")
    query = lc.query(binary)
    if any(query[k] != v for k, v in DEVICE.items()) or (
        query["device"],
        query["major"],
        query["minor"],
    ) != (0, 8, 9):
        raise ValueError("CUDA query differs from the registered device")
    dispatch, _ = cp.run_bench_with_clock_polling(binary, "cta-dispatch", 0, ["--repeats", "5"])
    if (dispatch["sm_count"], dispatch["repeats"], len(dispatch["probes"])) != (
        DEVICE["sm_count"],
        5,
        5,
    ):
        raise ValueError("CTA dispatch probe differs from the registered device or repeat count")
    return {"uuid": UUID, "driver": DRIVER, "query": query, "cta_dispatch": dispatch}


def build(query, dispatch, merged, source, samples, receipt, receipt_sha, reduction_sha):
    if set(merged) != set(MODES) or not rule_three_passed(receipt["rule_three"]):
        raise ValueError("cannot build from unregistered modes or failed Rule 3")
    records, values = carried(source, PINS["from_profile_sha256"])
    profile = cp.build_profile(
        query,
        merged["dram-bw"],
        dispatch,
        *[merged.get(m) for m in cp.BUILD_MODES[1:]],
        samples,
        carried_launch={name: source["measured"]["overhead"][name] for name in LAUNCH_FIELDS},
        carried_spill=source["measured"]["memory"]["spill_reload_latency_by_count"],
    )
    profile_launch.attach_all(profile, merged)
    for (section, name), value in values.items():
        profile["measured"][section][name] = value
    profile["provenance"]["profile_revision"] = cp.LONG_LAUNCH_REVISION
    profile["provenance"]["capture_protocol"] = {
        "minimum_launch_ns": 1e6,
        "freeze_manifest_sha256": PINS["freeze_manifest_sha256"],
        "rounds": selected_rounds({"rounds": [{"round": n} for n in range(1, 6)]}),
        "rule_three": receipt["rule_three"],
        "l2_knee_fallback_rounds": cp.near_capacity_knee(
            profile["measured"]["memory"]["l2_effective_capacity_bytes"],
            merged["l2"].get("capacity_sweep", []),
            profile["specs"]["l2_size_bytes"],
        ),
        "carried_over": records,
        "rtx4070_carry": {
            "measurement_commit": REVISION,
            **PINS,
            "rule_three_sha256": receipt_sha,
            "reduction_sha256": reduction_sha,
        },
    }
    cp.validate_profile(profile)
    verify_profile(profile)
    return profile


def campaign():
    base = Path.home() / "kei-scratch/virtualgpu/rtx4070-capture-20261129"
    return Campaign(base / "run", base / "vgpu_bench", base / PROTOCOL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("evaluate", "reduce", "profile"))
    stage = parser.parse_args().stage
    registered = campaign()
    if stage == "evaluate":
        if not registered.evaluate():
            raise SystemExit("Rule 3 failed. See rule-three.json. No profile may be built.")
    else:
        getattr(registered, stage)()


if __name__ == "__main__":
    main()
