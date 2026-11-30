"""CPU-only checks for the registered R1 microbenchmark inputs."""

from copy import deepcopy
from hashlib import sha256

import pytest

from microbench import long_capture, long_launch
from microbench import sync_load_share as share


def make_raw(capability=121, mode=share.MODE):
    points = []
    grid = share.REUSE_POINTS if mode == share.REUSE_MODE else share.POINTS_BY_TARGET[capability]
    for level, ctas, sharing, load in sorted(grid):
        points.append(
            {
                "level": level,
                "ctas_per_sm": ctas,
                "sharing": sharing,
                "load": load,
                "region_bytes": (64 << 10) if level == "l2" else (4 << 20),
                "dynamic_smem_bytes": {1: 101376, 2: 50176, 3: 33024, 4: 24576}[ctas],
                "ctas_per_sm_fit": ctas,
                "smids_by_launch": [[1, 4] * ctas, [4, 1] * ctas, [1, 4] * ctas],
                "steps": 1234,
                "launch_ns_samples": [1_500_000, 1_510_000],
            }
        )
    return {
        "sm_count": 2,
        "l2_bytes": 512 << 10,
        "smid_slots": 6,
        "compute_capability": capability,
        "samples": 2,
        "warmup": 1,
        "shared_mem_per_sm_bytes": 102400,
        "reserved_shared_mem_per_cta_bytes": 1024,
        "points": points,
    }


@pytest.mark.parametrize(("capability", "points"), [(121, 24), (89, 20)])
def test_registered_grid_and_schedule(capability, points):
    assert share.MODE not in long_capture.MODES + long_capture.OPT_IN_MODES
    raw = make_raw(capability)
    assert len(raw["points"]) == points
    assert sum(row["level"] == "l2" for row in raw["points"]) == 20
    assert all(row["status"] == "valid" for row in share.point_checks(raw)["points"])
    schedule, record = long_launch.freeze(share.MODE, raw)
    long_launch.check_schedule(record, schedule.encode())
    long_launch.verify(record, raw)
    changed = deepcopy(raw)
    changed["points"][0]["dynamic_smem_bytes"] -= 128
    with pytest.raises(ValueError, match="largest carveout"):
        share.point_checks(changed)
    with pytest.raises(ValueError, match="differs from the freeze"):
        long_launch.verify(record, changed)


def test_every_launch_must_have_the_requested_placement():
    raw = make_raw()
    row = raw["points"][0]
    row["smids_by_launch"][0] = [1] * (2 * row["ctas_per_sm"])
    row["ctas_per_sm_fit"] = 1
    report = share.point_checks(raw)["points"][0]
    assert report["status"] == "void"
    assert report["bad_launches"] == [0]
    assert len(report["errors"]) == 2


@pytest.mark.parametrize("bad_index", [0, 1, 2])
def test_legacy_grid_checks_warmup_and_timed_launches(bad_index):
    raw = make_raw(capability=89, mode=share.REUSE_MODE)
    assert len(raw["points"]) == 12
    assert sum(row["level"] == "l2" for row in raw["points"]) == 6
    assert all(
        row["status"] == "valid" for row in share.point_checks(raw, share.REUSE_MODE)["points"]
    )
    raw["points"][0]["smids_by_launch"][bad_index][0] = raw["smid_slots"]
    result = share.point_checks(raw, share.REUSE_MODE)["points"][0]
    assert result["status"] == "void"
    assert result["bad_launches"] == [bad_index]


def test_duplicate_geometry_cannot_replace_an_expected_point():
    raw = make_raw()
    raw["points"][0] = deepcopy(raw["points"][1])
    with pytest.raises(ValueError, match="registered device grid"):
        share.point_checks(raw)


def test_legacy_rtx4070_dram_region_scales_with_physical_l2():
    raw = make_raw(capability=89, mode=share.REUSE_MODE)
    raw.update(sm_count=46, smid_slots=48, l2_bytes=37_748_736)
    for row in raw["points"]:
        row["smids_by_launch"] = [list(range(46)) * row["ctas_per_sm"] for _ in range(3)]
        if row["level"] == "dram":
            row["region_bytes"] = 6_564_997
    assert all(
        row["status"] == "valid" for row in share.point_checks(raw, share.REUSE_MODE)["points"]
    )
    next(row for row in raw["points"] if row["level"] == "dram")["region_bytes"] = 4 << 20
    with pytest.raises(ValueError, match="unexpected region size"):
        share.point_checks(raw, share.REUSE_MODE)


def test_pilot_checks_placement_from_the_first_sizing_trial():
    raw = make_raw(capability=89)
    raw["samples"] = 3
    for row in raw["points"]:
        timings = [1_500_000, 1_510_000, 1_520_000]
        row["launch_ns_samples"] = timings
        row["sizing_trials"] = [
            {"steps": 1024, "launch_ns_samples": timings},
            {"steps": 1234, "launch_ns_samples": timings},
        ]
        row["smids_by_launch"] = [[1, 4] * row["ctas_per_sm"] for _ in range(8)]
    raw["points"][0]["smids_by_launch"][1][0] = -1
    report = share.point_checks(raw)["points"][0]
    assert report["status"] == "void"
    assert report["bad_launches"] == [1]
    raw["points"][0]["smids_by_launch"] = raw["points"][0]["smids_by_launch"][4:]
    with pytest.raises(ValueError, match="incomplete launch trace"):
        share.point_checks(raw)


def sass_text(cg_load="LDG.E.128.STRONG.GPU", cg_smid="SR_VIRTUALSMID", cg_work="HMMA.16816.F32"):
    sections = []
    for branch, ldg, smid, mma in (
        (0, "LDG.E.128", "SR_VIRTUALSMID", "HMMA.16816.F32"),
        (1, cg_load, cg_smid, cg_work),
    ):
        code = (
            f"S2R R2, {smid}",
            f"{ldg} R4, [R2.64]",
            "BAR.SYNC.DEFER_BLOCKING 0x0",
            "STS.128 [R10], R4",
            "LDSM.16.M88.4 R8, [R10]",
            f"{mma} R12, R8, R4, R12",
        )
        sections.append(f"Function : _ZN15sync_load_reuse12share_kernelILb{branch}EEEv")
        sections.extend(f" /*{i * 16:04x}*/ {op} ;" for i, op in enumerate(code))
    return "\n".join(sections)


@pytest.mark.parametrize(
    "changes",
    [
        {"cg_load": "LDG.E.128"},
        {"cg_smid": "SR_TID.X"},
        {"cg_work": "HMMA.1688.F32"},
    ],
)
def test_sass_requires_cache_policy_smid_and_equal_work(changes):
    assert share.sass_check(sass_text())["status"] == "passed"
    assert share.sass_check(sass_text(**changes))["status"] == "failed"


@pytest.mark.parametrize("mode", [share.MODE, share.REUSE_MODE])
@pytest.mark.parametrize(
    ("arch", "shared", "expects_pass"),
    [
        ("sm_89", (0, 0), True),
        ("sm_89", (1024, 1024), False),
        ("sm_121", (1024, 1024), True),
        ("sm_121", (0, 0), False),
        ("sm_121", (1023, 1023), False),
        ("sm_121", (1025, 1025), False),
        ("sm_121", (1536, 1536), False),
        ("sm_121", (5120, 5120), False),
        ("sm_121", (1024, None), False),
        ("sm_121", (1024, 0), False),
        ("sm_121", (0, 1024), False),
        ("sm_121a", (0, 0), True),
        ("sm_121a", (1024, 1024), False),
    ],
)
def test_binary_receipt_requires_exact_shared_baseline(
    monkeypatch, tmp_path, mode, arch, shared, expects_pass
):
    check_resource_receipt(monkeypatch, tmp_path, mode, arch, shared, expects_pass=expects_pass)


@pytest.mark.parametrize(("stack", "local"), [(16, 0), (0, 16), (None, 0), (0, None)])
def test_binary_receipt_still_requires_zero_stack_and_local(monkeypatch, tmp_path, stack, local):
    check_resource_receipt(
        monkeypatch,
        tmp_path,
        share.MODE,
        "sm_121",
        (1024, 1024),
        stack=stack,
        local=local,
        expects_pass=False,
    )


def check_resource_receipt(
    monkeypatch, tmp_path, mode, arch, shared, *, expects_pass, stack=0, local=0
):
    binary = tmp_path / "binary"
    binary.write_bytes(b"compiled bytes")
    output = tmp_path / "check.json"
    name = "12share_kernel" if mode == share.MODE else "6kernel"
    resources = ""
    for branch, size in enumerate(shared):
        usage = {"REG": 70, "STACK": stack, "SHARED": size, "LOCAL": local}
        fields = " ".join(f"{field}:{value}" for field, value in usage.items() if value is not None)
        resources += f" Function _ZN15sync_load_reuse{name}ILb{branch}EEEv:\n  {fields}\n"
    sass = sass_text().replace("12share_kernel", name)

    def disassemble(command, *, text):
        assert text
        assert command[1:3] == ["-arch", arch]
        assert command[-1] == str(binary)
        return resources if "-res-usage" in command else sass

    monkeypatch.setattr(share.subprocess, "check_output", disassemble)
    receipt = share.binary_receipt(binary, output, mode, arch)
    assert receipt["status"] == ("passed" if expects_pass else "failed")
    for path, key in (
        (binary, "binary_sha256"),
        (output.with_suffix(".sass.txt"), "sass_sha256"),
        (output.with_suffix(".resources.txt"), "resources_sha256"),
    ):
        assert receipt[key] == sha256(path.read_bytes()).hexdigest()
