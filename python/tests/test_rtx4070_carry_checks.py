"""Check the carry-over restrictions with public GB10 and synthetic inputs."""

import json
from pathlib import Path

import pytest

from scripts import rtx4070_carry_checks as checks
from scripts import spill_decision

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def profile():
    return json.loads((ROOT / "profiles/gb10-0.23.0.json").read_text())


def test_all_startup_fields_are_changed_separately_and_together(profile):
    variants = list(checks.trials(profile))
    assert len(variants) == 13
    before = profile["measured"]["overhead"]
    for label, trial in variants[1:]:
        field, factor = label.split("*")
        after = trial["measured"]["overhead"]
        for name in checks.carry.LAUNCH_FIELDS:
            expected = before[name]["value"]
            if name == field or field == "all_launch_fields":
                expected *= float(factor)
            assert after[name]["value"] == expected
        assert trial["measured"]["memory"] == profile["measured"]["memory"]


def test_guard_handles_floating_point_boundary_and_unchanged_threshold():
    assert checks.inspect([(8.573399999999996,), (8.573399999999998,)]) is None
    assert checks.inspect([(0.0,), (1e-12,)]) is None
    assert checks.inspect([(0.0,), (2e-12,)]) == "numeric sensitivity"
    assert checks.inspect([(0.10000000000001,)], [(0, 0.1)]).startswith("within")
    assert checks.inspect([(0.11,), (0.11,)], [(0, 0.1)], [False, True]).startswith("registered")


def test_mechanism_checks_actual_two_length_path_and_excludes_spill(profile):
    mech = next(m for m in checks.rm.MECHANISMS if m["name"] == "dependent_chain")
    section, field = mech["path"]
    profile["measured"][section][field] = profile["measured"][section][field][:1]
    variants = list(checks.trials(profile))
    rows = checks.mechanism_rows(mech, variants, checks._core)
    assert rows[0]["status"] == checks.ADMITTED
    assert len(rows[0]["trial_values"]) == 13
    assert checks.mechanism_summary({"dependent_chain": rows}, 13)["dependent_chain"]
    spill = next(m for m in checks.rm.MECHANISMS if m["name"] == "spill_l1_boundary")
    rows = checks.mechanism_rows(spill, variants, object())
    assert rows and all(row["status"] == checks.CARRIED for row in rows)


def test_multimode_waves_have_no_proof(profile):
    class Core:
        def predict_batch(self, irs, *args, **kwargs):
            return [{"status": "ok", "waves": 1.1} for _ in irs]

    mech = next(m for m in checks.rm.MECHANISMS if m["name"] == "dependent_chain")
    rows = checks.mechanism_rows(mech, [("baseline", profile)], Core())
    assert rows and all(row["status"] == checks.NOT_DECIDED for row in rows)


def non_mma_raw(profile, field, miss):
    leaf = profile["measured"]["compute"]["non_mma_issue_rate_per_sm_gips"]
    leaf.update(source="measured", value=field, per_cycle={"value": field / 2500})
    launch = {"length": 10001, "sm_mhz_before": [2500] * 5, "sm_mhz_after": [2500] * 5}
    mma = {
        "fp32_fma": {"warps_per_sm": 8, "launch": launch},
        "fp32_fma_tflops_samples": [field * 48 * 64 / 1e3 / (1 + miss)] * 5,
    }
    sfu = {
        "alu_issue_rate_per_sm_gips": [
            {
                "warps_per_sm": 8,
                "launch": launch,
                "rate_gwarp_inst_per_sm_samples": [field * 0.95] * 5,
            }
        ]
    }
    return mma, sfu


@pytest.mark.parametrize(
    "miss, expected", [(0.02, "pass"), (0.10, "not decided"), (0.15, "reject")]
)
def test_non_mma_gate_is_separate_and_precedes_frozen_scorer(
    profile, tmp_path, monkeypatch, miss, expected
):
    mma, sfu = non_mma_raw(profile, 8.5734, miss)
    check_gpu = checks.nm.check_gpu
    calls = []

    def frozen(*args):
        assert (tmp_path / "non-mma-gate.json").exists()
        calls.append(1)
        return check_gpu(*args)

    monkeypatch.setattr(checks.nm, "check_gpu", frozen)
    variants = list(checks.trials(profile))
    checks.non_mma(tmp_path, {}, variants, mma, sfu)
    decision = json.loads((tmp_path / "non-mma.json").read_text())
    assert decision["verdict"] == expected
    assert len(calls) == (0 if expected == "not decided" else 1)


@pytest.mark.parametrize(
    "after, mark", [(0.02, "passed"), (0.10, "failed"), (0.0937, "not decided")]
)
def test_f3_verdict_protects_registered_thresholds(after, mark):
    row = {"point": "point", "status": checks.ADMITTED, "sharing": 1}
    names = [m["name"] for m in checks.rm.MECHANISMS if m["name"] != "spill_l1_boundary"]
    stable = {name: [row | {"trial_values": [(1.0, 0.10)] * 13}] for name in names}
    f0 = stable | {
        "miss_merging": [
            row | {"trial_values": [(1.0, 0.10)] * 13},
            row | {"point": "shared", "sharing": 2, "trial_values": [(1.0, 0.10)] * 13},
        ]
    }
    f3 = stable | {
        "miss_merging": [
            f0["miss_merging"][0],
            f0["miss_merging"][1] | {"trial_values": [(1.0, after)] * 13},
        ]
    }
    result = checks.f3_criteria(f0, f3, 13)
    if after == 0.0937:
        # The mean absolute change across the two merging points equals the
        # registered noise when the shared point improves by twice that amount.
        f3["miss_merging"][1]["trial_values"] = [(1.0, 0.0874)] * 13
        result = checks.f3_criteria(f0, f3, 13)
    if after == 0.10:
        assert result["rows"]["miss_merging.mdape"]["status"] == mark
        assert result["status"] == checks.NOT_DECIDED  # MAPE is exactly at its threshold.
    else:
        assert result["status"] == mark
    assert result["spill_l1_boundary"] == checks.CARRIED


def test_frozen_spill_eligibility_requires_a_passing_spill_mode(profile, tmp_path):
    protocol = profile["provenance"]["capture_protocol"]
    protocol["rule_three"].pop("spill-latency")
    # Even if given a pathname, eligibility rejects before opening spill raws.
    assert spill_decision.eligible(profile, tmp_path / "unopened.json") == (
        "spill-latency did not pass the capture rules"
    )


def test_f3_lists_unshared_points_without_single_wave_proof(profile):
    class Core:
        def predict_batch(self, irs, *args, **kwargs):
            return [
                {"status": "ok", "waves": 2 if i < 2 else 1, "time_ns": i}
                for i, _ in enumerate(irs)
            ]

    mech = next(m for m in checks.rm.MECHANISMS if m["name"] == "miss_merging")
    section, field = mech["path"]
    points = profile["measured"][section][field]
    profile["measured"][section][field] = [
        p for p in points if p["sharing"] == 1 and p["stagger_stages"] == 0
    ][:2]
    rows = checks.mechanism_rows(mech, [("baseline", profile)], Core())
    assert [row["status"] for row in rows] == [checks.NOT_DECIDED, checks.ADMITTED]
    arms = {m["name"]: rows if m is mech else [] for m in checks.rm.MECHANISMS}
    result = checks.f3_criteria(arms, arms, 1)["rows"]
    assert result[f"unshared.{rows[0]['point']}"]["status"] == checks.NOT_DECIDED
    assert result[f"unshared.{rows[1]['point']}"]["status"] == "passed"
