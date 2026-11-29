"""Inventory and recipe checks against the merged MOV amendment."""

from collections import Counter

import pytest

from microbench.capture_posthoc import allowed_failures
from microbench.mix_issue_points import (
    BODY_SIZES,
    CALIBRATION,
    JUDGMENT,
    physical_inventory,
    points,
)

FULL = {"mode": "full", "static_qualification_sha256": "a" * 64}
FALLBACK = {"mode": "one_to_one", "static_qualification_sha256": "b" * 64}


def test_phase_inventories_are_disjoint_in_ids_and_work():
    calibration, judgment = points(CALIBRATION, selection=FULL), points(JUDGMENT, selection=FULL)
    assert Counter(p.kind for p in calibration) == {"throughput": 30, "latency": 5}
    assert Counter(p.kind for p in judgment) == {"mixed": 120, "regression": 20}
    assert not {p.id for p in calibration} & {p.id for p in judgment}

    def logical_work(point):
        return (point.opcodes, point.ratio, point.warps, point.chains)

    assert len({logical_work(p) for p in calibration + judgment}) == 175
    assert len(physical_inventory(CALIBRATION, selection=FULL)) == 70
    assert len(physical_inventory(JUDGMENT, selection=FULL)) == 280
    assert not physical_inventory(CALIBRATION, selection=FULL) & physical_inventory(
        JUDGMENT, selection=FULL
    )


@pytest.mark.parametrize(
    ("phase", "budgets"), [(CALIBRATION, (3, 10, 3)), (JUDGMENT, (14, 42, 14))]
)
def test_per_stream_budgets(phase, budgets):
    n = len(physical_inventory(phase, selection=FULL))
    assert tuple(allowed_failures(fraction, n) for fraction in (0.05, 0.15, 0.05)) == budgets


def test_amended_pairs_and_strata():
    counts = Counter(
        (p.opcodes, p.chains) for p in points(JUDGMENT, selection=FULL) if p.kind == "mixed"
    )
    assert set(counts) == {
        (pair, chains)
        for pair in (
            ("FFMA", "LOP3"),
            ("FADD", "IADD3"),
            ("FMUL", "IADD3"),
            ("IADD3", "LOP3"),
            ("FADD", "LOP3"),
        )
        for chains in (4, 8)
    }
    assert set(counts.values()) == {12}


def test_every_recipe_has_exact_order_and_separate_round_robin_chains():
    expected = {(1,): "A", (1, 3): "ABBB", (1, 1): "ABAB", (3, 1): "AAAB"}
    for phase in (CALIBRATION, JUDGMENT):
        for point in points(phase, selection=FULL):
            for body in BODY_SIZES:
                code = point.recipe(body)
                seen = Counter()
                motif = expected[point.ratio]
                assert len(code) == body
                for i, (op, chain) in enumerate(code):
                    assert op == point.opcodes["AB".index(motif[i % len(motif)])]
                    chain_count = (
                        point.chains * point.ratio[point.opcodes.index(op)] // sum(point.ratio)
                    )
                    assert chain == seen[op] % chain_count
                    seen[op] += 1
                assert set(Counter(code).values()) == {body // point.chains}


def test_unregistered_phase_and_body_are_rejected():
    with pytest.raises(ValueError, match="phase"):
        points("all", selection=FULL)
    with pytest.raises(ValueError, match="body size"):
        points(CALIBRATION, selection=FULL)[0].recipe(128)


def test_fallback_uses_same_strata_and_has_disjoint_geometry():
    fallback = points(JUDGMENT, selection=FALLBACK)
    assert len(fallback) == 60
    assert len(physical_inventory(JUDGMENT, selection=FALLBACK)) == 120
    assert tuple(allowed_failures(p, 120) for p in (0.05, 0.15, 0.05)) == (6, 18, 6)
    sizes = Counter(point.stratum_id for point in fallback if point.kind == "mixed")
    assert len(sizes) == 10 and set(sizes.values()) == {4}
    assert all(p.ratio == (1, 1) for p in fallback if p.kind == "mixed")
    assert points(CALIBRATION, selection=FALLBACK) == points(CALIBRATION, selection=FULL)
    assert all(p.stratum_id is None for p in fallback if p.kind == "regression")
    assert not (
        physical_inventory(CALIBRATION, selection=FALLBACK)
        & physical_inventory(JUDGMENT, selection=FALLBACK)
    )


def test_points_never_select_a_plan_from_a_stop_or_malformed_receipt():
    for selection in (
        {"mode": "stop", "static_qualification_sha256": "a" * 64},
        {"mode": "full", "static_qualification_sha256": "not a digest"},
        {"mode": "full"},
    ):
        with pytest.raises(ValueError, match="approved static"):
            points(JUDGMENT, selection=selection)
