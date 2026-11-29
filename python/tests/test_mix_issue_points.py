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


def test_phase_inventories_are_disjoint_in_ids_and_work():
    calibration, judgment = points(CALIBRATION), points(JUDGMENT)
    assert Counter(p.kind for p in calibration) == {"throughput": 30, "latency": 5}
    assert Counter(p.kind for p in judgment) == {"mixed": 120, "regression": 20}
    assert not {p.id for p in calibration} & {p.id for p in judgment}

    def logical_work(point):
        return (point.opcodes, point.ratio, point.warps, point.chains)

    assert len({logical_work(p) for p in calibration + judgment}) == 175
    assert len(physical_inventory(CALIBRATION)) == 70
    assert len(physical_inventory(JUDGMENT)) == 280
    assert not physical_inventory(CALIBRATION) & physical_inventory(JUDGMENT)


@pytest.mark.parametrize(
    ("phase", "budgets"), [(CALIBRATION, (3, 10, 3)), (JUDGMENT, (14, 42, 14))]
)
def test_per_stream_budgets(phase, budgets):
    n = len(physical_inventory(phase))
    assert tuple(allowed_failures(fraction, n) for fraction in (0.05, 0.15, 0.05)) == budgets


def test_amended_pairs_and_strata():
    counts = Counter((p.opcodes, p.chains) for p in points(JUDGMENT) if p.kind == "mixed")
    assert set(counts) == {
        (pair, chains)
        for pair in (
            ("FFMA", "LOP3"),
            ("FADD", "IADD3"),
            ("FMUL", "IADD3"),
            ("IADD3", "LOP3"),
            ("FADD", "LOP3"),
        )
        for chains in (1, 8)
    }
    assert set(counts.values()) == {12}


def test_every_recipe_has_exact_order_and_separate_round_robin_chains():
    expected = {(1,): "A", (1, 3): "ABBB", (1, 1): "ABAB", (3, 1): "AAAB"}
    for phase in (CALIBRATION, JUDGMENT):
        for point in points(phase):
            for body in BODY_SIZES:
                code = point.recipe(body)
                seen = Counter()
                motif = expected[point.ratio]
                assert len(code) == body
                for i, (op, chain) in enumerate(code):
                    assert op == point.opcodes["AB".index(motif[i % len(motif)])]
                    assert chain == seen[op] % point.chains
                    seen[op] += 1
                assert all(count % point.chains == 0 for count in seen.values())


def test_unregistered_phase_and_body_are_rejected():
    with pytest.raises(ValueError, match="phase"):
        points("all")
    with pytest.raises(ValueError, match="body size"):
        points(CALIBRATION)[0].recipe(128)
