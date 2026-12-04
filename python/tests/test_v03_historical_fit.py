"""Synthetic checks for the historical fit's frozen numerical reference."""

import math
import struct
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from validation import neusight
from validation.v03_historical_fit import (
    NEUSIGHT_SHA256,
    checked_tile,
    fit_historical,
    historical_median,
)


def synthetic_rows(width, split="development"):
    return [
        {
            "split": split,
            "measured_ns": measured_ns,
            "tile": neusight.TileFeatures(
                (i / 8.0,) + tuple((i * column % 17 - column) / 8.0 for column in range(1, width)),
                wave_floor_ns=5.0 + i,
                waves=3 + i % 3,
                launch_ns=20.0,
            ),
        }
        for i, measured_ns in enumerate((10.0, 44.0, 100.0, 122.0, 63.0, 87.125, 210.0))
    ]


def matrix_fixture(rows, family):
    return [
        {
            "source": "gb10-v02-" + family,
            "device": "gb10",
            "original_split": row["split"],
            "case_id": f"case-{i}",
            "config_id": "fixture",
            "cache": "warm",
            "sample_count": 30,
            "measured_ns": row["measured_ns"],
            "tile": {
                "values": list(row["tile"].values),
                "wave_floor_ns": row["tile"].wave_floor_ns,
                "waves": row["tile"].waves,
                "launch_ns": row["tile"].launch_ns,
            },
        }
        for i, row in enumerate(rows)
    ]


def fit_fixture(rows, family="gemm"):
    return fit_historical(matrix_fixture(rows, family), family=family)


def assert_fit_bits(actual, expected):
    for field in ("center", "scale", "weights"):
        a, b = getattr(actual, field), getattr(expected, field)
        assert a.dtype == b.dtype == np.dtype("float64")
        assert a.tobytes() == b.tobytes(), field
    assert struct.pack(">d", actual.intercept) == struct.pack(">d", expected.intercept)


@pytest.mark.parametrize("width", [13, 14])
def test_historical_numeric_core_matches_frozen_neusight_bit_for_bit(width):
    assert sha256(Path(neusight.__file__).read_bytes()).hexdigest() == NEUSIGHT_SHA256
    rows = synthetic_rows(width)
    actual, target = fit_fixture(rows, {13: "gemm", 14: "attention"}[width])
    assert_fit_bits(actual, neusight.fit(rows))
    assert target.dtype == np.dtype("float64")
    assert target[:2].tobytes() == np.zeros(2, dtype=np.float64).tobytes()
    assert struct.pack(">d", target[2]) == struct.pack(">d", math.log(16.0 / 7.0))


def test_historical_holdout_split_is_preserved():
    rows = synthetic_rows(13, "holdout")
    with pytest.raises(ValueError, match="only development"):
        neusight.fit(rows)
    matrix = matrix_fixture(rows, "gemm")
    before = deepcopy(matrix)
    actual, target = fit_historical(matrix, family="gemm")
    reference, reference_target = fit_fixture(synthetic_rows(13))
    assert matrix == before
    assert_fit_bits(actual, reference)
    assert target.tobytes() == reference_target.tobytes()


def test_changed_neusight_source_stops_fitting(tmp_path, monkeypatch):
    source = tmp_path / "neusight.py"
    source.write_bytes(Path(neusight.__file__).read_bytes() + b"\n")
    monkeypatch.setattr(neusight, "__file__", str(source))
    with pytest.raises(ValueError, match="frozen NeuSight numerical reference"):
        fit_fixture(synthetic_rows(13))


def test_historical_timing_reduction_uses_all_thirty_samples():
    # Median of the pooled blocks differs from the median of session medians.
    samples = [1.0] * 8 + [20.0] * 2 + [2.0] * 6 + [30.0] * 4 + [40.0] * 10
    assert historical_median(samples) == 20.0
    assert historical_median(list(range(1, 31))) == 15.5


@pytest.mark.parametrize("invalid", [0.0, -1.0, float("inf"), float("nan"), True, "1"])
def test_nonpositive_or_non_numeric_historical_timing_stops(invalid):
    with pytest.raises(ValueError, match="30 finite positive"):
        historical_median([1.0] * 29 + [invalid])


@pytest.mark.parametrize("count", [29, 31])
def test_incomplete_or_extra_historical_samples_stop(count):
    with pytest.raises(ValueError, match="30 finite positive"):
        historical_median([1.0] * count)


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"split": "diagnostic"}, "row identity"),
        ({"measured_ns": float("nan")}, "historical timing median"),
        ({"tile": None}, "four historical tile fields"),
    ],
)
def test_invalid_training_row_stops(changes, message):
    rows = matrix_fixture(synthetic_rows(13), "gemm")
    changes = {"original_split" if key == "split" else key: val for key, val in changes.items()}
    rows[0].update(changes)
    with pytest.raises(ValueError, match=message):
        fit_historical(rows, family="gemm")


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"waves": True}, "wave or launch"),
        ({"wave_floor_ns": 0.0}, "wave or launch"),
        ({"launch_ns": -1.0}, "wave or launch"),
        ({"values": (float("inf"),) + (0.0,) * 12}, "finite historical tile features"),
        ({"values": (1.0,)}, "feature width"),
    ],
)
def test_invalid_tile_or_feature_width_stops(changes, message):
    rows = synthetic_rows(13)
    rows[0]["tile"] = replace(rows[0]["tile"], **changes)
    with pytest.raises(ValueError, match=message):
        fit_fixture(rows)


def test_empty_fit_input_stops():
    with pytest.raises(ValueError, match="at least one training row"):
        fit_fixture([])


@pytest.mark.parametrize("width", [13, 14])
@pytest.mark.parametrize(
    "values",
    [(1.25,), (0.0,), (-0.0,), (0.0, -0.0)],
    ids=["nonzero", "positive-zero", "negative-zero", "mixed-zero"],
)
def test_numerically_constant_column_stops_before_solving(width, values, monkeypatch):
    rows = synthetic_rows(width)
    for index, row in enumerate(rows):
        tile = row["tile"]
        row["tile"] = replace(tile, values=(*tile.values[:-1], values[index % len(values)]))
    monkeypatch.setattr(np.linalg, "solve", lambda *_: pytest.fail("constant column reached solve"))
    with pytest.raises(ValueError, match=f"Exact constant feature column: {width - 1}"):
        fit_fixture(rows, {13: "gemm", 14: "attention"}[width])


def test_one_ulp_variation_is_not_an_exact_constant():
    rows = synthetic_rows(13)
    for i, row in enumerate(rows):
        value = math.nextafter(1.0, 2.0) if i == 0 else 1.0
        tile = row["tile"]
        row["tile"] = replace(tile, values=(value, *tile.values[1:]))
    actual, _ = fit_fixture(rows)
    assert_fit_bits(actual, neusight.fit(rows))


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), -float("inf")], ids=["nan", "inf", "-inf"]
)
def test_nonfinite_features_are_rejected_before_constant_column_check(value, monkeypatch):
    rows = synthetic_rows(13)
    for row in rows:
        tile = row["tile"]
        row["tile"] = replace(tile, values=(1.0, value, *tile.values[2:]))
    monkeypatch.setattr(np, "asarray", lambda *args, **kwargs: pytest.fail("unexpected matrix"))
    with pytest.raises(ValueError, match="finite historical tile features"):
        fit_fixture(rows)


@pytest.mark.parametrize(
    "width,count,mean,spread",
    [
        (13, 31, 0.0, 1.0),
        (14, 79, 0.0, 1.0),
        (13, 3612, 1e7, 1e-3),
        (14, 1128, 1e7, 1e-3),
        (13, 3612, 1e8, 1e-4),
        (14, 1128, 1e8, 1e-4),
        (13, 79, 0.0, 1e-160),
        (14, 79, 0.0, 1e-160),
    ],
)
@pytest.mark.parametrize("collinear", [True, False], ids=["collinear", "near-collinear"])
def test_scaled_families_preserve_frozen_fit_bits(width, count, mean, spread, collinear):
    rows = []
    for i in range(count):
        first = mean + spread * ((i % 251 - 125) / 73)
        jitter = 0.0 if collinear else spread * 0.01 * ((i % 17 - 8) / 8)
        values = (first, 2 * first + jitter) + tuple(
            (i * (column + 1) % 109 - 54) / 13 for column in range(2, width)
        )
        rows.append(
            {
                "split": "development",
                "measured_ns": 22.0 + (i % 47) * 0.75,
                "tile": neusight.TileFeatures(values, wave_floor_ns=3.0, waves=2, launch_ns=20.0),
            }
        )

    actual, target = fit_fixture(rows, {13: "gemm", 14: "attention"}[width])
    assert_fit_bits(actual, neusight.fit(rows))
    assert (actual.scale > 0).all()
    if spread == 1e-160:
        assert actual.scale[0] < 1e-150
    expected_targets = np.array(
        [
            math.log(
                max(
                    ((row["measured_ns"] - row["tile"].launch_ns) / row["tile"].waves)
                    / row["tile"].wave_floor_ns,
                    1.0,
                )
            )
            for row in rows
        ]
    )
    assert target.tobytes() == expected_targets.tobytes()


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), 10**1000], ids=["nan", "inf", "int-overflow"]
)
def test_invalid_target_inputs_never_reach_solver(value, monkeypatch):
    rows = synthetic_rows(14)
    rows[0]["measured_ns"] = value
    monkeypatch.setattr(np.linalg, "solve", lambda *_: pytest.fail("invalid target reached solve"))
    with pytest.raises(ValueError, match="historical timing median"):
        fit_fixture(rows, "attention")


@pytest.mark.parametrize("launch_ns,measured_ns", [(0.0, 1e308), (1e308, 1.0)])
def test_target_overflow_is_rejected_before_clamping(launch_ns, measured_ns, monkeypatch):
    rows = synthetic_rows(13)
    rows[0]["measured_ns"] = measured_ns
    rows[0]["tile"] = replace(rows[0]["tile"], launch_ns=launch_ns, wave_floor_ns=math.ulp(0.0))
    monkeypatch.setattr(np.linalg, "solve", lambda *_: pytest.fail("overflow reached solve"))
    with pytest.raises(ValueError, match="inverse-efficiency target is not finite"):
        fit_fixture(rows)


def test_nonfinite_median_after_pooling_is_rejected():
    with pytest.raises(ValueError, match="median is not finite"):
        historical_median([1e308] * 30)


def test_overflow_of_finite_feature_values_stops_before_solving(monkeypatch):
    rows = synthetic_rows(13)
    for i, row in enumerate(rows):
        tile = row["tile"]
        value = math.nextafter(1e308, 0) if i == 0 else 1e308
        row["tile"] = replace(tile, values=(value, *tile.values[1:]))
    monkeypatch.setattr(np.linalg, "solve", lambda *_: pytest.fail("overflow reached solve"))
    with pytest.raises(ValueError, match="feature normalization is not finite"):
        fit_fixture(rows)


def test_nonfinite_solver_output_is_rejected(monkeypatch):
    monkeypatch.setattr(np.linalg, "solve", lambda *_: np.full(13, float("inf")))
    with pytest.raises(ValueError, match="produced nonfinite weights"):
        fit_fixture(synthetic_rows(13))


@pytest.mark.parametrize("family,width", [("gemm", 13), ("attention", 14)])
def test_target_preserves_the_two_binary64_divisions(family, width):
    rows = matrix_fixture(synthetic_rows(width), family)
    rows[0]["measured_ns"] = 21.0
    rows[0]["tile"].update(launch_ns=20.0, wave_floor_ns=0.1, waves=9)
    _, target = fit_historical(rows, family=family)
    assert target[0].hex() == "0x1.af8e8210a4152p-4"
    assert target[0] != math.log(1.0 / (9 * 0.1))


@pytest.mark.parametrize(
    "field,value,expected",
    [
        ("target", 0.0, "matrix row fields"),
        ("family", "gemm", "matrix row fields"),
        ("report_sha256", "a" * 64, "matrix row fields"),
        ("sample_count", 29, "30 effective"),
        ("sample_count", 30.0, "30 effective"),
        ("sample_count", True, "30 effective"),
        ("measured_ns", 42, "timing median"),
        ("tile", {}, "four historical tile fields"),
    ],
)
def test_exact_stage_one_row_shape(field, value, expected):
    row = matrix_fixture(synthetic_rows(13), "gemm")[0]
    row[field] = value
    with pytest.raises(ValueError, match=expected):
        checked_tile(row, "gemm")


@pytest.mark.parametrize(
    "field,value,expected",
    [
        ("values", (0.0,) * 13, "feature width or container"),
        ("values", [0] * 13, "finite historical tile features"),
        ("values", [True] * 13, "finite historical tile features"),
        ("launch_ns", 0, "wave or launch provenance"),
        ("launch_ns", float("inf"), "wave or launch provenance"),
        ("wave_floor_ns", 1, "wave or launch provenance"),
        ("wave_floor_ns", float("nan"), "wave or launch provenance"),
        ("waves", 1.0, "wave or launch provenance"),
        ("waves", 10**1000, "wave or launch provenance"),
        ("unexpected", 0.0, "four historical tile fields"),
    ],
)
def test_exact_stage_one_tile_shape(field, value, expected):
    row = matrix_fixture(synthetic_rows(13), "gemm")[0]
    row["tile"][field] = value
    with pytest.raises(ValueError, match=expected):
        checked_tile(row, "gemm")


def test_checked_tile_preserves_signed_zero_in_values_and_launch():
    row = matrix_fixture(synthetic_rows(13), "gemm")[0]
    row["tile"]["values"][0] = -0.0
    row["tile"]["launch_ns"] = -0.0
    tile = checked_tile(row, "gemm")
    assert tile.values[0].hex() == tile.launch_ns.hex() == "-0x0.0p+0"


@pytest.mark.parametrize("family,width", [("gemm", 13), ("attention", 14)])
@pytest.mark.parametrize("value", [5e-324, 1e-200], ids=["subnormal", "variance-underflow"])
def test_nonconstant_column_with_zero_computed_scale_stops(family, width, value, monkeypatch):
    rows = matrix_fixture(synthetic_rows(width), family)
    column = width - 2
    for i, row in enumerate(rows):
        row["tile"]["values"][column] = value if i % 2 else 0.0

    matrix = np.asarray([row["tile"]["values"] for row in rows])
    assert (matrix.min(axis=0) != matrix.max(axis=0)).all()
    scale = matrix.std(axis=0)
    assert np.flatnonzero(scale == 0).tolist() == [column]

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid scale reached target calculation or solve")

    monkeypatch.setattr(math, "log", unexpected)
    monkeypatch.setattr(np.linalg, "solve", unexpected)
    with pytest.raises(ValueError, match=f"finite positive feature scale: column {column}$"):
        fit_historical(rows, family=family)
