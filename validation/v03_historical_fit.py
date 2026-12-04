"""Row checks and numerical fit for authorized v0.3 historical training."""

import math
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np

from validation import neusight

NEUSIGHT_SHA256 = "b1fc317d0357accc103bcf2bbe2b2463f08ecdccf89a91cdbfb3032c7b4e814b"
SAMPLES_PER_ROW = 30
FEATURE_WIDTHS = {"gemm": 13, "attention": 14}
ROW_KEY = ("source", "case_id", "config_id", "cache")
ROW_IDENTITY = (*ROW_KEY, "device", "original_split")
ROW_FIELDS = {*ROW_IDENTITY, "sample_count", "measured_ns", "tile"}
_TILE_FIELDS = {"values", "wave_floor_ns", "waves", "launch_ns"}


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def historical_median(samples):
    """Reduce one row after the three effective sessions have been verified."""
    if len(samples) != SAMPLES_PER_ROW or any(
        not _finite_number(sample) or sample <= 0 for sample in samples
    ):
        raise ValueError("Expected 30 finite positive historical timing samples")
    result = median(samples)
    if not math.isfinite(result):
        raise ValueError("Historical timing median is not finite")
    return result


def row_identity(row):
    """Return the registered ordering key after checking the identity fields."""
    if type(row) is not dict or any(
        type(row.get(field)) is not str or not row[field] for field in ROW_IDENTITY
    ):
        raise ValueError("Invalid historical row identity")
    if (
        row["cache"] not in ("cold", "warm")
        or row["original_split"] not in ("development", "holdout")
        or row["device"] not in ("gb10", "rtx4070")
    ):
        raise ValueError("Invalid historical row identity")
    return tuple(row[field] for field in ROW_KEY)


def _finite_float(value):
    return type(value) is float and math.isfinite(value)


def checked_tile(row, family):
    """Validate a stage 1 row and reconstruct its tile without coercing values."""
    if family not in FEATURE_WIDTHS:
        raise ValueError("Unknown historical fit family")
    if type(row) is not dict or row.keys() != ROW_FIELDS:
        raise ValueError("Unexpected historical matrix row fields")
    row_identity(row)
    if type(row["sample_count"]) is not int or row["sample_count"] != SAMPLES_PER_ROW:
        raise ValueError("Expected 30 effective historical samples")
    if not _finite_float(row["measured_ns"]) or row["measured_ns"] <= 0:
        raise ValueError("Expected a finite positive historical timing median")
    tile = row["tile"]
    if type(tile) is not dict or tile.keys() != _TILE_FIELDS:
        raise ValueError("Expected exactly four historical tile fields")
    waves, floor, launch = tile["waves"], tile["wave_floor_ns"], tile["launch_ns"]
    if (
        type(waves) is not int
        or waves <= 0
        or not _finite_number(waves)
        or not _finite_float(floor)
        or floor <= 0
        or not _finite_float(launch)
        or launch < 0
    ):
        raise ValueError("Invalid historical wave or launch provenance")
    values = tile["values"]
    if type(values) is not list or len(values) != FEATURE_WIDTHS[family]:
        raise ValueError("Invalid historical feature width or container")
    if not all(_finite_float(value) for value in values):
        raise ValueError("Expected finite historical tile features")
    return neusight.TileFeatures(tuple(values), wave_floor_ns=floor, waves=waves, launch_ns=launch)


def fit_historical(rows, *, family):
    """Fit already authorized rows in their fixed order and return the fit and target."""
    if sha256(Path(neusight.__file__).read_bytes()).hexdigest() != NEUSIGHT_SHA256:
        raise ValueError("The frozen NeuSight numerical reference has changed")
    if not rows:
        raise ValueError("Historical fitting requires at least one training row")
    tiles = [checked_tile(row, family) for row in rows]
    matrix = np.asarray([tile.values for tile in tiles], dtype=float)
    # The finite input check precedes numeric equality. Both zero signs are equal here.
    constant = np.flatnonzero(matrix.min(axis=0) == matrix.max(axis=0))
    if constant.size:
        raise ValueError(f"Exact constant feature column: {constant[0]}")

    # Preserve the frozen operation order for rows with finite positive scales.
    # The proposed historical precheck stops on an unusable scale before normalization.
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            center = matrix.mean(axis=0)
            scale = matrix.std(axis=0)
            invalid_scale = np.flatnonzero(~np.isfinite(scale) | (scale <= 0))
            if invalid_scale.size:
                raise ValueError(
                    f"Expected a finite positive feature scale: column {invalid_scale[0]}"
                )
            normalized = (matrix - center) / scale
    except FloatingPointError as error:
        raise ValueError("Historical feature normalization is not finite") from error

    if not all(np.isfinite(array).all() for array in (center, scale, normalized)):
        raise ValueError("Historical feature normalization is not finite")

    target = []
    for row, tile in zip(rows, tiles, strict=True):
        wave_ns = (row["measured_ns"] - tile.launch_ns) / tile.waves
        inverse_efficiency = wave_ns / tile.wave_floor_ns
        if not math.isfinite(inverse_efficiency):
            raise ValueError("Historical inverse-efficiency target is not finite")
        target.append(math.log(max(inverse_efficiency, 1.0)))
    target = np.asarray(target)
    intercept = float(target.mean())

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            ridge = normalized.T @ normalized + 1.0 * np.eye(matrix.shape[1])
            response = normalized.T @ (target - intercept)
    except FloatingPointError as error:
        raise ValueError("Historical ridge system is not finite") from error
    if not np.isfinite(ridge).all() or not np.isfinite(response).all():
        raise ValueError("Historical ridge system is not finite")

    try:
        weights = np.linalg.solve(ridge, response)
    except np.linalg.LinAlgError as error:
        raise ValueError("Historical ridge solve failed") from error
    if not np.isfinite(weights).all():
        raise ValueError("Historical fitting produced nonfinite weights")
    return neusight.EfficiencyFit(center, scale, weights, intercept), target
