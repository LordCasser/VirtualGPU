"""Prediction adapters for the three registered v0.3 methods."""

import json
import math

from validation import attention_baseline, baseline, neusight
from validation.provenance import require_formal_build
from validation.v02_inputs import DRAWS, SEED
from validation.v03_ldmatrix import canonical_ir


def method_prediction(core, revision, family, case, config, fit, method, cache, ir, profile_bytes):
    """Predict one method using the inputs of this archive arm."""
    profile_text = profile_bytes.decode("utf-8")
    if method == "core":
        result = core.predict(
            canonical_ir(ir).decode("utf-8"), profile_text, l2_state=cache, draws=DRAWS, seed=SEED
        )
        require_formal_build(result.get("build"), revision, "Core prediction")
        if result["status"] == "ok":
            nominal = result["time_ns"]
            draws = result["draws"]
            if (
                set(draws) != {str(i) for i in range(DRAWS + 1)}
                or draws["0"] != nominal
                or any(not math.isfinite(value) or value <= 0 for value in draws.values())
            ):
                raise ValueError("Unexpected core perturbation draws")
            result["nominal_latency_ns"] = nominal
        return result

    profile = json.loads(profile_text)
    artifact = {
        **config,
        "registers_per_thread": ir["resources"]["registers_per_thread"],
        "shared_bytes": ir["resources"]["static_smem_bytes"] + ir["launch"]["dynamic_smem_bytes"],
        "mma_shapes": sorted(
            {
                "x".join(map(str, op["inst_mnk"]))
                for op in ir["body"]["pipeline_loop"]["ops"]
                if op["kind"] == "mma"
            }
        ),
    }
    if family not in ("gemm", "attention") or method not in ("roofline_wave", "neusight_style"):
        raise ValueError("Unregistered prediction method")
    if family == "gemm" and method == "roofline_wave":
        key = config["config_id"]
        return baseline.predict(
            {
                "case_id": case["case_id"],
                "shape": case["shape"],
                "gpu": {"arch": profile["identity"]["arch"]},
                "configs": {key: dict(artifact, status="ok")},
            },
            profile,
        )[0]

    try:
        if method == "roofline_wave":
            latency = attention_baseline.roofline(case, artifact, profile)
        elif family == "gemm":
            latency = fit.predict_ns(
                neusight.tile_features(case["shape"], artifact, profile, cache)
            )
        else:
            latency = fit.predict_ns(
                attention_baseline.tile_features(case, artifact, profile, cache)
            )
    except ValueError as exc:
        return {"status": "unsupported", "reason": str(exc)}
    return {"status": "ok", "nominal_latency_ns": latency}
