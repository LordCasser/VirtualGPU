"""High-level Python API for batch KernelIR extraction and performance prediction."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from virtualgpu.frontend.triton_gemm import extract_gemm_kernel_ir


def _load_profile(profile: str | Path | Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    if isinstance(profile, Mapping):
        data = dict(profile)
        return json.dumps(data), data
    if isinstance(profile, str) and profile.lstrip().startswith("{"):
        return profile, json.loads(profile)
    path = Path(profile)
    if not path.is_file():
        if path.parent != Path("."):
            raise FileNotFoundError(f"Profile file not found: {profile}")
        # A bare name such as "rtx4070": a bundled profile.
        from virtualgpu.profile import profile_path

        path = profile_path(str(path))
    text = path.read_bytes().decode("utf-8")
    return text, json.loads(text)


def normalize_gemm_config(entry: Mapping[str, Any], index: int = 0) -> tuple[str, dict[str, int]]:
    """Normalize a suite config entry or raw Triton config dict into (config_id, config_dict)."""
    config_id = str(entry.get("config_id", f"cfg_{index:03d}"))
    cfg: dict[str, int] = {}
    if "tile" in entry:
        bm, bn, bk = entry["tile"]
        cfg["BM"] = int(bm)
        cfg["BN"] = int(bn)
        cfg["BK"] = int(bk)
    if "group_m" in entry:
        cfg["GROUP_M"] = int(entry["group_m"])
    for key in (
        "BM",
        "BN",
        "BK",
        "GROUP_M",
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_K",
        "GROUP_SIZE_M",
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "BLOCK_SIZE_K",
        "stride_am",
        "stride_ak",
        "stride_bk",
        "stride_bn",
        "stride_cm",
        "stride_cn",
        "num_warps",
        "num_stages",
        "multibuffer",
        "maxnreg",
    ):
        if key in entry and entry[key] is not None:
            cfg[key] = int(entry[key])
    return config_id, cfg


def _check_sampling(draws: int, seed: int) -> None:
    if draws < 0:
        raise ValueError(f"draws must be >= 0, got {draws}")
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")


def _core_predictions(
    irs: list[str], profile: str, l2_state: str, draws: int, seed: int, core_module: Any
) -> list[dict[str, Any]]:
    if not irs:
        return []
    if core_module is None:
        from virtualgpu import _core as core_module  # type: ignore[no-redef]

    # predict parallelizes the draws for a single IR; predict_batch parallelizes the IRs.
    if len(irs) > 1 and hasattr(core_module, "predict_batch"):
        return core_module.predict_batch(irs, profile, l2_state=l2_state, draws=draws, seed=seed)
    return [
        core_module.predict(ir, profile, l2_state=l2_state, draws=draws, seed=seed) for ir in irs
    ]


def _ir_target(ir: Any) -> dict[str, str] | None:
    # Malformed IR is left to the core, which reports it as unsupported.
    try:
        metadata = (json.loads(ir) if isinstance(ir, str) else ir)["metadata"]
        target = {"vendor": metadata["target_vendor"], "arch": metadata["target_arch"]}
    except (ValueError, TypeError, KeyError):
        return None
    return target if all(isinstance(v, str) for v in target.values()) else None


def _prediction_records(
    extracted: Mapping[str, dict[str, Any]],
    profile: tuple[str, dict[str, Any]],
    case_id: str,
    l2_state: str,
    draws: int,
    seed: int,
    core_module: Any,
) -> list[dict[str, Any]]:
    profile_text, profile_data = profile
    irs = (item["ir"] for item in extracted.values() if item["status"] == "ok")
    texts = [ir if isinstance(ir, str) else json.dumps(ir) for ir in irs]
    predictions = iter(_core_predictions(texts, profile_text, l2_state, draws, seed, core_module))
    digest = hashlib.sha256(profile_text.encode("utf-8")).hexdigest()
    identity = profile_data["identity"]
    records = []
    for config_id, item in extracted.items():
        rec: dict[str, Any] = {
            "case_id": case_id,
            "config_id": config_id,
            "profile_revision": profile_data["provenance"]["profile_revision"],
            "profile_sha256": digest,
            "profile": {key: identity[key] for key in ("vendor", "arch", "sku")},
        }
        if item["status"] == "ok":
            raw = dict(next(predictions))
            target = _ir_target(item["ir"])
            if target is not None:
                rec["ir_target"] = target
                if target["vendor"] != identity["vendor"] or target["arch"] != identity["arch"]:
                    rec["target_diagnostic"] = "ir_profile_target_mismatch"
        else:
            raw = {"status": "unsupported", "reason": item["reason"]}
        rec["status"] = raw.pop("status")
        rec["assumptions"] = {
            "l2_state": raw.pop("l2_state", l2_state),
            "dispatch_policy": raw.pop("dispatch_policy", "round_robin"),
        }
        if rec["status"] == "ok":
            rec["nominal_latency_ns"] = float(raw.pop("time_ns"))
            raw_draws = raw.pop("draws", None)
            if draws > 0:
                if not isinstance(raw_draws, Mapping) or "0" not in raw_draws:
                    raise RuntimeError(
                        "core.predict returned ok with draws > 0 but omitted draw map"
                    )
                rec["draws"] = {str(k): float(v) for k, v in raw_draws.items()}
            rec["diagnostics"] = raw
        else:
            rec["reason"] = raw.pop("reason", "unsupported")
        records.append(rec)
    return records


def predict_kernel_ir(
    ir: Mapping[str, Any] | str,
    profile: str | Path | Mapping[str, Any],
    *,
    case_id: str,
    config_id: str,
    l2_state: str = "cold",
    draws: int = 32,
    seed: int = 17,
    core_module: Any = None,
) -> dict[str, Any]:
    """Predict one pre-extracted IR and report its target and prediction profile."""
    _check_sampling(draws, seed)
    return _prediction_records(
        {config_id: {"status": "ok", "ir": ir}},
        _load_profile(profile),
        case_id,
        l2_state,
        draws,
        seed,
        core_module,
    )[0]


def extract_gemm_configs(
    fn: Any,
    *,
    shape: tuple[int, int, int],
    configs: Sequence[Mapping[str, Any]],
    target_arch: str,
    dtype: str = "f16",
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    ir_out_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract GEMM configs, optionally exporting successful IRs into a new directory."""
    M, N, K = (int(shape[0]), int(shape[1]), int(shape[2]))
    out_path = Path(ir_out_dir) if ir_out_dir is not None else None
    named_configs = {}
    for index, entry in enumerate(configs):
        config_id, cfg = normalize_gemm_config(entry, index)
        if config_id in named_configs:
            raise ValueError(f"Duplicate config_id: {config_id!r}")
        if out_path is not None and (
            not config_id or Path(f"{config_id}.json").name != f"{config_id}.json"
        ):
            raise ValueError(f"Exported config_id must be a filename component: {config_id!r}")
        named_configs[config_id] = cfg
    if out_path is not None:
        out_path.mkdir(parents=True)

    results: dict[str, dict[str, Any]] = {}
    for config_id, cfg in named_configs.items():
        try:
            ir = extract_gemm_kernel_ir(
                fn,
                M=M,
                N=N,
                K=K,
                config=cfg,
                target_arch=target_arch,
                dtype=dtype,
                cache_dir=cache_dir,
                use_cache=use_cache,
            )
        except Exception as exc:
            results[config_id] = {
                "status": "compile_error",
                "reason": f"{type(exc).__name__}: {exc}",
            }
            continue
        if out_path is not None:
            with (out_path / f"{config_id}.json").open("x", encoding="utf-8") as stream:
                json.dump(ir, stream)
        results[config_id] = {"status": "ok", "ir": ir}
    return results


def predict_gemm_configs(
    fn: Any,
    *,
    case_id: str,
    shape: tuple[int, int, int],
    configs: Sequence[Mapping[str, Any]],
    profile: str | Path | Mapping[str, Any],
    l2_state: str = "cold",
    dtype: str = "f16",
    draws: int = 32,
    seed: int = 17,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    ir_out_dir: str | Path | None = None,
    core_module: Any = None,
) -> list[dict[str, Any]]:
    """Compile a batch of GEMM configs offline and predict them against a GPU profile.

    Returns a list of prediction records matching validation/score.py's schema.
    """
    _check_sampling(draws, seed)
    loaded_profile = _load_profile(profile)
    _, profile_data = loaded_profile

    extracted = extract_gemm_configs(
        fn,
        shape=shape,
        configs=configs,
        target_arch=profile_data["identity"]["arch"],
        dtype=dtype,
        cache_dir=cache_dir,
        use_cache=use_cache,
        ir_out_dir=ir_out_dir,
    )

    return _prediction_records(
        extracted, loaded_profile, case_id, l2_state, draws, seed, core_module
    )


def predict_ir_dir(
    ir_dir: str | Path,
    *,
    case_id: str,
    profile: str | Path | Mapping[str, Any],
    l2_state: str = "cold",
    draws: int = 32,
    seed: int = 17,
    core_module: Any = None,
) -> list[dict[str, Any]]:
    """Predict every KernelIR JSON file in a directory and return validation records."""
    _check_sampling(draws, seed)
    loaded_profile = _load_profile(profile)
    extracted = {
        path.name.removesuffix(".json"): {"status": "ok", "ir": path.read_text(encoding="utf-8")}
        for path in sorted(Path(ir_dir).glob("*.json"))
    }
    return _prediction_records(
        extracted, loaded_profile, case_id, l2_state, draws, seed, core_module
    )
