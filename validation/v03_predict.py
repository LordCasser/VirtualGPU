"""Prepare one registered NVIDIA configuration for the v0.3 prediction path."""

from validation.provenance import REPO_ROOT, require_formal_build
from validation.v02_inputs import TARGETS
from validation.v03_archives import verify_archives
from validation.v03_artifacts import publish_result
from validation.v03_dependencies import APPROVED_SITES, import_closure
from validation.v03_fits import load_fit_bundle
from validation.v03_forecast_rows import assemble_case_rows
from validation.v03_method_predictions import method_prediction
from validation.v03_plan import SCORE_CODE, git, read_published, require_reviewed_code
from validation.v03_score import (
    CONTROL_IDS,
    SCORE_APPROVAL,
    TAG,
    published_tag_revision,
    verify_prediction_profiles,
    verify_score_approval,
)

KERNEL_MODULES = {"gemm": "validation.runner", "attention": "validation.attention"}
PREDICTION_ROOTS = (
    "validation.v03_approvals",
    "validation.v03_forecast",
    "validation.v03_predict",
    "validation.v03_aot_identity",
    "validation.v03_toolchain",
)


def verify_prediction_dependencies():
    tracked = git("ls-files", "-z", "--", "*.py").decode().rstrip("\0").split("\0")
    closure = import_closure(REPO_ROOT, PREDICTION_ROOTS, tracked, APPROVED_SITES)
    unbound = sorted(closure - set(SCORE_CODE))
    if unbound:
        raise ValueError(f"Unbound prediction dependencies: {', '.join(unbound)}")


def verify_prediction_checkout(main, release, release_sha, core):
    """Check the public approval and tagged inputs before processing configurations."""
    revision = published_tag_revision()
    approval, approval_sha = read_published(main, SCORE_APPROVAL, "score_approved")
    identity = {
        "score_approval_sha256": approval_sha,
        "score_code_commit": approval["score_code_commit"],
        "profiles": approval["profiles"],
    }
    code = verify_score_approval(main, identity, release, release_sha, revision)
    if require_reviewed_code(code, capture=False) != revision:
        raise ValueError("Predict only from the clean published v0.3-final checkout")
    verify_prediction_dependencies()
    verify_prediction_profiles(revision, identity["profiles"])
    build = core.build_info()
    require_formal_build(build, revision, "Prediction core")
    tag_object = git("rev-parse", f"refs/tags/{TAG}").decode().strip()
    return {
        "revision": revision,
        "tag_object": tag_object,
        "build": build,
        "release_sha256": release_sha,
        "inputs": release["inputs"],
        **identity,
    }


def load_prediction_fits(bundle_raw, identity, fit_sha256):
    """Decode the fit run's bundle bytes using the authorized Identity and SHA-256."""
    import numpy as np

    from validation.neusight import EfficiencyFit

    bundle = load_fit_bundle(bundle_raw, fit_sha256, identity=identity)
    fits = {}
    for family, entry in bundle["fits"].items():
        coefficients = entry["coefficients"]
        fits[family] = EfficiencyFit(
            np.asarray(coefficients["center"], dtype=float),
            np.asarray(coefficients["scale"], dtype=float),
            np.asarray(coefficients["weights"], dtype=float),
            float(coefficients["intercept"]),
        )
    return fits


def archive_identity(identity):
    """Return the registered identity fields shared by every forecast archive."""
    return {
        "revision": identity["revision"],
        "tag_object": identity["tag_object"],
        "build": identity["build"],
        "prediction_code_commit": identity["score_code_commit"],
        "profiles": identity["profiles"],
        "fits": identity["fits"],
        "inputs": identity["inputs"],
    }


def extract_config(family, module, target, case, config):
    """Dispatch only a registered single-configuration frontend request."""
    if (
        family not in KERNEL_MODULES
        or module != KERNEL_MODULES[family]
        or target not in TARGETS.values()
        or not isinstance(case, dict)
        or not isinstance(config, dict)
    ):
        raise ValueError("Expected a registered single-configuration NVIDIA workload")
    if family == "gemm":
        return _extract_gemm(case, config, target)
    return _extract_attention(case, config, target)


def _extract_gemm(case, config, target):
    from virtualgpu.frontend.compiler import MockTensor
    from virtualgpu.frontend.triton_gemm import extract_gemm_kernel_ir

    from validation.runner import dense_gemm

    m, n, k = case["shape"]
    bm, bn, bk = config["tile"]
    options = {
        "BM": bm,
        "BN": bn,
        "BK": bk,
        "GROUP_M": config["group_m"],
        "num_warps": config["num_warps"],
        "num_stages": config["num_stages"],
    }
    pointers = tuple(MockTensor("f16") for _ in range(3))
    return extract_gemm_kernel_ir(
        dense_gemm,
        M=m,
        N=n,
        K=k,
        config=options,
        target_arch=target,
        call_args=(*pointers, m, n, k),
        use_cache=False,
    )


def _extract_attention(case, config, target):
    from virtualgpu.frontend.triton_attention import extract_attention_kernel_ir

    from validation.attention import fused_attention, launch_spec
    from validation.attention_runner import _AOT_POINTERS

    _, constants, options = launch_spec(case, config)
    hq, hk, seq, dim, causal, scale, bm, bn = constants
    return extract_attention_kernel_ir(
        fused_attention,
        case["batch"],
        hq,
        seq,
        dim,
        {
            "num_warps": options["num_warps"],
            "num_stages": options["num_stages"],
            "BM": bm,
            "BN": bn,
            "SCALE_LOG2": scale,
        },
        target,
        H_kv=hk,
        causal=causal,
        call_args=(*_AOT_POINTERS, hq, hk, seq, dim),
        use_cache=False,
    )


def predict_registered_case(
    device, family, case, configs, captured, core, build, profile, fit, variants, frontend_errors
):
    """Run the preregistered case adapter after global freeze-input verification."""
    revision = build["commit"]
    return assemble_case_rows(
        family,
        case,
        captured,
        profile,
        variants,
        lambda key: extract_config(
            family, KERNEL_MODULES[family], TARGETS[device], case, configs[key]
        ),
        lambda key, method, cache, ir, profile_bytes: method_prediction(
            core, revision, family, case, configs[key], fit, method, cache, ir, profile_bytes
        ),
        build,
        frontend_errors,
    )


def assemble_forecast_bundle(identity, inputs, read_aot, predict_case, profiles, observe_toolchain):
    """Build the role-separated forecast bundle without writing any archive.

    Returns the archives, their coverage receipt, and the canonical bytes of every
    matched official IR keyed by the SHA-256 recorded in the official archive.
    """
    from validation.holdout import sha256
    from validation.v02_inputs import DRAWS, SEED
    from validation.v03_coverage import freeze_coverage
    from validation.v03_forecast_rows import prepare_forecast_run, sensitivity_profiles
    from validation.v03_ldmatrix import transform_sha256
    from validation.v03_plan import DEVICES, FAMILIES

    def generate():
        meta = {**archive_identity(identity), "draws": DRAWS, "seed": SEED}
        official = {**meta, "id": "official", "role": "official", "forecasts": {}, "ir": {}}
        control = {
            **meta,
            "id": "ldmatrix",
            "role": "control/ldmatrix",
            "transform_sha256": transform_sha256(),
            "variants": {name: {"forecasts": {}, "ir": {}} for name in ("corrected", "legacy")},
        }
        variants = sensitivity_profiles(profiles["rtx4070"])
        bodies = {}
        sensitivity = {
            **meta,
            "id": "sensitivity",
            "role": "sensitivity",
            "ir": {},
            "scenarios": {
                name: {"profile_sha256": sha256(raw), "forecasts": {}}
                for name, raw in variants.items()
            },
        }
        for device in DEVICES:
            for family in FAMILIES:
                cohort = f"{device}-{family}"
                target = inputs[family]["devices"][device]
                registered = inputs[family]["configs"]
                configs = {row["config_id"]: row for row in registered}
                active_variants = variants if device == "rtx4070" else {}
                for case in target["cases"]:
                    key = case["case_id"]
                    rows = predict_case(
                        device,
                        family,
                        case,
                        configs,
                        read_aot(device, family, case),
                        profiles[device],
                        active_variants,
                    )
                    _store_case(official, cohort, key, rows["forecasts"], rows["ir"]["official"])
                    bodies.update(rows["ir_bodies"])
                    for arm_name, arm_rows in rows["controls"].items():
                        ir_role = "official" if arm_name == "corrected" else "legacy"
                        _store_case(
                            control["variants"][arm_name],
                            cohort,
                            key,
                            arm_rows,
                            rows["ir"][ir_role],
                        )
                    if active_variants:
                        sensitivity["ir"].setdefault(cohort, {})[key] = rows["ir"]["official"]
                        for name, rows_for_scenario in rows["sensitivity"].items():
                            sensitivity["scenarios"][name]["forecasts"].setdefault(cohort, {})[
                                key
                            ] = rows_for_scenario
        archives = {"official": official, "sensitivity": sensitivity, "control/ldmatrix": control}
        return archives, freeze_coverage(archives), bodies

    return prepare_forecast_run(observe_toolchain, generate)


def _store_case(archive, cohort, key, forecasts, ir):
    archive["forecasts"].setdefault(cohort, {})[key] = forecasts
    archive["ir"].setdefault(cohort, {})[key] = ir


def publish_verified_freeze(
    root,
    destination,
    freeze,
    inputs,
    manifest_inputs,
    *,
    expected_authorization_sha256,
    expected_deployment_sha256,
    expected_core_wheel_sha256,
):
    """Publish the local freeze receipt only after validating every bound archive."""
    verify_archives(
        root,
        freeze,
        inputs,
        manifest_inputs,
        CONTROL_IDS,
        expected_authorization_sha256=expected_authorization_sha256,
        expected_deployment_sha256=expected_deployment_sha256,
        expected_core_wheel_sha256=expected_core_wheel_sha256,
    )
    publish_result(destination, freeze)
