"""Prepare one registered NVIDIA configuration for the v0.3 prediction path."""

from validation import v03_approvals
from validation.holdout import sha256
from validation.provenance import REPO_ROOT, require_formal_build
from validation.v02_inputs import TARGETS
from validation.v02_score import require_digest
from validation.v03_archives import verify_archives
from validation.v03_artifacts import Releases, canonical_json, publish_exclusive, read_regular
from validation.v03_dependencies import APPROVED_SITES, import_closure
from validation.v03_fits import load_fit_bundle
from validation.v03_forecast_rows import assemble_case_rows
from validation.v03_geometry import read_geometry_run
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
        raise ValueError(f"Predict only from the clean published {TAG} checkout")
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


def _freeze_index_sha(freeze, stage):
    reference = freeze.get(f"{stage}_run")
    if (
        type(reference) is not dict
        or reference.keys() != {"path", "sha256"}
        or reference["path"] != v03_approvals.index_name(stage)
    ):
        raise ValueError(f"Freeze: expected the {stage} index reference")
    require_digest(reference["sha256"], f"Freeze {stage} index")
    return reference["sha256"]


def _verify_distinct_run_files(root, forecast, geometry):
    # Reopen by descriptor and verify the bytes when observing the actual inode.
    references = [forecast.reference, geometry.reference]
    references.extend(forecast.index["artifacts"])
    references.extend(geometry.index["artifacts"])
    paths, identities = set(), set()
    for reference in references:
        path = reference["path"]
        raw, identity = read_regular(root.descriptor, path)
        if path in paths or identity in identities:
            raise ValueError("Freeze: multiple roles refer to the same path or file")
        if sha256(raw) != reference["sha256"]:
            raise ValueError("Freeze: a verified run file changed")
        paths.add(path)
        identities.add(identity)


def _verify_freeze_indexes(root, freeze, authorization, identity, prediction_record):
    forecast_sha = _freeze_index_sha(freeze, "forecast")
    geometry_sha = _freeze_index_sha(freeze, "geometry")
    forecast = v03_approvals.read_run(root, "forecast", expected_sha256=forecast_sha)
    v03_approvals.require_bound_run(
        forecast, authorization, prediction_record["deployments"]["forecast"], identity
    )
    geometry, marker_forecast, _ = read_geometry_run(
        root,
        expected_sha256=geometry_sha,
        authorization=authorization,
        identity=identity,
        geometry_deployment_sha256=prediction_record["deployments"]["geometry"],
        prediction_authorization=prediction_record,
    )
    if marker_forecast.reference != forecast.reference:
        raise ValueError("Freeze: geometry marker refers to another forecast index")

    listed = {
        ref["path"]: ref for ref in (*forecast.index["artifacts"], *geometry.index["artifacts"])
    }
    fields = {
        "predictions": "v03-predictions.json",
        "sensitivity": "v03-sensitivity.json",
        "toolchain": "v03-prediction-toolchain-receipt.json",
        "near_l2": "v03-near-l2-geometry.json",
    }
    if any(freeze.get(field) != listed[name] for field, name in fields.items()):
        raise ValueError("Freeze: an archive reference differs from its completion index")
    if freeze.get("controls") != {"ldmatrix": listed["v03-ldmatrix-control.json"]}:
        raise ValueError("Freeze: the ldmatrix reference differs from the forecast index")
    _verify_distinct_run_files(root, forecast, geometry)


def publish_verified_freeze(
    freeze,
    inputs,
    manifest_inputs,
    *,
    authority,
    checkout,
    forecast_deployment_path,
    geometry_deployment_path,
):
    """Publish under the shared approved root using the caller's pinned freeze authority.

    The caller obtains authority with read_authority(checkout, "freeze"). Both
    private deployments are read by digest before choosing the publication root.
    """
    if (
        type(authority) is not v03_approvals.Authority
        or authority.deployment_sha256 is not None
        or authority.authorization["path"] != v03_approvals.APPROVALS["prediction"][0]
    ):
        raise ValueError("Freeze: expected a verified freeze authority")
    authorization, identity, record = authority.authorization, authority.identity, authority.record
    core_build = identity["build"]
    freeze_build = {key: core_build[key] for key in ("commit", "dirty", "result_class")}
    if (
        freeze.get("prediction_authorization") != authorization
        or any(freeze.get(key) != identity[key] for key in ("revision", "tag_object", "profiles"))
        or freeze.get("build") != freeze_build
        or freeze["build"]["dirty"] is not False
    ):
        raise ValueError("Freeze: authorization or identity differs from the published authority")

    deployments = record["deployments"]
    forecast = v03_approvals.load_deployment(
        forecast_deployment_path, "forecast", deployments["forecast"], checkout
    )
    geometry = v03_approvals.load_deployment(
        geometry_deployment_path, "geometry", deployments["geometry"], checkout
    )
    output = forecast["output_root"]
    if output != geometry["output_root"]:
        raise ValueError("Freeze: forecast and geometry require the same approved output root")

    with Releases(lambda: ValueError("Freeze: the output root could not be closed")) as held:
        root = v03_approvals.open_root(output, "public_output")
        held.hold("public_output", root.close)
        _verify_freeze_indexes(root, freeze, authorization, identity, record)
        verify_archives(
            output["path"],
            freeze,
            inputs,
            manifest_inputs,
            CONTROL_IDS,
            expected_authorization_sha256=authorization["sha256"],
            expected_deployment_sha256=deployments["forecast"],
            expected_core_wheel_sha256=core_build["wheel_sha256"],
        )
        root.recheck()
        publish_exclusive(root.descriptor, "v03-freeze-amendment.json", canonical_json(freeze))
