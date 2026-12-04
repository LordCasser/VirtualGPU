"""Verify all registered forecast archives before any report can be opened."""

from subprocess import CalledProcessError

from validation.provenance import require_formal_build
from validation.v02_inputs import DRAWS, SEED
from validation.v02_score import METHODS, check_predictions, require_digest
from validation.v03_artifacts import load_archives
from validation.v03_coverage import check_shared_failures, freeze_coverage
from validation.v03_forecast_rows import SENSITIVITY_SCENARIOS
from validation.v03_geometry import diagnostic_source_digests, verify_geometry_before_release
from validation.v03_ldmatrix import transform_sha256
from validation.v03_plan import DEVICES, FAMILIES, git
from validation.v03_toolchain import EXPECTATION, verify_receipt

CACHES = ("warm", "cold")
LDMATRIX_VARIANTS = {"corrected", "legacy"}


def checked_coverage(forecasts, inventory, revision, *, control=False):
    if forecasts.keys() != inventory.keys():
        raise ValueError("Archive cohort coverage differs from the registered inventory")
    for cohort, cases in inventory.items():
        rows = forecasts[cohort]
        if rows.keys() != cases.keys():
            raise ValueError(f"{cohort}: archive case coverage differs from the manifest")
        for case_id, case in cases.items():
            predicted = rows[case_id]
            if control:
                if any(set(methods) != {"core"} for methods in predicted.values()):
                    raise ValueError(f"{cohort}/{case_id}: ldmatrix requires only core forecasts")
                # Reuse the formal core row and coverage checks without changing v0.2.
                predicted = {
                    cache: dict.fromkeys(METHODS, methods["core"])
                    for cache, methods in predicted.items()
                }
            check_predictions(case, predicted, revision)
            for methods in predicted.values():
                for predictions in methods.values():
                    if any(
                        row["status"] not in ("ok", "failed", "unsupported")
                        for row in predictions.values()
                    ):
                        raise ValueError(f"{cohort}/{case_id}: unknown forecast status")


def checked_ir_bindings(bindings, inventory):
    if bindings.keys() != inventory.keys():
        raise ValueError("Archive IR cohort coverage differs from the registered inventory")
    for cohort, cases in inventory.items():
        rows = bindings[cohort]
        if rows.keys() != cases.keys():
            raise ValueError(f"{cohort}: IR case coverage differs from the manifest")
        for case_id, case in cases.items():
            if set(rows[case_id]) != set(case["config_ids"]):
                raise ValueError(
                    f"{cohort}/{case_id}: IR candidate coverage differs from the manifest"
                )
            for row in rows[case_id].values():
                if row["status"] == "ok":
                    require_digest(row.get("sha256"), "Frozen IR")
                elif row["status"] not in ("failed", "unsupported"):
                    raise ValueError(f"{cohort}/{case_id}: unknown IR status")


# The exact top-level fields that the forecast entry writes for each role.
ROLE_FIELDS = {
    "official": {"forecasts", "ir"},
    "sensitivity": {"ir", "scenarios"},
    "control/ldmatrix": {"transform_sha256", "variants"},
}
NESTED_FIELDS = {
    "sensitivity": ("scenarios", {"profile_sha256", "forecasts"}),
    "control/ldmatrix": ("variants", {"forecasts", "ir"}),
}


def check_archive_identity(role, archive, freeze, manifest_inputs):
    expected = {
        "role": role,
        "id": role.removeprefix("control/"),
        "revision": freeze["revision"],
        "tag_object": freeze["tag_object"],
        "build": freeze["build"],
        "prediction_code_commit": freeze["score_code_commit"],
        "profiles": freeze["profiles"],
        "fits": freeze["fits"],
        "inputs": manifest_inputs,
        "draws": DRAWS,
        "seed": SEED,
    }
    if not isinstance(archive, dict) or archive.keys() != expected.keys() | ROLE_FIELDS[role]:
        raise ValueError(f"{role}: archive fields differ from its registered role")
    if any(archive[key] != value for key, value in expected.items()):
        raise ValueError(f"{role}: archive identity differs from the approved freeze")
    if role in NESTED_FIELDS:
        name, fields = NESTED_FIELDS[role]
        rows = archive[name]
        if not isinstance(rows, dict) or any(
            not isinstance(row, dict) or row.keys() != fields for row in rows.values()
        ):
            raise ValueError(f"{role}: {name} fields differ from the registered role")
    require_formal_build(archive.get("build"), freeze["revision"], f"{role} archive")


def verify_archive_bundle(archives, freeze, inputs, manifest_inputs, control_ids):
    """Verify archive identities, coverage, IR bindings, shared failures, and controls."""
    for role, archive in archives.items():
        check_archive_identity(role, archive, freeze, manifest_inputs)

    inventory = {
        f"{device}-{family}": {
            case["case_id"]: case for case in inputs[family]["devices"][device]["cases"]
        }
        for device in DEVICES
        for family in FAMILIES
    }
    official = archives["official"]
    revision = freeze["revision"]
    checked_coverage(official["forecasts"], inventory, revision)
    checked_ir_bindings(official["ir"], inventory)
    check_shared_failures(official["forecasts"], official["ir"])

    sensitivity = archives["sensitivity"]
    scenarios = sensitivity["scenarios"]
    if scenarios.keys() != SENSITIVITY_SCENARIOS:
        raise ValueError("Sensitivity must cover the twelve registered scenarios")
    target = {name: cases for name, cases in inventory.items() if name.startswith("rtx4070-")}
    if sensitivity["ir"] != {key: official["ir"][key] for key in target}:
        raise ValueError("Sensitivity must retain the official RTX 4070 IR")
    for scenario in scenarios.values():
        require_digest(scenario.get("profile_sha256"), "Sensitivity profile")
        checked_coverage(scenario["forecasts"], target, revision)
        check_shared_failures(scenario["forecasts"], sensitivity["ir"])

    if control_ids != {"ldmatrix"}:
        raise ValueError("No verifier is registered for the approved control set")
    control = archives["control/ldmatrix"]
    if control.get("transform_sha256") != transform_sha256():
        raise ValueError("The ldmatrix transform differs from the reviewed source")
    variants = control["variants"]
    if variants.keys() != LDMATRIX_VARIANTS:
        raise ValueError("The ldmatrix control must include corrected and legacy predictions")
    for variant in variants.values():
        checked_coverage(variant["forecasts"], inventory, revision, control=True)
        checked_ir_bindings(variant["ir"], inventory)
        check_shared_failures(variant["forecasts"], official["ir"])
    if variants["corrected"]["ir"] != official["ir"]:
        raise ValueError("The corrected control must use the official IR")
    for cohort, cases in inventory.items():
        for case_id in cases:
            for cache in CACHES:
                if (
                    variants["corrected"]["forecasts"][cohort][case_id][cache]["core"]
                    != official["forecasts"][cohort][case_id][cache]["core"]
                ):
                    raise ValueError("The corrected control must use the official core forecasts")
    if freeze.get("forecast_coverage") != freeze_coverage(archives):
        raise ValueError("Forecast coverage receipt differs from the frozen archives")


def verify_archives(
    root,
    freeze,
    inputs,
    manifest_inputs,
    control_ids,
    *,
    expected_authorization_sha256,
    expected_deployment_sha256,
    expected_core_wheel_sha256,
):
    if set(freeze["controls"]) != control_ids:
        raise ValueError("The freeze must provide exactly the approved control archives")
    controls = {f"control/{name}": freeze["controls"][name] for name in sorted(control_ids)}
    if "toolchain" not in freeze:
        raise ValueError("The freeze has no prediction toolchain receipt")
    for label, digest in (
        ("Toolchain receipt authorization", expected_authorization_sha256),
        ("Toolchain receipt deployment", expected_deployment_sha256),
        ("Toolchain receipt core wheel", expected_core_wheel_sha256),
    ):
        require_digest(digest, label)
    archives = load_archives(
        root,
        {
            "official": freeze["predictions"],
            "sensitivity": freeze["sensitivity"],
            **controls,
            "toolchain": freeze["toolchain"],
        },
    )
    try:
        expectation = git("show", f"{freeze['revision']}:{EXPECTATION}")
    except CalledProcessError as error:
        raise ValueError("The tag has no prediction toolchain expectation") from error
    verify_receipt(
        archives.pop("toolchain"),
        expectation,
        freeze,
        expected_authorization_sha256=expected_authorization_sha256,
        expected_deployment_sha256=expected_deployment_sha256,
        expected_core_wheel_sha256=expected_core_wheel_sha256,
    )
    verify_archive_bundle(archives, freeze, inputs, manifest_inputs, control_ids)
    official = archives["official"]
    revision = freeze["revision"]
    if "near_l2" not in freeze:
        raise ValueError("The freeze has no independent near-L2 artifact")
    sources = diagnostic_source_digests(
        revision, lambda commit, path: git("show", f"{commit}:{path}")
    )
    verify_geometry_before_release(root, freeze, inputs, manifest_inputs, official, sources)
    return archives
