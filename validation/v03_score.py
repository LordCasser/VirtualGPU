"""Score v0.3 only after verifying the published freeze and opening authorization."""

import argparse
from datetime import datetime
from functools import partial
from pathlib import Path

from validation.holdout import sha256
from validation.provenance import COMMIT_SHA, REPO_ROOT, require_formal_build
from validation.v02_score import (
    aggregate,
    check_predictions,
    checked_path,
    report_timings,
    scored_case,
    utc,
    verify_reports,
)
from validation.v03_approvals import (
    SCORE_APPROVAL,
    TAG_REF,
    ScoringAuthority,
    read_scoring_authority,
    read_scoring_run,
    require_active_tag_target,
)
from validation.v03_archives import verify_archives
from validation.v03_artifacts import (
    Releases,
    open_directory,
    publish_result,
    require_hard_links,
    reserve_attempt,
    strict_json,
)
from validation.v03_controls import ldmatrix_report
from validation.v03_dependencies import APPROVED_SITES, import_closure
from validation.v03_fit_closure import tagged_fit_bindings
from validation.v03_fits import (
    load_authorized_fit,
    verify_fit_identity,
    verify_frozen_fit,
    verify_scored_fit_wheel,
)
from validation.v03_plan import (
    DEVICES,
    FAMILIES,
    OPEN,
    PLAN,
    SCORE_CODE,
    aot_case,
    checked_json,
    git,
    introduction,
    load_plan,
    published_main,
    read_published,
    require_ancestor,
    require_reviewed_code,
)

FREEZE = "validation/v03-freeze-amendment.json"
TAG = TAG_REF.removeprefix("refs/tags/")
CONTROL_IDS = {"ldmatrix"}
PREDICTION_PROFILES = {
    "gb10": (
        "profiles/gb10-0.23.0.json",
        "f5fa8ecccc7900bf409a2c06f6119fd57c1c915c5d97d537d152335612ab0006",
    ),
    "rtx4070": (
        "validation/v03-prediction-profiles/rtx4070-carry-over.json",
        "507149c3f2a56d38eff34eba1561a7a445eb9a35b0b3f1e17c22ab874a84d021",
    ),
}


def verify_prediction_profiles(revision, profiles):
    if not isinstance(profiles, dict) or profiles.keys() != PREDICTION_PROFILES.keys():
        raise ValueError("The freeze must identify both prediction profiles")
    for device, (path, digest) in PREDICTION_PROFILES.items():
        if profiles[device] != {"path": path, "sha256": digest}:
            raise ValueError(f"{device}: prediction profile binding differs from the registration")
        if sha256(git("show", f"{revision}:{path}")) != digest:
            raise ValueError(f"{device}: frozen prediction profile digest mismatch")


def require_tagged_core(core, revision):
    if not Path(core.__file__).resolve().is_relative_to((REPO_ROOT / "python").resolve()):
        raise ValueError("The loaded core extension must come from the tagged checkout")
    require_formal_build(core.build_info(), revision, "Local core")


def session_receipt_name(case_id, session, attempt):
    stem = f"{case_id}-session-{session}"
    return f"{stem}.json" if attempt == 1 else f"{stem}-attempt-{attempt}.json"


def verify_scoring_dependencies():
    tracked = git("ls-files", "-z", "--", "*.py").decode().rstrip("\0").split("\0")
    closure = import_closure(REPO_ROOT, ("validation.v03_score",), tracked, APPROVED_SITES)
    unbound = sorted(closure - set(SCORE_CODE))
    if unbound:
        raise ValueError(f"Unbound scoring dependencies: {', '.join(unbound)}")


def published_seal_paths():
    return {
        f"{device}-{family}": f"validation/v03-{device}-{family}-seal.json"
        for device in DEVICES
        for family in FAMILIES
    }


def verify_seal_order(main, plan_commit, frozen_at):
    for path in published_seal_paths().values():
        sealed_at = introduction(main, path)
        if sealed_at in (plan_commit, frozen_at):
            raise ValueError("Cohort seals must follow release and precede prediction freeze")
        require_ancestor(plan_commit, sealed_at)
        require_ancestor(sealed_at, frozen_at)


def verify_published_seals(main, references):
    paths = published_seal_paths()
    if references.keys() != paths.keys():
        raise ValueError("The freeze must identify all four published seals")
    for name, path in paths.items():
        if sha256(git("show", f"{main}:{path}")) != references[name]["sha256"]:
            raise ValueError(f"{name}: frozen seal differs from the published seal")


def require_strict_record(main, path, digest):
    """Reject duplicate fields and non-finite numbers in the bytes that were just verified."""
    raw = git("show", f"{main}:{path}")
    if sha256(raw) != digest:
        raise ValueError(f"{path}: published bytes changed between reads")
    strict_json(raw)


def verify_score_approval(main, freeze, release, release_sha, revision):
    if git("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise ValueError("Score approval verification requires complete Git history")
    approval, digest = read_published(main, SCORE_APPROVAL, "score_approved")
    require_strict_record(main, SCORE_APPROVAL, digest)
    if "fits" in approval:
        raise ValueError("Score approval precedes the fit output and cannot bind it")
    frozen_fields = ("score_code_commit", "profiles")
    if (
        digest != freeze.get("score_approval_sha256")
        or approval.get("release_sha256") != release_sha
        or any(approval.get(field) != freeze.get(field) for field in frozen_fields)
    ):
        raise ValueError(
            "Score approval must identify the exact freeze bindings and manifest release"
        )
    ids = approval.get("control_ids")
    if ids != sorted(CONTROL_IDS):
        raise ValueError("Score approval must identify exactly the registered controls")
    changes = (
        git("log", "--first-parent", "--format=%H", main, "--", SCORE_APPROVAL)
        .decode()
        .splitlines()
    )
    if len(changes) != 1:
        raise ValueError("Score approval must be introduced once without later changes")
    score_commit = approval.get("score_code_commit")
    approved_at = changes[0]
    changes_at_approval = (
        git("diff", "--name-status", "--find-renames", f"{approved_at}^1", approved_at)
        .decode()
        .splitlines()
    )
    if f"A\t{SCORE_APPROVAL}" not in changes_at_approval:
        raise ValueError("Score approval history must record an addition")
    plan_commit = introduction(main, PLAN)
    if (
        plan_commit == approved_at
        or not isinstance(score_commit, str)
        or score_commit == approved_at
    ):
        raise ValueError("Score approval must follow the independently reviewed score code commit")
    require_ancestor(plan_commit, approved_at)
    require_ancestor(release["code_commit"], score_commit)
    require_ancestor(score_commit, approved_at)
    require_ancestor(approved_at, revision)
    if sha256(git("show", f"{revision}:{SCORE_APPROVAL}")) != digest:
        raise ValueError("The tagged score approval differs from the published approval")
    return score_commit


def published_tag_revision():
    tag_ref = f"refs/tags/{TAG}"
    tag = git("rev-parse", "--verify", tag_ref).decode().strip()
    if git("ls-remote", "--exit-code", "origin", tag_ref).decode().split() != [tag, tag_ref]:
        raise ValueError(f"The local {TAG} tag differs from the published tag")
    kind = git("--no-replace-objects", "cat-file", "-t", tag).decode().strip()
    payload = git("--no-replace-objects", "cat-file", "tag", tag) if kind == "tag" else b""
    revision = require_active_tag_target(kind, payload)
    peeled = git("--no-replace-objects", "rev-parse", f"{tag}^{{commit}}").decode().strip()
    if revision != peeled:
        raise ValueError("The annotated tag target differs from the peeled commit")
    return revision


def _verified_freeze_with_authority(main, release, release_sha, root):
    freeze, sha = read_published(main, FREEZE, "predictions_frozen")
    opened, opening_sha = read_published(main, OPEN, "opening_approved")
    frozen_at, opened_at = introduction(main, FREEZE), introduction(main, OPEN)
    plan_commit = introduction(main, PLAN)
    require_ancestor(plan_commit, frozen_at)
    require_ancestor(frozen_at, opened_at)
    if (
        opened_at == frozen_at
        or opened["freeze_sha256"] != sha
        or datetime.fromisoformat(opened["timestamp_utc"])
        < datetime.fromisoformat(freeze["timestamp_utc"])
    ):
        raise ValueError("Opening authorization must follow and identify the published freeze")
    # JSON validity only. The opening gate above keeps its place before any further access.
    require_strict_record(main, FREEZE, sha)
    require_strict_record(main, OPEN, opening_sha)
    verify_seal_order(main, plan_commit, frozen_at)
    revision = published_tag_revision()
    if revision == frozen_at:
        raise ValueError("The freeze must follow the tagged revision in a separate commit")
    require_ancestor(revision, frozen_at)
    score_commit = verify_score_approval(main, freeze, release, release_sha, revision)
    head = require_reviewed_code(score_commit, capture=False)
    if (
        freeze["revision"] != revision
        or head != revision
        or freeze["release_sha256"] != release_sha
    ):
        raise ValueError(
            "Score only from the clean tagged checkout against its approved manifest release"
        )
    verify_scoring_dependencies()
    verify_prediction_profiles(revision, freeze["profiles"])
    from virtualgpu import _core

    require_tagged_core(_core, revision)
    build = _core.build_info()
    tag_object = git("rev-parse", f"refs/tags/{TAG}").decode().strip()
    if freeze.get("tag_object") != tag_object or freeze.get("build") != build:
        raise ValueError("The freeze must bind the published tag object and formal build")

    def read_fit_bindings(history, tag_object, revision):
        if history.introduction(FREEZE) != frozen_at:
            raise ValueError("The scoring freeze commit differs from its published addition")
        return tagged_fit_bindings(str(REPO_ROOT), history, tag_object, revision)

    authority = read_scoring_authority(str(REPO_ROOT), main, frozen_at, read_fit_bindings)
    if type(authority) is not ScoringAuthority:
        raise ValueError("Scoring requires its verified scoring authority")
    verify_fit_identity(authority, freeze)
    verify_frozen_fit(authority, freeze)
    with Releases(lambda: ValueError("Scoring evidence directory could not be closed")) as held:
        directory = held.acquire(open_directory, str(root))
        verify_scored_fit_wheel(directory, authority, freeze)
        load_authorized_fit(directory, authority, partial(read_scoring_run, directory))
    return freeze, sha, opening_sha, authority


def verified_freeze(main, release, release_sha, root):
    freeze, sha, opening_sha, _authority = _verified_freeze_with_authority(
        main, release, release_sha, root
    )
    return freeze, sha, opening_sha


def prepare_collection(freeze, inputs, root, aot_directory, archive, capture_profiles):
    names = {f"{device}-{family}" for device in DEVICES for family in FAMILIES}
    if set(archive) != names or set(freeze["seals"]) != names:
        raise ValueError("The freeze must include predictions and receipts for all four cohorts")
    collection, label_paths = {}, set()
    for name in sorted(names):
        device, family = name.split("-")
        seal_ref = freeze["seals"][name]
        seal = checked_json(checked_path(root, seal_ref["path"]), seal_ref["sha256"])
        if seal["reports"].keys() & seal["failures"].keys():
            raise ValueError(f"{name}: duplicate attempt across receipt categories")
        if (
            seal["pending"]
            or seal["release_sha256"] != freeze["release_sha256"]
            or (seal["device"], seal["family"]) != (device, family)
        ):
            raise ValueError(f"{name}: missing or invalid cohort seal")
        cases = inputs[family]["devices"][device]["cases"]
        if set(archive[name]) != {case["case_id"] for case in cases}:
            raise ValueError(f"{name}: prediction case inventory differs from the manifest")
        entries = {}
        for case in cases:
            key = case["case_id"]
            forecast = archive[name][key]
            check_predictions(case, forecast, freeze["revision"])
            artifact = aot_case(aot_directory, inputs, device, family, case)
            effective, failed = {}, []
            for filename, row in (seal["reports"] | seal["failures"]).items():
                if row["case_id"] != key:
                    continue
                session, attempt = row.get("session"), row.get("attempt")
                # JSON true and 1.0 compare equal to 1. Attempts start at 1 and have no registered limit.
                if (
                    type(session) is not int
                    or session not in (1, 2, 3)
                    or type(attempt) is not int
                    or attempt < 1
                ):
                    raise ValueError(
                        f"{name}/{filename}: session and attempt must be registered integers"
                    )
                if (
                    filename != session_receipt_name(key, row["session"], row["attempt"])
                    or row["aot_sha256"] != artifact["sha256"]
                    or row["manifest_sha256"] != inputs["aot"]["manifests"][family]
                    or row["release_sha256"] != freeze["release_sha256"]
                    or row.get("profile_sha256") != capture_profiles[device]
                ):
                    raise ValueError(f"{name}/{filename}: receipt identity mismatch")
                path = checked_path(root, f"{name}/sealed/{filename}")
                if "sha256" in row:
                    label_paths.add(path)
                if row["status"] == "complete" and filename in seal["reports"]:
                    if row["session"] in effective:
                        raise ValueError(f"{name}/{key}: duplicate effective session")
                    effective[row["session"]] = path, row
                elif row["status"] == "protocol_failed" and filename in seal["failures"]:
                    failed.append((path if "sha256" in row else None, row))
                else:
                    raise ValueError(f"{name}/{filename}: invalid receipt classification")
            if set(effective) != {1, 2, 3}:
                raise ValueError(f"{name}/{key}: all three valid sessions are required")
            first = effective[1][1]
            # Scoring compares every parsed report with this commit after the attempt marker.
            commit = first.get("source_commit")
            if (
                not isinstance(commit, str)
                or not COMMIT_SHA.fullmatch(commit)
                or any(row.get("source_commit") != commit for _, row in effective.values())
            ):
                raise ValueError(f"{name}/{key}: effective sessions need one valid source commit")
            entries[key] = {
                "case": case,
                "reports": effective,
                "failed": failed,
                "forecasts": forecast,
                "capture_sha256": artifact["sha256"],
                "capture_profile_sha256": first["profile_sha256"],
                "receipt_manifest": first["manifest_sha256"],
                "capture": {
                    "configs": artifact["configs"],
                    "kernel_key": first["kernel_key"],
                    "source": {
                        "commit": first["source_commit"],
                        "python_dirty": False,
                        "validation_dirty": False,
                    },
                },
            }
        if len(seal["reports"]) != 3 * len(cases) or any(
            row["case_id"] not in entries for row in seal["failures"].values()
        ):
            raise ValueError(f"{name}: extraneous sealed receipt")
        collection[name] = entries
    if set(root.glob("*-*/sealed/*.json")) != label_paths:
        raise ValueError("Sealed report inventory differs from the approved receipts")
    return collection


def verify_collection_reports(collection):
    # The existing verifier hashes every report before the first timing parse.
    on_disk = {
        name: {
            key: {**entry, "failed": [(p, r) for p, r in entry["failed"] if p is not None]}
            for key, entry in cases.items()
        }
        for name, cases in collection.items()
    }
    return verify_reports(on_disk)


def score_collection(collection, snapshots):
    cohorts, sessions, devices = {}, set(), {}
    for name, entries in collection.items():
        cases = {}
        for key, entry in entries.items():
            timings, statuses, probes = report_timings(
                name,
                key,
                entry,
                snapshots[name][key],
                sessions,
                devices,
                legacy=False,
            )
            case = scored_case(timings, entry["forecasts"], statuses)
            case["cache_control_ns"] = probes
            case["failed_capture_attempts"] = [receipt for _, receipt in entry["failed"]]
            cases[key] = case
        cohorts[name] = aggregate(cases)
    return cohorts


def run_scoring(
    main,
    root,
    aot_directory,
    output,
    freeze,
    freeze_sha,
    opening_sha,
    release,
    inputs,
    *,
    expected_authorization_sha256,
    expected_deployment_sha256,
    expected_core_wheel_sha256,
):
    marker = root / f".v03-score-{freeze_sha}.started.json"
    controls_output = root / f"v03-control-ldmatrix-{freeze_sha}.json"
    if marker.exists():
        raise FileExistsError(marker)
    if output.exists():
        raise FileExistsError(output)
    if output.resolve() == controls_output.resolve() or controls_output.exists():
        raise ValueError("The official and control output paths must be separate and unused")
    archives = verify_archives(
        root,
        freeze,
        inputs,
        release["inputs"],
        CONTROL_IDS,
        expected_authorization_sha256=expected_authorization_sha256,
        expected_deployment_sha256=expected_deployment_sha256,
        expected_core_wheel_sha256=expected_core_wheel_sha256,
    )
    verify_published_seals(main, freeze["seals"])
    collection = prepare_collection(
        freeze,
        inputs,
        root,
        aot_directory,
        archives["official"]["forecasts"],
        release["capture_profiles"],
    )
    require_hard_links(output.parent)
    snapshots = verify_collection_reports(collection)
    reports = {
        path.relative_to(root).as_posix(): receipt["sha256"]
        for cases in collection.values()
        for entry in cases.values()
        for path, receipt in (*entry["reports"].values(), *entry["failed"])
        if path is not None
    }
    reserve_attempt(
        marker,
        {
            "freeze_sha256": freeze_sha,
            "release_sha256": freeze["release_sha256"],
            "opening_sha256": opening_sha,
            "score_approval_sha256": freeze["score_approval_sha256"],
            "score_code_commit": freeze["score_code_commit"],
            "revision": freeze["revision"],
            "seals": freeze["seals"],
            "reports": reports,
            "output": str(output),
        },
    )
    cohorts = score_collection(collection, snapshots)
    decisions = {
        device: all(cohorts[f"{device}-{family}"]["pass"] for family in FAMILIES)
        for device in DEVICES
    }
    publish_result(
        output,
        {
            "timestamp_utc": utc(),
            "revision": freeze["revision"],
            "cohorts": cohorts,
            "devices": decisions,
        },
    )
    measurements = {
        cohort: {
            case_id: {
                cache: {
                    key: row["measured_median_ns"]
                    for key, row in methods["core"]["configs"].items()
                }
                for cache, methods in case["cache"].items()
            }
            for case_id, case in cohort_result["cases"].items()
        }
        for cohort, cohort_result in cohorts.items()
    }
    attention_stages = {
        row["config_id"]: row["num_stages"] for row in inputs["attention"]["configs"]
    }
    publish_result(
        controls_output,
        ldmatrix_report(archives["control/ldmatrix"], measurements, attention_stages),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("aot_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main_revision = published_main()
    release, release_sha, inputs = load_plan(main_revision)
    root = args.directory.resolve()
    freeze, freeze_sha, opening_sha, authority = _verified_freeze_with_authority(
        main_revision, release, release_sha, root
    )
    output = args.output.absolute()
    run_scoring(
        main_revision,
        root,
        args.aot_directory,
        output,
        freeze,
        freeze_sha,
        opening_sha,
        release,
        inputs,
        expected_authorization_sha256=authority.authorization["sha256"],
        expected_deployment_sha256=authority.record["deployments"]["forecast"],
        expected_core_wheel_sha256=authority.identity["build"]["wheel_sha256"],
    )


if __name__ == "__main__":
    main()
