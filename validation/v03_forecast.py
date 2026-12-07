"""Formal v0.3 forecast entry: verified inputs in, write-once outputs out."""

import _signal
import posix


def _early_sigint_handler(_signum, _frame):
    posix._exit(130)


if __name__ == "__main__":
    _signal.signal(_signal.SIGINT, _early_sigint_handler)

import argparse  # noqa: E402
import fcntl  # noqa: E402
import hashlib  # noqa: E402
import importlib.machinery  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import signal  # noqa: E402
import stat  # noqa: E402
import sys  # noqa: E402
import sysconfig  # noqa: E402
import traceback  # noqa: E402
import typing as _STDLIB_TYPING  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from datetime import datetime, timedelta  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

_STDLIB_TYPING_REFS = (
    _STDLIB_TYPING,
    getattr(_STDLIB_TYPING, "io", None),
    getattr(_STDLIB_TYPING, "re", None),
)

IR_DIRECTORY = "ir"
PRIVATE_FAILURE_FILENAME = "v03-forecast-failure-private.json"
PRIVATE_FAILURE_KEYS = frozenset(
    {
        "stage",
        "identity",
        "authorization_sha256",
        "marker_sha256",
        "rule",
        "exception_type",
        "message",
        "traceback",
        "tool_output",
    }
)
_ENTRY_RELATIVE_PATH = "validation/v03_forecast.py"
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_NAME_RE = re.compile(r"[A-Za-z0-9._][A-Za-z0-9._+-]*")
_FORBIDDEN_PRE_AUTH_MODULES = frozenset({"numpy", "torch", "triton", "virtualgpu"})
_PRE_AUTH_ALLOWED_REPO_MODULES = frozenset(
    {
        "validation",
        "validation.holdout",
        "validation.v03_approvals",
        "validation.v03_artifacts",
        "validation.v03_score_code",
    }
)
_FIT_ENVIRONMENT_KEYS = frozenset(
    {
        "python",
        "git",
        "numpy",
        "libraries",
        "openblas_version",
        "threads",
        "dependency_wheels",
    }
)
_FORECAST_PROFILES = {
    "gb10": "profiles/gb10-0.23.0.json",
    "rtx4070": "validation/v03-prediction-profiles/rtx4070-carry-over.json",
}
_FORECAST_DEVICES = {"gb10": "sm_121", "rtx4070": "sm_89"}
_FORECAST_FAMILIES = ("gemm", "attention")
_FORECAST_INPUT_KEYS = frozenset({"gemm", "attention", "aot", "history"})

FORECAST_POST_MARKER_RULES = frozenset(
    {
        "aot_input",
        "forecast_compute",
        "toolchain_after",
        "archive_validation",
        "publication",
        "unexpected",
    }
)
FORECAST_FAILURE_RULES = FORECAST_POST_MARKER_RULES | frozenset(
    {
        "usage",
        "bootstrap",
        "authority",
        "deployment",
        "environment_before",
        "prerequisites",
        "marker",
        "cleanup",
        "interrupted",
    }
)


class ForecastRuleError(ValueError):
    """Fixed public failure rule for the formal forecast entry; never quotes paths or input."""

    def __init__(
        self,
        rule,
        *,
        original_type=None,
        original_message=None,
        original_traceback=None,
    ):
        if rule not in FORECAST_FAILURE_RULES:
            rule = "unexpected"
        super().__init__(f"Formal forecast failed: {rule}")
        self.rule = rule
        self.original_type = original_type
        self.original_message = original_message
        self.original_traceback = original_traceback


def _exception_type_name(exc):
    cls = type(exc)
    if cls.__module__ in ("builtins", "__main__"):
        return cls.__qualname__
    return f"{cls.__module__}.{cls.__qualname__}"


def _step(rule, fn):
    """Map ordinary errors and SystemExit to fixed ForecastRuleError; propagate KeyboardInterrupt."""
    try:
        return fn()
    except ForecastRuleError:
        raise
    except (Exception, SystemExit) as exc:
        raise ForecastRuleError(
            rule,
            original_type=_exception_type_name(exc),
            original_message=str(exc),
            original_traceback=traceback.format_exc(),
        ) from None


def _write_ir_exclusive(directory, name, raw):
    """DECISIONS-37 item 2: write one IR file exclusively under Releases with os.write loop + fsync."""
    from validation.v03_artifacts import PublicationInterrupted as _PublicationInterrupted
    from validation.v03_artifacts import Releases as _Releases

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with _Releases(_PublicationInterrupted) as held:
        descriptor = held.acquire(os.open, name, flags, 0o444, dir_fd=directory)
        view = memoryview(raw)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("Short zero-byte write while storing official IR")
            view = view[written:]
        os.fsync(descriptor)


def _canonical_object(raw):
    # Bytes and digest only. The frontend builds the IR and the core validates its schema.
    from validation.v03_artifacts import strict_json as _strict_json
    from validation.v03_ldmatrix import canonical_ir as _canonical_ir

    record = _strict_json(raw)
    return isinstance(record, dict) and _canonical_ir(record) == raw


def verify_ir_store(root, official_ir):
    """Require exactly the IR files that the official archive indexes, with matching bytes."""
    from validation.v03_artifacts import Releases as _Releases

    dir_flags = os.O_RDONLY | os.O_DIRECTORY
    with _Releases(lambda: ValueError("Root directory could not be closed")) as held:
        root_fd = held.acquire(os.open, root, dir_flags)
        _verify_ir_store_fd(root_fd, official_ir)


# --- Bootstrap, DECISIONS-33 shadowing refusal, and pre-authorization isolation ---


def _actual_standard_library():
    stdlib = sysconfig.get_path("stdlib")
    platstdlib = sysconfig.get_path("platstdlib")
    if not isinstance(stdlib, str) or not isinstance(platstdlib, str):
        raise ValueError("Interpreter did not report standard library paths")
    derived = []
    for item in (stdlib, platstdlib, f"{platstdlib}/lib-dynload"):
        if item not in derived:
            derived.append(item)
    return derived


def _derive_checkout(entry_file):
    if not isinstance(entry_file, str) or not os.path.isabs(entry_file):
        raise ValueError("Forecast entry must be launched by an absolute file path")
    path = Path(entry_file)
    if path.name != "v03_forecast.py" or path.parent.name != "validation":
        raise ValueError("Forecast entry must run from validation/v03_forecast.py")
    return str(path.parent.parent)


_PRE_AUTH_REPO_MODULE_NAMES = (
    "holdout",
    "v03_approvals",
    "v03_artifacts",
    "v03_forecast",
    "v03_score_code",
)


def reject_validation_shadowing(checkout):
    """DECISIONS-33 & DECISIONS-33A: refuse validation and pre-auth repo module shadowing via lstat."""
    checkout_stat = os.lstat(checkout)
    if not stat.S_ISDIR(checkout_stat.st_mode):
        raise ValueError("Checkout root must be a real directory")
    validation_dir = os.path.join(checkout, "validation")
    validation_stat = os.lstat(validation_dir)
    if not stat.S_ISDIR(validation_stat.st_mode):
        raise ValueError("Checkout validation directory must be a real directory")
    suffixes = tuple(importlib.machinery.all_suffixes())
    for suffix in suffixes:
        for candidate in (
            os.path.join(checkout, f"validation{suffix}"),
            os.path.join(validation_dir, f"__init__{suffix}"),
        ):
            try:
                os.lstat(candidate)
            except FileNotFoundError:
                continue
            raise ValueError("Checkout contains a validation package shadowing entry")
    # DECISIONS-33A item 1: every pre-authorization repository module must exist solely as a
    # regular <name>.py file with no same-name directory/entry or other import suffix.
    for mod_name in _PRE_AUTH_REPO_MODULE_NAMES:
        py_path = os.path.join(validation_dir, f"{mod_name}.py")
        py_stat = os.lstat(py_path)
        if not stat.S_ISREG(py_stat.st_mode):
            raise ValueError("Pre-authorization repository module is not a regular file")
        for forbidden in (
            os.path.join(validation_dir, mod_name),
            *(
                os.path.join(validation_dir, f"{mod_name}{suffix}")
                for suffix in suffixes
                if suffix != ".py"
            ),
        ):
            try:
                os.lstat(forbidden)
            except FileNotFoundError:
                continue
            raise ValueError("Checkout contains a pre-authorization module shadowing entry")


def _verify_real_directory(path):
    from validation.v03_artifacts import Releases as _Releases
    from validation.v03_artifacts import open_directory as _open_directory
    from validation.v03_artifacts import private_path as _private_path

    if not _private_path(path):
        raise ValueError("Directory path is not written canonically")
    with _Releases(lambda: ValueError("Directory descriptor could not be closed")) as held:
        held.acquire(_open_directory, path)


def _require_pre_auth_isolation(checkout, modules):
    """Ensure no third-party or unapproved repository modules loaded before authorization."""
    for name, module in list(modules.items()):
        top = name.partition(".")[0]
        if top in _FORBIDDEN_PRE_AUTH_MODULES:
            raise ValueError(f"Forbidden module loaded before authorization: {name}")
        origin = getattr(module, "__file__", None)
        if not isinstance(origin, str):
            continue
        if origin == checkout or origin.startswith(checkout + "/"):
            if name == "__main__":
                if origin != f"{checkout}/{_ENTRY_RELATIVE_PATH}":
                    raise ValueError("Entry __main__ file differs from the forecast script")
                continue
            if name not in _PRE_AUTH_ALLOWED_REPO_MODULES:
                raise ValueError(
                    f"Unexpected repository module loaded before authorization: {name}"
                )


def _repo_relative_path(value):
    if type(value) is not str or not value or value.startswith("/"):
        return False
    parts = value.split("/")
    return all(_NAME_RE.fullmatch(part) is not None and part not in (".", "..") for part in parts)


def _enumerate_checkout_python_paths(checkout):
    candidates = set()
    root = Path(checkout)
    for base in (root / "validation", root / "python" / "virtualgpu"):
        if not base.is_dir():
            continue
        for item in base.rglob("*.py"):
            if item.is_symlink() or not item.is_file():
                continue
            rel = item.relative_to(root).as_posix()
            if _repo_relative_path(rel):
                candidates.add(rel)
    return sorted(candidates)


def _require_legacy_utc_timestamp(value, label):
    if not isinstance(value, str):
        raise ValueError(f"{label}: expected a UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{label}: expected a UTC timestamp") from None
    if parsed.utcoffset() != timedelta(0):
        raise ValueError(f"{label}: expected a UTC timestamp")


def _verify_reviewed_score_code(history, revision, release_raw, score_approval_raw):
    """Verify registered score-approval history chain and unchanged SCORE_CODE via strict Git."""
    from validation.v03_approvals import SCORE_APPROVAL
    from validation.v03_artifacts import strict_json as _strict_json
    from validation.v03_score_code import SCORE_CODE as _SCORE_CODE

    release = _strict_json(release_raw)
    if type(release) is not dict or release.get("status") != "released":
        raise ValueError("Manifest release status mismatch")
    _require_legacy_utc_timestamp(release.get("timestamp_utc"), "Manifest release")
    release_code_commit = release.get("code_commit")
    if type(release_code_commit) is not str or _COMMIT_RE.fullmatch(release_code_commit) is None:
        raise ValueError("Manifest release lacks a valid code_commit")

    score_approval = _strict_json(score_approval_raw)
    if type(score_approval) is not dict or score_approval.get("status") != "score_approved":
        raise ValueError("Score approval status mismatch")
    _require_legacy_utc_timestamp(score_approval.get("timestamp_utc"), "Score approval")
    if "fits" in score_approval:
        raise ValueError("Score approval precedes the fit output and cannot bind it")
    if score_approval.get("release_sha256") != hashlib.sha256(release_raw).hexdigest():
        raise ValueError("Score approval release_sha256 differs from manifest release")
    if score_approval.get("control_ids") != ["ldmatrix"]:
        raise ValueError("Score approval must identify exactly the registered controls")

    score_commit = score_approval.get("score_code_commit")
    if type(score_commit) is not str or _COMMIT_RE.fullmatch(score_commit) is None:
        raise ValueError("Score approval lacks a valid score_code_commit")

    plan_commit = history.introduction("validation/v03-manifest-release.json")
    approved_at = history.introduction(SCORE_APPROVAL)
    if not history.reaches(plan_commit, release_code_commit):
        raise ValueError("Manifest release code_commit is not an ancestor of the plan commit")
    history.require_before(plan_commit, approved_at, "Score approval")
    if not history.reaches(score_commit, release_code_commit):
        raise ValueError("score_code_commit must descend from release code_commit")
    history.require_before(score_commit, approved_at, "Score approval")
    if not history.reaches(revision, approved_at):
        raise ValueError("Score approval commit is not an ancestor of the tagged revision")
    if not history.reaches(revision, score_commit):
        raise ValueError("score_code_commit is not an ancestor of the tagged revision")

    for path in _SCORE_CODE:
        if history.entry(score_commit, path) != history.entry(revision, path):
            raise ValueError(f"Reviewed code differs between score_code_commit and tag: {path}")
    return score_commit


def _collect_forecast_tag_inputs(history, tag_object, revision, checkout):
    """Read required tagged blobs and verify score-code review chain through strict Git."""
    from validation.v03_approvals import SCORE_APPROVAL
    from validation.v03_score_code import SCORE_CODE as _SCORE_CODE

    release_raw = history.blob(history.pin, "validation/v03-manifest-release.json")
    score_approval_raw = history.blob(revision, SCORE_APPROVAL)
    verified_score_commit = _verify_reviewed_score_code(
        history, revision, release_raw, score_approval_raw
    )
    fit_environment_raw = history.blob(revision, "validation/v03-fit-environment.json")
    input_blobs = {
        "gemm": history.blob(revision, "validation/v03-gemm-holdout.json"),
        "attention": history.blob(revision, "validation/v03-attention-holdout.json"),
        "aot": history.blob(revision, "validation/v03-holdout-aot-audit.json"),
        "history": history.blob(revision, "validation/v03-holdout-history.json"),
    }
    profile_blobs = {
        device: history.blob(revision, rel_path) for device, rel_path in _FORECAST_PROFILES.items()
    }
    tag_blobs = {}
    for rel in sorted(set(_SCORE_CODE) | set(_enumerate_checkout_python_paths(checkout))):
        if history.entry(revision, rel) is not None:
            tag_blobs[rel] = history.blob(revision, rel)
    return {
        "release_raw": release_raw,
        "score_approval_raw": score_approval_raw,
        "verified_score_commit": verified_score_commit,
        "fit_environment_raw": fit_environment_raw,
        "input_blobs": input_blobs,
        "profile_blobs": profile_blobs,
        "tag_blobs": tag_blobs,
    }


# --- Cross-expectation bindings (SCHEMAS-v10 §9 lines 1541-1544 & §10 lines 2200-2201) ---


def verify_forecast_fit_cross_bindings(
    prediction_expectation, fit_expectation_raw, expected_fit_expectation_sha256
):
    """Verify the three SCHEMAS-v10 cross-bindings between prediction and fitting expectations.

    1. §9 (1541-1544): interpreter native role SHA == fit_environment.python.executable_sha256.
    2. §9 (1541-1544): NumPy wheel archive SHA == fit_environment.numpy.wheel_sha256.
    3. §10 (2200-2201): prediction_expectation.git == fit_environment.git (/usr/bin/git + SHA).
    """
    from validation.v03_artifacts import read_canonical as _read_canonical

    if (
        type(expected_fit_expectation_sha256) is not str
        or _DIGEST_RE.fullmatch(expected_fit_expectation_sha256) is None
    ):
        raise ValueError("Fit environment expectation digest is invalid")
    if (
        not isinstance(fit_expectation_raw, (bytes, bytearray))
        or hashlib.sha256(fit_expectation_raw).hexdigest() != expected_fit_expectation_sha256
    ):
        raise ValueError("Tagged fit environment expectation digest differs from matrix authority")
    fit_record = _read_canonical(fit_expectation_raw)
    if type(fit_record) is not dict or set(fit_record) != _FIT_ENVIRONMENT_KEYS:
        raise ValueError("Tagged fit environment expectation has unexpected keys")

    fit_python = fit_record["python"]
    fit_git = fit_record["git"]
    fit_numpy = fit_record["numpy"]
    if (
        type(fit_python) is not dict
        or set(fit_python) != {"implementation", "version", "executable_sha256"}
        or type(fit_python["executable_sha256"]) is not str
        or _DIGEST_RE.fullmatch(fit_python["executable_sha256"]) is None
    ):
        raise ValueError("Tagged fit environment python pin is invalid")
    if (
        type(fit_git) is not dict
        or set(fit_git) != {"executable", "sha256"}
        or fit_git["executable"] != "/usr/bin/git"
        or type(fit_git["sha256"]) is not str
        or _DIGEST_RE.fullmatch(fit_git["sha256"]) is None
    ):
        raise ValueError("Tagged fit environment git pin is invalid")
    if (
        type(fit_numpy) is not dict
        or set(fit_numpy) != {"version", "wheel_sha256"}
        or type(fit_numpy["wheel_sha256"]) is not str
        or _DIGEST_RE.fullmatch(fit_numpy["wheel_sha256"]) is None
    ):
        raise ValueError("Tagged fit environment numpy pin is invalid")

    pred_interp_sha = next(
        (
            row["sha256"]
            for row in prediction_expectation["native_files"]
            if row["role"] == "interpreter"
        ),
        None,
    )
    if pred_interp_sha != fit_python["executable_sha256"]:
        raise ValueError("Prediction toolchain interpreter SHA differs from fitting expectation")

    numpy_rows = [row for row in prediction_expectation["wheels"] if row["distribution"] == "numpy"]
    if len(numpy_rows) != 1 or numpy_rows[0]["sha256"] != fit_numpy["wheel_sha256"]:
        raise ValueError("Prediction toolchain NumPy archive SHA differs from fitting expectation")

    if prediction_expectation["git"] != fit_git:
        raise ValueError("Prediction toolchain Git pin differs from fitting expectation")

    return fit_record


_SELECTOR_PROBE_EVENT = "virtualgpu.v03_forecast.selector_gate_probe"
_SELECTOR_AUDIT_STATE = {
    "installed": False,
    "active": False,
    "allowed_paths": frozenset(),
    "probe_token": None,
    "probe_seen": False,
    "refused": False,
}


def _selector_process_gate(event, args):
    """DECISIONS-38 item 1 & DECISIONS-36A item 2: active only during Triton ptxas selector window."""
    if not _SELECTOR_AUDIT_STATE["active"]:
        return
    if event == _SELECTOR_PROBE_EVENT:
        if len(args) == 1 and args[0] is _SELECTOR_AUDIT_STATE["probe_token"]:
            _SELECTOR_AUDIT_STATE["probe_seen"] = True
        return
    if event == "os.system":
        _SELECTOR_AUDIT_STATE["refused"] = True
        raise PermissionError("Unapproved process launch during Triton ptxas selection")
    if event == "subprocess.Popen":
        executable, argv, _cwd, _env = args
    elif event in ("os.posix_spawn", "os.posix_spawnp", "os.exec"):
        executable, argv, _env = args
    else:
        return

    if not isinstance(executable, (str, bytes, os.PathLike)):
        _SELECTOR_AUDIT_STATE["refused"] = True
        raise PermissionError("Unapproved process executable during Triton ptxas selection")
    exe_str = os.fsdecode(executable)
    if exe_str not in _SELECTOR_AUDIT_STATE["allowed_paths"]:
        _SELECTOR_AUDIT_STATE["refused"] = True
        raise PermissionError("Unapproved process executable during Triton ptxas selection")
    if not isinstance(argv, (list, tuple)) or len(argv) != 2:
        _SELECTOR_AUDIT_STATE["refused"] = True
        raise PermissionError("Unapproved process arguments during Triton ptxas selection")
    if not all(isinstance(item, (str, bytes, os.PathLike)) for item in argv):
        _SELECTOR_AUDIT_STATE["refused"] = True
        raise PermissionError("Unapproved process arguments during Triton ptxas selection")
    if os.fsdecode(argv[0]) != exe_str or os.fsdecode(argv[1]) != "--version":
        _SELECTOR_AUDIT_STATE["refused"] = True
        raise PermissionError("Unapproved process arguments during Triton ptxas selection")


def _ensure_selector_audit_hook():
    if not _SELECTOR_AUDIT_STATE["installed"]:
        sys.addaudithook(_selector_process_gate)
        _SELECTOR_AUDIT_STATE["installed"] = True


def _resolve_runtime_assemblers(toolchain, find_bundled_ptxas_fn, get_ptxas_fn):
    """DECISIONS-36 item 1, DECISIONS-38 item 1 & DECISIONS-36A item 2: verify identity BEFORE selector.

    Installs a one-time audit hook active only during the selector window, proves the hook is live
    via a per-window audited probe event, and records any refusal stickily so a caught/swallowed
    error inside the selector still fails environment_before.
    """
    from validation.v03_ptxas import TARGETS as _PTXAS_TARGETS

    pins_by_target = {pin.target: pin for pin in toolchain.assemblers}
    if set(pins_by_target) != set(_PTXAS_TARGETS):
        raise ValueError("Approved toolchain assemblers differ from registered targets")

    # 1. Verify every approved ptxas executable's file identity & bundled location BEFORE
    # triggering Triton's NvidiaTool descriptor (which may execute `[path, "--version"]`).
    pre_identities = {}
    bundled_by_target = {}
    for target, pin in pins_by_target.items():
        pre_identities[target] = pin.file_identity()
        arch_num = int(target.removeprefix("sm_"))
        _, bundled_path = find_bundled_ptxas_fn(arch_num)
        if type(bundled_path) is not str or bundled_path != str(pin.path):
            raise ValueError(f"{target}: bundled ptxas path differs from approved pin")
        bundled_by_target[target] = Path(bundled_path)

    # 2. Trigger Triton's real selector under the verified-live, sticky process-launch audit gate.
    _ensure_selector_audit_hook()
    resolved = {}
    for target, pin in pins_by_target.items():
        arch_num = int(target.removeprefix("sm_"))
        probe_token = object()
        _SELECTOR_AUDIT_STATE["allowed_paths"] = frozenset({str(pin.path)})
        _SELECTOR_AUDIT_STATE["probe_token"] = probe_token
        _SELECTOR_AUDIT_STATE["probe_seen"] = False
        _SELECTOR_AUDIT_STATE["refused"] = False
        _SELECTOR_AUDIT_STATE["active"] = True
        try:
            sys.audit(_SELECTOR_PROBE_EVENT, probe_token)
            if not _SELECTOR_AUDIT_STATE["probe_seen"]:
                raise ValueError("Triton ptxas selector process audit gate is not active")
            selected = get_ptxas_fn(arch_num)
            if _SELECTOR_AUDIT_STATE["refused"]:
                raise ValueError(
                    f"{target}: Triton ptxas selector attempted an unapproved process launch"
                )
        finally:
            _SELECTOR_AUDIT_STATE["active"] = False
            _SELECTOR_AUDIT_STATE["allowed_paths"] = frozenset()
            _SELECTOR_AUDIT_STATE["probe_token"] = None
            _SELECTOR_AUDIT_STATE["probe_seen"] = False
            _SELECTOR_AUDIT_STATE["refused"] = False
        if isinstance(selected, (str, bytes, os.PathLike)):
            raise ValueError(
                f"{target}: Triton ptxas selector must return a tool object with .path"
            )
        selected_path = getattr(selected, "path", None)
        if type(selected_path) is not str or not selected_path:
            raise ValueError(f"{target}: Triton ptxas selector object lacks a valid string .path")
        if selected_path != str(pin.path):
            raise ValueError(f"{target}: Triton-selected ptxas path differs from approved pin")
        if pin.file_identity() != pre_identities[target]:
            raise ValueError(f"{target}: approved ptxas file changed during selector check")
        resolved[target] = (Path(selected_path), bundled_by_target[target])
    return resolved


def _default_load_runtime_modules(toolchain, revision):
    """Import approved stage dependencies after sys.path is configured and verify _core identity.

    DECISIONS-44: import exactly what the forecast stage needs before the first boundary:
    numpy, triton, the formal virtualgpu package (whose __init__ pulls jsonschema and its closure),
    and torch/pynvml/cuda.bindings through the unchanged validation.runner module.
    """
    import numpy  # noqa: F401
    import triton  # noqa: F401
    import virtualgpu  # noqa: F401
    from triton.backends.nvidia.compiler import get_ptxas
    from virtualgpu import _core as loaded_core
    from virtualgpu.frontend.compiler import find_bundled_ptxas

    from validation import runner as _runner  # noqa: F401
    from validation.v03_toolchain import CORE_MODULE, formal_build

    core_member = dict(toolchain.core["modules"])[CORE_MODULE]
    expected_core_file = str(Path(toolchain.core["root"]) / core_member)
    if getattr(loaded_core, "__file__", None) != expected_core_file:
        raise ValueError("Loaded virtualgpu._core file differs from verified core wheel")
    build_info = getattr(loaded_core, "build_info", None)
    if not callable(build_info):
        raise ValueError("Loaded virtualgpu._core lacks callable build_info()")
    formal_build(build_info(), revision)
    assemblers = _resolve_runtime_assemblers(toolchain, find_bundled_ptxas, get_ptxas)
    return loaded_core, assemblers


@dataclass(frozen=True)
class PreparedForecast:
    """Verified pre-marker state produced by Part 1 (bootstrap -> auth -> deployment -> env_before)."""

    checkout: str
    default_sys_path: tuple
    actual_stdlib: tuple
    authority: object
    deployment: dict
    expectation: dict
    fit_expectation: dict
    toolchain: object
    loaded_core: object
    core_sha256: str
    before_stamps: tuple
    observe_boundary: object
    tool_outputs: list


def prepare_formal_forecast(deployment_path, *, entry_file=__file__, load_runtime_modules=None):
    """Execute forecast entry Part 1: bootstrap, strict Git authority, deployment, and env_before."""

    # 1. Bootstrap under -I -S -B: derive checkout, enforce DECISIONS-33 before sys.path append.
    def _bootstrap():
        if not (
            sys.flags.isolated == 1
            and sys.flags.no_site == 1
            and sys.flags.dont_write_bytecode == 1
        ):
            raise ValueError("Formal forecast requires python -I -S -B")
        checkout = _derive_checkout(entry_file)
        default_sys_path = list(sys.path)
        if checkout in default_sys_path:
            raise ValueError("Checkout root must not appear in default sys.path before bootstrap")
        reject_validation_shadowing(checkout)
        sys.path.append(checkout)
        from validation import v03_approvals, v03_artifacts

        if not v03_artifacts.private_path(checkout):
            raise ValueError("Checkout path is not written canonically")
        _verify_real_directory(checkout)
        v03_approvals.read_checkout_file(checkout, _ENTRY_RELATIVE_PATH)
        actual_stdlib = _actual_standard_library()
        v03_approvals.require_standard_zip(default_sys_path, actual_stdlib[0])
        _require_pre_auth_isolation(checkout, sys.modules)
        return checkout, default_sys_path, actual_stdlib, v03_approvals

    checkout, default_sys_path, actual_stdlib, v03_approvals = _step("bootstrap", _bootstrap)

    # 2. Strict Git authority verification (before touching deployment or any third-party module).
    def _read_auth():
        _require_pre_auth_isolation(checkout, sys.modules)
        authority = v03_approvals.read_authority(
            checkout,
            "forecast",
            reader=lambda history, tag_object, revision: _collect_forecast_tag_inputs(
                history, tag_object, revision, checkout
            ),
        )
        if type(authority) is not v03_approvals.Authority:
            raise ValueError("Formal forecast requires a stage authority")
        if authority.head != authority.revision or authority.status != b"":
            raise ValueError("Formal forecast requires a clean checkout at the tagged revision")
        _require_pre_auth_isolation(checkout, sys.modules)
        return authority

    authority = _step("authority", _read_auth)

    # 3. Private forecast deployment verification (fixed filename, SHA match before using paths).
    deployment = _step(
        "deployment",
        lambda: v03_approvals.load_deployment(
            deployment_path, "forecast", authority.deployment_sha256, checkout
        ),
    )

    # 4. Pre-marker toolchain, cross-bindings, full import_paths, wheel verification, and 1st observation.
    def _verify_env_before():
        from validation import v03_score_code, v03_toolchain

        expectation = v03_toolchain.load_expectation(authority.expectation)
        matrix_record, _ = authority.authorizations["matrix"]
        fit_expectation = verify_forecast_fit_cross_bindings(
            expectation,
            authority.extra["fit_environment_raw"],
            matrix_record["environment_expectation"]["sha256"],
        )
        toolchain = v03_toolchain.load_private_binding(
            deployment["toolchain"],
            expectation,
            expected_checkout=checkout,
            expected_revision=authority.revision,
        )
        # Complete all zero-I/O interpreter, startup, stdlib, and full import_paths checks
        # BEFORE opening any wheel or mutating sys.path.
        v03_toolchain.require_approved_x86_64_interpreter()
        v03_toolchain.verify_startup(
            sys.flags,
            os.environ,
            toolchain.environment,
            list(toolchain.import_paths),
            list(toolchain.import_paths),
        )
        v03_toolchain.verify_standard_library_roots(
            {"roots": list(toolchain.standard_library)}, actual_stdlib
        )
        wheel_roots = [toolchain.core["root"], *(str(pin.root) for pin in toolchain.wheels)]
        v03_toolchain.verify_import_paths(
            list(toolchain.import_paths),
            default_sys_path,
            wheel_roots,
            checkout,
            actual_stdlib,
            label="Forecast",
        )
        tag_blobs = authority.extra["tag_blobs"]
        allowed_source_paths = set(v03_score_code.SCORE_CODE)
        reviewed_rows = [
            {"module": mod, "path": rel, "sha256": digest}
            for mod, rel, digest in toolchain.reviewed_sources
        ]
        v03_toolchain.verify_reviewed_sources(
            reviewed_rows, checkout, tag_blobs, allowed_source_paths
        )

        wheel_sha = authority.identity["build"]["wheel_sha256"]
        # Verify all wheels (archives, tags, unpacked trees, forbidden packages, core tag blobs)
        # BEFORE modifying sys.path or importing any wheel module.
        v03_toolchain.verify_toolchain_wheels(
            toolchain, expected_core_wheel_sha256=wheel_sha, tag_blobs=tag_blobs
        )
        v03_toolchain.verify_bootstrap_typing_refs(_STDLIB_TYPING_REFS)

        # Configure exact approved sys.path and load approved wheel modules.
        sys.path[:] = list(toolchain.import_paths)
        loader = (
            _default_load_runtime_modules if load_runtime_modules is None else load_runtime_modules
        )
        loaded_core, runtime_assemblers = loader(toolchain, authority.revision)

        tool_outputs = []

        def observe_boundary():
            if list(sys.path) != list(toolchain.import_paths):
                raise ValueError("Runtime sys.path differs from approved forecast import_paths")
            v03_approvals.require_standard_zip(sys.path, actual_stdlib[0])
            runtime = SimpleNamespace(
                flags=sys.flags,
                environment=dict(os.environ),
                import_paths=list(sys.path),
                modules=sys.modules,
                implementation=platform.python_implementation().lower(),
                version=platform.python_version(),
                executable=sys.executable,
                standard_library=list(_actual_standard_library()),
                assemblers=runtime_assemblers,
            )
            return v03_toolchain.observe_boundary(
                expectation,
                toolchain,
                runtime,
                expected_core_wheel_sha256=wheel_sha,
                tag_blobs=tag_blobs,
                allowed_source_paths=allowed_source_paths,
                entry_relative_path=_ENTRY_RELATIVE_PATH,
                expected_typing_refs=_STDLIB_TYPING_REFS,
                tool_outputs=tool_outputs,
            )

        before_stamps, core_sha256 = observe_boundary()
        if core_sha256 != wheel_sha:
            raise ValueError("Observed core wheel SHA-256 differs from approved build identity")
        return PreparedForecast(
            checkout=checkout,
            default_sys_path=tuple(default_sys_path),
            actual_stdlib=tuple(actual_stdlib),
            authority=authority,
            deployment=deployment,
            expectation=expectation,
            fit_expectation=fit_expectation,
            toolchain=toolchain,
            loaded_core=loaded_core,
            core_sha256=core_sha256,
            before_stamps=before_stamps,
            observe_boundary=observe_boundary,
            tool_outputs=tool_outputs,
        )

    return _step("environment_before", _verify_env_before)


@dataclass(frozen=True)
class ForecastPrerequisites:
    """Verified pre-marker metadata (zero AOT case files and zero fit bundle bodies opened)."""

    release: dict
    inputs: dict
    score_code_commit: str
    profiles_raw: dict
    profiles_parsed: dict
    aot_root: str
    fit_index: dict
    fit_marker: dict
    stage2_receipt: dict


def _is_valid_aot_basename(name):
    """Exact AOT case basename accepted by v03_artifacts.read_regular (DECISIONS-37 item 3)."""
    from validation.v03_artifacts import file_name as _file_name

    return _file_name(name)


def verify_aot_input_root(aot_root_path):
    """Verify the bound AOT input root is a canonical real directory without opening any AOT file."""
    _verify_real_directory(aot_root_path)
    return aot_root_path


def parse_forecast_tagged_inputs(authority):
    """Validate tagged release, manifests, AOT audit metadata index, score approval, and profiles.

    Reads only bytes already authenticated in authority.extra; never opens external AOT case files.
    """
    from validation.v03_artifacts import strict_json as _strict_json

    extra = authority.extra
    pred_record = authority.record

    release_raw = extra["release_raw"]
    if hashlib.sha256(release_raw).hexdigest() != pred_record["release_sha256"]:
        raise ValueError("Manifest release digest differs from prediction authorization")
    release = _strict_json(release_raw)
    if type(release) is not dict or release.get("status") != "released":
        raise ValueError("Manifest release status mismatch")
    release_inputs = release.get("inputs")
    if type(release_inputs) is not dict or set(release_inputs) != _FORECAST_INPUT_KEYS:
        raise ValueError("Manifest release inputs are incomplete")
    capture_profiles = release.get("capture_profiles")
    if type(capture_profiles) is not dict or set(capture_profiles) != set(_FORECAST_DEVICES):
        raise ValueError("Manifest release capture_profiles are incomplete")

    parsed_inputs = {}
    for key in ("gemm", "attention", "aot", "history"):
        raw = extra["input_blobs"][key]
        if hashlib.sha256(raw).hexdigest() != release_inputs[key]:
            raise ValueError(f"Tagged {key} input digest differs from release")
        parsed = _strict_json(raw)
        if type(parsed) is not dict:
            raise ValueError(f"Tagged {key} input must be a JSON object")
        parsed_inputs[key] = parsed

    aot = parsed_inputs["aot"]
    if aot.get("history_sha256") != release_inputs["history"] or aot.get("manifests") != {
        family: release_inputs[family] for family in _FORECAST_FAMILIES
    }:
        raise ValueError("Tagged AOT audit differs from release inputs")

    cohorts = aot.get("cohorts")
    expected_cohorts = {
        f"{device}-{family}" for device in _FORECAST_DEVICES for family in _FORECAST_FAMILIES
    }
    if type(cohorts) is not dict or set(cohorts) != expected_cohorts:
        raise ValueError("Tagged AOT audit cohort coverage is incomplete")
    for device in _FORECAST_DEVICES:
        for family in _FORECAST_FAMILIES:
            cohort_name = f"{device}-{family}"
            manifest_devices = parsed_inputs[family].get("devices")
            if type(manifest_devices) is not dict or device not in manifest_devices:
                raise ValueError(f"Manifest {family} is missing device {device}")
            manifest_cases = manifest_devices[device].get("cases")
            if type(manifest_cases) is not list:
                raise ValueError(f"Manifest {cohort_name} cases must be a list")
            cohort_entry = cohorts[cohort_name]
            cohort_cases = cohort_entry.get("cases") if type(cohort_entry) is dict else None
            if type(cohort_cases) is not dict:
                raise ValueError(f"AOT audit {cohort_name} cases must be a JSON object")
            for case in manifest_cases:
                case_id = case.get("case_id") if type(case) is dict else None
                if type(case_id) is not str or case_id not in cohort_cases:
                    raise ValueError(f"AOT audit {cohort_name} is missing manifest case")
                row = cohort_cases[case_id]
                if type(row) is not dict:
                    raise ValueError(f"AOT audit entry for {cohort_name}/{case_id} is invalid")
                aot_file = row.get("aot_file")
                aot_sha = row.get("aot_sha256")
                if (
                    not _is_valid_aot_basename(aot_file)
                    or type(aot_sha) is not str
                    or _DIGEST_RE.fullmatch(aot_sha) is None
                ):
                    raise ValueError(
                        f"AOT audit entry for {cohort_name}/{case_id} has invalid filename or digest"
                    )

    score_raw = extra["score_approval_raw"]
    if hashlib.sha256(score_raw).hexdigest() != pred_record["score_approval_sha256"]:
        raise ValueError("Score approval digest differs from prediction authorization")
    score_approval = _strict_json(score_raw)
    if type(score_approval) is not dict:
        raise ValueError("Score approval must be a JSON object")
    score_code_commit = score_approval.get("score_code_commit")
    if (
        type(score_code_commit) is not str
        or _COMMIT_RE.fullmatch(score_code_commit) is None
        or score_code_commit != extra["verified_score_commit"]
        or score_approval.get("profiles") != authority.identity["profiles"]
    ):
        raise ValueError("Score approval lacks a valid bound score_code_commit or profiles")

    profiles_raw = {}
    profiles_parsed = {}
    for device, target_arch in _FORECAST_DEVICES.items():
        raw = extra["profile_blobs"][device]
        expected_sha = authority.identity["profiles"][device]["sha256"]
        if hashlib.sha256(raw).hexdigest() != expected_sha:
            raise ValueError(f"{device}: tagged prediction profile digest differs from identity")
        parsed = _strict_json(raw)
        if type(parsed) is not dict:
            raise ValueError(f"{device}: tagged prediction profile must be a JSON object")
        prof_identity = parsed.get("identity")
        if type(prof_identity) is not dict or prof_identity.get("arch") != target_arch:
            raise ValueError(f"{device}: tagged prediction profile arch differs from target")
        profiles_raw[device] = raw
        profiles_parsed[device] = parsed

    return release, parsed_inputs, score_code_commit, profiles_raw, profiles_parsed


def verify_fit_index_prerequisites(public_root, authority):
    """Verify upstream fit index, fit marker, and Stage 2 PASS receipt BEFORE marking.

    Reads ONLY v03-fit-run.json, .v03-fit-<sha>.started.json, and v03-fit-stage2-receipt.json.
    Never opens v03-fit-bundle.json or v03-fit-environment-receipt.json before the forecast marker.
    """
    from validation import v03_approvals, v03_fits
    from validation.v03_artifacts import read_canonical as _read_canonical
    from validation.v03_artifacts import read_regular as _read_regular

    pred_record = authority.record
    fit_record, fit_auth_ref = authority.authorizations["fit"]
    identity = authority.identity

    fit_run_ref = pred_record["fit_run"]
    if fit_run_ref["path"] != "v03-fit-run.json":
        raise ValueError("Fit run reference path differs from v03-fit-run.json")
    public_root.recheck()
    index_raw, _ = _read_regular(public_root.descriptor, "v03-fit-run.json")
    if hashlib.sha256(index_raw).hexdigest() != fit_run_ref["sha256"]:
        raise ValueError("Fit completion index digest differs from prediction authorization")
    fit_index = _read_canonical(index_raw)
    if type(fit_index) is not dict or set(fit_index) != set(v03_approvals.INDEX_KEYS):
        raise ValueError("Fit completion index has unexpected keys")
    if fit_index["status"] != "complete" or fit_index["stage"] != "fit":
        raise ValueError("Fit completion index status or stage mismatch")
    v03_approvals.require_stage_timestamp(fit_index["timestamp_utc"], "Fit completion index")
    if (
        fit_index["identity"] != identity
        or fit_index["authorization"] != fit_auth_ref
        or fit_index["deployment_sha256"] != fit_record["deployment_sha256"]
    ):
        raise ValueError("Fit completion index differs from bound fit authorization or identity")

    fit_marker_name = v03_approvals.marker_name("fit", fit_auth_ref["sha256"])
    expected_names = sorted((fit_marker_name, *v03_approvals.STAGE_OUTPUTS["fit"]))
    artifacts = fit_index["artifacts"]
    if (
        type(artifacts) is not list
        or any(
            type(ref) is not dict
            or set(ref) != {"path", "sha256"}
            or type(ref["path"]) is not str
            or type(ref["sha256"]) is not str
            or _DIGEST_RE.fullmatch(ref["sha256"]) is None
            for ref in artifacts
        )
        or [ref["path"] for ref in artifacts] != expected_names
    ):
        raise ValueError("Fit completion index artifacts differ from registered fit outputs")
    by_path = {ref["path"]: ref for ref in artifacts}

    if pred_record["fits"] != by_path[v03_fits.FIT_BUNDLE_NAME]:
        raise ValueError("Fit completion index bundle reference differs from prediction authority")

    marker_raw, _ = _read_regular(public_root.descriptor, fit_marker_name)
    if hashlib.sha256(marker_raw).hexdigest() != by_path[fit_marker_name]["sha256"]:
        raise ValueError("Fit attempt marker digest differs from fit completion index")
    fit_marker = _read_canonical(marker_raw)
    marker_keys = {
        "status",
        "stage",
        "timestamp_utc",
        "identity",
        "deployment_sha256",
        "authorization",
    }
    if type(fit_marker) is not dict or set(fit_marker) != marker_keys:
        raise ValueError("Fit attempt marker has unexpected keys")
    if fit_marker["status"] != "started" or fit_marker["stage"] != "fit":
        raise ValueError("Fit attempt marker status or stage mismatch")
    v03_approvals.require_stage_timestamp(fit_marker["timestamp_utc"], "Fit attempt marker")
    if (
        fit_marker["identity"] != identity
        or fit_marker["authorization"] != fit_auth_ref
        or fit_marker["deployment_sha256"] != fit_record["deployment_sha256"]
    ):
        raise ValueError("Fit attempt marker differs from fit completion index")

    fit_env_ref = by_path[v03_fits.FIT_ENVIRONMENT_RECEIPT_NAME]
    stage2_receipt = v03_fits.verify_stage2_receipt(public_root.descriptor, authority, fit_env_ref)
    return fit_index, fit_marker, stage2_receipt


def reserve_forecast_marker_with_prerequisites(prepared, public_root, evidence_root):
    """Run all pre-marker control checks (without reading AOT/fit bodies), then reserve marker."""
    from validation import v03_approvals

    def _verify_prereqs():
        public_root.recheck()
        evidence_root.recheck()
        aot_root = verify_aot_input_root(prepared.deployment["input_roots"]["aot"]["path"])
        release, parsed_inputs, score_code_commit, profiles_raw, profiles_parsed = (
            parse_forecast_tagged_inputs(prepared.authority)
        )
        fit_index, fit_marker, stage2_receipt = verify_fit_index_prerequisites(
            public_root, prepared.authority
        )
        return ForecastPrerequisites(
            release=release,
            inputs=parsed_inputs,
            score_code_commit=score_code_commit,
            profiles_raw=profiles_raw,
            profiles_parsed=profiles_parsed,
            aot_root=aot_root,
            fit_index=fit_index,
            fit_marker=fit_marker,
            stage2_receipt=stage2_receipt,
        )

    prereqs = _step("prerequisites", _verify_prereqs)
    marker = _step(
        "marker",
        lambda: v03_approvals.reserve_marker(
            public_root,
            "forecast",
            prepared.authority.identity,
            prepared.authority.deployment_sha256,
            prepared.authority.authorization,
        ),
    )
    return prereqs, marker


def _verify_ir_store_fd(root_fd, official_ir):
    """Verify ir/<sha256>.json inside an open public_output root descriptor using read_regular."""
    from validation.v03_artifacts import Releases as _Releases
    from validation.v03_artifacts import read_regular as _read_regular

    indexed = {
        binding["sha256"]
        for cases in official_ir.values()
        for bindings in cases.values()
        for binding in bindings.values()
        if binding["status"] == "ok"
    }
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with _Releases(lambda: ValueError("IR directory could not be closed")) as held:
        directory = held.acquire(os.open, IR_DIRECTORY, dir_flags, dir_fd=root_fd)
        if set(os.listdir(directory)) != {f"{digest}.json" for digest in indexed}:
            raise ValueError("Stored IR files differ from the official archive index")
        for digest in sorted(indexed):
            raw, _ = _read_regular(directory, f"{digest}.json")
            if hashlib.sha256(raw).hexdigest() != digest or not _canonical_object(raw):
                raise ValueError(f"Stored official IR differs from its digest: {digest}")


def _publish_ir_store_exclusive(root_fd, bodies, official_ir):
    """Create a fresh ir/ directory inside root_fd, write each IR exclusively via Releases, and verify."""
    from validation.v03_artifacts import PublicationInterrupted as _PublicationInterrupted
    from validation.v03_artifacts import Releases as _Releases

    for digest, raw in bodies.items():
        if type(digest) is not str or _DIGEST_RE.fullmatch(digest) is None:
            raise ValueError("Official IR digest is invalid")
        if hashlib.sha256(raw).hexdigest() != digest or not _canonical_object(raw):
            raise ValueError("Official IR is not a canonical object with its archived SHA-256")
    # Never reuse a pre-existing ir/ directory from any earlier attempt (SCHEMAS-v10 §9).
    os.mkdir(IR_DIRECTORY, 0o700, dir_fd=root_fd)
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with _Releases(_PublicationInterrupted) as held:
        directory = held.acquire(os.open, IR_DIRECTORY, dir_flags, dir_fd=root_fd)
        for digest, raw in sorted(bodies.items()):
            _write_ir_exclusive(directory, f"{digest}.json", raw)
        os.fsync(directory)
    os.fsync(root_fd)
    _verify_ir_store_fd(root_fd, official_ir)


def load_frontend_errors():
    """Return the exact registered 4-tuple of per-config frozen-frontend exceptions.

    Does not include OutOfResources (absent from registered sources) or OSError/FileNotFoundError
    (toolchain failures abort the run at run level). Must only be called post-authorization.
    """
    import triton
    from triton.runtime.errors import PTXASError

    return (triton.CompilationError, PTXASError, ValueError, RuntimeError)


def read_bound_aot_case(aot_root, inputs, device, family, case):
    """Post-marker safe no-follow read of one AOT case file, then unchanged v03_plan.aot_case."""
    from validation.v03_artifacts import Releases as _Releases
    from validation.v03_artifacts import open_directory as _open_directory
    from validation.v03_artifacts import read_regular as _read_regular
    from validation.v03_artifacts import strict_json as _strict_json
    from validation.v03_plan import aot_case as _aot_case

    row = inputs["aot"]["cohorts"][f"{device}-{family}"]["cases"][case["case_id"]]
    aot_file = row["aot_file"]
    aot_sha = row["aot_sha256"]
    if (
        not _is_valid_aot_basename(aot_file)
        or type(aot_sha) is not str
        or _DIGEST_RE.fullmatch(aot_sha) is None
    ):
        raise ValueError("Invalid bound AOT case filename or digest")
    with _Releases(lambda: ValueError("AOT input directory could not be closed")) as held:
        directory = held.acquire(_open_directory, aot_root)
        raw, _ = _read_regular(directory, aot_file)
    if hashlib.sha256(raw).hexdigest() != aot_sha:
        raise ValueError("AOT case file digest differs from the bound AOT audit")
    parsed = _strict_json(raw)
    if type(parsed) is not dict:
        raise ValueError("AOT case file must be a JSON object")
    loaded = _aot_case(Path(aot_root), inputs, device, family, case)
    return loaded["configs"]


def load_post_marker_fits(public_root, prepared, prereqs):
    """Post-marker single-read verification and in-memory loading of fit coefficients."""
    from validation import v03_approvals, v03_fits, v03_predict

    public_root.recheck()
    fit_run, _bundle_doc, stage2 = v03_fits.verify_fit_prerequisites(
        public_root.descriptor,
        prepared.authority,
        lambda stage, expected_sha: v03_approvals.read_run(public_root, stage, expected_sha),
    )
    if fit_run.index != prereqs.fit_index or stage2 != prereqs.stage2_receipt:
        raise ValueError("Fit run or Stage 2 receipt changed after marker reservation")
    return v03_predict.load_prediction_fits(
        fit_run.outputs[v03_fits.FIT_BUNDLE_NAME],
        prepared.authority.identity,
        prepared.authority.record["fits"]["sha256"],
    )


def execute_and_publish_forecast(
    prepared,
    prereqs,
    public_root,
    marker,
    *,
    predict_case_fn=None,
):
    """Execute post-marker fit/AOT reads, prediction, second boundary check, validation, and publish."""
    from validation import v03_approvals, v03_archives, v03_artifacts, v03_predict, v03_toolchain

    authority = prepared.authority

    def _compute():
        fits = load_post_marker_fits(public_root, prepared, prereqs)
        formal_three_field_build = v03_toolchain.formal_build(
            prepared.loaded_core.build_info(), authority.revision
        )
        archive_identity_input = {
            "revision": authority.revision,
            "tag_object": authority.tag_object,
            "build": formal_three_field_build,
            "score_code_commit": prereqs.score_code_commit,
            "profiles": authority.identity["profiles"],
            "fits": authority.record["fits"],
            "inputs": prereqs.release["inputs"],
        }

        def _read_aot(device, family, case):
            return _step(
                "aot_input",
                lambda: read_bound_aot_case(prereqs.aot_root, prereqs.inputs, device, family, case),
            )

        if predict_case_fn is None:
            frontend_errors = load_frontend_errors()

            def _predict_case(device, family, case, configs, captured, base_profile, variants):
                return v03_predict.predict_registered_case(
                    device,
                    family,
                    case,
                    configs,
                    captured,
                    prepared.loaded_core,
                    formal_three_field_build,
                    base_profile,
                    fits[family],
                    variants,
                    frontend_errors,
                )
        else:
            _predict_case = predict_case_fn

        boundary_calls = {"count": 0}
        expected_before = (prepared.before_stamps, prepared.core_sha256)

        def _observe_after():
            after_stamps, after_core_sha = prepared.observe_boundary()
            if after_core_sha != prepared.core_sha256:
                raise ValueError("Observed core wheel SHA-256 changed during forecast execution")
            v03_toolchain.require_unchanged_toolchain(prepared.before_stamps, after_stamps)
            return (after_stamps, after_core_sha)

        def _observe_for_bundle():
            boundary_calls["count"] += 1
            if boundary_calls["count"] == 1:
                return expected_before
            return _step("toolchain_after", _observe_after)

        archives, coverage, bodies = v03_predict.assemble_forecast_bundle(
            archive_identity_input,
            prereqs.inputs,
            _read_aot,
            _predict_case,
            prereqs.profiles_raw,
            _observe_for_bundle,
        )
        if boundary_calls["count"] != 2:
            raise ForecastRuleError("toolchain_after")
        return formal_three_field_build, archives, coverage, bodies

    formal_three_field_build, archives, coverage, bodies = _step("forecast_compute", _compute)

    def _validate_archives():
        receipt_identity = {
            "revision": authority.revision,
            "tag_object": authority.tag_object,
            "build": formal_three_field_build,
        }
        receipt = v03_toolchain.toolchain_receipt(
            authority.expectation,
            authority.deployment_sha256,
            authority.authorization["sha256"],
            receipt_identity,
            prepared.core_sha256,
        )
        v03_toolchain.verify_receipt(
            receipt,
            authority.expectation,
            receipt_identity,
            expected_authorization_sha256=authority.authorization["sha256"],
            expected_deployment_sha256=authority.deployment_sha256,
            expected_core_wheel_sha256=prepared.core_sha256,
        )
        freeze_meta = {
            "revision": authority.revision,
            "tag_object": authority.tag_object,
            "build": formal_three_field_build,
            "score_code_commit": prereqs.score_code_commit,
            "profiles": authority.identity["profiles"],
            "fits": authority.record["fits"],
            "forecast_coverage": coverage,
        }
        v03_archives.verify_archive_bundle(
            archives,
            freeze_meta,
            prereqs.inputs,
            prereqs.release["inputs"],
            {"ldmatrix"},
        )
        indexed_ir = {
            binding["sha256"]
            for cases in archives["official"]["ir"].values()
            for bindings in cases.values()
            for binding in bindings.values()
            if binding["status"] == "ok"
        }
        if set(bodies) != indexed_ir:
            raise ValueError("Official IR bodies differ from the official archive index")
        for digest, raw in bodies.items():
            if hashlib.sha256(raw).hexdigest() != digest or not _canonical_object(raw):
                raise ValueError("Official IR body is not canonical JSON matching its digest")
        fixed_outputs = (
            ("v03-predictions.json", v03_artifacts.canonical_json(archives["official"])),
            ("v03-sensitivity.json", v03_artifacts.canonical_json(archives["sensitivity"])),
            (
                "v03-ldmatrix-control.json",
                v03_artifacts.canonical_json(archives["control/ldmatrix"]),
            ),
            ("v03-prediction-toolchain-receipt.json", v03_artifacts.canonical_json(receipt)),
        )
        expected_outputs = {}
        for name, raw in fixed_outputs:
            v03_artifacts.read_canonical(raw)
            expected_outputs[name] = hashlib.sha256(raw).hexdigest()
        return receipt, fixed_outputs, expected_outputs

    receipt, fixed_outputs, expected_outputs = _step("archive_validation", _validate_archives)

    def _publish():
        public_root.recheck()
        _publish_ir_store_exclusive(public_root.descriptor, bodies, archives["official"]["ir"])
        for name, raw in fixed_outputs:
            public_root.recheck()
            v03_artifacts.publish_exclusive(public_root.descriptor, name, raw)
        index_ref = v03_approvals.publish_index(public_root, "forecast", marker, expected_outputs)
        return index_ref

    index_ref = _step("publication", _publish)
    return {
        "marker": marker,
        "index": index_ref,
        "receipt": receipt,
        "coverage": coverage,
    }


def build_private_failure_record(prepared, marker, error):
    """Build the SCHEMAS-v10 §9 / DECISIONS-35 item 3 private failure diagnostic record."""
    if isinstance(error, ForecastRuleError) and error.rule in FORECAST_POST_MARKER_RULES:
        rule = error.rule
    else:
        rule = "unexpected"

    if isinstance(error, ForecastRuleError) and error.original_type is not None:
        exception_type = str(error.original_type)
        message = "" if error.original_message is None else str(error.original_message)
        tb_text = "" if error.original_traceback is None else str(error.original_traceback)
    else:
        exception_type = _exception_type_name(error)
        message = str(error)
        tb_text = "".join(traceback.format_exception(type(error), error, error.__traceback__))

    tool_output = [
        {"tool": str(row["tool"]), "output_base64": str(row["output_base64"])}
        for row in prepared.tool_outputs
    ]
    return {
        "stage": "forecast",
        "identity": prepared.authority.identity,
        "authorization_sha256": prepared.authority.authorization["sha256"],
        "marker_sha256": marker["sha256"],
        "rule": rule,
        "exception_type": exception_type,
        "message": message,
        "traceback": tb_text,
        "tool_output": tool_output,
    }


def persist_private_failure_evidence(evidence_root, prepared, marker, error):
    """Attempt one exclusive write of v03-forecast-failure-private.json in private_evidence_root."""
    from validation import v03_artifacts

    record = build_private_failure_record(prepared, marker, error)
    raw = v03_artifacts.canonical_json(record)
    v03_artifacts.read_canonical(raw)
    evidence_root.recheck()
    v03_artifacts.publish_exclusive(evidence_root.descriptor, PRIVATE_FAILURE_FILENAME, raw)
    return {"path": PRIVATE_FAILURE_FILENAME, "sha256": hashlib.sha256(raw).hexdigest()}


def run_formal_forecast(
    deployment_path,
    *,
    entry_file=__file__,
    load_runtime_modules=None,
    predict_case_fn=None,
):
    """Formal forecast entry runner: bootstrap, auth, env_before, prereqs, marker, compute, publish."""
    prepared = prepare_formal_forecast(
        deployment_path,
        entry_file=entry_file,
        load_runtime_modules=load_runtime_modules,
    )
    from validation import v03_approvals, v03_artifacts

    with v03_artifacts.Releases(lambda: ForecastRuleError("cleanup")) as held:
        public_root = _step(
            "prerequisites",
            lambda: v03_approvals.open_root(prepared.deployment["output_root"], "public_output"),
        )
        held.hold("public_output", public_root.close)
        evidence_root = _step(
            "prerequisites",
            lambda: v03_approvals.open_root(
                prepared.deployment["private_evidence_root"], "private_evidence"
            ),
        )
        held.hold("private_evidence", evidence_root.close)

        prereqs, marker = reserve_forecast_marker_with_prerequisites(
            prepared, public_root, evidence_root
        )
        try:
            return execute_and_publish_forecast(
                prepared,
                prereqs,
                public_root,
                marker,
                predict_case_fn=predict_case_fn,
            )
        except BaseException as primary:
            try:
                persist_private_failure_evidence(evidence_root, prepared, marker, primary)
            except KeyboardInterrupt as interrupt:
                # DECISIONS-39 & DECISIONS-36A item 3: raise the second interrupt chained from primary.
                raise interrupt from primary
            except BaseException:
                # DECISIONS-39 item 1: any failure while writing evidence (including SystemExit)
                # is swallowed so the first error is preserved and re-raised unchanged.
                pass
            if isinstance(primary, (KeyboardInterrupt, SystemExit, ForecastRuleError)):
                raise
            raise ForecastRuleError("unexpected") from None


_PUBLIC_STDERR_FD = None


def _write_public_stderr(message):
    """Write one fixed public diagnostic line to the saved original stderr fd (or sys.stderr)."""
    raw = message.encode("utf-8")
    if _PUBLIC_STDERR_FD is not None:
        view = memoryview(raw)
        while view:
            view = view[os.write(_PUBLIC_STDERR_FD, view) :]
        return
    sys.stderr.write(message)
    sys.stderr.flush()


def _install_output_boundary():
    """DECISIONS-36 item 4 & DECISIONS-36A item 1: save stderr >= 3 via F_DUPFD_CLOEXEC, redirect fd 1/2 to devnull."""
    global _PUBLIC_STDERR_FD
    if _PUBLIC_STDERR_FD is not None:
        return
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            try:
                stream.flush()
            except Exception:
                pass
    saved = fcntl.fcntl(2, fcntl.F_DUPFD_CLOEXEC, 3)
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            if devnull != 1:
                os.dup2(devnull, 1)
            if devnull != 2:
                os.dup2(devnull, 2)
        finally:
            if devnull not in (1, 2):
                os.close(devnull)
    except BaseException:
        os.close(saved)
        raise
    _PUBLIC_STDERR_FD = saved


class _OnceStoreAction(argparse.Action):
    """DECISIONS-36 item 3: accept each CLI option at most once; reject repeats as usage."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            raise ForecastRuleError("usage")
        setattr(namespace, self.dest, values)


class _SilentArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that never writes usage, program name, or details to stdout/stderr."""

    def error(self, message):
        raise ForecastRuleError("usage")

    def exit(self, status=0, message=None):
        raise ForecastRuleError("usage")

    def print_usage(self, file=None):
        pass

    def print_help(self, file=None):
        pass


def main(argv=None):
    """CLI entry point: restores default SIGINT, redirects fd 1/2 to /dev/null, writes fixed stderr."""
    signal.signal(signal.SIGINT, signal.default_int_handler)
    _install_output_boundary()
    parser = _SilentArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--deployment", required=True, action=_OnceStoreAction, default=None)
    try:
        args = parser.parse_args(argv)
    except ForecastRuleError as error:
        _write_public_stderr(f"{error}\n")
        return 2
    except (Exception, SystemExit):
        _write_public_stderr("Formal forecast failed: usage\n")
        return 2

    try:
        run_formal_forecast(args.deployment, entry_file=__file__)
    except ForecastRuleError as error:
        _write_public_stderr(f"{error}\n")
        return 1
    except (Exception, SystemExit):
        _write_public_stderr("Formal forecast failed: unexpected\n")
        return 1
    except KeyboardInterrupt:
        _write_public_stderr("Formal forecast failed: interrupted\n")
        return 130
    except BaseException:
        _write_public_stderr("Formal forecast failed: interrupted\n")
        return 1
    return 0


if __name__ == "__main__":
    try:
        _exit_code = main()
    except KeyboardInterrupt:
        _write_public_stderr("Formal forecast failed: interrupted\n")
        _exit_code = 130
    except SystemExit:
        _write_public_stderr("Formal forecast failed: unexpected\n")
        _exit_code = 1
    except BaseException:
        _write_public_stderr("Formal forecast failed: interrupted\n")
        _exit_code = 1
    raise SystemExit(_exit_code)
