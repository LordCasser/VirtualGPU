"""Parametrized synthetic and temporary-repository tests for SCHEMAS-v10 checker Part 1 (r4).

Covers all SCHEMAS-v10 §§1, 2, 4, 5, 6, 8, 10, 12, DECISIONS-11/11A, and DECISIONS-16
A1/A2/B1-B9/N1-N6 requirements, including all 22 counterexamples from review 16.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import copy
import errno
import hashlib
import inspect
import json
import os
import platform
import selectors
import shutil
import signal
import subprocess
import sys
import textwrap
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from validation import v03_check_fit as entry
from validation import v03_fit_checker as checker

REPO_ROOT = Path(__file__).resolve().parents[2]


def _rmtree_force(path: Path) -> None:
    def _onexc(func, p: str, _exc: BaseException) -> None:
        try:
            os.chmod(os.path.dirname(p), 0o700)
        except OSError:
            pass
        try:
            os.chmod(p, 0o700)
        except OSError:
            pass
        func(p)

    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        shutil.rmtree(path, onexc=_onexc)


@pytest.fixture(autouse=True)
def _cleanup_test_tmp_path(request: pytest.FixtureRequest):
    tp: Path | None = (
        request.getfixturevalue("tmp_path") if "tmp_path" in request.fixturenames else None
    )
    yield
    if tp is not None and tp.is_dir():
        for child in list(tp.iterdir()):
            _rmtree_force(child)


def _spec_env_libraries(libm_sha: str | None = None, **extra: object) -> dict[str, object]:
    out: dict[str, object] = {
        "libm": NO_SYMLINK_PROBE["libm_sha256"] if libm_sha is None else libm_sha,
        "numpy_core": {
            "distribution": "numpy",
            "member": "numpy/_core/_multiarray_umath.cpython-312-x86_64-linux-gnu.so",
            "sha256": "3" * 64,
        },
        "numpy_linalg": {
            "distribution": "numpy",
            "member": "numpy/linalg/_umath_linalg.cpython-312-x86_64-linux-gnu.so",
            "sha256": "4" * 64,
        },
        "openblas": {
            "distribution": "numpy",
            "member": "numpy.libs/libscipy_openblas64_.so",
            "sha256": "5" * 64,
        },
    }
    out.update(extra)
    return out


def _spec_dep_libraries(libm_path: str | None = None, **extra: str) -> dict[str, str]:
    out: dict[str, str] = {
        "libm": NO_SYMLINK_PROBE["libm"] if libm_path is None else libm_path,
        "numpy_core": "/tmp/np_root/numpy/_core/_multiarray_umath.cpython-312-x86_64-linux-gnu.so",
        "numpy_linalg": "/tmp/np_root/numpy/linalg/_umath_linalg.cpython-312-x86_64-linux-gnu.so",
        "openblas": "/tmp/np_root/numpy.libs/libscipy_openblas64_.so",
    }
    out.update(extra)
    return out


REAL_GIT = "/usr/bin/git"
REAL_GIT_SHA256 = hashlib.sha256(Path(REAL_GIT).read_bytes()).hexdigest()
NO_SYMLINK_PYTHON = os.path.realpath(sys.executable)
NO_SYMLINK_PYTHON_SHA256 = hashlib.sha256(Path(NO_SYMLINK_PYTHON).read_bytes()).hexdigest()

# Independent specification constants (never derived from entry.* under test; DECISIONS-20 §6)
SPEC_GIT_CONFIG_BYTES = (
    "[core]\n"
    "\trepositoryformatversion = 0\n"
    "\tfilemode = true\n"
    "\tbare = false\n"
    "\tlogallrefupdates = true\n"
    '[remote "origin"]\n'
    "\turl = https://github.com/VirtualGPU/VirtualGPU.git\n"
    "\tfetch = +refs/heads/*:refs/remotes/origin/*\n"
    '[branch "main"]\n'
    "\tremote = origin\n"
    "\tmerge = refs/heads/main\n"
).encode("ascii")
SPEC_LOCAL_MAIN_PIN_REF = "refs/remotes/origin/main"
SPEC_V03_TAG_REF = "refs/tags/v0.3-final-2"
SPEC_K15_V02_TAG_REF = "refs/tags/v0.2-final"
SPEC_K15_V02_TAG_OBJECT = "ea2ced7e13023f528b859e7ad8860f9373d773e8"
SPEC_K15_V02_TAG_COMMIT = "e70824b9c3ea5d6818a5bef306ee21c9e5d2d74a"
SPEC_K15_FREEZE_AMENDMENT_BLOB = "f655ed69fc8b01d42d1e1b02773b55a33ca76b74"
SPEC_K15_FREEZE_AMENDMENT_INTRO = "6d007ac5074c79e7bdf8b6ee1e988867d38943c8"
SPEC_HISTORICAL_OLD_GB10_PROFILE_SHA256 = (
    "6f4c9340e206cc60d05e7557a5acdffd2610e6778ac360ccc22faeb61bc542a1"
)
SPEC_HISTORICAL_INPUTS_SHA256 = "e0128ad31f379973ea23bc06572dd1040bf4a348670bae1c04ee05dffd26c79b"
SPEC_SCOPE_REGISTRATION_PATH = "validation/v03-training-profile-amendment.md"
SPEC_SCOPE_REGISTRATION_COMMIT = "df3bb765aa50a23d767a5d4ea985d182c584ddd7"
SPEC_SCOPE_REGISTRATION_SHA256 = "c28b92dafabcf34da8fd551a2f33c0ca7ca21c06752ac6c5a2ea689f9a29b9e3"
SPEC_EXECUTION_REGISTRATION_PATH = "validation/v03-training-execution-amendment.md"
SPEC_EXECUTION_REGISTRATION_COMMIT = "111a0fec8a5b0bc2185ff8cb4e3851ac57720b7e"
SPEC_EXECUTION_REGISTRATION_SHA256 = (
    "a5ddec0c5c37c0a98e7f26c376b776310265755005bd9410021bd07aec0b65ce"
)
SPEC_APPROVED_PROFILES: dict[str, tuple[str, str]] = {
    "gb10": (
        "profiles/gb10-0.23.0.json",
        "f5fa8ecccc7900bf409a2c06f6119fd57c1c915c5d97d537d152335612ab0006",
    ),
    "rtx4070": (
        "validation/v03-prediction-profiles/rtx4070-carry-over.json",
        "507149c3f2a56d38eff34eba1561a7a445eb9a35b0b3f1e17c22ab874a84d021",
    ),
}
SPEC_AUTH_PATHS: dict[str, str] = {
    "matrix": "validation/v03-approvals/attempt-2/matrix.json",
    "fit": "validation/v03-approvals/attempt-2/fit.json",
    "prediction": "validation/v03-approvals/attempt-2/prediction.json",
}
SPEC_STAGE_OUTPUT_NAMES: dict[str, list[str]] = {
    "matrix": [
        "v03-fit-matrix.json",
        "v03-fit-row-inventory.json",
        "v03-matrix-environment-receipt.json",
        "v03-matrix-run.json",
    ],
    "fit": [
        "v03-fit-bundle.json",
        "v03-fit-environment-receipt.json",
        "v03-fit-run.json",
    ],
}
SPEC_FIT_REQUIRED_CODE_PATHS = (
    "validation/v03_fit_environment.py",
    "validation/v03_fit_historical.py",
    "validation/v03_historical_fit.py",
)
SPEC_PRIVATE_RUNTIME_FILENAME = "v03-fit-private-runtime.json"
SPEC_ROOT_ID_FILENAME = ".v03-root-id.json"
SPEC_ROOT_ID_SCHEMA = "v03-root-id-v1"
SPEC_FAMILY_ROW_COUNTS = {"gemm": 3612, "attention": 1128}
SPEC_FAMILY_FEATURE_WIDTH = {"gemm": 13, "attention": 14}


def _canon_json(obj: object) -> bytes:
    return (
        json.dumps(
            obj, allow_nan=False, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
        + b"\n"
    )


def _probe_no_symlink_python() -> dict[str, object]:
    code = (
        "import json, math, os, platform, sys, sysconfig; "
        "s=sysconfig.get_path('stdlib'); p=sysconfig.get_path('platstdlib'); "
        "r=[]; [r.append(x) for x in (s, p, p+'/lib-dynload') if x not in r]; "
        "maps=sorted({l.split(None, 5)[5].strip() for l in open('/proc/self/maps') "
        "if len(l.split(None, 5))>=6 and l.split(None, 5)[5].strip().startswith('/') "
        "and os.path.basename(l.split(None, 5)[5].strip().split(' ', 1)[0]).startswith('libm.so')}); "
        "print(json.dumps({'roots': r, 'sys_path': list(sys.path), "
        "'version': platform.python_version(), 'libm': maps[0]}))"
    )
    out = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", "-c", code],
        check=True,
        capture_output=True,
        text=True,
        timeout=5.0,
    ).stdout
    data = json.loads(out)
    data["libm_sha256"] = hashlib.sha256(Path(data["libm"]).read_bytes()).hexdigest()
    return data


NO_SYMLINK_PROBE = _probe_no_symlink_python()


def _git(repo: Path, *args: str) -> str:
    env = {
        "PATH": "/usr/bin:/bin",
        "LC_ALL": "C",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "GIT_AUTHOR_DATE": "2026-11-30T00:00:00+00:00",
        "GIT_COMMITTER_DATE": "2026-11-30T00:00:00+00:00",
    }
    proc = subprocess.run(
        [REAL_GIT, "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=10.0,
    )
    return proc.stdout.strip()


def _write_canonical(path: Path, obj: dict) -> str:
    raw = _canon_json(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _make_root_dir(path: Path, purpose: str, nonce: str = "a" * 32) -> dict[str, str]:
    path.mkdir(parents=True, exist_ok=True)
    sha = _write_canonical(
        path / SPEC_ROOT_ID_FILENAME,
        {"schema": SPEC_ROOT_ID_SCHEMA, "purpose": purpose, "nonce": nonce},
    )
    return {"path": str(path), "root_id_sha256": sha}


def _init_formal_temp_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    (repo / ".git" / "config").write_bytes(SPEC_GIT_CONFIG_BYTES)


def _commit_file(repo: Path, rel: str, content: bytes, msg: str, mode: int | None = None) -> str:
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)
    if mode is not None:
        os.chmod(p, mode)
    _git(repo, "add", rel)
    _git(repo, "commit", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


def _pin_local_main(repo: Path, commit: str | None = None) -> str:
    target = commit or _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", SPEC_LOCAL_MAIN_PIN_REF, target)
    return target


def _make_fake_git(root: Path, name: str, body: str) -> Path:
    p = root / name
    p.write_text(f"#!{NO_SYMLINK_PYTHON}\n{body}\n", encoding="utf-8")
    os.chmod(p, 0o755)
    return p


# ---------------------------------------------------------------------------
# 1. Static isolation & absence of bypass hooks or fake formal entries
# ---------------------------------------------------------------------------


def test_static_isolation_and_no_bypass_hooks():
    src = Path(entry.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {
        "numpy",
        "torch",
        "triton",
        "virtualgpu",
        "neusight",
        "baseline",
        "attention_baseline",
        "score",
        "v03_historical_fit",
        "v03_fit_historical",
        "v03_historical_features",
        "v03_historical_inputs",
        "v03_artifacts",
        "v03_plan",
        "v03_approvals",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in sys.stdlib_module_names
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not (set(node.module.split(".")) & forbidden)
            for alias in node.names:
                assert alias.name not in forbidden
            if node.module == "validation":
                assert [a.name for a in node.names] == ["v03_fit_checker"]
            else:
                assert node.module.split(".")[0] in sys.stdlib_module_names
        elif isinstance(node, ast.ExceptHandler):
            assert node.type is not None
            exc_text = ast.unparse(node.type)
            assert "BaseException" not in exc_text
            if "Exception" in exc_text:
                # DECISIONS-23 A4, 19B §3 & 39 §1: only cleanup helper, failure writer, and CLI main may catch Exception
                fn_nodes = [
                    n
                    for n in ast.walk(tree)
                    if isinstance(n, ast.FunctionDef)
                    and n.name
                    in {
                        "_run_cleanup_steps_preserving_interrupts",
                        "_write_private_failure_once",
                        "main",
                    }
                    and n.lineno <= node.lineno <= (n.end_lineno or n.lineno)
                ]
                assert len(fn_nodes) == 1, (
                    f"Unexpected broad Exception handler at line {node.lineno}"
                )

    assert hasattr(entry, "evaluate_and_publish_stage1")
    assert hasattr(entry, "evaluate_and_publish_stage2")
    sig = inspect.signature(entry.bootstrap_checker_context)
    assert set(sig.parameters.keys()) == {"stage", "deployment_path", "default_sys_path"}


# ---------------------------------------------------------------------------
# 2. §1 & §12 Strict UTF-8 / JSON / canonical bytes & raw str path rule (N-4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("require_canonical", [True, False])
@pytest.mark.parametrize(
    ("case_id", "payload", "pattern"),
    [
        ("utf8_bom", b'\xef\xbb\xbf{"a":1}\n', "UTF-8 BOM rejected"),
        ("utf16le_bom", '{"a":1}\n'.encode("utf-16"), "invalid UTF-8"),
        ("utf16be_bom", b"\xfe\xff" + '{"a":1}\n'.encode("utf-16-be"), "invalid UTF-8"),
        ("utf16le_nobom", b'{\x00"\x00a\x00"\x00:\x001\x00}\x00', "invalid JSON syntax"),
        ("utf16be_nobom", '{"a":1}\n'.encode("utf-16-be"), "invalid JSON syntax"),
        ("utf32le_bom", '{"a":1}\n'.encode("utf-32"), "invalid UTF-8"),
        ("utf32be_bom", b"\x00\x00\xfe\xff" + '{"a":1}\n'.encode("utf-32-be"), "invalid UTF-8"),
        ("utf32be_nobom", '{"a":1}\n'.encode("utf-32-be"), "invalid JSON syntax"),
        ("raw_surrogate", b'{"a":"\xed\xa0\x80"}\n', "invalid UTF-8"),
        ("overlong_utf8", b'{"a":"\xc0\xaf"}\n', "invalid UTF-8"),
        ("truncated_utf8", b'{"a":"\xe2\x82"}\n', "invalid UTF-8"),
        ("invalid_utf8", b'{"a":"\xff"}\n', "invalid UTF-8"),
        ("dup_key", b'{"secret_k":1,"secret_k":2}\n', "Duplicate JSON key rejected"),
        ("nan", b'{"secret_k":NaN}\n', "Non-standard JSON constant rejected"),
        ("pos_inf", b'{"secret_k":Infinity}\n', "Non-standard JSON constant rejected"),
        ("neg_inf", b'{"secret_k":-Infinity}\n', "Non-standard JSON constant rejected"),
        ("pos_overflow", b'{"secret_k":1e999}\n', "Non-finite JSON float rejected"),
        ("neg_overflow", b'{"secret_k":-1e999}\n', "Non-finite JSON float rejected"),
        ("huge_int", b'{"secret_k":' + (b"9" * 5000) + b"}\n", "invalid JSON numeric value"),
        ("deep_list", b"[" * 10000 + b"0" + b"]" * 10000 + b"\n", "JSON nesting depth exceeded"),
        (
            "deep_obj",
            b'{"secret_k":' * 10000 + b"0" + b"}" * 10000 + b"\n",
            "JSON nesting depth exceeded",
        ),
    ],
)
def test_strict_json_counterexamples(
    tmp_path: Path, require_canonical: bool, case_id: str, payload: bytes, pattern: str
):
    p = tmp_path / f"{case_id}_{require_canonical}.json"
    p.write_bytes(payload)
    with pytest.raises(entry.CheckError, match=pattern) as ei:
        entry.read_strict_json_file(str(p), role="matrix", require_canonical=require_canonical)
    msg = str(ei.value)
    assert str(tmp_path) not in msg
    assert "secret_k" not in msg


def test_strict_json_valid_and_raw_str_path_only(tmp_path: Path):
    obj_in = {
        "emoji": "\U0001f600",
        "accent": "\u00e9",
        "ints": [0, -7, 30, 2**62],
        "floats": [0.0, -0.0, 1.5, -1e308, 5e-324],
    }
    p_ok = tmp_path / "ok.json"
    sha_ok = _write_canonical(p_ok, obj_in)
    assert b"\\u00e9" in p_ok.read_bytes()

    loaded, actual_sha, _ = entry.read_strict_json_file(
        str(p_ok), role="matrix", expected_sha256=sha_ok, require_canonical=True
    )
    assert actual_sha == sha_ok
    assert loaded["emoji"] == "\U0001f600"
    assert loaded["accent"] == "\u00e9"
    assert [type(v) for v in loaded["ints"]] == [int, int, int, int]
    assert [checker.float_bits(v) for v in loaded["floats"]] == [
        checker.float_bits(v) for v in obj_in["floats"]
    ]

    # N-4: pathlib.Path pre-normalization rejected (raw str required)
    with pytest.raises(entry.CheckError, match="must be a raw str"):
        entry.read_strict_json_file(p_ok, role="matrix")  # type: ignore[arg-type]
    with pytest.raises(entry.CheckError, match="must be a raw str"):
        entry.read_regular_bytes(p_ok, role="matrix")  # type: ignore[arg-type]

    # Parseable deep nesting rejected during canonical verification
    p_1200 = tmp_path / "deep_1200.json"
    p_1200.write_bytes(b"[" * 1200 + b"0" + b"]" * 1200 + b"\n")
    entry.read_strict_json_file(str(p_1200), role="matrix", require_canonical=False)
    with pytest.raises(entry.CheckError, match="JSON nesting depth exceeded"):
        entry.read_strict_json_file(str(p_1200), role="matrix", require_canonical=True)

    # Non-canonical formatting rejected
    p_noncanon = tmp_path / "noncanon.json"
    p_noncanon.write_text('{"b": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(entry.CheckError, match="non-canonical JSON bytes"):
        entry.read_strict_json_file(str(p_noncanon), role="matrix", require_canonical=True)

    # require_canonical strict bool
    with pytest.raises(entry.CheckError, match="require_canonical must be bool"):
        entry.read_strict_json_file(str(p_ok), role="matrix", require_canonical=1)  # type: ignore[arg-type]

    # N-5 (DECISIONS-16): valid JSON escaped lone surrogate NOT rejected; raw UTF-8 surrogate IS rejected
    obj_s, _ = entry.parse_strict_json_bytes(
        b'{"a":"\\ud800"}\n', role="surr", require_canonical=True
    )
    assert obj_s == {"a": "\ud800"}


def test_utc_decimal_and_ref_path_validators():
    assert entry.is_valid_utc("2026-11-30T12:34:56.000123+00:00")
    for bad_utc in (
        "2026-11-30T12:34:56Z",
        "2026-11-30T23:59:60.000000+00:00",
        "2026-02-30T00:00:00.000000+00:00",
        "2026-11-30T12:34:56.000000+08:00",
    ):
        assert not entry.is_valid_utc(bad_utc)

    for good_dec in ("0", "-0", "0.000001", "1.0", "-1.25E-10"):
        assert entry.is_valid_decimal_str(good_dec)
    for bad_dec in ("+1.0", "1e-5", "NaN", "Infinity", ".5", "1.", 1.0):
        assert not entry.is_valid_decimal_str(bad_dec)

    # B-9 / R3: validate_ref & validate_authorization_ref reject abs and '..' even when expected_path=None
    with pytest.raises(entry.CheckError, match="must not start or end with '/'"):
        entry.validate_ref({"path": "/etc/passwd", "sha256": "a" * 64})
    with pytest.raises(entry.CheckError, match="invalid path component"):
        entry.validate_authorization_ref(
            {"path": "../../secret", "commit": "b" * 40, "sha256": "a" * 64}
        )


# ---------------------------------------------------------------------------
# 3. §1 & §5 & A2 Path grammar, StandardLibrary, checker sys.path
# ---------------------------------------------------------------------------


def test_private_path_valid_dot_and_internal_plus_minus():
    assert entry.validate_private_abs_path("/tmp/.v03-root-id.json") == ("tmp", ".v03-root-id.json")
    assert entry.validate_private_abs_path("/opt/a+b-c/v1.0_x") == ("opt", "a+b-c", "v1.0_x")


@pytest.mark.parametrize(
    ("bad_path", "pattern"),
    [
        ("", "non-empty path string"),
        ("/", "non-canonical absolute path"),
        ("relative/path", "non-canonical absolute path"),
        ("//double/lead", "non-canonical absolute path"),
        ("/trailing/slash/", "non-canonical absolute path"),
        ("/a//b", "invalid path component"),
        ("/a/./b", "invalid path component"),
        ("/a/../b", "invalid path component"),
        ("/a/+leadplus", "must not start with '\\+' or '-'"),
        ("/a/-leadminus", "must not start with '\\+' or '-'"),
        ("/a/has space", "disallowed characters"),
        ("/a/non_ascii_\u00e9", "disallowed characters"),
        ("/a/nul\x00byte", "disallowed characters"),
        ("/a/back\\slash", "disallowed characters"),
    ],
)
def test_private_path_counterexamples(bad_path: str, pattern: str):
    with pytest.raises(entry.CheckError, match=pattern):
        entry.validate_private_abs_path(bad_path)


def test_stdlib_symlink_directory_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    real_base = tmp_path / "real_uv_python"
    (real_base / "lib" / "python3.12" / "lib-dynload").mkdir(parents=True)
    sym_parent = tmp_path / "symlink_uv_dir"
    sym_parent.symlink_to(real_base)

    sym_stdlib = str(sym_parent / "lib" / "python3.12")
    sym_dynload = f"{sym_stdlib}/lib-dynload"
    monkeypatch.setattr(entry, "derive_actual_stdlib_roots", lambda: [sym_stdlib, sym_dynload])

    with pytest.raises(
        entry.CheckError, match="Rejected missing, non-directory, or symlink path component"
    ):
        entry.verify_standard_library({"roots": [sym_stdlib, sym_dynload]})


@pytest.mark.parametrize(
    ("case_id", "pattern"),
    [
        ("duplicate", "duplicate entry rejected"),
        ("reordered", "mismatch with observed interpreter stdlib roots"),
        ("count_mismatch", "mismatch with observed interpreter stdlib roots"),
        ("missing_dir", "Rejected missing, non-directory, or symlink path component"),
        ("leaf_symlink", "Rejected missing, non-directory, or symlink path component"),
        ("site_packages", "site-packages/dist-packages rejected"),
        ("site_packages_child", "site-packages/dist-packages rejected"),
        ("dist_packages", "site-packages/dist-packages rejected"),
        ("dist_packages_child", "site-packages/dist-packages rejected"),
    ],
)
def test_standard_library_counterexamples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_id: str, pattern: str
):
    d1, d2 = tmp_path / "lib1", tmp_path / "lib2"
    d1.mkdir()
    d2.mkdir()
    sym_leaf = tmp_path / "sym_leaf"
    sym_leaf.symlink_to(d1)
    sp = tmp_path / "site-packages"
    (sp / "child").mkdir(parents=True)
    dp = tmp_path / "dist-packages"
    (dp / "child").mkdir(parents=True)
    cases = {
        "duplicate": ([str(d1), str(d1)], [str(d1), str(d1)]),
        "reordered": ([str(d2), str(d1)], [str(d1), str(d2)]),
        "count_mismatch": ([str(d1)], [str(d1), str(d2)]),
        "missing_dir": ([str(tmp_path / "missing")], [str(tmp_path / "missing")]),
        "leaf_symlink": ([str(sym_leaf)], [str(sym_leaf)]),
        "site_packages": ([str(sp)], [str(sp)]),
        "site_packages_child": ([str(sp / "child")], [str(sp / "child")]),
        "dist_packages": ([str(dp)], [str(dp)]),
        "dist_packages_child": ([str(dp / "child")], [str(dp / "child")]),
    }
    declared, observed = cases[case_id]
    monkeypatch.setattr(entry, "derive_actual_stdlib_roots", lambda: list(observed))
    with pytest.raises(entry.CheckError, match=pattern):
        entry.verify_standard_library({"roots": declared})


def test_checker_import_paths_a2_rule_and_counterexamples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """DECISIONS-16 A2, DECISIONS-17A, DECISIONS-17B-1 & DECISIONS-20 §§1,4 import_paths."""
    d_repo = tmp_path / "repo"
    d_std = tmp_path / "std"
    d_np = tmp_path / "numpy_root"
    d_fw = tmp_path / "fw_root"
    d_np_sp = tmp_path / "venv" / "lib" / "python3.12" / "site-packages" / "numpy_root"
    d_fw_sp = tmp_path / "venv" / "lib" / "python3.12" / "site-packages" / "fw_root"
    for d in (d_repo, d_std, d_np, d_fw, d_np_sp, d_fw_sp):
        d.mkdir(parents=True)
    absent_zip = tmp_path / "python312.zip"

    monkeypatch.setattr(entry, "derive_actual_stdlib_roots", lambda: [str(d_std)])
    default_sp = [str(absent_zip), str(d_std)]
    # Both relative orders of the two wheel roots are accepted (checkout MUST be last)
    full_np_fw = [*default_sp, str(d_np), str(d_fw), str(d_repo)]
    full_fw_np = [*default_sp, str(d_fw), str(d_np), str(d_repo)]
    expected_checker = [*default_sp, str(d_repo)]

    monkeypatch.setattr(sys, "path", list(expected_checker))
    assert (
        entry.verify_checker_import_paths(
            full_np_fw,
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
            stdlib_roots=[str(d_std)],
        )
        == expected_checker
    )
    assert (
        entry.verify_checker_import_paths(
            full_fw_np,
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
            stdlib_roots=[str(d_std)],
        )
        == expected_checker
    )

    # DECISIONS-20 §1 (RB-1): producer wheel roots containing site-packages MUST be accepted
    full_sp_wheels = [*default_sp, str(d_np_sp), str(d_fw_sp), str(d_repo)]
    assert (
        entry.verify_checker_import_paths(
            full_sp_wheels,
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np_sp),
            formal_wheel_root=str(d_fw_sp),
            stdlib_roots=[str(d_std)],
        )
        == expected_checker
    )

    # DECISIONS-20 §4 (RB-4): spoofed default_sys_path not matching observed stdlib MUST be rejected
    d_fake = tmp_path / "fake_def"
    d_fake.mkdir()
    with pytest.raises(
        entry.CheckError, match="non-zip entries do not match observed interpreter stdlib roots"
    ):
        entry.verify_checker_import_paths(
            [str(d_fake), str(d_np), str(d_fw), str(d_repo)],
            checkout=str(d_repo),
            default_sys_path=[str(d_fake)],
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )

    # DECISIONS-20 §4: pre-Git sys.path check rejects wrong sys.path before Git launch
    with monkeypatch.context() as mp:
        mp.setattr(sys, "path", [str(d_repo), *default_sp])
        with pytest.raises(
            entry.CheckError, match="actual sys.path disagrees with default_sys_path \\+ checkout"
        ):
            entry.verify_default_sys_path(default_sp, expected_checkout=str(d_repo))

    # DECISIONS-17B-1 counterexample 1: wheel root inserted BETWEEN default items
    bad_between_defaults = [str(absent_zip), str(d_np), str(d_std), str(d_fw), str(d_repo)]
    with pytest.raises(
        entry.CheckError, match="default interpreter sys.path items must appear contiguously first"
    ):
        entry.verify_checker_import_paths(
            bad_between_defaults,
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )

    # DECISIONS-17B-1 counterexample 2: checkout placed BEFORE wheel roots
    bad_checkout_before_wheels = [*default_sp, str(d_repo), str(d_np), str(d_fw)]
    with pytest.raises(
        entry.CheckError, match="must appear immediately after default sys.path and before checkout"
    ):
        entry.verify_checker_import_paths(
            bad_checkout_before_wheels,
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )

    # DECISIONS-17A: checkout prepended to front of actual sys.path -> rejected
    monkeypatch.setattr(sys, "path", [str(d_repo), *default_sp])
    with pytest.raises(entry.CheckError, match="actual sys.path disagrees"):
        entry.verify_checker_import_paths(
            full_np_fw,
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )

    # DECISIONS-17A: duplicate checkout in actual sys.path -> rejected
    monkeypatch.setattr(sys, "path", [*default_sp, str(d_repo), str(d_repo)])
    with pytest.raises(entry.CheckError, match="actual sys.path disagrees"):
        entry.verify_checker_import_paths(
            full_np_fw,
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )

    monkeypatch.setattr(sys, "path", list(expected_checker))
    # Duplicates in declared import_paths rejected
    with pytest.raises(entry.CheckError, match="duplicate entry rejected"):
        entry.verify_checker_import_paths(
            full_np_fw + [str(d_std)],
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )

    # site-packages inside default_sys_path rejected (B5)
    sp = tmp_path / "site-packages"
    sp.mkdir()
    with pytest.raises(entry.CheckError, match="site-packages/dist-packages rejected"):
        entry.verify_checker_import_paths(
            [*default_sp, str(sp), str(d_np), str(d_fw), str(d_repo)],
            checkout=str(d_repo),
            default_sys_path=[*default_sp, str(sp)],
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )

    # Existing pythonXY.zip (regular file AND symlink; restored old #4) rejected
    absent_zip.write_bytes(b"zip")
    with pytest.raises(entry.CheckError, match="pythonXY.zip entry must not exist"):
        entry.verify_checker_import_paths(
            full_np_fw,
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )
    absent_zip.unlink()
    absent_zip.symlink_to(tmp_path / "missing_zip_target")
    with pytest.raises(entry.CheckError, match="pythonXY.zip entry must not exist"):
        entry.verify_checker_import_paths(
            full_np_fw,
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )
    absent_zip.unlink()


# ---------------------------------------------------------------------------
# 4. §5 & §12 VerifiedDirectory, RootId, publish residues, FIFO & FD leaks
# ---------------------------------------------------------------------------


def test_verified_directory_root_id_validation(tmp_path: Path):
    pub_path = tmp_path / "pub_root_check"
    pub_id = _make_root_dir(pub_path, "public_output", nonce="0" * 32)
    with entry.VerifiedDirectory(
        pub_id["path"],
        expected_purpose="public_output",
        expected_root_id_sha256=pub_id["root_id_sha256"],
    ) as vdir:
        sha, raw = entry.publish_canonical_json_once(vdir, "ok.json", {"a": 1})
        assert (pub_path / "ok.json").read_bytes() == raw and sha == hashlib.sha256(raw).hexdigest()
        with pytest.raises(entry.CheckError, match="destination already exists"):
            entry.publish_canonical_json_once(vdir, "ok.json", {"a": 2})
        # Restored old #37 & kills IM06: owner_approved forbidden in published payloads
        with pytest.raises(entry.CheckError, match="must not contain owner_approved"):
            entry.publish_canonical_json_once(vdir, "bad_owner.json", {"owner_approved": True})
        assert not (pub_path / "bad_owner.json").exists()

    with pytest.raises(entry.CheckError, match="purpose mismatch"):
        entry.VerifiedDirectory(
            pub_id["path"],
            expected_purpose="private_evidence",
            expected_root_id_sha256=pub_id["root_id_sha256"],
        )
    with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
        entry.VerifiedDirectory(
            pub_id["path"], expected_purpose="public_output", expected_root_id_sha256="f" * 64
        )


def test_publish_prelink_failure_cleans_temp_without_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pub_path = tmp_path / "pub_prelink"
    pub_id = _make_root_dir(pub_path, "public_output", nonce="1" * 32)
    with entry.VerifiedDirectory(
        pub_id["path"],
        expected_purpose="public_output",
        expected_root_id_sha256=pub_id["root_id_sha256"],
    ) as vdir:
        # Restored old #10: os.link failure cleans temp without creating target and leaks no private path
        with monkeypatch.context() as mp:
            mp.setattr(
                os, "link", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("prelink_link_err"))
            )
            with pytest.raises(entry.CheckError, match="publication failed during link") as ei:
                entry.publish_canonical_json_once(vdir, "prelink_link.json", {"x": 1})
            assert str(tmp_path) not in str(ei.value)
        assert not (pub_path / "prelink_link.json").exists()
        assert not list(pub_path.glob(".prelink_link.json.*.partial"))

        with monkeypatch.context() as mp:
            mp.setattr(os, "fsync", lambda _fd: (_ for _ in ()).throw(OSError("prelink_fsync_err")))
            with pytest.raises(
                entry.CheckError, match="publication failed during temporary file sync"
            ) as ei2:
                entry.publish_canonical_json_once(vdir, "prelink.json", {"x": 2})
            assert str(tmp_path) not in str(ei2.value)
    assert not (pub_path / "prelink.json").exists()
    assert not list(pub_path.glob(".prelink.json.*.partial"))


def test_publish_postlink_unlink_failure_preserves_target_and_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pub_path = tmp_path / "pub_post_unlink"
    pub_id = _make_root_dir(pub_path, "public_output", nonce="2" * 32)
    with entry.VerifiedDirectory(
        pub_id["path"],
        expected_purpose="public_output",
        expected_root_id_sha256=pub_id["root_id_sha256"],
    ) as vdir:
        monkeypatch.setattr(
            os, "unlink", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("unlink_err"))
        )
        with pytest.raises(entry.CheckError, match="temporary file cleanup; target may exist"):
            entry.publish_canonical_json_once(vdir, "post-unlink.json", {"x": 2})
    assert (pub_path / "post-unlink.json").exists()
    assert list(pub_path.glob(".post-unlink.json.*.partial"))


def test_publish_postlink_dir_fsync_failure_preserves_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pub_path = tmp_path / "pub_post_dirfsync"
    pub_id = _make_root_dir(pub_path, "public_output", nonce="3" * 32)
    orig_fsync = os.fsync
    calls = {"n": 0}

    def fail_on_second(fd):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("dir_fsync_err")
        orig_fsync(fd)

    with entry.VerifiedDirectory(
        pub_id["path"],
        expected_purpose="public_output",
        expected_root_id_sha256=pub_id["root_id_sha256"],
    ) as vdir:
        monkeypatch.setattr(os, "fsync", fail_on_second)
        with pytest.raises(entry.CheckError, match="directory fsync; target may exist"):
            entry.publish_canonical_json_once(vdir, "post-dirfsync.json", {"x": 3})
    assert (pub_path / "post-dirfsync.json").exists()
    assert not list(pub_path.glob(".post-dirfsync.json.*.partial"))


def test_publish_dir_swap_leaves_target_in_former_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    swap_path, swap_old = tmp_path / "swap_pub", tmp_path / "swap_old"
    swap_id = _make_root_dir(swap_path, "public_output", nonce="4" * 32)
    orig_fsync = os.fsync
    calls = {"n": 0}

    def swap_on_second(fd):
        orig_fsync(fd)
        calls["n"] += 1
        if calls["n"] == 2:
            os.rename(swap_path, swap_old)
            os.mkdir(swap_path)

    with entry.VerifiedDirectory(
        swap_id["path"],
        expected_purpose="public_output",
        expected_root_id_sha256=swap_id["root_id_sha256"],
    ) as sdir:
        with monkeypatch.context() as mp:
            mp.setattr(os, "fsync", swap_on_second)
            with pytest.raises(entry.CheckError, match="former directory"):
                entry.publish_canonical_json_once(sdir, "swapped.json", {"x": 4})
    assert not (swap_path / "swapped.json").exists() and (swap_old / "swapped.json").exists()


def test_fifo_root_id_tamper_and_no_fd_leak(tmp_path: Path):
    # FIFO rejected without hang (P1)
    fifo = tmp_path / "p.fifo"
    os.mkfifo(fifo)
    with pytest.raises(entry.CheckError, match="not a regular file"):
        entry.read_regular_bytes(str(fifo), role="fifo")

    # Root-ID tamper before publish (P2)
    pub_path = tmp_path / "pub_tamper"
    pub_id = _make_root_dir(pub_path, "public_output", nonce="5" * 32)
    with entry.VerifiedDirectory(
        pub_id["path"],
        expected_purpose="public_output",
        expected_root_id_sha256=pub_id["root_id_sha256"],
    ) as vdir:
        (pub_path / entry.ROOT_ID_FILENAME).write_bytes(b'{"tampered":true}\n')
        with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
            entry.publish_canonical_json_once(vdir, "after_tamper.json", {"x": 5})
        assert not (pub_path / "after_tamper.json").exists()

    # FD leak check across repeated failures (P3)
    fds_before = len(os.listdir("/proc/self/fd"))
    for _ in range(30):
        with pytest.raises(entry.CheckError, match="not a regular file"):
            entry.read_regular_bytes(str(fifo), role="fifo")
        with pytest.raises(
            entry.CheckError, match="cannot open regular file without following symlinks"
        ):
            entry.read_strict_json_file(str(tmp_path / "missing.json"), role="m")
        with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
            entry.VerifiedDirectory(
                pub_id["path"], expected_purpose="public_output", expected_root_id_sha256="0" * 64
            )
    assert len(os.listdir("/proc/self/fd")) == fds_before


# ---------------------------------------------------------------------------
# 5. §8 & B-6 Environment expectation schema, /proc/self/maps '(deleted)', /proc/self/exe
# ---------------------------------------------------------------------------


def test_checker_environment_verification_positive_and_counterexamples(
    monkeypatch: pytest.MonkeyPatch,
):
    good_env = {
        "git": {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256},
        "python": {
            "implementation": "cpython",
            "version": NO_SYMLINK_PROBE["version"],
            "executable_sha256": NO_SYMLINK_PYTHON_SHA256,
        },
        "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
        "libraries": _spec_env_libraries(),
        "dependency_wheels": [],
        "openblas_version": "0.3.34.237.2",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
    }
    entry.validate_fit_environment_expectation(good_env)

    # Extra key rejected (B7)
    bad_extra = {**good_env, "rogue": 1}
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry.validate_fit_environment_expectation(bad_extra)

    # Missing required top-level key rejected (B7)
    bad_missing = {k: v for k, v in good_env.items() if k != "threads"}
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry.validate_fit_environment_expectation(bad_missing)

    # Positive checker environment check succeeds even when producer thread env vars are unset
    cur_exe = os.path.realpath(sys.executable)
    cur_libm_path = NO_SYMLINK_PROBE["libm"]
    cur_libm_sha = NO_SYMLINK_PROBE["libm_sha256"]
    cur_py_sha = hashlib.sha256(Path(cur_exe).read_bytes()).hexdigest()
    cur_env = copy.deepcopy(good_env)
    cur_env["python"]["version"] = platform.python_version()
    cur_env["python"]["executable_sha256"] = cur_py_sha
    cur_env["libraries"]["libm"] = cur_libm_sha
    cur_dep = {
        "runtime": {
            "interpreter": cur_exe,
            "libraries": _spec_dep_libraries(cur_libm_path),
            "dependency_wheels": [],
        }
    }
    monkeypatch.setattr(sys, "executable", cur_exe)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    res = entry.observe_and_verify_checker_environment(cur_env, cur_dep)
    assert res["architecture"] == "x86_64"
    assert res["libm"]["sha256"] == cur_libm_sha
    assert res["python"]["sha256"] == cur_py_sha

    # Library role mismatch rejected
    bad_dep_role = copy.deepcopy(cur_dep)
    bad_dep_role["runtime"]["libraries"]["libz"] = cur_libm_path
    with pytest.raises(entry.CheckError, match="deployment library role set disagrees"):
        entry.observe_and_verify_checker_environment(cur_env, bad_dep_role)

    # Interpreter path, version, SHA-256, libm SHA-256, and arch mismatches rejected
    bad_dep_exe = copy.deepcopy(cur_dep)
    bad_dep_exe["runtime"]["interpreter"] = "/usr/bin/nonexistent_python_bin"
    with pytest.raises(entry.CheckError, match="running interpreter disagrees with deployment"):
        entry.observe_and_verify_checker_environment(cur_env, bad_dep_exe)

    bad_ver = copy.deepcopy(cur_env)
    bad_ver["python"]["version"] = "3.99.99"
    with pytest.raises(entry.CheckError, match="running version disagrees with expectation"):
        entry.observe_and_verify_checker_environment(bad_ver, cur_dep)

    bad_py_sha = copy.deepcopy(cur_env)
    bad_py_sha["python"]["executable_sha256"] = "0" * 64
    with pytest.raises(entry.CheckError, match="running interpreter SHA-256 mismatch"):
        entry.observe_and_verify_checker_environment(bad_py_sha, cur_dep)

    bad_libm_sha = copy.deepcopy(cur_env)
    bad_libm_sha["libraries"]["libm"] = "0" * 64
    with pytest.raises(entry.CheckError, match="libm SHA-256 mismatch"):
        entry.observe_and_verify_checker_environment(bad_libm_sha, cur_dep)

    with monkeypatch.context() as mp:
        mp.setattr(platform, "machine", lambda: "aarch64")
        with pytest.raises(entry.CheckError, match="architecture must be x86_64"):
            entry.observe_and_verify_checker_environment(cur_env, cur_dep)

    # /proc/self/maps '(deleted)' preserved and NOT stripped (B6)
    deleted_line = (
        "7f0000000000-7f0000001000 r-xp 00000000 08:20 12345 "
        "/usr/lib/x86_64-linux-gnu/libm.so.6 (deleted)\n"
    )
    parsed = entry._parse_proc_maps_libm(deleted_line)
    assert parsed == [("/usr/lib/x86_64-linux-gnu/libm.so.6 (deleted)", 8, 32, 12345)]


# ---------------------------------------------------------------------------
# 6. §10, A1, B-1..B-4, N-1..N-2 GitPin, admission, _CatFileBatch, reader
# ---------------------------------------------------------------------------


def test_git_pin_and_shadow_symlink_rejection(tmp_path: Path):
    assert (
        entry.verify_git_pin({"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}) == REAL_GIT_SHA256
    )
    with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
        entry.verify_git_pin({"executable": REAL_GIT, "sha256": "0" * 64})
    with pytest.raises(entry.CheckError, match="executable must be /usr/bin/git"):
        entry.verify_git_pin({"executable": "/bin/git", "sha256": REAL_GIT_SHA256})
    with pytest.raises(entry.CheckError, match="empty entry in fixed PATH rejected"):
        entry._resolve_git_in_path(":/usr/bin:/bin")

    # N-1 / B8: earlier shadowing symlink git in PATH is rejected rather than skipped
    shadow_dir = tmp_path / "shadow_bin"
    shadow_dir.mkdir()
    real_evil = tmp_path / "evil_git"
    real_evil.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(real_evil, 0o755)
    (shadow_dir / "git").symlink_to(real_evil)
    with pytest.raises(entry.CheckError, match="symlink git entry in PATH rejected"):
        entry._resolve_git_in_path(f"{shadow_dir}:/usr/bin:/bin")


@pytest.mark.parametrize(
    ("case_id", "pattern"),
    [
        ("extra_lf", "exact required bytes"),
        ("spaces_not_tab", "exact required bytes"),
        ("extensions_section", "exact required bytes"),
        ("legacy_dotted_section", "exact required bytes"),
        ("format0_config_worktree", "config.worktree: forbidden repository feature"),
        ("commondir", "commondir: forbidden repository feature"),
        ("gitdir", "gitdir: forbidden repository feature"),
        ("shallow", "shallow: forbidden repository feature"),
        ("grafts", "grafts: forbidden repository feature"),
        ("alternates", "alternates: forbidden repository feature"),
        ("http_alternates", "http-alternates: forbidden repository feature"),
        ("promisor", "promisor file rejected"),
        ("loose_replace", "refs.replace: forbidden repository feature"),
        ("packed_replace", "refs/replace found in packed-refs"),
        ("head_symlink", "HEAD: cannot open regular file without following symlinks"),
        ("fixed_ref_symlink", "symlink along fixed ref path rejected"),
    ],
)
def test_repository_admission_a1_counterexamples(tmp_path: Path, case_id: str, pattern: str):
    repo = tmp_path / f"admit_{case_id}"
    _init_formal_temp_repo(repo)
    _commit_file(repo, "x.txt", b"x\n", "c1")
    entry.admit_repository(str(repo))

    if case_id == "extra_lf":
        (repo / ".git" / "config").write_bytes(SPEC_GIT_CONFIG_BYTES + b"\n")
    elif case_id == "spaces_not_tab":
        (repo / ".git" / "config").write_bytes(SPEC_GIT_CONFIG_BYTES.replace(b"\t", b"    "))
    elif case_id == "extensions_section":
        (repo / ".git" / "config").write_bytes(
            SPEC_GIT_CONFIG_BYTES + b"[extensions]\n\tworktreeConfig = true\n"
        )
    elif case_id == "legacy_dotted_section":
        (repo / ".git" / "config").write_bytes(
            SPEC_GIT_CONFIG_BYTES + b"[core.extra]\n\tfoo = bar\n"
        )
    elif case_id == "format0_config_worktree":
        (repo / ".git" / "config.worktree").write_text("[core]\n\tbare = false\n", encoding="utf-8")
    elif case_id == "commondir":
        # Real Git 2.43.0 redirection counterexample (G9)
        alt = tmp_path / "alt_common"
        shutil.copytree(repo / ".git", alt)
        (repo / ".git" / "commondir").write_text(str(alt) + "\n", encoding="utf-8")
    elif case_id == "gitdir":
        (repo / ".git" / "gitdir").write_text(str(tmp_path) + "\n", encoding="utf-8")
    elif case_id == "shallow":
        (repo / ".git" / "shallow").write_bytes(b"0" * 40 + b"\n")
    elif case_id == "grafts":
        (repo / ".git" / "info" / "grafts").write_bytes(b"0" * 40 + b"\n")
    elif case_id == "alternates":
        (repo / ".git" / "objects" / "info" / "alternates").write_bytes(b"/tmp/other\n")
    elif case_id == "http_alternates":
        (repo / ".git" / "objects" / "info" / "http-alternates").write_bytes(
            b"https://example.com\n"
        )
    elif case_id == "promisor":
        (repo / ".git" / "objects" / "pack" / "pack-test.promisor").write_bytes(b"")
    elif case_id == "loose_replace":
        p = repo / ".git" / "refs" / "replace" / ("a" * 40)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"b" * 40 + b"\n")
    elif case_id == "packed_replace":
        (repo / ".git" / "packed-refs").write_bytes(
            f"{'a' * 40} refs/replace/{'b' * 40}\n".encode("ascii")
        )
    elif case_id == "head_symlink":
        target = tmp_path / "fake_head"
        target.write_text("ref: refs/heads/main\n", encoding="utf-8")
        (repo / ".git" / "HEAD").unlink()
        (repo / ".git" / "HEAD").symlink_to(target)
    elif case_id == "fixed_ref_symlink":
        target = tmp_path / "fake_ref"
        target.write_text("0" * 40 + "\n", encoding="utf-8")
        p = repo / ".git" / "refs" / "remotes" / "origin"
        p.mkdir(parents=True, exist_ok=True)
        (p / "main").symlink_to(target)

    with pytest.raises(entry.CheckError, match=pattern):
        entry.admit_repository(str(repo))


def test_catfile_batch_multiplex_trailing_stdout_deadlocks_and_exception_masking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Covers B-1 (G1/G2/G3), B-2 (G4), B-3 (G5/G6), and N-2 (G7c) with strict timeouts."""
    tiny = tmp_path / "tiny"
    _init_formal_temp_repo(tiny)
    c1 = _commit_file(tiny, "a.txt", b"hello\n", "c1")
    c2 = _commit_file(tiny, "b.txt", b"world\n", "c2")
    _pin_local_main(tiny, c2)
    hello_oid = hashlib.sha1(b"blob 6\0hello\n").hexdigest()

    # G1: trailing stdout after final object rejected in close()
    fake_extra = _make_fake_git(
        tmp_path,
        "fake_extra.py",
        textwrap.dedent(
            """
            import sys
            for line in sys.stdin.buffer:
                req = line.strip().decode("ascii")
                sys.stdout.buffer.write(f"{req} blob 6\\nhello\\n\\n".encode("ascii"))
                sys.stdout.buffer.flush()
            sys.stdout.buffer.write(b"EXTRA_TRAILING\\n")
            sys.stdout.buffer.flush()
            """
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr(entry, "FORMAL_GIT_EXECUTABLE", str(fake_extra))
        b = entry._CatFileBatch(str(tiny))
        assert b.read_object(hello_oid, expected_type="blob") == ("blob", b"hello\n")
        with pytest.raises(entry.CheckError, match="Unexpected trailing stdout"):
            b.close()

    # G2: 256 KiB trailing stdout on close() does NOT deadlock (bounded in subprocess with timeout)
    fake_dl_close = _make_fake_git(
        tmp_path,
        "fake_dl_close.py",
        textwrap.dedent(
            """
            import sys
            for line in sys.stdin.buffer:
                req = line.strip().decode("ascii")
                sys.stdout.buffer.write(f"{req} blob 6\\nhello\\n\\n".encode("ascii"))
                sys.stdout.buffer.flush()
            sys.stdout.buffer.write(b"X" * (256 * 1024))
            sys.stdout.buffer.flush()
            """
        ),
    )
    g2_code = textwrap.dedent(
        """
        import sys
        sys.path.append(sys.argv[1])
        from validation import v03_check_fit as e
        e.FORMAL_GIT_EXECUTABLE = sys.argv[2]
        b = e._CatFileBatch(sys.argv[3])
        b.read_object(sys.argv[4], expected_type="blob")
        try:
            b.close()
        except e.CheckError as exc:
            assert "Unexpected trailing stdout" in str(exc), str(exc)
            print("G2_OK")
        else:
            raise AssertionError("expected trailing stdout rejection")
        """
    )
    p_g2 = subprocess.run(
        [
            NO_SYMLINK_PYTHON,
            "-I",
            "-S",
            "-B",
            "-c",
            g2_code,
            str(REPO_ROOT),
            str(fake_dl_close),
            str(tiny),
            hello_oid,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    assert "G2_OK" in p_g2.stdout

    # G3: 128 KiB stderr before stdout does NOT deadlock and triggers real 64 KiB cap (bounded subprocess)
    fake_dl_stderr = _make_fake_git(
        tmp_path,
        "fake_dl_stderr.py",
        textwrap.dedent(
            """
            import sys
            for line in sys.stdin.buffer:
                sys.stderr.buffer.write(b"E" * (128 * 1024))
                sys.stderr.buffer.flush()
                req = line.strip().decode("ascii")
                sys.stdout.buffer.write(f"{req} blob 6\\nhello\\n\\n".encode("ascii"))
                sys.stdout.buffer.flush()
            """
        ),
    )
    g3_code = textwrap.dedent(
        """
        import sys
        sys.path.append(sys.argv[1])
        from validation import v03_check_fit as e
        e.FORMAL_GIT_EXECUTABLE = sys.argv[2]
        b = e._CatFileBatch(sys.argv[3])
        try:
            b.read_object(sys.argv[4], expected_type="blob")
        except e.CheckError as exc:
            assert "stderr exceeded 64 KiB limit" in str(exc), str(exc)
        else:
            raise AssertionError("expected stderr cap rejection")
        try:
            b.read_object(sys.argv[4], expected_type="blob")
        except e.CheckError as exc:
            assert "closed or failed" in str(exc), str(exc)
            print("G3_OK")
        else:
            raise AssertionError("expected failed batch reuse rejection")
        """
    )
    p_g3 = subprocess.run(
        [
            NO_SYMLINK_PYTHON,
            "-I",
            "-S",
            "-B",
            "-c",
            g3_code,
            str(REPO_ROOT),
            str(fake_dl_stderr),
            str(tiny),
            hello_oid,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    assert "G3_OK" in p_g3.stdout

    # G5: non-ASCII header raises CheckError and aborts child/closes pipes
    fake_nonascii = _make_fake_git(
        tmp_path,
        "fake_nonascii.py",
        textwrap.dedent(
            """
            import sys
            sys.stdin.buffer.readline()
            sys.stdout.buffer.write(b"\\xff blob 1\\n")
            sys.stdout.buffer.flush()
            sys.stdin.buffer.read()
            """
        ),
    )
    fds_before = len(os.listdir("/proc/self/fd"))
    with monkeypatch.context() as mp:
        mp.setattr(entry, "FORMAL_GIT_EXECUTABLE", str(fake_nonascii))
        b_na = entry._CatFileBatch(str(tiny))
        with pytest.raises(entry.CheckError, match="Non-ASCII header"):
            b_na.read_object(hello_oid)
        assert b_na._closed and b_na._failed and b_na._proc.poll() is not None
    assert len(os.listdir("/proc/self/fd")) == fds_before

    # G6: __exit__ does NOT mask primary exception when child exits nonzero
    fake_exit1 = _make_fake_git(
        tmp_path,
        "fake_exit1.py",
        "import sys\nsys.stdin.buffer.read()\nsys.exit(1)\n",
    )
    with monkeypatch.context() as mp:
        mp.setattr(entry, "FORMAL_GIT_EXECUTABLE", str(fake_exit1))
        with pytest.raises(RuntimeError, match="PRIMARY_MUST_SURVIVE"):
            with entry._CatFileBatch(str(tiny)):
                raise RuntimeError("PRIMARY_MUST_SURVIVE")

    # G4: failed StrictOfflineGitReader is permanently unusable even for cached items
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    reader = entry.StrictOfflineGitReader(str(tiny), git_pin=git_pin)
    assert reader.read_blob_at_commit(c2, "a.txt")[0] == b"hello\n"
    with pytest.raises(entry.CheckError, match="Missing or malformed Git object"):
        reader._batch.read_object("0" * 40)
    with pytest.raises(entry.CheckError, match="closed or failed"):
        reader.is_ancestor(c1, c2, strict=True)
    with pytest.raises(entry.CheckError, match="closed or failed"):
        reader.read_blob_at_commit(c2, "a.txt")
    with pytest.raises(entry.CheckError, match="closed or failed"):
        reader._batch.read_object(c2)

    # G7c: duplicate tag header rejected
    dup_tag = (
        f"object {'1' * 40}\nobject {'2' * 40}\ntype commit\ntag v0.3-final-2\n\nmsg\n".encode(
            "ascii"
        )
    )
    with pytest.raises(entry.CheckError, match="Duplicate object header"):
        entry._parse_tag_object(dup_tag)


def test_offline_git_reader_ancestry_immutability_missing_parent_and_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Restored full Git history checks: second-parent tag, merge, revert, missing parent & cumulative cap."""
    repo = tmp_path / "hist_repo"
    _init_formal_temp_repo(repo)
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    c_a = _commit_file(repo, "base.txt", b"root\n", "root A")
    _git(repo, "checkout", "-b", "side")
    c_t = _commit_file(repo, "side.txt", b"side\n", "tag T on side")
    _git(repo, "checkout", "main")
    _git(repo, "merge", "--no-ff", "side", "-m", "merge M")
    c_m = _git(repo, "rev-parse", "HEAD")
    c_f = _commit_file(repo, "auth/ok.json", b'{"ok":true}\n', "add auth F")

    _commit_file(repo, "bad/mode.txt", b"m\n", "add mode")
    _commit_file(repo, "bad/mode.txt", b"m\n", "chmod mode", mode=0o755)
    _commit_file(repo, "bad/revert.txt", b"v1\n", "add revert")
    _commit_file(repo, "bad/revert.txt", b"v2\n", "edit revert")
    _commit_file(repo, "bad/revert.txt", b"v1\n", "revert back to v1")
    _commit_file(repo, "bad/readd.txt", b"r\n", "add readd")
    _git(repo, "rm", "bad/readd.txt")
    _git(repo, "commit", "-m", "rm readd")
    _commit_file(repo, "bad/readd.txt", b"r\n", "readd")
    _commit_file(repo, "bad/oldname.txt", b"x\n", "add oldname")
    _git(repo, "mv", "bad/oldname.txt", "bad/newname.txt")
    _git(repo, "commit", "-m", "rename")
    main_tip = _pin_local_main(repo)

    # Ignored file rejects clean-tree gate
    (repo / ".gitignore").write_text("ignored.tmp\n", encoding="utf-8")
    (repo / "ignored.tmp").write_text("secret\n", encoding="utf-8")
    with pytest.raises(entry.CheckError, match="Working tree is not clean"):
        entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)
    (repo / "ignored.tmp").unlink()
    (repo / ".gitignore").unlink()

    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as reader:
        assert reader.main_pin == main_tip
        assert reader.is_ancestor(c_t, c_f, strict=True)
        assert not reader.is_ancestor(c_f, c_t, strict=True)
        assert not reader.is_ancestor(c_t, c_t, strict=True)
        assert reader.is_ancestor(c_t, c_t, strict=False)
        with pytest.raises(entry.CheckError, match="not on the first-parent"):
            reader.first_parent_position(c_t)
        assert reader.verify_immutable_first_parent_addition("side.txt")[0] == c_m
        assert reader.verify_immutable_first_parent_addition("auth/ok.json")[0] == c_f
        assert (
            reader.verify_immutable_first_parent_addition("base.txt", allow_root_introduction=True)[
                0
            ]
            == c_a
        )
        with pytest.raises(entry.CheckError, match="cannot be introduced in root commit"):
            reader.verify_immutable_first_parent_addition("base.txt", allow_root_introduction=False)
        for bad_path in ("bad/mode.txt", "bad/revert.txt", "bad/readd.txt", "bad/oldname.txt"):
            with pytest.raises(entry.CheckError, match="modified, mode-changed, or deleted"):
                reader.verify_immutable_first_parent_addition(bad_path)

    # Absent K15 tag fails and marks reader failed (B-2)
    r_k15 = entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)
    with pytest.raises(entry.CheckError, match="Git command failed"):
        r_k15.verify_k15_v02_tag_ref()
    with pytest.raises(entry.CheckError, match="previously failed"):
        r_k15.close()

    # Missing non-first-parent reachable commit fails full-graph check
    obj_path = repo / ".git" / "objects" / c_t[:2] / c_t[2:]
    os.chmod(obj_path, 0o644)
    obj_path.unlink()
    with pytest.raises(entry.CheckError, match="Missing or malformed Git object"):
        entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)


def test_cat_file_batch_cumulative_stdout_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Cumulative stdout cap across multiple objects in _CatFileBatch."""
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    cum_repo = tmp_path / "cum_cap_repo"
    _init_formal_temp_repo(cum_repo)
    _commit_file(cum_repo, "f1.bin", b"A" * 500, "f1")
    c_cum2 = _commit_file(cum_repo, "f2.bin", b"B" * 500, "f2")
    _pin_local_main(cum_repo, c_cum2)
    r_cum = entry.StrictOfflineGitReader(str(cum_repo), git_pin=git_pin)
    with monkeypatch.context() as mp:
        mp.setattr(entry, "GIT_STDOUT_LIMIT", r_cum._batch._stdout_total + 700)
        r_cum.read_blob_at_commit(c_cum2, "f1.bin")
        with pytest.raises(entry.CheckError, match="cumulative stdout exceeded 64 MiB limit"):
            r_cum.read_blob_at_commit(c_cum2, "f2.bin")
    with pytest.raises(entry.CheckError, match="previously failed"):
        r_cum.close()


def test_reader_failed_state_blocks_cached_reads(tmp_path: Path):
    """After a non-batch reader failure sets _failed=True, even cached reads must be rejected (B-2)."""
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    repo = tmp_path / "fail_cache_repo"
    _init_formal_temp_repo(repo)
    c1 = _commit_file(repo, "cached.txt", b"hello\n", "c1")
    _pin_local_main(repo, c1)
    r = entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)
    # Prime blob cache while healthy
    assert r.read_blob_at_commit(c1, "cached.txt")[0] == b"hello\n"
    # Trigger a reader-level failure
    with pytest.raises(entry.CheckError, match="Git command failed"):
        r.verify_k15_v02_tag_ref()
    assert r._failed
    # Subsequent cached read must still fail because reader is failed/closed
    with pytest.raises(entry.CheckError, match="closed or failed"):
        r.read_blob_at_commit(c1, "cached.txt")
    with pytest.raises(entry.CheckError, match="previously failed"):
        r.close()


def test_decisions_11a_rename_into_path_modes_and_symlink_rejection(tmp_path: Path):
    """Test DECISIONS-11 §4 & DECISIONS-11A N5 (pending owner approval) and root commit."""
    repo = tmp_path / "d11a_repo"
    _init_formal_temp_repo(repo)
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    c_root = _commit_file(repo, "root.txt", b"root\n", "root")
    _commit_file(repo, "staging/draft.json", b'{"a":1}\n', "stage draft")
    (repo / "auth").mkdir(exist_ok=True)
    _git(repo, "mv", "staging/draft.json", "auth/renamed_in.json")
    _git(repo, "commit", "-m", "rename into fixed path")
    c_renamed_in = _git(repo, "rev-parse", "HEAD")

    _commit_file(repo, "staging/draft2.json", b'{"b":2}\n', "stage draft2")
    _git(repo, "mv", "staging/draft2.json", "auth/move_cycle.json")
    _git(repo, "commit", "-m", "rename into move_cycle")
    _git(repo, "mv", "auth/move_cycle.json", "staging/away.json")
    _git(repo, "commit", "-m", "move away")
    _git(repo, "mv", "staging/away.json", "auth/move_cycle.json")
    _git(repo, "commit", "-m", "move back")

    c_exec_ok = _commit_file(repo, "auth/exec_ok.json", b'{"e":1}\n', "add 755 ok", mode=0o755)
    _commit_file(repo, "auth/exec_changed.json", b'{"e":2}\n', "add 755", mode=0o755)
    _commit_file(repo, "auth/exec_changed.json", b'{"e":2}\n', "chmod 644", mode=0o644)

    (repo / "auth" / "sym_entry.json").symlink_to("../root.txt")
    _git(repo, "add", "auth/sym_entry.json")
    _git(repo, "commit", "-m", "add symlink")
    _pin_local_main(repo)

    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as reader:
        assert (
            reader.verify_immutable_first_parent_addition("auth/renamed_in.json")[0] == c_renamed_in
        )
        assert reader.verify_immutable_first_parent_addition("auth/exec_ok.json")[0] == c_exec_ok
        assert (
            reader.verify_immutable_first_parent_addition("root.txt", allow_root_introduction=True)[
                0
            ]
            == c_root
        )
        with pytest.raises(entry.CheckError, match="cannot be introduced in root commit"):
            reader.verify_immutable_first_parent_addition("root.txt", allow_root_introduction=False)
        with pytest.raises(entry.CheckError, match="modified, mode-changed, or deleted"):
            reader.verify_immutable_first_parent_addition("auth/move_cycle.json")
        with pytest.raises(entry.CheckError, match="modified, mode-changed, or deleted"):
            reader.verify_immutable_first_parent_addition("auth/exec_changed.json")
        with pytest.raises(entry.CheckError, match="not a regular file"):
            reader.verify_immutable_first_parent_addition("auth/sym_entry.json")


# ---------------------------------------------------------------------------
# 7. End-to-end offline authorization chain, K15, deployment (B-7, B-8),
#    and real `-I -S -B` file-entry bootstrap (B-5, B-6, A2)
# ---------------------------------------------------------------------------


_ORIG_ENTRY_GIT_PINS = (
    entry.K15_V02_TAG_OBJECT,
    entry.K15_V02_TAG_COMMIT,
    entry.K15_FREEZE_AMENDMENT_INTRO,
    entry.K15_FREEZE_AMENDMENT_BLOB,
    entry.SCOPE_REGISTRATION_COMMIT,
    entry.EXECUTION_REGISTRATION_COMMIT,
    dict(entry.HISTORICAL_OLD_PROFILE_SHAS),
)


@pytest.fixture(autouse=True)
def _restore_entry_git_pins():
    """Restore module-level Git pin constants after each test when synthetic e2e repos rebind them."""
    try:
        yield
    finally:
        (
            entry.K15_V02_TAG_OBJECT,
            entry.K15_V02_TAG_COMMIT,
            entry.K15_FREEZE_AMENDMENT_INTRO,
            entry.K15_FREEZE_AMENDMENT_BLOB,
            entry.SCOPE_REGISTRATION_COMMIT,
            entry.EXECUTION_REGISTRATION_COMMIT,
            old_prof_shas,
        ) = _ORIG_ENTRY_GIT_PINS
        entry.HISTORICAL_OLD_PROFILE_SHAS = dict(old_prof_shas)


def _build_end_to_end_temp_repo(tmp_path: Path, *, raw_entry: bool = False) -> dict[str, object]:
    """Build a self-contained non-shallow synthetic repo via git init + git archive HEAD.

    Never clones REPO_ROOT, so the temporary checkout is completely independent of the
    source repository's depth (.git/shallow in CI actions/checkout), alternates, or hooks.
    """
    import io
    import tarfile

    repo = tmp_path / "e2e_checkout"
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    (repo / ".git" / "config").write_bytes(SPEC_GIT_CONFIG_BYTES)

    archive_proc = subprocess.run(
        [REAL_GIT, "-C", str(REPO_ROOT), "archive", "--format=tar", "HEAD"],
        check=True,
        capture_output=True,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
        timeout=15.0,
    )
    with tarfile.open(fileobj=io.BytesIO(archive_proc.stdout), mode="r:") as tf:
        tf.extractall(repo, filter="data")

    # Stage authorizations are added after the synthetic freeze tag.
    for auth_path in SPEC_AUTH_PATHS.values():
        (repo / auth_path).unlink(missing_ok=True)

    # Separate v0.2-final base, freeze amendment introduction, and scope registration into
    # deterministic first-parent commits on main so K15 and scope-registration checks work
    # identically whether REPO_ROOT is a full clone or a depth-1 CI shallow clone.
    freeze_path = repo / entry.K15_FREEZE_AMENDMENT_PATH
    freeze_orig_obj = json.loads(freeze_path.read_text(encoding="utf-8"))
    freeze_path.unlink()

    scope_path = repo / SPEC_SCOPE_REGISTRATION_PATH
    scope_orig_bytes = scope_path.read_bytes()
    scope_path.unlink()

    # Main already carries the real execution registration; capture its bytes and unlink so it is introduced once later.
    exec_bytes = (repo / SPEC_EXECUTION_REGISTRATION_PATH).read_bytes()
    (repo / SPEC_EXECUTION_REGISTRATION_PATH).unlink(missing_ok=True)

    gb10_old_sha = hashlib.sha256((repo / "profiles" / "gb10.json").read_bytes()).hexdigest()

    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "synthetic v0.2-final base")
    v02_commit = _git(repo, "rev-parse", "HEAD")
    _git(repo, "tag", "-a", "v0.2-final", "-m", "synthetic v0.2-final", v02_commit)
    v02_tag_obj = _git(repo, "rev-parse", "--verify", SPEC_K15_V02_TAG_REF)

    freeze_synth_obj = copy.deepcopy(freeze_orig_obj)
    freeze_synth_obj["build"]["commit"] = v02_commit
    freeze_synth_obj["tag_object"] = v02_tag_obj
    freeze_synth_bytes = (json.dumps(freeze_synth_obj, indent=2, sort_keys=False) + "\n").encode(
        "utf-8"
    )
    freeze_commit = _commit_file(
        repo, entry.K15_FREEZE_AMENDMENT_PATH, freeze_synth_bytes, "add synthetic freeze amendment"
    )
    freeze_blob_oid = _git(repo, "rev-parse", f"HEAD:{entry.K15_FREEZE_AMENDMENT_PATH}")

    scope_commit = _commit_file(
        repo, SPEC_SCOPE_REGISTRATION_PATH, scope_orig_bytes, "add scope registration"
    )
    exec_sha = hashlib.sha256(exec_bytes).hexdigest()
    exec_commit = _commit_file(
        repo, SPEC_EXECUTION_REGISTRATION_PATH, exec_bytes, "add execution reg"
    )

    # Bind synthetic repo pins both in-process (restored by _restore_entry_git_pins) and in the
    # temporary checkout's validation/v03_check_fit.py (exact-length literal replacements so line
    # numbers and APPROVED_CHECKER_LAUNCH_SITES stay unchanged).
    (
        orig_v02_tag_obj,
        orig_v02_commit,
        orig_freeze_intro,
        orig_freeze_blob,
        orig_scope_commit,
        orig_exec_commit,
        orig_old_prof_shas,
    ) = _ORIG_ENTRY_GIT_PINS
    orig_gb10_old_sha = orig_old_prof_shas["profiles/gb10.json"]

    entry.K15_V02_TAG_OBJECT = v02_tag_obj
    entry.K15_V02_TAG_COMMIT = v02_commit
    entry.K15_FREEZE_AMENDMENT_INTRO = freeze_commit
    entry.K15_FREEZE_AMENDMENT_BLOB = freeze_blob_oid
    entry.SCOPE_REGISTRATION_COMMIT = scope_commit
    entry.EXECUTION_REGISTRATION_COMMIT = exec_commit
    entry.HISTORICAL_OLD_PROFILE_SHAS = {
        **orig_old_prof_shas,
        "profiles/gb10.json": gb10_old_sha,
    }

    # In the temporary repo copy ONLY, equip validation/v03_check_fit.py with a __main__
    # driver so __main__.__file__ == <repo>/validation/v03_check_fit.py (DECISIONS-20 §4)
    # without adding any test hook to the real production file.
    orig_entry_src = Path(entry.__file__).read_text(encoding="utf-8")
    patched_entry_src = (
        orig_entry_src.replace(orig_v02_tag_obj, v02_tag_obj)
        .replace(orig_v02_commit, v02_commit)
        .replace(orig_freeze_intro, freeze_commit)
        .replace(orig_freeze_blob, freeze_blob_oid)
        .replace(orig_scope_commit, scope_commit)
        .replace(orig_exec_commit, exec_commit)
        .replace(orig_gb10_old_sha, gb10_old_sha)
    )
    if raw_entry:
        (repo / "validation" / "v03_check_fit.py").write_text(patched_entry_src, encoding="utf-8")
    else:
        main_block = (
            'if __name__ == "__main__":\n'
            "    try:\n"
            "        raise SystemExit(main())\n"
            "    except KeyboardInterrupt:\n"
            "        raise SystemExit(EXIT_INTERRUPTED) from None"
        )
        assert main_block in patched_entry_src
        driver_tail = textwrap.dedent(
            """\
            if __name__ == "__main__":
                _co, _def_sys_path = prepare_entry_sys_path()
                if len(sys.argv) >= 3 and sys.argv[2] == "--pollute-validation-ns":
                    sys.modules["validation"].__path__.append(sys.argv[3])
                if len(sys.argv) >= 3 and sys.argv[2] == "--prepend-checkout":
                    sys.path[:] = [_co, *_def_sys_path]
                _res = bootstrap_checker_context(
                    stage="matrix",
                    deployment_path=sys.argv[1],
                    default_sys_path=_def_sys_path,
                )
                _out = {
                    "checkout": _res["checkout"],
                    "verified": sorted(_res["verified_modules"].keys()),
                    "loaded": sorted(sys.modules.keys()),
                    "arch": _res["checker_environment"]["architecture"],
                    "checker_sys_path": _res["checker_sys_path"],
                    "json_file": json.__file__,
                }
                _res["private_dir"].close()
                _res["public_dir"].close()
                print(json.dumps(_out))
            """
        )
        (repo / "validation" / "v03_check_fit.py").write_text(
            patched_entry_src.replace(main_block, driver_tail, 1),
            encoding="utf-8",
        )
    shutil.copy2(Path(checker.__file__), repo / "validation" / "v03_fit_checker.py")

    # Ensure all 3 fitting roots exist in this synthetic checkout (v03_fit_environment.py may be unmerged)
    for fit_root in SPEC_FIT_REQUIRED_CODE_PATHS:
        fp = repo / fit_root
        if not fp.exists():
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(
                "# Synthetic fitting root placeholder for Part 1 test\n", encoding="utf-8"
            )

    env_obj = {
        "git": {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256},
        "python": {
            "implementation": "cpython",
            "version": NO_SYMLINK_PROBE["version"],
            "executable_sha256": NO_SYMLINK_PYTHON_SHA256,
        },
        "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
        "libraries": _spec_env_libraries(),
        "dependency_wheels": [],
        "openblas_version": "0.3.34.237.2",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
    }
    env_raw = _canon_json(env_obj)
    env_sha = hashlib.sha256(env_raw).hexdigest()
    _commit_file(repo, "validation/v03-fit-environment.json", env_raw, "add fit env expectation")

    if _git(repo, "status", "--porcelain"):
        _git(repo, "add", "validation")
        _git(repo, "commit", "-m", "pin checker part 1 and synthetic roots")

    tag_commit = _git(repo, "rev-parse", "HEAD")
    _git(repo, "tag", "-a", "v0.3-final-2", "-m", "synthetic v0.3-final-2", tag_commit)
    tag_obj = _git(repo, "rev-parse", "--verify", SPEC_V03_TAG_REF)

    cmp_map = {
        p: hashlib.sha256((repo / p).read_bytes()).hexdigest()
        for p in ("validation/v03_check_fit.py", "validation/v03_fit_checker.py")
    }
    fit_map = {
        p: hashlib.sha256((repo / p).read_bytes()).hexdigest() for p in SPEC_FIT_REQUIRED_CODE_PATHS
    }

    pub_id = _make_root_dir(tmp_path / "public_root", "public_output", nonce="a" * 32)
    priv_id = _make_root_dir(tmp_path / "private_root", "private_evidence", nonce="b" * 32)
    ext_in = tmp_path / "ext_inputs"
    for sub in ("hist", "ir", "build", "numpy_root", "fw_root"):
        (ext_in / sub).mkdir(parents=True)

    file_sys_path = [*NO_SYMLINK_PROBE["sys_path"], str(repo)]
    producer_import_paths = [
        *NO_SYMLINK_PROBE["sys_path"],
        str(ext_in / "numpy_root"),
        str(ext_in / "fw_root"),
        str(repo),
    ]

    def _make_deployment(stage_name: str, nonce: str) -> tuple[Path, str, dict]:
        dep_obj = {
            "stage": stage_name,
            "nonce": nonce,
            "output_root": pub_id,
            "private_evidence_root": priv_id,
            "checkout": str(repo),
            "input_roots": {
                "historical_inputs": {"path": str(ext_in / "hist")},
                "historical_ir": {"path": str(ext_in / "ir")},
                "build": {"path": str(ext_in / "build")},
            },
            "runtime": {
                "interpreter": NO_SYMLINK_PYTHON,
                "numpy_wheel": str(ext_in / "build" / "numpy.whl"),
                "numpy_root": str(ext_in / "numpy_root"),
                "formal_wheel": {
                    "distribution": "virtualgpu",
                    "version": "0.3.0",
                    "archive": str(ext_in / "build" / "virtualgpu-0.3.0.whl"),
                    "root": str(ext_in / "fw_root"),
                    "modules": [["virtualgpu", "virtualgpu/__init__.py"]],
                },
                "dependency_wheels": [],
                "libraries": _spec_dep_libraries(),
                "standard_library": {"roots": NO_SYMLINK_PROBE["roots"]},
                "import_paths": producer_import_paths,
                "expectation": str(tmp_path / SPEC_PRIVATE_RUNTIME_FILENAME),
                "runtime_expectation_sha256": "4" * 64,
            },
        }
        dep_path = tmp_path / "deployments" / f"v03-{stage_name}-deployment.json"
        dep_sha = _write_canonical(dep_path, dep_obj)
        return dep_path, dep_sha, dep_obj

    mat_dep_path, mat_dep_sha, mat_dep_obj = _make_deployment("matrix", "c" * 32)
    fit_dep_path, fit_dep_sha, _ = _make_deployment("fit", "d" * 32)

    common_ident = {
        "revision": tag_commit,
        "tag_object": tag_obj,
        "build": {
            "commit": tag_commit,
            "dirty": False,
            "result_class": "formal",
            "wheel_sha256": "5" * 64,
        },
        "profiles": {
            dev: {"path": p_path, "sha256": p_sha}
            for dev, (p_path, p_sha) in SPEC_APPROVED_PROFILES.items()
        },
        "registrations": {
            "scope": {
                "commit": scope_commit,
                "path": SPEC_SCOPE_REGISTRATION_PATH,
                "sha256": SPEC_SCOPE_REGISTRATION_SHA256,
            },
            "execution": {
                "commit": exec_commit,
                "path": SPEC_EXECUTION_REGISTRATION_PATH,
                "sha256": exec_sha,
            },
        },
    }

    matrix_auth = {
        **common_ident,
        "status": "matrix_approved",
        "timestamp_utc": "2026-11-30T10:00:00.000000+00:00",
        "output_names": SPEC_STAGE_OUTPUT_NAMES["matrix"],
        "historical_inputs_sha256": SPEC_HISTORICAL_INPUTS_SHA256,
        "fit_code_sha256": fit_map,
        "comparison_code_sha256": cmp_map,
        "environment_expectation": {
            "path": "validation/v03-fit-environment.json",
            "sha256": env_sha,
        },
        "build_receipt": {"path": "v03-fit-build-receipt.json", "sha256": "6" * 64},
        "deployment_sha256": mat_dep_sha,
    }
    _commit_file(repo, SPEC_AUTH_PATHS["matrix"], _canon_json(matrix_auth), "auth matrix")

    fit_auth = {
        **common_ident,
        "status": "fit_approved",
        "timestamp_utc": "2026-11-30T11:00:00.000000+00:00",
        "output_names": SPEC_STAGE_OUTPUT_NAMES["fit"],
        "matrix_run": {"path": "v03-matrix-run.json", "sha256": "7" * 64},
        "matrix": {"path": "v03-fit-matrix.json", "sha256": "8" * 64},
        "row_inventory": {"path": "v03-fit-row-inventory.json", "sha256": "9" * 64},
        "stage1_receipt": {"path": "v03-fit-stage1-receipt.json", "sha256": "a" * 64},
        "deployment_sha256": fit_dep_sha,
    }
    _commit_file(repo, SPEC_AUTH_PATHS["fit"], _canon_json(fit_auth), "auth fit")

    _pin_local_main(repo)
    _git(repo, "checkout", "--detach", tag_commit)

    return {
        "repo": repo,
        "tag_commit": tag_commit,
        "v02_tag_obj": v02_tag_obj,
        "v02_tag_commit": v02_commit,
        "scope_commit": scope_commit,
        "boot_entry": repo / "validation" / "v03_check_fit.py",
        "mat_dep_path": mat_dep_path,
        "mat_dep_sha": mat_dep_sha,
        "mat_dep_obj": mat_dep_obj,
        "matrix_auth": matrix_auth,
        "fit_auth": fit_auth,
        "common_ident": common_ident,
        "file_sys_path": file_sys_path,
    }


def test_e2e_bootstrap_k15_auths_and_b5_b7_b8_counterexamples(tmp_path: Path):
    ctx = _build_end_to_end_temp_repo(tmp_path)
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    # 1. Offline authorization chain (matrix & fit only; prediction rejected per B-7) + K15
    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as reader:
        assert reader.verify_k15_v02_tag_ref() == (ctx["v02_tag_obj"], ctx["v02_tag_commit"])
        auths = entry.load_verified_authorizations(reader, up_to_stage="fit")
        assert set(auths.keys()) == {"matrix", "fit"}
        with pytest.raises(entry.CheckError, match="only 'matrix' or 'fit'"):
            entry.load_verified_authorizations(reader, up_to_stage="prediction")

    # 2. Real `-I -S -B` file-entry bootstrap succeeds (with full A2 import_paths & B-6 maps/exe)
    proc_ok = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", str(ctx["boot_entry"]), str(ctx["mat_dep_path"])],
        check=True,
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    boot = json.loads(proc_ok.stdout)
    assert boot["checkout"] == str(repo)
    assert boot["arch"] == "x86_64"
    assert boot["checker_sys_path"] == ctx["file_sys_path"]
    assert set(boot["verified"]) == {
        "validation/v03_check_fit.py",
        "validation/v03_fit_checker.py",
    }
    # Restored old #2: verify forbidden producer/third-party modules are absent from loaded sys.modules
    loaded_set = set(boot["loaded"])
    for forbidden_mod in (
        "numpy",
        "torch",
        "triton",
        "virtualgpu",
        "validation.v03_approvals",
        "validation.v03_artifacts",
        "validation.v03_plan",
    ):
        assert forbidden_mod not in loaded_set

    # Restored old #2 & kills IM11: wrong expected_deployment_sha256 rejected
    with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
        entry.load_verified_checker_deployment(
            str(ctx["mat_dep_path"]),
            expected_stage="matrix",
            expected_deployment_sha256="0" * 64,
            expected_checkout=str(repo),
        )

    # 3. B-5 (B2): `-c` invocation MUST be rejected (__main__ has no __file__)
    proc_c = subprocess.run(
        [
            NO_SYMLINK_PYTHON,
            "-I",
            "-S",
            "-B",
            "-c",
            "import sys; d=list(sys.path); sys.path.append(sys.argv[1]); from validation import v03_check_fit as e; e.bootstrap_checker_context(stage='matrix', deployment_path=sys.argv[2], default_sys_path=d)",
            str(repo),
            str(ctx["mat_dep_path"]),
        ],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert proc_c.returncode != 0 and "__main__ must be a real file" in proc_c.stderr

    # 3b. DECISIONS-17A: real file entry with shadowing json.py in checkout loads stdlib json
    shadow_dir = tmp_path / "shadow_checkout"
    shadow_dir.mkdir()
    (shadow_dir / "json.py").write_text(
        "raise RuntimeError('SHADOW_JSON_LOADED')\n", encoding="utf-8"
    )
    shadow_entry = shadow_dir / "entry_append.py"
    shadow_entry.write_text(
        "import os, sys; sys.path.append(os.path.dirname(os.path.abspath(__file__))); import json; print(json.__file__)\n",
        encoding="utf-8",
    )
    p_append = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", str(shadow_entry)],
        check=True,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    assert str(shadow_dir) not in p_append.stdout
    shadow_prepend = shadow_dir / "entry_prepend.py"
    shadow_prepend.write_text(
        "import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import json\n",
        encoding="utf-8",
    )
    p_prepend = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", str(shadow_prepend)],
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    assert p_prepend.returncode != 0 and "SHADOW_JSON_LOADED" in p_prepend.stderr

    # 3c. DECISIONS-20 §4: pre-Git sys.path check catches prepended checkout immediately
    proc_prep = subprocess.run(
        [
            NO_SYMLINK_PYTHON,
            "-I",
            "-S",
            "-B",
            str(ctx["boot_entry"]),
            str(ctx["mat_dep_path"]),
            "--prepend-checkout",
        ],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert (
        proc_prep.returncode != 0
        and "actual sys.path disagrees with default_sys_path + checkout" in proc_prep.stderr
    )

    # 4. B-5 (B1) / DECISIONS-20 §4: non-entry runner rejected as __main__
    evil_mod = tmp_path / "evil_helper.py"
    evil_mod.write_text("X = 1\n", encoding="utf-8")
    evil_runner = tmp_path / "evil_runner.py"
    evil_runner.write_text(
        textwrap.dedent(
            """
            import importlib.util, sys
            d = list(sys.path)
            spec = importlib.util.spec_from_file_location("evil_helper", sys.argv[3])
            m = importlib.util.module_from_spec(spec)
            sys.modules["evil_helper"] = m
            spec.loader.exec_module(m)
            sys.path.append(sys.argv[1])
            from validation import v03_check_fit as e
            e.bootstrap_checker_context(stage="matrix", deployment_path=sys.argv[2], default_sys_path=d)
            """
        ),
        encoding="utf-8",
    )
    proc_evil = subprocess.run(
        [
            NO_SYMLINK_PYTHON,
            "-I",
            "-S",
            "-B",
            str(evil_runner),
            str(repo),
            str(ctx["mat_dep_path"]),
            str(evil_mod),
        ],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert (
        proc_evil.returncode != 0
        and "__main__ must be the exact checker entry file" in proc_evil.stderr
    )

    # 5. B-5 (B3): producer module validation.v03_historical_fit rejected pre-auth
    fake_prod = type(sys)("validation.v03_historical_fit")
    sys.modules["validation.v03_historical_fit"] = fake_prod
    try:
        with pytest.raises(entry.CheckError, match="Forbidden pre-authorization module"):
            entry.verify_no_forbidden_preauth_modules()
    finally:
        sys.modules.pop("validation.v03_historical_fit", None)

    # 5b. B-5 (B4): polluted namespace package validation.__path__ rejected
    ext_ns = tmp_path / "ext_validation_ns"
    ext_ns.mkdir()
    proc_ns = subprocess.run(
        [
            NO_SYMLINK_PYTHON,
            "-I",
            "-S",
            "-B",
            str(ctx["boot_entry"]),
            str(ctx["mat_dep_path"]),
            "--pollute-validation-ns",
            str(ext_ns),
        ],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert (
        proc_ns.returncode != 0
        and "Namespace package __path__ outside allowed directories" in proc_ns.stderr
    )

    # 5c. B-7 (G8): fit_code_sha256 missing required root rejected in schema
    bad_mat_missing_fit = copy.deepcopy(ctx["matrix_auth"])
    bad_mat_missing_fit["fit_code_sha256"] = {"nonexistent/bogus_fitter.py": "0" * 64}
    with pytest.raises(entry.CheckError, match="missing required code root"):
        entry._validate_auth_schema("matrix", bad_mat_missing_fit)

    # 6. B-8 (R1, R2): malformed PrivateCoreWheel & overlapping input_roots / bad expectation basename
    dep_bad_fw = copy.deepcopy(ctx["mat_dep_obj"])
    dep_bad_fw["runtime"]["formal_wheel"] = {"archive": "../evil.whl", "bogus": 1}
    p_bad_fw = tmp_path / "bad_fw" / "v03-matrix-deployment.json"
    sha_bad_fw = _write_canonical(p_bad_fw, dep_bad_fw)
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry.load_verified_checker_deployment(
            str(p_bad_fw),
            expected_stage="matrix",
            expected_deployment_sha256=sha_bad_fw,
            expected_checkout=str(repo),
        )

    dep_bad_exp = copy.deepcopy(ctx["mat_dep_obj"])
    dep_bad_exp["runtime"]["expectation"] = str(tmp_path / "private_root" / "wrong-name.json")
    p_bad_exp = tmp_path / "bad_exp" / "v03-matrix-deployment.json"
    sha_bad_exp = _write_canonical(p_bad_exp, dep_bad_exp)
    with pytest.raises(entry.CheckError, match="basename must be v03-fit-private-runtime.json"):
        entry.load_verified_checker_deployment(
            str(p_bad_exp),
            expected_stage="matrix",
            expected_deployment_sha256=sha_bad_exp,
            expected_checkout=str(repo),
        )

    dep_bad_in = copy.deepcopy(ctx["mat_dep_obj"])
    dep_bad_in["input_roots"]["historical_inputs"]["path"] = str(repo / "inside_checkout")
    p_bad_in = tmp_path / "bad_in" / "v03-matrix-deployment.json"
    sha_bad_in = _write_canonical(p_bad_in, dep_bad_in)
    with pytest.raises(entry.CheckError, match="must be outside checkout"):
        entry.load_verified_checker_deployment(
            str(p_bad_in),
            expected_stage="matrix",
            expected_deployment_sha256=sha_bad_in,
            expected_checkout=str(repo),
        )

    # Restored old #2: matrix.json modified in a subsequent commit on main is rejected end-to-end
    _git(repo, "checkout", "main")
    tampered_mat = copy.deepcopy(ctx["matrix_auth"])
    tampered_mat["timestamp_utc"] = "2026-11-30T10:00:01.000000+00:00"
    _commit_file(repo, SPEC_AUTH_PATHS["matrix"], _canon_json(tampered_mat), "tamper matrix auth")
    _pin_local_main(repo)
    _git(repo, "checkout", "--detach", str(ctx["tag_commit"]))
    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as reader_tampered:
        with pytest.raises(entry.CheckError, match="modified, mode-changed, or deleted"):
            entry.load_verified_authorizations(reader_tampered, up_to_stage="matrix")


# ---------------------------------------------------------------------------
# 8. §6 & B-9 Strict v10 Stage 1 & Stage 2 receipt validation
# ---------------------------------------------------------------------------


def _sample_identity() -> dict:
    return {
        "revision": "1" * 40,
        "tag_object": "2" * 40,
        "build": {
            "commit": "1" * 40,
            "dirty": False,
            "result_class": "formal",
            "wheel_sha256": "3" * 64,
        },
        "profiles": {
            dev: {"path": p_path, "sha256": p_sha}
            for dev, (p_path, p_sha) in SPEC_APPROVED_PROFILES.items()
        },
        "registrations": {
            "scope": {
                "commit": entry.SCOPE_REGISTRATION_COMMIT,
                "path": SPEC_SCOPE_REGISTRATION_PATH,
                "sha256": SPEC_SCOPE_REGISTRATION_SHA256,
            },
            "execution": {
                "commit": entry.EXECUTION_REGISTRATION_COMMIT,
                "path": SPEC_EXECUTION_REGISTRATION_PATH,
                "sha256": entry.EXECUTION_REGISTRATION_SHA256,
            },
        },
    }


def _sample_diff() -> dict:
    return {
        "official": "1.0",
        "reference": "1.0",
        "absolute": "0",
        "relative": "0",
        "normalized": "0",
    }


def _sample_b_result(family: str) -> dict:
    w = SPEC_FAMILY_FEATURE_WIDTH[family]
    return {
        "pass": True,
        "checked_rows": SPEC_FAMILY_ROW_COUNTS[family],
        "failures": [],
        "maxima": {"a": "0", "b": "0", "c": "0", "d": "0", "e": "0"},
        "e_worst_row": None,
        "diagnostics": {
            "center": [_sample_diff() for _ in range(w)],
            "scale": [_sample_diff() for _ in range(w)],
            "intercept": _sample_diff(),
            "weights": [_sample_diff() for _ in range(w)],
            "kappa_inf": "12.5",
            "residual_l2_approx": "0.0001",
        },
    }


def _base_stage1_receipt() -> dict:
    return {
        "identity": _sample_identity(),
        "timestamp_utc": "2026-11-30T12:00:00.000000+00:00",
        "status": "PASS",
        "authorization": {
            "path": SPEC_AUTH_PATHS["matrix"],
            "commit": "a" * 40,
            "sha256": "b" * 64,
        },
        "deployment_sha256": "c" * 64,
        "comparison_code_sha256": {
            "validation/v03_check_fit.py": "d" * 64,
            "validation/v03_fit_checker.py": "e" * 64,
        },
        "private_environment_sha256": "f" * 64,
        "stage": 1,
        "matrix_run": {"path": "v03-matrix-run.json", "sha256": "1" * 64},
        "matrix": {"path": "v03-fit-matrix.json", "sha256": "2" * 64},
        "row_inventory": {"path": "v03-fit-row-inventory.json", "sha256": "3" * 64},
        "environment_receipt": {"path": "v03-matrix-environment-receipt.json", "sha256": "4" * 64},
        "families": {
            "gemm": {"pass": True, "checked_rows": 3612, "failures": []},
            "attention": {"pass": True, "checked_rows": 1128, "failures": []},
        },
    }


def _base_stage2_receipt() -> dict:
    return {
        "identity": _sample_identity(),
        "timestamp_utc": "2026-11-30T13:00:00.000000+00:00",
        "status": "PASS",
        "authorization": {"path": SPEC_AUTH_PATHS["fit"], "commit": "a" * 40, "sha256": "b" * 64},
        "deployment_sha256": "c" * 64,
        "comparison_code_sha256": {
            "validation/v03_check_fit.py": "d" * 64,
            "validation/v03_fit_checker.py": "e" * 64,
        },
        "private_environment_sha256": "f" * 64,
        "stage": 2,
        "matrix_run": {"path": "v03-matrix-run.json", "sha256": "1" * 64},
        "fit_run": {"path": "v03-fit-run.json", "sha256": "2" * 64},
        "matrix": {"path": "v03-fit-matrix.json", "sha256": "3" * 64},
        "row_inventory": {"path": "v03-fit-row-inventory.json", "sha256": "4" * 64},
        "fits": {"path": "v03-fit-bundle.json", "sha256": "5" * 64},
        "stage1_receipt": {"path": "v03-fit-stage1-receipt.json", "sha256": "6" * 64},
        "environment_receipt": {"path": "v03-fit-environment-receipt.json", "sha256": "7" * 64},
        "epsilon": "0.000001",
        "penalty": "1.0",
        "families": {
            "gemm": {
                "class_a": {"pass": True, "checked_rows": 3612, "failures": []},
                "class_b": _sample_b_result("gemm"),
            },
            "attention": {
                "class_a": {"pass": True, "checked_rows": 1128, "failures": []},
                "class_b": _sample_b_result("attention"),
            },
        },
    }


def test_v10_receipts_valid_pass_fail_and_b9_semantics():
    entry.validate_stage1_receipt(_base_stage1_receipt())
    entry.validate_stage2_receipt(_base_stage2_receipt())

    # Restored old #36: valid Stage 1 coverage FAIL receipt accepted
    s1_cov_fail = _base_stage1_receipt()
    s1_cov_fail["status"] = "FAIL"
    s1_cov_fail["families"]["gemm"]["pass"] = False
    s1_cov_fail["families"]["gemm"]["failures"] = [
        {"rule": "coverage", "row_index": None, "field": None}
    ]
    entry.validate_stage1_receipt(s1_cov_fail)

    # Valid FAIL with arithmetic + B_e on DIFFERENT rows and maxima.e = None
    s2_ok_mixed = _base_stage2_receipt()
    s2_ok_mixed["status"] = "FAIL"
    s2_ok_mixed["families"]["gemm"]["class_b"]["pass"] = False
    s2_ok_mixed["families"]["gemm"]["class_b"]["maxima"]["e"] = None
    s2_ok_mixed["families"]["gemm"]["class_b"]["failures"] = [
        {"rule": "B_e", "row_index": 1, "field": None},
        {"rule": "arithmetic", "row_index": 2, "field": None},
    ]
    entry.validate_stage2_receipt(s2_ok_mixed)

    # -0 accepted as nonnegative Decimal
    s2_negzero = _base_stage2_receipt()
    s2_negzero["families"]["gemm"]["class_b"]["maxima"]["a"] = "-0"
    entry.validate_stage2_receipt(s2_negzero)


@pytest.mark.parametrize(
    ("case_id", "pattern"),
    [
        ("s1_missing_checker_roots", "missing required code root"),
        ("s1_test_path_in_code_map", "test path excluded"),
        ("s1_coverage_plus_value", "sole record"),
        ("s1_leading_zero_index", "invalid value field"),
        ("s1_owner_approved", "exact schema"),
        ("s1_wrong_checked_rows", "must equal 3612"),
        ("s1_status_mismatch", "disagrees with family pass flags"),
        ("s2_missing_checker_roots", "missing required code root"),
        ("s2_negative_maxima_a", "must be nonnegative"),
        ("s2_maxima_e_gt_eps_without_failure", "B_e failures must match"),
        ("s2_wrong_family_worst_row", "unregistered source or family mismatch"),
        ("s2_same_row_be_and_arith", "same row cannot have both B_e and arithmetic"),
        ("s2_arith_nonnull_e", "null maxima.e"),
        ("s2_zero_e_with_worst_row", "must be null when maxima.e is zero"),
        ("s2_disallowed_rule", "disallowed failure rule"),
        ("s2_unsorted_failures", "strictly sorted"),
    ],
)
def test_v10_receipt_b9_counterexamples(case_id: str, pattern: str):
    if case_id.startswith("s1_"):
        rec = _base_stage1_receipt()
        if case_id == "s1_missing_checker_roots":
            rec["comparison_code_sha256"] = {"README.md": "d" * 64}
        elif case_id == "s1_test_path_in_code_map":
            rec["comparison_code_sha256"]["python/tests/test_v03_check_fit.py"] = "a" * 64
        elif case_id == "s1_coverage_plus_value":
            rec["status"] = "FAIL"
            rec["families"]["gemm"]["pass"] = False
            rec["families"]["gemm"]["failures"] = [
                {"rule": "coverage", "row_index": None, "field": None},
                {"rule": "value", "row_index": 0, "field": "measured_ns"},
            ]
        elif case_id == "s1_leading_zero_index":
            rec["status"] = "FAIL"
            rec["families"]["gemm"]["pass"] = False
            rec["families"]["gemm"]["failures"] = [
                {"rule": "value", "row_index": 0, "field": "tile.values[01]"}
            ]
        elif case_id == "s1_owner_approved":
            rec["owner_approved"] = False
        elif case_id == "s1_wrong_checked_rows":
            rec["families"]["gemm"]["checked_rows"] = 100
        elif case_id == "s1_status_mismatch":
            rec["status"] = "FAIL"
        with pytest.raises(entry.CheckError, match=pattern):
            entry.validate_stage1_receipt(rec)
    else:
        rec = _base_stage2_receipt()
        if case_id == "s2_missing_checker_roots":
            rec["comparison_code_sha256"] = {"README.md": "d" * 64}
        elif case_id == "s2_negative_maxima_a":
            rec["families"]["gemm"]["class_b"]["maxima"]["a"] = "-0.1"
        elif case_id == "s2_maxima_e_gt_eps_without_failure":
            rec["families"]["gemm"]["class_b"]["maxima"]["e"] = "0.5"
            rec["families"]["gemm"]["class_b"]["e_worst_row"] = {
                "source": "gb10-v02-gemm",
                "case_id": "c1",
                "config_id": "cfg1",
                "cache": "warm",
            }
        elif case_id == "s2_wrong_family_worst_row":
            rec["families"]["gemm"]["class_b"]["maxima"]["e"] = "0.0000005"
            rec["families"]["gemm"]["class_b"]["e_worst_row"] = {
                "source": "gb10-v02-attention",
                "case_id": "c1",
                "config_id": "cfg1",
                "cache": "warm",
            }
        elif case_id == "s2_same_row_be_and_arith":
            rec["status"] = "FAIL"
            rec["families"]["gemm"]["class_b"]["pass"] = False
            rec["families"]["gemm"]["class_b"]["maxima"]["e"] = None
            rec["families"]["gemm"]["class_b"]["failures"] = [
                {"rule": "B_e", "row_index": 3, "field": None},
                {"rule": "arithmetic", "row_index": 3, "field": None},
            ]
        elif case_id == "s2_arith_nonnull_e":
            rec["status"] = "FAIL"
            rec["families"]["gemm"]["class_b"]["pass"] = False
            rec["families"]["gemm"]["class_b"]["failures"] = [
                {"rule": "arithmetic", "row_index": 5, "field": None}
            ]
        elif case_id == "s2_zero_e_with_worst_row":
            rec["families"]["gemm"]["class_b"]["e_worst_row"] = {
                "source": "gb10-v02-gemm",
                "case_id": "c1",
                "config_id": "cfg1",
                "cache": "warm",
            }
        elif case_id == "s2_disallowed_rule":
            rec["status"] = "FAIL"
            rec["families"]["gemm"]["class_b"]["pass"] = False
            rec["families"]["gemm"]["class_b"]["failures"] = [
                {"rule": "parameters", "row_index": None, "field": None}
            ]
        elif case_id == "s2_unsorted_failures":
            rec["status"] = "FAIL"
            rec["families"]["gemm"]["class_b"]["pass"] = False
            rec["families"]["gemm"]["class_b"]["maxima"]["a"] = "0.1"
            rec["families"]["gemm"]["class_b"]["maxima"]["c"] = "0.1"
            rec["families"]["gemm"]["class_b"]["failures"] = [
                {"rule": "B_c", "row_index": None, "field": "coefficients.intercept"},
                {"rule": "B_a", "row_index": None, "field": "coefficients.center[0]"},
            ]
        with pytest.raises(entry.CheckError, match=pattern):
            entry.validate_stage2_receipt(rec)


def test_attach_stage2_targets_rejects_negative_target():
    with pytest.raises(entry.CheckError, match="nonnegative float"):
        entry.attach_stage2_targets([{"a": 1}], [-0.1])


# ---------------------------------------------------------------------------
# 9. DECISIONS-20 RB-1..RB-5, §5 FD holding, IM01-IM12, and RN-1..RN-4
# ---------------------------------------------------------------------------


def test_rb1_wheel_root_site_packages_and_wheel_member_name_rules(tmp_path: Path):
    """DECISIONS-20 §1 (RB-1): site-packages allowed in wheel roots; wheel member uses _member_name."""
    d_repo = tmp_path / "repo"
    d_np_sp = tmp_path / "venv" / "lib" / "python3.12" / "site-packages" / "numpy_root"
    d_fw_sp = tmp_path / "venv" / "lib" / "python3.12" / "site-packages" / "fw_root"
    for d in (d_repo, d_np_sp, d_fw_sp):
        d.mkdir(parents=True)

    # A1_1b: _validate_fit_runtime_paths accepts producer wheel roots under site-packages
    rt_with_sp = {
        "interpreter": NO_SYMLINK_PYTHON,
        "numpy_wheel": str(tmp_path / "build" / "numpy.whl"),
        "numpy_root": str(d_np_sp),
        "formal_wheel": {
            "distribution": "virtualgpu",
            "version": "0.3.0",
            "archive": str(tmp_path / "build" / "vgpu.whl"),
            "root": str(d_fw_sp),
            "modules": [["virtualgpu", "virtualgpu/-helper@1.py"]],
        },
        "dependency_wheels": [],
        "libraries": _spec_dep_libraries(),
        "standard_library": {"roots": NO_SYMLINK_PROBE["roots"]},
        "import_paths": [*NO_SYMLINK_PROBE["sys_path"], str(d_np_sp), str(d_fw_sp), str(d_repo)],
        "expectation": str(tmp_path / SPEC_PRIVATE_RUNTIME_FILENAME),
        "runtime_expectation_sha256": "4" * 64,
    }
    entry._validate_fit_runtime_paths(rt_with_sp, label="rt")

    # A1_2: WheelRole.member accepts non-private-charset POSIX relative path
    env_wheel = {
        "git": {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256},
        "python": {
            "implementation": "cpython",
            "version": NO_SYMLINK_PROBE["version"],
            "executable_sha256": NO_SYMLINK_PYTHON_SHA256,
        },
        "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
        "libraries": _spec_env_libraries(
            openblas={
                "distribution": "numpy",
                "member": "numpy.libs/libscipy_openblas64_@1.so",
                "sha256": "3" * 64,
            },
        ),
        "dependency_wheels": [],
        "openblas_version": "0.3.34.237.2",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
    }
    entry.validate_fit_environment_expectation(env_wheel)

    # Wheel member rejection counterexamples
    for bad_member, pat in (
        ("", "expected non-empty wheel member path"),
        ("/abs/member.so", "must be relative"),
        ("trailing/", "must be relative"),
        ("a//b.so", "empty, '\\.', or '\\.\\.' segment"),
        ("a/./b.so", "empty, '\\.', or '\\.\\.' segment"),
        ("a/../b.so", "empty, '\\.', or '\\.\\.' segment"),
        ("a\\b.so", "disallowed backslash or NUL"),
        ("a\x00b.so", "disallowed backslash or NUL"),
    ):
        with pytest.raises(entry.CheckError, match=pat):
            entry.validate_wheel_member_path(bad_member, label="m")


def test_rb2_sigchld_non_default_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """DECISIONS-20 §2: refuse to launch Git if SIGCHLD is not SIG_DFL."""
    tiny = tmp_path / "tiny_sig"
    _init_formal_temp_repo(tiny)
    _commit_file(tiny, "a.txt", b"a\n", "c1")
    monkeypatch.setattr(
        signal, "getsignal", lambda sig: signal.SIG_IGN if sig == signal.SIGCHLD else signal.SIG_DFL
    )
    with pytest.raises(entry.CheckError, match="SIGCHLD to be SIG_DFL"):
        entry._run_capped_git(str(tiny), ["rev-parse", "HEAD"])
    with pytest.raises(entry.CheckError, match="SIGCHLD to be SIG_DFL"):
        entry._CatFileBatch(str(tiny))


def test_rb2_error_stops_waiting_eof_and_kills_descendant_group(tmp_path: Path):
    """DECISIONS-20 §2: on error (stderr cap), stop waiting for EOF immediately and SIGKILL process group."""
    tiny = tmp_path / "tiny_desc"
    _init_formal_temp_repo(tiny)
    _commit_file(tiny, "a.txt", b"a\n", "c1")
    pid_file = tmp_path / "holder.pid"
    ready_fifo = tmp_path / "ready.fifo"
    hold_fifo = tmp_path / "hold.fifo"
    os.mkfifo(ready_fifo)
    os.mkfifo(hold_fifo)

    holder = _make_fake_git(
        tmp_path,
        "holder.py",
        textwrap.dedent(
            f"""
            import os
            with open({str(pid_file)!r}, "w") as f:
                f.write(str(os.getpid()))
            with open({str(ready_fifo)!r}, "w") as rf:
                rf.write("ok")
            with open({str(hold_fifo)!r}, "r") as hf:
                hf.read()
            """
        ),
    )
    fake_git = _make_fake_git(
        tmp_path,
        "fake_err_desc.py",
        textwrap.dedent(
            f"""
            import subprocess, sys
            subprocess.Popen([{str(holder)!r}], close_fds=False)
            with open({str(ready_fifo)!r}, "r") as rf:
                rf.read()
            sys.stderr.buffer.write(b"E" * (128 * 1024))
            sys.stderr.buffer.flush()
            sys.exit(1)
            """
        ),
    )
    driver = textwrap.dedent(
        """
        import sys
        sys.path.append(sys.argv[1])
        from validation import v03_check_fit as e
        e.FORMAL_GIT_EXECUTABLE = sys.argv[2]
        try:
            e._run_capped_git(sys.argv[3], ["rev-parse", "HEAD"])
        except e.CheckError as exc:
            assert "stderr exceeded 64 KiB limit" in str(exc), str(exc)
            print("KILLED_OK")
        else:
            raise AssertionError("expected stderr cap error")
        """
    )
    try:
        proc = subprocess.run(
            [
                NO_SYMLINK_PYTHON,
                "-I",
                "-S",
                "-B",
                "-c",
                driver,
                str(REPO_ROOT),
                str(fake_git),
                str(tiny),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        assert "KILLED_OK" in proc.stdout
        holder_pid = int(pid_file.read_text(encoding="utf-8").strip())
        # Confirm grandchild was terminated by process-group SIGKILL (poll up to 3s; gone or zombie 'Z' counts)
        deadline = time.monotonic() + 3.0
        terminated = False
        while time.monotonic() < deadline:
            try:
                os.kill(holder_pid, 0)
            except ProcessLookupError:
                terminated = True
                break
            try:
                stat_text = Path(f"/proc/{holder_pid}/stat").read_text(encoding="utf-8")
                rparen = stat_text.rfind(")")
                if rparen != -1:
                    proc_state = stat_text[rparen + 2 :].split(" ", 1)[0]
                    if proc_state == "Z":
                        terminated = True
                        break
            except OSError:
                terminated = True
                break
            time.sleep(0.02)
        assert terminated, f"grandchild pid {holder_pid} still alive after process-group SIGKILL"
    finally:
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text(encoding="utf-8").strip()), signal.SIGKILL)
            except (OSError, ValueError):
                pass


def test_rb2_selector_and_read_oserror_cleanup_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Covers review16_r2 A2_4, A2_5, A2_6, A2_7: OSError cleanup, permanent failure, no exception masking."""
    tiny = tmp_path / "tiny_oserr"
    _init_formal_temp_repo(tiny)
    c1 = _commit_file(tiny, "a.txt", b"hello\n", "c1")
    _pin_local_main(tiny, c1)
    hello_oid = hashlib.sha1(b"blob 6\0hello\n").hexdigest()
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    orig_sel = selectors.DefaultSelector

    # A2_4: selector OSError in _CatFileBatch._pump_io converts to CheckError, kills child, blocks cache
    b1 = entry._CatFileBatch(str(tiny))
    try:
        b1.read_object(c1, expected_type="commit")

        class BadSel(orig_sel):  # type: ignore[misc]
            def select(self, timeout=None):
                raise OSError("sel_err")

        with monkeypatch.context() as mp:
            mp.setattr(selectors, "DefaultSelector", BadSel)
            with pytest.raises(entry.CheckError, match="Selector error communicating"):
                b1.read_object(hello_oid, expected_type="blob")
        assert b1._failed and b1._proc.poll() is not None
        with pytest.raises(entry.CheckError, match="closed or failed"):
            b1.read_object(c1, expected_type="commit")
    finally:
        b1._abort()

    # A2_5: selector OSError in _CatFileBatch.close() marks _failed=True so 2nd close fails
    b2 = entry._CatFileBatch(str(tiny))
    try:

        class BadSel2(orig_sel):  # type: ignore[misc]
            def select(self, timeout=None):
                raise OSError("close_sel_err")

        with monkeypatch.context() as mp:
            mp.setattr(selectors, "DefaultSelector", BadSel2)
            with pytest.raises(entry.CheckError, match="Selector error draining"):
                b2.close()
        assert b2._failed
        with pytest.raises(entry.CheckError, match="previously failed"):
            b2.close()
    finally:
        b2._abort()

    # A2_6: selector OSError in _run_capped_git invalidates StrictOfflineGitReader
    r = entry.StrictOfflineGitReader(str(tiny), git_pin=git_pin)
    try:

        class BadSel3(orig_sel):  # type: ignore[misc]
            def select(self, timeout=None):
                raise OSError("run_git_sel_boom")

        with monkeypatch.context() as mp:
            mp.setattr(selectors, "DefaultSelector", BadSel3)
            with pytest.raises(
                entry.CheckError, match="Selector error reading from Git subprocess"
            ):
                r._run_git(["rev-parse", "HEAD"])
        with pytest.raises(entry.CheckError, match="closed or failed"):
            _ = r.main_pin
    finally:
        r._abort()

    # A2_7: waitid/poll OSError in _abort() does not mask primary RuntimeError and still closes pipes
    b3 = entry._CatFileBatch(str(tiny))
    try:
        with monkeypatch.context() as mp:
            mp.setattr(
                os, "waitid", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("waitid_boom"))
            )
            with pytest.raises(RuntimeError, match="PRIMARY_ERR_ABORT"):
                with b3:
                    raise RuntimeError("PRIMARY_ERR_ABORT")
        assert b3._proc.stdin.closed and b3._proc.stdout.closed and b3._proc.stderr.closed
    finally:
        b3._abort()


def test_rb2_waitid_echild_never_signals_unrelated_pid(monkeypatch: pytest.MonkeyPatch):
    """DECISIONS-20 §2: dummy check that ECHILD/unrecognized waitid NEVER calls killpg or kill."""
    signaled: list[tuple[str, int]] = []
    monkeypatch.setattr(os, "killpg", lambda pid, sig: signaled.append(("killpg", pid)))
    monkeypatch.setattr(os, "kill", lambda pid, sig: signaled.append(("kill", pid)))

    dummy_proc = SimpleNamespace(pid=999999, wait=lambda: 0, poll=lambda: None)

    # Case 1: waitid raises ECHILD
    monkeypatch.setattr(
        os, "waitid", lambda *_a, **_kw: (_ for _ in ()).throw(ChildProcessError("ECHILD"))
    )
    notes: list[str] = []
    assert entry._terminate_and_reap_process_group(dummy_proc, notes) is False  # type: ignore[arg-type]
    assert not signaled and any("cleanup_unconfirmed" in n for n in notes)

    # Case 2: waitid returns mismatched si_pid
    monkeypatch.setattr(os, "waitid", lambda *_a, **_kw: SimpleNamespace(si_pid=12345))
    notes2: list[str] = []
    assert entry._terminate_and_reap_process_group(dummy_proc, notes2) is False  # type: ignore[arg-type]
    assert not signaled and any("unrecognized_waitid_result" in n for n in notes2)


def test_rb2_blocking_io_not_eof_and_partial_stdin_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """DECISIONS-20 §2: BlockingIOError is never treated as EOF; partial os.write completes cleanly."""
    tiny = tmp_path / "tiny_part"
    _init_formal_temp_repo(tiny)
    c1 = _commit_file(tiny, "a.txt", b"hello\n", "c1")
    _pin_local_main(tiny, c1)
    hello_oid = hashlib.sha1(b"blob 6\0hello\n").hexdigest()

    orig_read = os.read
    orig_write = os.write
    state = {"read_blocked": False, "write_calls": 0}

    def flaky_read(fd: int, n: int) -> bytes:
        if not state["read_blocked"]:
            state["read_blocked"] = True
            raise BlockingIOError("EAGAIN")
        return orig_read(fd, n)

    def partial_write(fd: int, data: bytes | memoryview) -> int:
        state["write_calls"] += 1
        return orig_write(fd, data[:5])

    with entry._CatFileBatch(str(tiny)) as b:
        with monkeypatch.context() as mp:
            mp.setattr(os, "read", flaky_read)
            mp.setattr(os, "write", partial_write)
            obj_type, payload = b.read_object(hello_oid, expected_type="blob")
            assert (obj_type, payload) == ("blob", b"hello\n")
            assert state["read_blocked"] and state["write_calls"] > 1


def test_rb2_interrupt_during_cleanup_preserves_first_error_as_cause():
    """DECISIONS-20 §2: KeyboardInterrupt during cleanup runs remaining steps and sets __cause__=first_err."""
    ran: list[str] = []
    first_err = entry.CheckError("ORIGINAL_FAILURE")

    def step1() -> None:
        ran.append("step1")
        raise KeyboardInterrupt("CTRL_C")

    def step2() -> None:
        ran.append("step2")

    with pytest.raises(KeyboardInterrupt, match="CTRL_C") as ei:
        entry._run_cleanup_steps_preserving_interrupts(first_err, [step1, step2])
    assert ran == ["step1", "step2"]
    assert ei.value.__cause__ is first_err


def test_rb3_literal_git_tree_object_validation(tmp_path: Path):
    """DECISIONS-20 §3 (RB-3): test all malformed and valid literal tree objects via git hash-object --literally."""
    repo = tmp_path / "lit_tree_repo"
    _init_formal_temp_repo(repo)
    c1 = _commit_file(repo, "ok.txt", b"ok\n", "c1")
    _pin_local_main(repo, c1)
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    blob_raw = bytes.fromhex(hashlib.sha1(b"blob 3\0ok\n").hexdigest())

    def _hash_tree(raw: bytes) -> str:
        p = subprocess.run(
            [
                REAL_GIT,
                "-C",
                str(repo),
                "hash-object",
                "-w",
                "--literally",
                "-t",
                "tree",
                "--stdin",
            ],
            input=raw,
            check=True,
            capture_output=True,
            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
            timeout=10.0,
        )
        return p.stdout.decode("ascii").strip()

    # Valid 20-byte last entry AND valid non-UTF-8 entry name accepted (DECISIONS-23 A3)
    ok_oid = _hash_tree(b"100644 ok.txt\x00" + blob_raw)
    non_utf8_oid = _hash_tree(
        b"100644 raw\xffname.bin\x00" + blob_raw + b"100644 ok.txt\x00" + blob_raw
    )
    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as rl:
        assert rl._get_tree(ok_oid) == {b"ok.txt": ("100644", blob_raw.hex())}
        assert rl._get_tree(non_utf8_oid) == {
            b"raw\xffname.bin": ("100644", blob_raw.hex()),
            b"ok.txt": ("100644", blob_raw.hex()),
        }

    for raw_tree, pat in (
        (b"100644 ok.txt\x00" + blob_raw[:19], "truncated"),
        (b"100644 ok.txt" + blob_raw, "truncated"),
        ((b"100644 ok.txt\x00" + blob_raw) * 2, "Duplicate entry name"),
        (b"100644 \x00" + blob_raw, "Invalid Git tree entry name"),
        (b"999999 ok.txt\x00" + blob_raw, "Invalid Git tree entry mode"),
        (b"040000 sub\x00" + blob_raw, "Invalid Git tree entry mode"),
        (b"100644 .\x00" + blob_raw, "Invalid Git tree entry name"),
        (b"100644 ..\x00" + blob_raw, "Invalid Git tree entry name"),
        (b"100644 .git\x00" + blob_raw, "Invalid Git tree entry name"),
        (b"100644 a/b\x00" + blob_raw, "Invalid Git tree entry name"),
    ):
        bad_oid = _hash_tree(raw_tree)
        with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as rl:
            with pytest.raises(entry.CheckError, match=pat):
                rl._get_tree(bad_oid)


def test_rb4_module_whitelist_fake_builtin_frozen_namespace_and_main(
    monkeypatch: pytest.MonkeyPatch,
):
    """DECISIONS-20 §4 (RB-4): reject forged built-in/frozen modules, foreign namespaces, and wrong __main__."""
    stdlib_roots = NO_SYMLINK_PROBE["roots"]
    monkeypatch.setattr(entry, "derive_actual_stdlib_roots", lambda: list(stdlib_roots))

    # Run inside a clean -I -S -B subprocess so sys.modules has no pytest/uv-symlink noise
    code = textwrap.dedent(
        """
        import sys, types
        from types import SimpleNamespace
        repo = sys.argv[1]
        sys.path.append(repo)
        from validation import v03_check_fit as e
        stdlib = e.derive_actual_stdlib_roots()
        orig_main = getattr(sys.modules["__main__"], "__file__", None)

        # 1. Forged built-in module rejected (A5_2: real ModuleSpec + BuiltinImporter but not in builtin_module_names)
        import importlib.machinery
        sys.modules["__main__"].__file__ = f"{repo}/validation/v03_check_fit.py"
        fb = types.ModuleType("evil_fake_builtin")
        fb.__spec__ = importlib.machinery.ModuleSpec(
            "evil_fake_builtin", importlib.machinery.BuiltinImporter, origin="built-in"
        )
        sys.modules["evil_fake_builtin"] = fb
        try:
            e._verify_module_whitelist(
                checkout=repo, stdlib_roots=stdlib,
                allowed_checkout_paths=e.CHECKER_REQUIRED_CODE_PATHS,
                comparison_code_sha256=None, tag_blobs_by_path=None, require_all_checker_roots=True,
            )
            raise AssertionError("fake builtin accepted")
        except e.CheckError as exc:
            assert "without approved classification" in str(exc), str(exc)
        finally:
            sys.modules.pop("evil_fake_builtin", None)

        # 2. Forged frozen module rejected (real ModuleSpec + FrozenImporter but not _imp.is_frozen)
        ff = types.ModuleType("evil_fake_frozen")
        ff.__spec__ = importlib.machinery.ModuleSpec(
            "evil_fake_frozen", importlib.machinery.FrozenImporter, origin="frozen"
        )
        sys.modules["evil_fake_frozen"] = ff
        try:
            e._verify_module_whitelist(
                checkout=repo, stdlib_roots=stdlib,
                allowed_checkout_paths=e.CHECKER_REQUIRED_CODE_PATHS,
                comparison_code_sha256=None, tag_blobs_by_path=None, require_all_checker_roots=True,
            )
            raise AssertionError("fake frozen accepted")
        except e.CheckError as exc:
            assert "without approved classification" in str(exc), str(exc)
        finally:
            sys.modules.pop("evil_fake_frozen", None)

        # 3. Forged namespace package rejected (A5_3)
        fn = types.ModuleType("evil_ns_pkg")
        fn.__path__ = [stdlib[0]]
        fn.__spec__ = SimpleNamespace(origin=None, submodule_search_locations=[stdlib[0]])
        sys.modules["evil_ns_pkg"] = fn
        try:
            e._verify_module_whitelist(
                checkout=repo, stdlib_roots=stdlib,
                allowed_checkout_paths=e.CHECKER_REQUIRED_CODE_PATHS,
                comparison_code_sha256=None, tag_blobs_by_path=None, require_all_checker_roots=True,
            )
            raise AssertionError("fake namespace accepted")
        except e.CheckError as exc:
            assert "Disallowed namespace package rejected" in str(exc), str(exc)
        finally:
            sys.modules.pop("evil_ns_pkg", None)

        # 4. Pre-auth rejects test file as __main__ (A5_4)
        sys.modules["__main__"].__file__ = f"{repo}/python/tests/test_v03_check_fit.py"
        try:
            e.verify_preauth_loaded_modules(repo)
            raise AssertionError("test file accepted as __main__")
        except e.CheckError as exc:
            assert "__main__ must be the exact checker entry file" in str(exc), str(exc)
        finally:
            if orig_main is not None:
                sys.modules["__main__"].__file__ = orig_main

        print("RB4_OK")
        """
    )
    proc = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", "-c", code, str(REPO_ROOT)],
        check=True,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    assert "RB4_OK" in proc.stdout


def test_section5_reader_holds_and_releases_checkout_git_fds(tmp_path: Path):
    """DECISIONS-20 §5: StrictOfflineGitReader holds checkout/.git FDs and releases each exactly once."""
    tiny = tmp_path / "fd_repo"
    _init_formal_temp_repo(tiny)
    c1 = _commit_file(tiny, "a.txt", b"a\n", "c1")
    _pin_local_main(tiny, c1)
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    fds_before = len(os.listdir("/proc/self/fd"))
    r = entry.StrictOfflineGitReader(str(tiny), git_pin=git_pin)
    try:
        targets = []
        for fd_name in os.listdir("/proc/self/fd"):
            try:
                targets.append(os.readlink(f"/proc/self/fd/{fd_name}"))
            except OSError:
                pass
        assert str(tiny) in targets
        assert str(tiny / ".git") in targets
    finally:
        r.close()
        r.close()  # Repeated close is idempotent and never double-closes
    assert len(os.listdir("/proc/self/fd")) == fds_before


def test_im01_fit_code_sha256_tag_blob_mismatch(tmp_path: Path):
    """Kills IM01: fit_code_sha256 entry differing from tagged Git blob is rejected."""
    ctx = _build_end_to_end_temp_repo(tmp_path)
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    _git(repo, "checkout", "main")
    _git(repo, "reset", "--hard", str(ctx["tag_commit"]))
    bad_mat = copy.deepcopy(ctx["matrix_auth"])
    bad_mat["fit_code_sha256"]["validation/v03_historical_fit.py"] = "0" * 64
    _commit_file(repo, SPEC_AUTH_PATHS["matrix"], _canon_json(bad_mat), "bad fit_code sha")
    _pin_local_main(repo)
    _git(repo, "checkout", "--detach", str(ctx["tag_commit"]))
    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as r:
        with pytest.raises(entry.CheckError, match="tagged blob mismatch"):
            entry.load_verified_authorizations(r, up_to_stage="matrix")


@pytest.mark.parametrize("auth_stage", ["matrix", "fit", "prediction"])
def test_im02_auth_paths_present_in_tag_rejected(tmp_path: Path, auth_stage: str):
    """Kills IM02: any of the three authorization paths present in v0.3 tag tree is rejected."""
    repo = tmp_path / f"in_tag_{auth_stage}"
    _init_formal_temp_repo(repo)
    _commit_file(repo, "base.txt", b"base\n", "base")
    _git(repo, "checkout", "-b", "side")
    t_commit = _commit_file(
        repo, SPEC_AUTH_PATHS[auth_stage], b'{"in_tag":true}\n', f"add {auth_stage}"
    )
    _git(repo, "tag", "-a", "v0.3-final-2", "-m", "side tag", t_commit)
    _git(repo, "checkout", "main")
    _git(repo, "merge", "--no-ff", "side", "-m", "merge side")
    _pin_local_main(repo)
    _git(repo, "checkout", "--detach", t_commit)
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as r:
        with pytest.raises(entry.CheckError, match="must not exist in v0.3 tag tree"):
            entry.load_verified_authorizations(r, up_to_stage="matrix")


def test_im03_recheck_repo_and_git_detects_config_tamper_on_close(tmp_path: Path):
    """Kills IM03: tampering .git/config after reader init is caught by _recheck_repo_and_git()."""
    tiny = tmp_path / "recheck_repo"
    _init_formal_temp_repo(tiny)
    c1 = _commit_file(tiny, "a.txt", b"a\n", "c1")
    _pin_local_main(tiny, c1)
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    r = entry.StrictOfflineGitReader(str(tiny), git_pin=git_pin)
    (tiny / ".git" / "config").write_bytes(SPEC_GIT_CONFIG_BYTES + b"\n")
    with pytest.raises(entry.CheckError, match="exact required bytes"):
        r.close()


def test_im04_and_im05_proc_self_exe_and_maps_dev_ino_mismatch_rejected(
    monkeypatch: pytest.MonkeyPatch,
):
    """Kills IM04 (/proc/self/exe check) and IM05 (/proc/self/maps (dev, ino) check)."""
    cur_exe = os.path.realpath(sys.executable)
    cur_py_sha = hashlib.sha256(Path(cur_exe).read_bytes()).hexdigest()
    cur_env = {
        "git": {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256},
        "python": {
            "implementation": "cpython",
            "version": platform.python_version(),
            "executable_sha256": cur_py_sha,
        },
        "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
        "libraries": _spec_env_libraries(),
        "dependency_wheels": [],
        "openblas_version": "0.3.34.237.2",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
    }
    cur_dep = {
        "runtime": {
            "interpreter": cur_exe,
            "libraries": _spec_dep_libraries(),
            "dependency_wheels": [],
        }
    }
    monkeypatch.setattr(sys, "executable", cur_exe)

    # IM04: /proc/self/exe readlink disagrees with opened interpreter
    with monkeypatch.context() as mp:
        mp.setattr(
            os, "readlink", lambda p: "/usr/bin/other_python" if p == "/proc/self/exe" else cur_exe
        )
        with pytest.raises(entry.CheckError, match="/proc/self/exe disagrees"):
            entry.observe_and_verify_checker_environment(cur_env, cur_dep)

    # IM05: /proc/self/maps (dev, ino) disagrees with opened libm file
    with monkeypatch.context() as mp:
        mp.setattr(
            entry,
            "_parse_proc_maps_libm",
            lambda _txt: [(NO_SYMLINK_PROBE["libm"], 0, 0, 999999999)],
        )
        with pytest.raises(entry.CheckError, match="mapped libm device/inode disagrees"):
            entry.observe_and_verify_checker_environment(cur_env, cur_dep)


def test_im07_formal_wheel_outside_build_root_rejected(tmp_path: Path):
    """Kills IM07: formal_wheel.archive outside input_roots.build is rejected."""
    ctx = _build_end_to_end_temp_repo(tmp_path)
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    dep = copy.deepcopy(ctx["mat_dep_obj"])
    dep["runtime"]["formal_wheel"]["archive"] = str(tmp_path / "elsewhere" / "virtualgpu-0.3.0.whl")
    p_dep = tmp_path / "im07" / "v03-matrix-deployment.json"
    sha_dep = _write_canonical(p_dep, dep)
    with pytest.raises(entry.CheckError, match="must reside under input_roots.build"):
        entry.load_verified_checker_deployment(
            str(p_dep),
            expected_stage="matrix",
            expected_deployment_sha256=sha_dep,
            expected_checkout=str(repo),
        )


def test_im08_and_im09_auth_stage_order_and_identity_mismatch_rejected(tmp_path: Path):
    """Kills IM08 (matrix < fit order) and IM09 (cross-stage Identity equality)."""
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    # IM08: fit.json committed BEFORE matrix.json violates stage order
    ctx1 = _build_end_to_end_temp_repo(tmp_path / "im08")
    r1: Path = ctx1["repo"]  # type: ignore[assignment]
    _git(r1, "checkout", "main")
    _git(r1, "reset", "--hard", str(ctx1["tag_commit"]))
    _commit_file(r1, SPEC_AUTH_PATHS["fit"], _canon_json(ctx1["fit_auth"]), "fit first")
    _commit_file(r1, SPEC_AUTH_PATHS["matrix"], _canon_json(ctx1["matrix_auth"]), "matrix second")
    _pin_local_main(r1)
    _git(r1, "checkout", "--detach", str(ctx1["tag_commit"]))
    with entry.StrictOfflineGitReader(str(r1), git_pin=git_pin) as rd1:
        with pytest.raises(entry.CheckError, match="stage authorization order violated"):
            entry.load_verified_authorizations(rd1, up_to_stage="fit")

    # IM09: fit.json Identity differs from matrix.json Identity
    _rmtree_force(tmp_path / "im08")
    ctx2 = _build_end_to_end_temp_repo(tmp_path / "im09")
    r2: Path = ctx2["repo"]  # type: ignore[assignment]
    _git(r2, "checkout", "main")
    _git(r2, "reset", "--hard", str(ctx2["tag_commit"]))
    _commit_file(r2, SPEC_AUTH_PATHS["matrix"], _canon_json(ctx2["matrix_auth"]), "matrix ok")
    bad_fit = copy.deepcopy(ctx2["fit_auth"])
    bad_fit["build"]["wheel_sha256"] = "0" * 64
    _commit_file(r2, SPEC_AUTH_PATHS["fit"], _canon_json(bad_fit), "fit mismatched identity")
    _pin_local_main(r2)
    _git(r2, "checkout", "--detach", str(ctx2["tag_commit"]))
    with entry.StrictOfflineGitReader(str(r2), git_pin=git_pin) as rd2:
        with pytest.raises(
            entry.CheckError, match="identity disagrees with upstream matrix authorization"
        ):
            entry.load_verified_authorizations(rd2, up_to_stage="fit")


def test_im10_k15_wrong_tag_name_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Kills IM10: K15 annotated tag with tag header != 'v0.2-final' is rejected."""
    tiny = tmp_path / "im10_repo"
    _init_formal_temp_repo(tiny)
    c1 = _commit_file(tiny, "a.txt", b"a\n", "c1")
    _git(tiny, "tag", "-a", "v0.2-wrong", "-m", "wrong tag name", c1)
    wrong_tag_oid = _git(tiny, "rev-parse", "--verify", "refs/tags/v0.2-wrong")
    _git(tiny, "update-ref", SPEC_K15_V02_TAG_REF, wrong_tag_oid)
    _pin_local_main(tiny, c1)
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    with monkeypatch.context() as mp:
        mp.setattr(entry, "K15_V02_TAG_OBJECT", wrong_tag_oid)
        mp.setattr(entry, "K15_V02_TAG_COMMIT", c1)
        r = entry.StrictOfflineGitReader(str(tiny), git_pin=git_pin)
        with pytest.raises(entry.CheckError, match="does not point to pinned commit"):
            r.verify_k15_v02_tag_ref()
        with pytest.raises(entry.CheckError, match="previously failed"):
            r.close()


def test_im12_catfile_sha1_verification_mismatch_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Kills IM12: tampered blob payload failing SHA-1 recomputation in _CatFileBatch is rejected."""
    tiny = tmp_path / "im12_repo"
    _init_formal_temp_repo(tiny)
    _commit_file(tiny, "a.txt", b"hello\n", "c1")
    hello_oid = hashlib.sha1(b"blob 6\0hello\n").hexdigest()
    fake_tamper = _make_fake_git(
        tmp_path,
        "fake_tamper_sha1.py",
        textwrap.dedent(
            """
            import sys
            for line in sys.stdin.buffer:
                req = line.strip().decode("ascii")
                sys.stdout.buffer.write(f"{req} blob 6\\nTAMPER\\n".encode("ascii"))
                sys.stdout.buffer.flush()
            """
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr(entry, "FORMAL_GIT_EXECUTABLE", str(fake_tamper))
        b = entry._CatFileBatch(str(tiny))
        with pytest.raises(entry.CheckError, match="Git object SHA-1 verification failed"):
            b.read_object(hello_oid, expected_type="blob")


def test_rn1_rn3_rn4_maps_spaces_symlink_path_dir_oversized_header_and_diff_relative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Covers RN-1 (/proc/self/maps space in parent dir), RN-3 (symlink PATH dir & oversized header), RN-4 (Difference.relative)."""
    # RN-1: parent directory containing space is preserved
    spaced = "7f0000000000-7f0000001000 r-xp 00000000 08:20 12345 /tmp/my dir/libm.so.6\n"
    assert entry._parse_proc_maps_libm(spaced) == [("/tmp/my dir/libm.so.6", 8, 32, 12345)]

    # RN-3a: shadowing symlink directory in PATH rejected
    real_dir = tmp_path / "real_bin"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_bin"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(entry.CheckError, match="symlink or non-directory PATH component rejected"):
        entry._resolve_git_in_path(f"{sym_dir}:/usr/bin:/bin")

    # RN-3b: single read delivering >4096-byte header line with LF is still rejected
    tiny = tmp_path / "rn3_repo"
    _init_formal_temp_repo(tiny)
    _commit_file(tiny, "a.txt", b"a\n", "c1")
    fake_long_hdr = _make_fake_git(
        tmp_path,
        "fake_long_hdr.py",
        textwrap.dedent(
            """
            import sys
            sys.stdin.buffer.readline()
            sys.stdout.buffer.write(b"A" * 5000 + b"\\n")
            sys.stdout.buffer.flush()
            """
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr(entry, "FORMAL_GIT_EXECUTABLE", str(fake_long_hdr))
        b = entry._CatFileBatch(str(tiny))
        with pytest.raises(entry.CheckError, match="Malformed oversized header"):
            b.read_object("a" * 40)

    # RN-4: Difference.relative must be null iff reference == 0
    entry._validate_difference(
        {"official": "0", "reference": "0", "absolute": "0", "relative": None, "normalized": "0"},
        label="diff_ok_zero",
    )
    with pytest.raises(entry.CheckError, match="must be null when reference is zero"):
        entry._validate_difference(
            {
                "official": "1.0",
                "reference": "0",
                "absolute": "1.0",
                "relative": "0.5",
                "normalized": "1.0",
            },
            label="diff_bad_zero",
        )
    with pytest.raises(entry.CheckError, match="must not be null when reference is non-zero"):
        entry._validate_difference(
            {
                "official": "1.0",
                "reference": "1.0",
                "absolute": "0",
                "relative": None,
                "normalized": "0",
            },
            label="diff_bad_nonzero",
        )


# ---------------------------------------------------------------------------
# 10. DECISIONS-23 A1-A4 & B1 (20 mutation gaps from review 14)
# ---------------------------------------------------------------------------


def test_decisions23_a1_standard_zip_exact_location_and_l01(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """DECISIONS-23 A1 & L01: only dirname(stdlib)/python{major}{minor}.zip at index 0 allowed."""
    d_std = tmp_path / "lib" / "python3.12"
    d_dyn = d_std / "lib-dynload"
    d_other = tmp_path / "writable"
    d_repo = tmp_path / "repo"
    d_np = tmp_path / "np"
    d_fw = tmp_path / "fw"
    for d in (d_std, d_dyn, d_other, d_repo, d_np, d_fw):
        d.mkdir(parents=True)

    ver_zip = f"python{sys.version_info.major}{sys.version_info.minor}.zip"
    good_zip = tmp_path / "lib" / ver_zip
    monkeypatch.setattr(entry, "derive_actual_stdlib_roots", lambda: [str(d_std), str(d_dyn)])

    # Positive: exact standard zip at index 0 (absent) passes
    assert entry.verify_default_sys_path([str(good_zip), str(d_std), str(d_dyn)]) == [
        str(good_zip),
        str(d_std),
        str(d_dyn),
    ]

    # L01: existing standard zip directly rejected by verify_default_sys_path (before Git)
    good_zip.write_bytes(b"zip")
    with pytest.raises(entry.CheckError, match="pythonXY.zip entry must not exist"):
        entry.verify_default_sys_path([str(good_zip), str(d_std), str(d_dyn)])
    good_zip.unlink()

    # Wrong directory (e.g. writable dir python999.zip or same version in wrong dir) rejected
    for bad_def, pat in (
        (
            [str(d_other / "python999.zip"), str(d_std), str(d_dyn)],
            "non-standard or misplaced pythonXY.zip",
        ),
        (
            [str(d_other / ver_zip), str(d_std), str(d_dyn)],
            "non-standard or misplaced pythonXY.zip",
        ),
        (
            [str(tmp_path / "lib" / "python399.zip"), str(d_std), str(d_dyn)],
            "non-standard or misplaced pythonXY.zip",
        ),
        ([str(d_std), str(good_zip), str(d_dyn)], "standard pythonXY.zip entry must appear first"),
        (
            [str(good_zip), str(d_other / "python999.zip"), str(d_std), str(d_dyn)],
            "non-standard or misplaced pythonXY.zip",
        ),
    ):
        with pytest.raises(entry.CheckError, match=pat):
            entry.verify_default_sys_path(bad_def)

    # K20: checkout must be the final element of declared_import_paths
    other_last = tmp_path / "not_checkout"
    other_last.mkdir()
    def_sp = [str(good_zip), str(d_std), str(d_dyn)]
    monkeypatch.setattr(sys, "path", [*def_sp, str(other_last)])
    with pytest.raises(entry.CheckError, match="checkout must appear once as the final element"):
        entry.verify_checker_import_paths(
            [*def_sp, str(d_np), str(d_fw), str(other_last)],
            checkout=str(d_repo),
            default_sys_path=def_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )


def test_decisions23_a2_registration_must_be_ancestor_of_tag(tmp_path: Path):
    """DECISIONS-23 A2: registration introduced after tag OR on non-ancestor branch of side tag rejected."""
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    # Case 1: execution registration merged into main AFTER tag commit (same bytes in side tag)
    ctx1 = _build_end_to_end_temp_repo(tmp_path / "a2_after")
    r1: Path = ctx1["repo"]  # type: ignore[assignment]
    _git(r1, "checkout", "main")
    # Build a history where tag is created on a side branch carrying identical execution reg bytes,
    # then main adds execution reg AFTER tag (so main's intro commit is NOT an ancestor of tag)
    parent_of_tag = _git(r1, "rev-parse", f"{ctx1['tag_commit']}~3")
    _git(r1, "reset", "--hard", parent_of_tag)
    _git(r1, "checkout", "-b", "side_tag_branch")
    exec_bytes = (REPO_ROOT / SPEC_EXECUTION_REGISTRATION_PATH).read_bytes()
    _commit_file(r1, SPEC_EXECUTION_REGISTRATION_PATH, exec_bytes, "side exec reg")
    # Copy env + validation files from original tag commit
    _git(
        r1,
        "checkout",
        str(ctx1["tag_commit"]),
        "--",
        "validation/v03-fit-environment.json",
        "validation/v03_check_fit.py",
        "validation/v03_fit_checker.py",
        *SPEC_FIT_REQUIRED_CODE_PATHS,
    )
    _git(r1, "commit", "-m", "side tag tree")
    side_tag_c = _git(r1, "rev-parse", "HEAD")
    _git(r1, "tag", "-f", "-a", "v0.3-final-2", "-m", "side tag", side_tag_c)
    side_tag_obj = _git(r1, "rev-parse", "--verify", SPEC_V03_TAG_REF)

    _git(r1, "checkout", "main")
    main_exec_c = _commit_file(
        r1, SPEC_EXECUTION_REGISTRATION_PATH, exec_bytes, "main exec reg after side"
    )
    _git(r1, "merge", "--no-ff", "side_tag_branch", "-m", "merge side tag")
    bad_mat = copy.deepcopy(ctx1["matrix_auth"])
    bad_mat["revision"] = side_tag_c
    bad_mat["tag_object"] = side_tag_obj
    bad_mat["build"]["commit"] = side_tag_c
    bad_mat["registrations"]["execution"]["commit"] = main_exec_c
    _commit_file(r1, SPEC_AUTH_PATHS["matrix"], _canon_json(bad_mat), "matrix auth")
    _pin_local_main(r1)
    _git(r1, "checkout", "--detach", side_tag_c)

    entry.EXECUTION_REGISTRATION_COMMIT = main_exec_c
    with entry.StrictOfflineGitReader(str(r1), git_pin=git_pin) as rd:
        with pytest.raises(entry.CheckError, match="not an ancestor of v0.3 tag"):
            entry.load_verified_authorizations(rd, up_to_stage="matrix")


def test_decisions23_a4_cleanup_intercepts_ordinary_exception():
    """DECISIONS-23 A4: ordinary Exception (e.g. RuntimeError) in a cleanup step never masks first_err."""
    ran: list[str] = []
    notes: list[str] = []
    first_err = entry.CheckError("FIRST_ERROR")

    def boom_step() -> None:
        ran.append("boom")
        raise RuntimeError("unexpected_cleanup_boom")

    def next_step() -> None:
        ran.append("next")

    entry._run_cleanup_steps_preserving_interrupts(first_err, [boom_step, next_step], notes=notes)
    assert ran == ["boom", "next"]
    assert "cleanup_error:RuntimeError" in notes


def test_b1_k02_k04_k05_git_history_and_tag_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Kills K02 (_verify_first_parent_chain), K04 (HEAD == tag), K05 (tag reachable from main)."""
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    # K02: tampered rev-list --first-parent output disagreeing with commit objects rejected
    r_k02 = tmp_path / "k02_repo"
    _init_formal_temp_repo(r_k02)
    _commit_file(r_k02, "a.txt", b"1\n", "c1")
    c2 = _commit_file(r_k02, "b.txt", b"2\n", "c2")
    _pin_local_main(r_k02, c2)
    orig_run = entry._run_capped_git

    def spoof_rev_list(co: str, args: list[str]) -> bytes:
        if args[:2] == ["rev-list", "--first-parent"]:
            return f"{c2}\n".encode("ascii")  # omits parent c1!
        return orig_run(co, args)

    with monkeypatch.context() as mp:
        mp.setattr(entry, "_run_capped_git", spoof_rev_list)
        with pytest.raises(
            entry.CheckError, match="First-parent chain terminated before root commit"
        ):
            entry.StrictOfflineGitReader(str(r_k02), git_pin=git_pin)

    # K04: HEAD != v0.3 tag commit rejected
    r_k04 = tmp_path / "k04_repo"
    _init_formal_temp_repo(r_k04)
    tc1 = _commit_file(r_k04, "a.txt", b"1\n", "c1")
    _git(r_k04, "tag", "-a", "v0.3-final-2", "-m", "v0.3-final-2", tc1)
    tc2 = _commit_file(r_k04, "b.txt", b"2\n", "c2")
    _pin_local_main(r_k04, tc2)
    # HEAD is at tc2 != tc1
    r4 = entry.StrictOfflineGitReader(str(r_k04), git_pin=git_pin)
    with pytest.raises(entry.CheckError, match="HEAD must equal the v0.3 tag commit"):
        r4.resolve_v03_tag()
    r4._abort()

    # K05: v0.3 tag commit NOT reachable from pinned main rejected
    r_k05 = tmp_path / "k05_repo"
    _init_formal_temp_repo(r_k05)
    m1 = _commit_file(r_k05, "a.txt", b"1\n", "m1")
    _pin_local_main(r_k05, m1)
    _git(r_k05, "checkout", "-b", "unmerged")
    u1 = _commit_file(r_k05, "u.txt", b"u\n", "u1")
    _git(r_k05, "tag", "-a", "v0.3-final-2", "-m", "unmerged tag", u1)
    _git(r_k05, "checkout", "--detach", u1)
    r5 = entry.StrictOfflineGitReader(str(r_k05), git_pin=git_pin)
    with pytest.raises(entry.CheckError, match="not reachable from pinned main"):
        r5.resolve_v03_tag()
    r5._abort()


def test_b1_k07_k09_k10_k36_authorization_registration_and_profile_guards(tmp_path: Path):
    """Kills K07 (auth strictly after tag), K09 (reg tag bytes), K10 (reg commit/sha), K36 (profile tag sha)."""
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    # K07: authorization introduced BEFORE tag (not a strict descendant of tag; tag on side branch)
    ctx7 = _build_end_to_end_temp_repo(tmp_path / "k07")
    r7: Path = ctx7["repo"]  # type: ignore[assignment]
    _git(r7, "checkout", "main")
    _git(r7, "reset", "--hard", str(ctx7["tag_commit"]))
    # Create a side branch from tag_commit for the new tag, while matrix.json is committed on main BEFORE merging side
    _git(r7, "checkout", "-b", "tag_side")
    _commit_file(r7, "side_only.txt", b"s\n", "side commit")
    new_tag_c = _git(r7, "rev-parse", "HEAD")
    _git(r7, "tag", "-f", "-a", "v0.3-final-2", "-m", "side tag", new_tag_c)
    new_tag_obj = _git(r7, "rev-parse", "--verify", SPEC_V03_TAG_REF)
    _git(r7, "checkout", "main")
    m_auth7 = copy.deepcopy(ctx7["matrix_auth"])
    m_auth7["revision"] = new_tag_c
    m_auth7["tag_object"] = new_tag_obj
    m_auth7["build"]["commit"] = new_tag_c
    _commit_file(r7, SPEC_AUTH_PATHS["matrix"], _canon_json(m_auth7), "auth before side merge")
    _git(r7, "merge", "--no-ff", "tag_side", "-m", "merge tag_side")
    _pin_local_main(r7)
    _git(r7, "checkout", "--detach", new_tag_c)
    with entry.StrictOfflineGitReader(str(r7), git_pin=git_pin) as rd7:
        with pytest.raises(entry.CheckError, match="not strictly after tag"):
            entry.load_verified_authorizations(rd7, up_to_stage="matrix")

    # K09: registration bytes in tag differ from main addition (r_intro IS ancestor of side tag)
    _rmtree_force(tmp_path / "k07")
    ctx9 = _build_end_to_end_temp_repo(tmp_path / "k09")
    r9: Path = ctx9["repo"]  # type: ignore[assignment]
    _git(r9, "checkout", "main")
    _git(r9, "reset", "--hard", str(ctx9["tag_commit"]))
    _git(r9, "checkout", "-b", "tamper_reg_tag")
    _commit_file(
        r9,
        SPEC_EXECUTION_REGISTRATION_PATH,
        b"# DIFFERENT BYTES IN TAG\n",
        "tamper exec reg in tag",
    )
    tag9_c = _git(r9, "rev-parse", "HEAD")
    _git(r9, "tag", "-f", "-a", "v0.3-final-2", "-m", "tag9", tag9_c)
    tag9_obj = _git(r9, "rev-parse", "--verify", SPEC_V03_TAG_REF)
    _git(r9, "checkout", "main")
    _git(
        r9, "merge", "--no-ff", "-s", "ours", "tamper_reg_tag", "-m", "merge keeping main exec reg"
    )
    m_auth9 = copy.deepcopy(ctx9["matrix_auth"])
    m_auth9["revision"] = tag9_c
    m_auth9["tag_object"] = tag9_obj
    m_auth9["build"]["commit"] = tag9_c
    _commit_file(r9, SPEC_AUTH_PATHS["matrix"], _canon_json(m_auth9), "auth9")
    _pin_local_main(r9)
    _git(r9, "checkout", "--detach", tag9_c)
    with entry.StrictOfflineGitReader(str(r9), git_pin=git_pin) as rd9:
        with pytest.raises(entry.CheckError, match="tag blob disagrees with main addition"):
            entry.load_verified_authorizations(rd9, up_to_stage="matrix")

    # K10: Identity execution registration commit disagrees with main introduction commit
    _rmtree_force(tmp_path / "k09")
    ctx10 = _build_end_to_end_temp_repo(tmp_path / "k10")
    r10: Path = ctx10["repo"]  # type: ignore[assignment]
    _git(r10, "checkout", "main")
    _git(r10, "reset", "--hard", str(ctx10["tag_commit"]))
    m_auth10 = copy.deepcopy(ctx10["matrix_auth"])
    m_auth10["registrations"]["execution"]["commit"] = "0" * 40
    _commit_file(r10, SPEC_AUTH_PATHS["matrix"], _canon_json(m_auth10), "auth10 bad reg commit")
    _pin_local_main(r10)
    _git(r10, "checkout", "--detach", str(ctx10["tag_commit"]))
    with entry.StrictOfflineGitReader(str(r10), git_pin=git_pin) as rd10:
        with pytest.raises(
            entry.CheckError, match="does not match approved execution registration"
        ):
            entry.load_verified_authorizations(rd10, up_to_stage="matrix")
    entry.EXECUTION_REGISTRATION_COMMIT = "0" * 40
    with entry.StrictOfflineGitReader(str(r10), git_pin=git_pin) as rd10:
        with pytest.raises(entry.CheckError, match="commit or sha256 mismatch on main"):
            entry.load_verified_authorizations(rd10, up_to_stage="matrix")

    # K36: tagged profile blob SHA-256 mismatch rejected
    _rmtree_force(tmp_path / "k10")
    ctx36 = _build_end_to_end_temp_repo(tmp_path / "k36")
    r36: Path = ctx36["repo"]  # type: ignore[assignment]
    _git(r36, "checkout", "main")
    _git(r36, "reset", "--hard", str(ctx36["tag_commit"]))
    _commit_file(r36, SPEC_APPROVED_PROFILES["gb10"][0], b'{"tampered":true}\n', "tamper profile")
    tag36_c = _git(r36, "rev-parse", "HEAD")
    _git(r36, "tag", "-f", "-a", "v0.3-final-2", "-m", "tag36", tag36_c)
    tag36_obj = _git(r36, "rev-parse", "--verify", SPEC_V03_TAG_REF)
    m_auth36 = copy.deepcopy(ctx36["matrix_auth"])
    m_auth36["revision"] = tag36_c
    m_auth36["tag_object"] = tag36_obj
    m_auth36["build"]["commit"] = tag36_c
    _commit_file(r36, SPEC_AUTH_PATHS["matrix"], _canon_json(m_auth36), "auth36")
    _pin_local_main(r36)
    _git(r36, "checkout", "--detach", tag36_c)
    with entry.StrictOfflineGitReader(str(r36), git_pin=git_pin) as rd36:
        with pytest.raises(entry.CheckError, match="profiles.gb10: tagged blob SHA-256 mismatch"):
            entry.load_verified_authorizations(rd36, up_to_stage="matrix")


def test_b1_k30_k31_k34_l03_bootstrap_module_and_deployment_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Kills K30 (checkout env != tag blob), K31 (loaded module != tag blob), K34 (dep checkout), L03 (-I -S -B)."""
    # L03: verify_isolated_startup_flags rejects when any of -I, -S, -B is missing
    for bad_flags in (
        SimpleNamespace(isolated=0, no_site=1, dont_write_bytecode=1),
        SimpleNamespace(isolated=1, no_site=0, dont_write_bytecode=1),
        SimpleNamespace(isolated=1, no_site=1, dont_write_bytecode=0),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(sys, "flags", bad_flags)
            with pytest.raises(entry.CheckError, match="Interpreter must be started with -I -S -B"):
                entry.verify_isolated_startup_flags()

    # K31: loaded checkout module bytes differing from tag_blobs_by_path rejected
    code_k31 = textwrap.dedent(
        """
        import hashlib, sys
        from pathlib import Path
        repo = sys.argv[1]
        sys.path.append(repo)
        from validation import v03_check_fit as e
        stdlib = e.derive_actual_stdlib_roots()
        sys.modules["__main__"].__file__ = f"{repo}/validation/v03_check_fit.py"
        cmp_map = {
            p: hashlib.sha256((Path(repo) / p).read_bytes()).hexdigest()
            for p in ("validation/v03_check_fit.py", "validation/v03_fit_checker.py")
        }
        wrong_blobs = {
            "validation/v03_check_fit.py": b"# WRONG BYTES\\n",
            "validation/v03_fit_checker.py": (Path(repo) / "validation/v03_fit_checker.py").read_bytes(),
        }
        try:
            e.verify_loaded_checker_modules(
                checkout=repo,
                comparison_code_sha256=cmp_map,
                tag_blobs_by_path=wrong_blobs,
                stdlib_roots=stdlib,
            )
            raise AssertionError("K31 should have failed")
        except e.CheckError as exc:
            assert "bytes differ from tagged Git blob" in str(exc), str(exc)
            print("K31_OK")
        """
    )
    p_k31 = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", "-c", code_k31, str(REPO_ROOT)],
        check=True,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    assert "K31_OK" in p_k31.stdout

    # K34: deployment checkout != expected_checkout rejected
    ctx = _build_end_to_end_temp_repo(tmp_path)
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    dep_wrong_co = copy.deepcopy(ctx["mat_dep_obj"])
    dep_wrong_co["checkout"] = str(tmp_path / "other_checkout")
    p_wco = tmp_path / "k34" / "v03-matrix-deployment.json"
    sha_wco = _write_canonical(p_wco, dep_wrong_co)
    with pytest.raises(entry.CheckError, match="disagrees with running checkout"):
        entry.load_verified_checker_deployment(
            str(p_wco),
            expected_stage="matrix",
            expected_deployment_sha256=sha_wco,
            expected_checkout=str(repo),
        )

    # K30: checkout environment file bytes differing from tagged blob rejected in bootstrap
    code_k30 = textwrap.dedent(
        """
        import sys
        from pathlib import Path
        repo = Path(sys.argv[1])
        dep_path = sys.argv[2]
        default_sp = list(sys.path)
        sys.path.append(str(repo))
        from validation import v03_check_fit as e
        sys.modules["__main__"].__file__ = str(repo / "validation" / "v03_check_fit.py")
        orig_read_blob = e.StrictOfflineGitReader.read_blob_at_commit
        def tampered_env_blob(self, commit_oid, rel_path):
            data, sha = orig_read_blob(self, commit_oid, rel_path)
            if rel_path == "validation/v03-fit-environment.json":
                return b"{\\"tampered\\":true}\\n", sha
            return data, sha
        e.StrictOfflineGitReader.read_blob_at_commit = tampered_env_blob
        try:
            e.bootstrap_checker_context(stage="matrix", deployment_path=dep_path, default_sys_path=default_sp)
            raise AssertionError("K30 should have failed")
        except e.CheckError as exc:
            assert "checkout bytes differ from tagged blob" in str(exc), str(exc)
            print("K30_OK")
        """
    )
    p_k30 = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", "-c", code_k30, str(repo), str(ctx["mat_dep_path"])],
        check=True,
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert "K30_OK" in p_k30.stdout


def test_b1_k15_k16_k28_batch_protocol_and_dir_recheck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Kills K15 (missing trailing LF), K16 (buffered extra_buf on close), K28 (VerifiedDirectory replaced)."""
    tiny = tmp_path / "k15_k16"
    _init_formal_temp_repo(tiny)
    _commit_file(tiny, "a.txt", b"hello\n", "c1")
    hello_oid = hashlib.sha1(b"blob 6\0hello\n").hexdigest()

    # K15: trailer after payload is 'X' instead of '\n'
    fake_bad_lf = _make_fake_git(
        tmp_path,
        "fake_bad_lf.py",
        textwrap.dedent(
            """
            import sys
            req = sys.stdin.buffer.readline().strip().decode("ascii")
            sys.stdout.buffer.write(f"{req} blob 6\\nhello\\nX".encode("ascii"))
            sys.stdout.buffer.flush()
            """
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr(entry, "FORMAL_GIT_EXECUTABLE", str(fake_bad_lf))
        b15 = entry._CatFileBatch(str(tiny))
        with pytest.raises(entry.CheckError, match="Missing trailing LF after Git object payload"):
            b15.read_object(hello_oid, expected_type="blob")

    # K16: extra bytes already buffered in self._buf before close()
    fake_buffered = _make_fake_git(
        tmp_path,
        "fake_buffered.py",
        textwrap.dedent(
            """
            import sys
            req = sys.stdin.buffer.readline().strip().decode("ascii")
            sys.stdout.buffer.write(f"{req} blob 6\\nhello\\n\\nEXTRA_BUFFERED\\n".encode("ascii"))
            sys.stdout.buffer.flush()
            sys.stdin.buffer.read()
            """
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr(entry, "FORMAL_GIT_EXECUTABLE", str(fake_buffered))
        b16 = entry._CatFileBatch(str(tiny))
        assert b16.read_object(hello_oid, expected_type="blob") == ("blob", b"hello\n")
        assert bytes(b16._buf).startswith(b"EXTRA_BUFFERED")
        with pytest.raises(entry.CheckError, match="Unexpected trailing stdout"):
            b16.close()

    # K28: VerifiedDirectory.recheck detects directory replacement even with identical root-id file
    d_orig = tmp_path / "vd_orig"
    d_old = tmp_path / "vd_old"
    rid = _make_root_dir(d_orig, "public_output", nonce="9" * 32)
    with entry.VerifiedDirectory(
        rid["path"], expected_purpose="public_output", expected_root_id_sha256=rid["root_id_sha256"]
    ) as vd:
        os.rename(d_orig, d_old)
        _make_root_dir(d_orig, "public_output", nonce="9" * 32)
        with pytest.raises(entry.CheckError, match="directory was replaced"):
            vd.recheck()


def test_b1_k24_l08_k26_l06_receipt_invariants():
    """Kills K24 (a-d maxima iff failure), L08 (null e requires arithmetic), K26 (Class A pass iff empty), L06 (Stage 2 status)."""
    # K24: maxima.a > epsilon without B_a failure rejected
    r24 = _base_stage2_receipt()
    r24["families"]["gemm"]["class_b"]["maxima"]["a"] = "0.5"
    with pytest.raises(entry.CheckError, match="B_a failures must match"):
        entry.validate_stage2_receipt(r24)

    # L08: maxima.e is None without any arithmetic failure rejected
    r_l08 = _base_stage2_receipt()
    r_l08["families"]["gemm"]["class_b"]["maxima"]["e"] = None
    with pytest.raises(
        entry.CheckError, match="null maxima.e requires at least one arithmetic failure"
    ):
        entry.validate_stage2_receipt(r_l08)

    # K26: Class A pass=False with empty failures rejected
    r26 = _base_stage1_receipt()
    r26["status"] = "FAIL"
    r26["families"]["gemm"]["pass"] = False
    r26["families"]["gemm"]["failures"] = []
    with pytest.raises(entry.CheckError, match="must equal \\(len\\(failures\\) == 0\\)"):
        entry.validate_stage1_receipt(r26)

    # L06: Stage 2 receipt status disagrees with all-pass families
    r_l06 = _base_stage2_receipt()
    r_l06["status"] = "FAIL"
    with pytest.raises(
        entry.CheckError, match="stage2_receipt.status: disagrees with family pass flags"
    ):
        entry.validate_stage2_receipt(r_l06)


# ---------------------------------------------------------------------------
# 11. Review 14 round-2 20 gaps (N02, N09-N15, N20-N21, N27-N28, N30, N32,
#     N34-N35, C01, C03, C05, K06) + exhaustive mutation coverage
# ---------------------------------------------------------------------------


def test_r2_n12_n13_n14_n15_n32_n34_n35_auth_and_identity_guards(tmp_path: Path):
    """Kills N12 (build.dirty), N13 (scope commit pin), N14 (historical_inputs), N15 (output_names), N32 (ident vs tag), N34 (status), N35 (shared code sha)."""
    ctx = _build_end_to_end_temp_repo(tmp_path)
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    # N12: build.dirty must be False
    id_dirty = copy.deepcopy(ctx["common_ident"])
    id_dirty["build"]["dirty"] = True
    with pytest.raises(entry.CheckError, match="build.dirty: must be false"):
        entry.validate_identity(id_dirty)

    # N13: registrations.scope.commit must equal pinned commit
    id_bad_scope = copy.deepcopy(ctx["common_ident"])
    id_bad_scope["registrations"]["scope"]["commit"] = "0" * 40
    with pytest.raises(entry.CheckError, match="does not match approved scope registration"):
        entry.validate_identity(id_bad_scope)

    # N14: matrix historical_inputs_sha256 must equal pinned digest
    mat_n14 = copy.deepcopy(ctx["matrix_auth"])
    mat_n14["historical_inputs_sha256"] = "0" * 64
    with pytest.raises(entry.CheckError, match="historical_inputs_sha256: mismatch"):
        entry._validate_auth_schema("matrix", mat_n14)

    # N15: matrix output_names must equal exact stage list
    mat_n15 = copy.deepcopy(ctx["matrix_auth"])
    mat_n15["output_names"] = ["v03-fit-matrix.json"]
    with pytest.raises(entry.CheckError, match="must match fixed sorted matrix outputs"):
        entry._validate_auth_schema("matrix", mat_n15)

    # N34: auth status must equal exact stage status
    mat_n34 = copy.deepcopy(ctx["matrix_auth"])
    mat_n34["status"] = "wrong_status"
    with pytest.raises(entry.CheckError, match="unexpected status"):
        entry._validate_auth_schema("matrix", mat_n34)

    # N35: shared path across fit_code_sha256 and comparison_code_sha256 must have identical sha256
    mat_n35 = copy.deepcopy(ctx["matrix_auth"])
    mat_n35["fit_code_sha256"]["validation/v03_check_fit.py"] = "0" * 64
    with pytest.raises(
        entry.CheckError, match="shared code path has differing SHA-256 across maps"
    ):
        entry._validate_auth_schema("matrix", mat_n35)

    # N32: auth identity revision/tag_object must match resolved v0.3 tag
    _git(repo, "checkout", "main")
    _git(repo, "reset", "--hard", str(ctx["tag_commit"]))
    mat_n32 = copy.deepcopy(ctx["matrix_auth"])
    mat_n32["revision"] = "f" * 40
    mat_n32["build"]["commit"] = "f" * 40
    _commit_file(repo, SPEC_AUTH_PATHS["matrix"], _canon_json(mat_n32), "bad revision in auth")
    _pin_local_main(repo)
    _git(repo, "checkout", "--detach", str(ctx["tag_commit"]))
    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as rd:
        with pytest.raises(
            entry.CheckError, match="identity revision/tag_object disagrees with v0.3 tag"
        ):
            entry.load_verified_authorizations(rd, up_to_stage="matrix")


def test_r2_n09_n10_n11_deployment_guards(tmp_path: Path):
    """Kills N09 (stage mismatch), N10 (wrong basename), N11 (private_evidence_root overlaps output_root)."""
    ctx = _build_end_to_end_temp_repo(tmp_path)
    repo: Path = ctx["repo"]  # type: ignore[assignment]

    # N09: deployment stage mismatch
    dep_n09 = copy.deepcopy(ctx["mat_dep_obj"])
    dep_n09["stage"] = "fit"
    p_n09 = tmp_path / "n09" / "v03-matrix-deployment.json"
    sha_n09 = _write_canonical(p_n09, dep_n09)
    with pytest.raises(entry.CheckError, match="deployment.matrix.stage: mismatch"):
        entry.load_verified_checker_deployment(
            str(p_n09),
            expected_stage="matrix",
            expected_deployment_sha256=sha_n09,
            expected_checkout=str(repo),
        )

    # N10: deployment basename mismatch
    p_n10 = tmp_path / "n10" / "wrong-deployment-name.json"
    sha_n10 = _write_canonical(p_n10, ctx["mat_dep_obj"])
    with pytest.raises(entry.CheckError, match="basename must be v03-matrix-deployment.json"):
        entry.load_verified_checker_deployment(
            str(p_n10),
            expected_stage="matrix",
            expected_deployment_sha256=sha_n10,
            expected_checkout=str(repo),
        )

    # N11: private_evidence_root overlaps output_root
    dep_n11 = copy.deepcopy(ctx["mat_dep_obj"])
    dep_n11["private_evidence_root"]["path"] = dep_n11["output_root"]["path"] + "/nested_priv"
    p_n11 = tmp_path / "n11" / "v03-matrix-deployment.json"
    sha_n11 = _write_canonical(p_n11, dep_n11)
    with pytest.raises(
        entry.CheckError, match="private_evidence_root and output_root must be disjoint"
    ):
        entry.load_verified_checker_deployment(
            str(p_n11),
            expected_stage="matrix",
            expected_deployment_sha256=sha_n11,
            expected_checkout=str(repo),
        )


def test_r2_n27_n30_c01_c03_bootstrap_and_module_callsites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Kills N27 (unlisted repo module), N30 (import_paths extra entry), C01 (bootstrap calls -I -S -B), C03 (bootstrap calls preauth module audit)."""
    # N30: extra entry in declared_import_paths (length != n_def + 3)
    d_std = tmp_path / "lib" / "python3.12"
    d_repo = tmp_path / "repo"
    d_np = tmp_path / "np"
    d_fw = tmp_path / "fw"
    d_extra = tmp_path / "extra"
    for d in (d_std, d_repo, d_np, d_fw, d_extra):
        d.mkdir(parents=True)
    monkeypatch.setattr(entry, "derive_actual_stdlib_roots", lambda: [str(d_std)])
    monkeypatch.setattr(sys, "path", [str(d_std), str(d_extra), str(d_repo)])
    with pytest.raises(entry.CheckError, match="unexpected length"):
        entry.verify_checker_import_paths(
            [str(d_std), str(d_np), str(d_fw), str(d_extra), str(d_repo)],
            checkout=str(d_repo),
            default_sys_path=[str(d_std)],
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )

    # C01: bootstrap_checker_context itself invokes verify_isolated_startup_flags() (launch WITHOUT -I -S -B)
    code_c01 = textwrap.dedent(
        """
        import sys
        repo = sys.argv[1]
        default_sp = list(sys.path)
        sys.path.append(repo)
        from validation import v03_check_fit as e
        try:
            e.bootstrap_checker_context(stage="matrix", deployment_path="/nonexistent/v03-matrix-deployment.json", default_sys_path=default_sp)
            raise AssertionError("C01 should have failed")
        except e.CheckError as exc:
            assert "Interpreter must be started with -I -S -B" in str(exc), str(exc)
            print("C01_OK")
        """
    )
    p_c01 = subprocess.run(
        [NO_SYMLINK_PYTHON, "-c", code_c01, str(REPO_ROOT)],
        check=True,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    assert "C01_OK" in p_c01.stdout

    # C03 & N27: bootstrap_checker_context invokes verify_preauth_loaded_modules BEFORE Git,
    # rejecting an unlisted module inside checkout (not in FORBIDDEN_PREAUTH_MODULES and not a checker root)
    unlisted_repo = tmp_path / "unlisted_repo"
    (unlisted_repo / "validation").mkdir(parents=True)
    shutil.copy2(Path(entry.__file__), unlisted_repo / "validation" / "v03_check_fit.py")
    shutil.copy2(Path(checker.__file__), unlisted_repo / "validation" / "v03_fit_checker.py")
    (unlisted_repo / "validation" / "_unlisted_helper.py").write_text("VAL = 1\n", encoding="utf-8")
    code_c03 = textwrap.dedent(
        """
        import sys
        repo = sys.argv[1]
        default_sp = list(sys.path)
        sys.path.append(repo)
        from validation import v03_check_fit as e
        from validation import _unlisted_helper
        sys.modules["__main__"].__file__ = f"{repo}/validation/v03_check_fit.py"
        try:
            e.bootstrap_checker_context(stage="matrix", deployment_path="/nonexistent/v03-matrix-deployment.json", default_sys_path=default_sp)
            raise AssertionError("C03/N27 should have failed")
        except e.CheckError as exc:
            assert "Loaded local module not in approved whitelist" in str(exc), str(exc)
            print("C03_N27_OK")
        """
    )
    p_c03 = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", "-c", code_c03, str(unlisted_repo)],
        check=True,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    assert "C03_N27_OK" in p_c03.stdout


def test_r2_n02_n28_c05_k06_git_and_k15_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Kills N02 (chain starts at pin), N28 (_run_capped_git stdout cap), C05 (mid-chain parent mismatch), K06 (K15 tag object pin)."""
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    repo = tmp_path / "git_r2"
    _init_formal_temp_repo(repo)
    c1 = _commit_file(repo, "a.txt", b"1\n", "c1")
    c2 = _commit_file(repo, "b.txt", b"2\n", "c2")
    c3 = _commit_file(repo, "c.txt", b"3\n", "c3")
    _pin_local_main(repo, c3)

    # N28: plain _run_capped_git stdout exceeding limit rejected
    with monkeypatch.context() as mp:
        mp.setattr(entry, "GIT_STDOUT_LIMIT", 10)
        with pytest.raises(entry.CheckError, match="Git stdout exceeded 64 MiB limit"):
            entry._run_capped_git(str(repo), ["rev-parse", "HEAD"])

    orig_run = entry._run_capped_git

    # N02: rev-list --first-parent not starting at main_pin rejected
    def spoof_n02(co: str, args: list[str]) -> bytes:
        if args[:2] == ["rev-list", "--first-parent"]:
            return f"{c2}\n{c1}\n".encode("ascii")
        return orig_run(co, args)

    with monkeypatch.context() as mp:
        mp.setattr(entry, "_run_capped_git", spoof_n02)
        with pytest.raises(
            entry.CheckError, match="First-parent history does not start at pinned main"
        ):
            entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)

    # C05: rev-list --first-parent skips c2 (claims c3 -> c1 directly) rejected in _verify_first_parent_chain
    def spoof_c05(co: str, args: list[str]) -> bytes:
        if args[:2] == ["rev-list", "--first-parent"]:
            return f"{c3}\n{c1}\n".encode("ascii")
        return orig_run(co, args)

    with monkeypatch.context() as mp:
        mp.setattr(entry, "_run_capped_git", spoof_c05)
        with pytest.raises(
            entry.CheckError, match="First-parent chain disagrees with verified commit objects"
        ):
            entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)

    # K06: refs/tags/v0.2-final resolves to a valid annotated tag pointing to pinned commit,
    #      named 'v0.2-final', but with a DIFFERENT tag object OID than K15_V02_TAG_OBJECT
    _git(repo, "tag", "-a", "v0.2-final", "-m", "wrong object oid", c1)
    with monkeypatch.context() as mp:
        mp.setattr(entry, "K15_V02_TAG_COMMIT", c1)
        r_k06 = entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)
        with pytest.raises(
            entry.CheckError, match="does not resolve to pinned annotated tag object"
        ):
            r_k06.verify_k15_v02_tag_ref()
        with pytest.raises(entry.CheckError, match="previously failed"):
            r_k06.close()


def test_r2_n20_n21_stage2_epsilon_and_penalty_guards():
    """Kills N20 (epsilon != '0.000001') and N21 (penalty != '1.0')."""
    r20 = _base_stage2_receipt()
    r20["epsilon"] = "0.000002"
    with pytest.raises(entry.CheckError, match="epsilon: must be '0.000001'"):
        entry.validate_stage2_receipt(r20)

    r21 = _base_stage2_receipt()
    r21["penalty"] = "2.0"
    with pytest.raises(entry.CheckError, match="penalty: must be '1.0'"):
        entry.validate_stage2_receipt(r21)


# ---------------------------------------------------------------------------
# 12. Exhaustive mutation inventory coverage (closing all non-redundant gaps)
# ---------------------------------------------------------------------------


def test_ex_core_json_path_root_and_publish_guards(tmp_path: Path):
    """Covers core JSON/path/RootId/VerifiedDirectory/publish/GitPin input validation guards."""
    with pytest.raises(entry.CheckError, match="expected JSON object"):
        entry._require_exact_keys([], frozenset({"a"}), label="x")
    with pytest.raises(entry.CheckError, match="expected non-empty relative path"):
        entry.validate_repo_relative_path("", label="rel")

    # parse_strict_json_bytes argument guards
    with pytest.raises(entry.CheckError, match="must be bytes"):
        entry.parse_strict_json_bytes("{}", role="r")  # type: ignore[arg-type]
    with pytest.raises(entry.CheckError, match="role must be a non-empty str"):
        entry.parse_strict_json_bytes(b"{}\n", role="")
    with pytest.raises(entry.CheckError, match="require_canonical must be bool"):
        entry.parse_strict_json_bytes(b"{}\n", role="r", require_canonical=1)  # type: ignore[arg-type]
    with pytest.raises(entry.CheckError, match="expected SHA-256 must be 64 lowercase hex"):
        entry.parse_strict_json_bytes(b"{}\n", role="r", expected_sha256="bad")

    # read_strict_json_file argument guards
    p_ok = tmp_path / "ok.json"
    _write_canonical(p_ok, {"a": 1})
    with pytest.raises(entry.CheckError, match="role must be a non-empty str"):
        entry.read_strict_json_file(str(p_ok), role="")
    with pytest.raises(entry.CheckError, match="expected SHA-256 must be 64 lowercase hex"):
        entry.read_strict_json_file(str(p_ok), role="r", expected_sha256="bad")

    # validate_root_id_object & VerifiedDirectory guards
    with pytest.raises(entry.CheckError, match="Invalid expected root purpose"):
        entry.validate_root_id_object(
            {"schema": SPEC_ROOT_ID_SCHEMA, "purpose": "public_output", "nonce": "a" * 32},
            expected_purpose="bogus",
        )
    with pytest.raises(entry.CheckError, match="unexpected schema"):
        entry.validate_root_id_object(
            {"schema": "wrong", "purpose": "public_output", "nonce": "a" * 32},
            expected_purpose="public_output",
        )
    with pytest.raises(entry.CheckError, match="invalid nonce"):
        entry.validate_root_id_object(
            {"schema": SPEC_ROOT_ID_SCHEMA, "purpose": "public_output", "nonce": "bad"},
            expected_purpose="public_output",
        )

    pub_path = tmp_path / "vd_args"
    pub_id = _make_root_dir(pub_path, "public_output", nonce="1" * 32)
    with pytest.raises(entry.CheckError, match="must be provided together"):
        entry.VerifiedDirectory(pub_id["path"], expected_purpose="public_output")
    with pytest.raises(entry.CheckError, match="invalid expected root_id_sha256"):
        entry.VerifiedDirectory(
            pub_id["path"], expected_purpose="public_output", expected_root_id_sha256="bad"
        )
    vd = entry.VerifiedDirectory(
        pub_id["path"],
        expected_purpose="public_output",
        expected_root_id_sha256=pub_id["root_id_sha256"],
    )
    vd.close()
    with pytest.raises(entry.CheckError, match="directory handle is closed"):
        _ = vd.dir_fd

    # publish_canonical_json_once argument & float roundtrip guards
    with pytest.raises(entry.CheckError, match="must be a VerifiedDirectory"):
        entry.publish_canonical_json_once("not_vd", "a.json", {"a": 1})  # type: ignore[arg-type]
    with entry.VerifiedDirectory(
        pub_id["path"],
        expected_purpose="public_output",
        expected_root_id_sha256=pub_id["root_id_sha256"],
    ) as vd2:
        with pytest.raises(entry.CheckError, match="must not start with"):
            entry.publish_canonical_json_once(vd2, "-bad.json", {"a": 1})
        with pytest.raises(entry.CheckError, match="must be a JSON object"):
            entry.publish_canonical_json_once(vd2, "list.json", [1, 2])  # type: ignore[arg-type]
        with pytest.raises(entry.CheckError, match="not canonically JSON-serializable"):
            entry.publish_canonical_json_once(vd2, "nan.json", {"x": float("nan")})

    # GitPin argument guards
    with pytest.raises(entry.CheckError, match="fixed PATH must be a non-empty string"):
        entry._resolve_git_in_path("")
    with pytest.raises(entry.CheckError, match="invalid sha256"):
        entry.verify_git_pin({"executable": REAL_GIT, "sha256": "bad"})


def test_ex_env_expectation_and_checker_env_guards(monkeypatch: pytest.MonkeyPatch):
    """Covers all 14 field guards of validate_fit_environment_expectation and checker env guards."""
    base_env = {
        "git": {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256},
        "python": {
            "implementation": "cpython",
            "version": NO_SYMLINK_PROBE["version"],
            "executable_sha256": NO_SYMLINK_PYTHON_SHA256,
        },
        "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
        "libraries": _spec_env_libraries(
            openblas={
                "distribution": "numpy",
                "member": "numpy.libs/lib.so",
                "sha256": "3" * 64,
            },
        ),
        "dependency_wheels": [],
        "openblas_version": "0.3.34.237.2",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
    }
    cases = [
        (lambda e: e["python"].__setitem__("implementation", "pypy"), "must be 'cpython'"),
        (lambda e: e["python"].__setitem__("version", ""), "expected non-empty str"),
        (lambda e: e["python"].__setitem__("executable_sha256", "bad"), "invalid sha256"),
        (lambda e: e["git"].__setitem__("executable", "/bin/git"), "invalid GitPin"),
        (lambda e: e["numpy"].__setitem__("version", ""), "expected non-empty str"),
        (lambda e: e["numpy"].__setitem__("wheel_sha256", "bad"), "invalid sha256"),
        (lambda e: e.__setitem__("libraries", {}), "must be object containing required roles"),
        (lambda e: e["libraries"].__setitem__("libm", "bad"), "invalid sha256"),
        (
            lambda e: e["libraries"].__setitem__(
                "", {"distribution": "n", "member": "a", "sha256": "3" * 64}
            ),
            "invalid role key",
        ),
        (
            lambda e: e["libraries"]["openblas"].__setitem__("distribution", ""),
            "distribution: invalid",
        ),
        (lambda e: e["libraries"]["openblas"].__setitem__("sha256", "bad"), "sha256: invalid"),
        (lambda e: e.__setitem__("openblas_version", ""), "expected non-empty str"),
        (lambda e: e["threads"].__setitem__("openblas", 2), "must be exact int 1"),
        (lambda e: e["threads"].__setitem__("omp_num_threads_env", "2"), "must be '1'"),
    ]
    for mutate_fn, pat in cases:
        bad = copy.deepcopy(base_env)
        mutate_fn(bad)
        with pytest.raises(entry.CheckError, match=pat):
            entry.validate_fit_environment_expectation(bad)

    # _parse_proc_maps_libm malformed dev/ino
    with pytest.raises(entry.CheckError, match="malformed device/inode"):
        entry._parse_proc_maps_libm("7f00-7f01 r-xp 0000 NOTDEV 123 /usr/lib/libm.so.6\n")

    # observe_and_verify_checker_environment non-cpython & missing libm in maps
    cur_exe = os.path.realpath(sys.executable)
    cur_env = copy.deepcopy(base_env)
    cur_env["python"]["version"] = platform.python_version()
    cur_env["python"]["executable_sha256"] = hashlib.sha256(Path(cur_exe).read_bytes()).hexdigest()
    cur_env["libraries"] = _spec_env_libraries()
    cur_dep = {
        "runtime": {
            "interpreter": cur_exe,
            "libraries": _spec_dep_libraries(),
            "dependency_wheels": [],
        }
    }
    monkeypatch.setattr(sys, "executable", cur_exe)
    with monkeypatch.context() as mp:
        mp.setattr(sys, "implementation", SimpleNamespace(name="pypy"))
        with pytest.raises(entry.CheckError, match="not cpython"):
            entry.observe_and_verify_checker_environment(cur_env, cur_dep)
    with monkeypatch.context() as mp:
        mp.setattr(entry, "_parse_proc_maps_libm", lambda _t: [])
        with pytest.raises(entry.CheckError, match="no libm mapping observed"):
            entry.observe_and_verify_checker_environment(cur_env, cur_dep)
    with pytest.raises(entry.CheckError, match="expected non-empty list"):
        entry._validate_real_stdlib_roots_list([], label="stdlib")


def test_ex_import_paths_and_module_whitelist_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Covers remaining import_paths and _verify_module_whitelist guards."""
    d_std = tmp_path / "lib" / "python3.12"
    d_repo = tmp_path / "repo"
    d_np = tmp_path / "np"
    d_fw = tmp_path / "fw"
    for d in (d_std, d_repo, d_np, d_fw):
        d.mkdir(parents=True)
    monkeypatch.setattr(entry, "derive_actual_stdlib_roots", lambda: [str(d_std)])

    with pytest.raises(entry.CheckError, match="expected non-empty list"):
        entry.verify_default_sys_path([])
    with pytest.raises(entry.CheckError, match="stdlib roots disagree"):
        entry.verify_default_sys_path([str(d_std)], expected_stdlib_roots=[str(d_repo)])
    with pytest.raises(entry.CheckError, match="must not contain checkout"):
        entry.verify_default_sys_path([str(d_std)], expected_checkout=str(d_std))
    with pytest.raises(entry.CheckError, match="must not contain checkout or wheel roots"):
        entry.verify_checker_import_paths(
            [str(d_std), str(d_np), str(d_fw), str(d_repo)],
            checkout=str(d_repo),
            default_sys_path=[str(d_std)],
            numpy_root=str(d_std),
            formal_wheel_root=str(d_fw),
        )
    with pytest.raises(entry.CheckError, match="expected non-empty list"):
        entry.verify_checker_import_paths(
            [],
            checkout=str(d_repo),
            default_sys_path=[str(d_std)],
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )
    with pytest.raises(entry.CheckError, match="missing required checker root"):
        entry.verify_loaded_checker_modules(
            checkout=str(d_repo),
            comparison_code_sha256={"validation/v03_check_fit.py": "0" * 64},
            tag_blobs_by_path={},
            stdlib_roots=[str(d_std)],
        )

    # Subprocess whitelist checks: SHA mismatch, site-packages __file__, outside checkout/stdlib, non-str __file__, absent __main__
    code = textwrap.dedent(
        """
        import sys, types
        from pathlib import Path
        repo, ext_file, sp_file = sys.argv[1], sys.argv[2], sys.argv[3]
        sys.path.append(repo)
        from validation import v03_check_fit as e
        stdlib = e.derive_actual_stdlib_roots()
        sys.modules["__main__"].__file__ = f"{repo}/validation/v03_check_fit.py"

        # 1. Loaded checkout module SHA-256 mismatch
        try:
            e._verify_module_whitelist(
                checkout=repo, stdlib_roots=stdlib,
                allowed_checkout_paths=e.CHECKER_REQUIRED_CODE_PATHS,
                comparison_code_sha256={"validation/v03_check_fit.py": "0"*64, "validation/v03_fit_checker.py": "0"*64},
                tag_blobs_by_path=None, require_all_checker_roots=True,
            )
            raise AssertionError("sha mismatch passed")
        except e.CheckError as exc:
            assert "SHA-256 mismatch" in str(exc), str(exc)

        # 2. Loaded module outside checkout & stdlib
        m_ext = types.ModuleType("ext_mod")
        m_ext.__file__ = ext_file
        sys.modules["ext_mod"] = m_ext
        try:
            e._verify_module_whitelist(
                checkout=repo, stdlib_roots=stdlib,
                allowed_checkout_paths=e.CHECKER_REQUIRED_CODE_PATHS,
                comparison_code_sha256=None, tag_blobs_by_path=None, require_all_checker_roots=True,
            )
            raise AssertionError("ext_mod passed")
        except e.CheckError as exc:
            assert "outside approved checkout and stdlib" in str(exc), str(exc)
        finally:
            sys.modules.pop("ext_mod", None)

        # 3. Loaded module from site-packages
        m_sp = types.ModuleType("sp_mod")
        m_sp.__file__ = sp_file
        sys.modules["sp_mod"] = m_sp
        try:
            e._verify_module_whitelist(
                checkout=repo, stdlib_roots=stdlib,
                allowed_checkout_paths=e.CHECKER_REQUIRED_CODE_PATHS,
                comparison_code_sha256=None, tag_blobs_by_path=None, require_all_checker_roots=True,
            )
            raise AssertionError("sp_mod passed")
        except e.CheckError as exc:
            assert "site-packages/dist-packages rejected" in str(exc), str(exc)
        finally:
            sys.modules.pop("sp_mod", None)

        # 4. Non-string __file__
        m_bad = types.ModuleType("bad_file_mod")
        m_bad.__file__ = 12345
        sys.modules["bad_file_mod"] = m_bad
        try:
            e._verify_module_whitelist(
                checkout=repo, stdlib_roots=stdlib,
                allowed_checkout_paths=e.CHECKER_REQUIRED_CODE_PATHS,
                comparison_code_sha256=None, tag_blobs_by_path=None, require_all_checker_roots=True,
            )
            raise AssertionError("bad_file_mod passed")
        except e.CheckError as exc:
            assert "non-string __file__" in str(exc), str(exc)
        finally:
            sys.modules.pop("bad_file_mod", None)

        # 5. Empty module name in sys.modules
        sys.modules[""] = types.ModuleType("empty")
        try:
            e._verify_module_whitelist(
                checkout=repo, stdlib_roots=stdlib,
                allowed_checkout_paths=e.CHECKER_REQUIRED_CODE_PATHS,
                comparison_code_sha256=None, tag_blobs_by_path=None, require_all_checker_roots=True,
            )
            raise AssertionError("empty mod_name passed")
        except e.CheckError as exc:
            assert "invalid module name" in str(exc), str(exc)
        finally:
            sys.modules.pop("", None)

        # 6. Absent __main__
        saved_main = sys.modules.pop("__main__")
        try:
            e._verify_module_whitelist(
                checkout=repo, stdlib_roots=stdlib,
                allowed_checkout_paths=e.CHECKER_REQUIRED_CODE_PATHS,
                comparison_code_sha256=None, tag_blobs_by_path=None, require_all_checker_roots=True,
            )
            raise AssertionError("absent __main__ passed")
        except e.CheckError as exc:
            assert "__main__ is absent" in str(exc), str(exc)
        finally:
            sys.modules["__main__"] = saved_main

        print("WHITELIST_EX_OK")
        """
    )
    ext_file = tmp_path / "ext_mod.py"
    ext_file.write_text("X = 1\n", encoding="utf-8")
    sp_dir = tmp_path / "site-packages"
    sp_dir.mkdir()
    sp_file = sp_dir / "sp_mod.py"
    sp_file.write_text("Y = 1\n", encoding="utf-8")
    proc = subprocess.run(
        [
            NO_SYMLINK_PYTHON,
            "-I",
            "-S",
            "-B",
            "-c",
            code,
            str(REPO_ROOT),
            str(ext_file),
            str(sp_file),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    assert "WHITELIST_EX_OK" in proc.stdout


def test_ex_repo_admission_catfile_and_object_parsers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Covers admission edge cases, _CatFileBatch protocol/close guards, and commit/tag/tree parsers."""
    # Admission: .git/info file, .git/refs/remotes file, .git/refs/tags/v0.3-final-2 symlink, v0.2-final symlink, packed-refs symlink
    for kind, pat in (
        ("info_file", "must be a real non-symlink directory"),
        ("remotes_file", "must be a real non-symlink directory"),
        ("ref_is_dir", "loose ref entry is not a regular file"),
        ("v03_tag_symlink", "symlink along fixed ref path rejected"),
        ("v02_tag_symlink", "symlink along fixed ref path rejected"),
        ("packed_refs_symlink", "packed-refs must be a real non-symlink regular file"),
    ):
        r = tmp_path / f"adm_{kind}"
        _init_formal_temp_repo(r)
        _commit_file(r, "a.txt", b"a\n", "c1")
        if kind == "info_file":
            shutil.rmtree(r / ".git" / "info")
            (r / ".git" / "info").write_text("bad", encoding="utf-8")
        elif kind == "remotes_file":
            (r / ".git" / "refs" / "remotes").write_text("bad", encoding="utf-8")
        elif kind == "ref_is_dir":
            (r / ".git" / "refs" / "remotes" / "origin" / "main").mkdir(parents=True)
        elif kind == "v03_tag_symlink":
            (r / ".git" / "refs" / "tags" / "v0.3-final-2").symlink_to("/nonexistent")
        elif kind == "v02_tag_symlink":
            (r / ".git" / "refs" / "tags" / "v0.2-final").symlink_to("/nonexistent")
        elif kind == "packed_refs_symlink":
            (r / ".git" / "packed-refs").symlink_to("/nonexistent")
        with pytest.raises(entry.CheckError, match=pat):
            entry.admit_repository(str(r))

    # _CatFileBatch guards
    tiny = tmp_path / "batch_ex"
    _init_formal_temp_repo(tiny)
    _commit_file(tiny, "a.txt", b"hello\n", "c1")
    hello_oid = hashlib.sha1(b"blob 6\0hello\n").hexdigest()

    b_ok = entry._CatFileBatch(str(tiny))
    assert b_ok.read_object(hello_oid, expected_type="blob") == ("blob", b"hello\n")
    # Cache hit with wrong expected_type
    with pytest.raises(entry.CheckError, match="Unexpected Git object type"):
        b_ok.read_object(hello_oid, expected_type="commit")
    b_ok._abort()

    b_bad_oid = entry._CatFileBatch(str(tiny))
    with pytest.raises(entry.CheckError, match="40 lowercase hex OID"):
        b_bad_oid.read_object("not-a-hex-oid")

    b_wrong_type = entry._CatFileBatch(str(tiny))
    with pytest.raises(entry.CheckError, match="Unexpected Git object type"):
        b_wrong_type.read_object(hello_oid, expected_type="tree")

    # Fake git: mismatched resp_oid, invalid size token, oversized header without LF, close() rc != 0, close() stderr cap, early EOF
    for fk_name, body, call_mode, pat in (
        (
            "bad_resp",
            'sys.stdin.buffer.readline(); sys.stdout.buffer.write(b"' + "0" * 40 + ' blob 1\\n")',
            "read",
            "Mismatched OID or unknown object type",
        ),
        (
            "bad_size",
            'r=sys.stdin.buffer.readline().strip().decode(); sys.stdout.buffer.write(f"{r} blob -5\\n".encode())',
            "read",
            "Invalid object size token",
        ),
        (
            "no_lf_hdr",
            'sys.stdin.buffer.readline(); sys.stdout.buffer.write(b"A"*5000)',
            "read",
            "Malformed oversized header",
        ),
        (
            "early_eof",
            "sys.stdin.buffer.readline(); sys.exit(0)",
            "read",
            "Invalid or truncated header",
        ),
        ("close_rc", "sys.stdin.buffer.read(); sys.exit(2)", "close", "exited with status 2"),
        (
            "close_err",
            'sys.stdin.buffer.read(); sys.stderr.buffer.write(b"E"*(70*1024)); sys.stderr.buffer.flush()',
            "close",
            "stderr exceeded 64 KiB limit",
        ),
    ):
        fk = _make_fake_git(
            tmp_path, f"fk_{fk_name}.py", f"import sys\n{body}\nsys.stdout.buffer.flush()\n"
        )
        with monkeypatch.context() as mp:
            mp.setattr(entry, "FORMAL_GIT_EXECUTABLE", str(fk))
            bb = entry._CatFileBatch(str(tiny))
            with pytest.raises(entry.CheckError, match=pat):
                if call_mode == "read":
                    bb.read_object(hello_oid)
                else:
                    bb.close()

    # Commit / tag / tree parser guards
    good_oid = "a" * 40
    with pytest.raises(entry.CheckError, match="duplicate tree header"):
        entry._parse_commit_object(f"tree {good_oid}\ntree {good_oid}\n\nmsg\n".encode())
    with pytest.raises(entry.CheckError, match="Invalid tree OID"):
        entry._parse_commit_object(b"tree NOTHEX\n\nmsg\n")
    with pytest.raises(entry.CheckError, match="Invalid parent OID"):
        entry._parse_commit_object(f"tree {good_oid}\nparent NOTHEX\n\nmsg\n".encode())
    with pytest.raises(entry.CheckError, match="missing tree header"):
        entry._parse_commit_object(b"parent " + good_oid.encode() + b"\n\nmsg\n")

    with pytest.raises(entry.CheckError, match="Duplicate type header"):
        entry._parse_tag_object(f"object {good_oid}\ntype commit\ntype commit\ntag v1\n\n".encode())
    with pytest.raises(entry.CheckError, match="Duplicate tag header"):
        entry._parse_tag_object(f"object {good_oid}\ntype commit\ntag v1\ntag v2\n\n".encode())
    with pytest.raises(entry.CheckError, match="Malformed annotated tag object"):
        entry._parse_tag_object(f"object {good_oid}\ntype commit\n\n".encode())
    with pytest.raises(entry.CheckError, match="missing space"):
        entry._parse_tree_entries(b"100644nospace")


def test_ex_git_reader_and_ref_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Covers StrictOfflineGitReader init, recheck, tag, K15, blob & first-parent edge guards."""
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    repo = tmp_path / "rd_ex"
    _init_formal_temp_repo(repo)
    c1 = _commit_file(repo, "sub/a.txt", b"a\n", "c1")
    _pin_local_main(repo, c1)

    with pytest.raises(entry.CheckError, match="non-canonical absolute path"):
        entry.StrictOfflineGitReader("relative/path", git_pin=git_pin)
    with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
        entry.StrictOfflineGitReader(
            str(repo), git_pin={"executable": REAL_GIT, "sha256": "0" * 64}
        )

    orig_run = entry._run_capped_git
    with monkeypatch.context() as mp:
        mp.setattr(
            entry,
            "_run_capped_git",
            lambda co, a: b"NOTHEX\n" if a == ["rev-parse", "HEAD"] else orig_run(co, a),
        )
        with pytest.raises(entry.CheckError, match="Invalid HEAD revision"):
            entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)
    with monkeypatch.context() as mp:
        mp.setattr(
            entry,
            "_run_capped_git",
            lambda co, a: (
                f"{c1}\nBADHEX\n".encode()
                if a[:2] == ["rev-list", "--first-parent"]
                else orig_run(co, a)
            ),
        )
        with pytest.raises(entry.CheckError, match="Invalid commit ID"):
            entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)

    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as r:
        with pytest.raises(entry.CheckError, match="Disallowed ref for rev-parse"):
            r._rev_parse_ref("refs/heads/main")
        with pytest.raises(entry.CheckError, match="not present in verified reachable graph"):
            r.tree_entry_at_commit("0" * 40, "sub/a.txt")
        with pytest.raises(entry.CheckError, match="Path absent at commit"):
            r.read_blob_at_commit(c1, "missing.txt")
        with pytest.raises(entry.CheckError, match="not a regular file"):
            r.read_blob_at_commit(c1, "sub")
        with pytest.raises(entry.CheckError, match="never introduced on first-parent main"):
            r.verify_immutable_first_parent_addition("never_added.txt")

    # Checkout replaced during reader lifetime caught by _recheck_repo_and_git
    r_rep = tmp_path / "rd_replace"
    r_old = tmp_path / "rd_old"
    _init_formal_temp_repo(r_rep)
    rc1 = _commit_file(r_rep, "a.txt", b"a\n", "c1")
    _pin_local_main(r_rep, rc1)
    rd = entry.StrictOfflineGitReader(str(r_rep), git_pin=git_pin)
    os.rename(r_rep, r_old)
    shutil.copytree(r_old, r_rep)
    with pytest.raises(entry.CheckError, match="replaced during operation"):
        rd._run_git(["rev-parse", "HEAD"])

    # v0.3 tag pointing to blob rejected; v0.3 tag with wrong tag name rejected; K15 commit unreachable rejected
    r_tag = tmp_path / "rd_tag"
    _init_formal_temp_repo(r_tag)
    tc1 = _commit_file(r_tag, "a.txt", b"a\n", "c1")
    _pin_local_main(r_tag, tc1)
    blob_oid = hashlib.sha1(b"blob 2\0a\n").hexdigest()
    _git(r_tag, "update-ref", SPEC_V03_TAG_REF, blob_oid)
    rd_t1 = entry.StrictOfflineGitReader(str(r_tag), git_pin=git_pin)
    with pytest.raises(entry.CheckError, match="must resolve to an annotated tag object"):
        rd_t1.resolve_v03_tag()

    _git(r_tag, "tag", "-a", "wrong-v03-name", "-m", "m", tc1)
    wrong_t = _git(r_tag, "rev-parse", "--verify", "refs/tags/wrong-v03-name")
    _git(r_tag, "update-ref", SPEC_V03_TAG_REF, wrong_t)
    rd_t2 = entry.StrictOfflineGitReader(str(r_tag), git_pin=git_pin)
    with pytest.raises(entry.CheckError, match="does not point to v0.3-final-2 commit"):
        rd_t2.resolve_v03_tag()

    # K15 tag pointing to unreachable commit
    _git(r_tag, "checkout", "--orphan", "unreach")
    uc1 = _commit_file(r_tag, "u.txt", b"u\n", "u1")
    _git(r_tag, "tag", "-a", "v0.2-final", "-m", "k15", uc1)
    k15_obj = _git(r_tag, "rev-parse", "--verify", SPEC_K15_V02_TAG_REF)
    _git(r_tag, "checkout", "main")
    with monkeypatch.context() as mp:
        mp.setattr(entry, "K15_V02_TAG_OBJECT", k15_obj)
        mp.setattr(entry, "K15_V02_TAG_COMMIT", uc1)
        rd_k = entry.StrictOfflineGitReader(str(r_tag), git_pin=git_pin)
        with pytest.raises(entry.CheckError, match="not reachable from pinned main"):
            rd_k.verify_k15_v02_tag_ref()


def test_ex_identity_auth_and_deployment_guards(tmp_path: Path):
    """Covers all remaining Identity, Auth, PrivateCoreWheel, FitRuntimePaths, and Deployment guards."""
    # Ref & code map guards
    with pytest.raises(entry.CheckError, match="expected a.txt"):
        entry.validate_ref({"path": "b.txt", "sha256": "a" * 64}, expected_path="a.txt")
    with pytest.raises(entry.CheckError, match="invalid sha256"):
        entry.validate_ref({"path": "a.txt", "sha256": "bad"})
    with pytest.raises(entry.CheckError, match="expected a.txt"):
        entry.validate_authorization_ref(
            {"path": "b.txt", "commit": "a" * 40, "sha256": "b" * 64}, expected_path="a.txt"
        )
    with pytest.raises(entry.CheckError, match="invalid commit"):
        entry.validate_authorization_ref({"path": "a.txt", "commit": "bad", "sha256": "b" * 64})
    with pytest.raises(entry.CheckError, match="invalid sha256"):
        entry.validate_authorization_ref({"path": "a.txt", "commit": "a" * 40, "sha256": "bad"})
    with pytest.raises(entry.CheckError, match="expected non-empty path-to-sha map"):
        entry.validate_code_sha_map({}, label="m")
    with pytest.raises(entry.CheckError, match="invalid sha256"):
        entry.validate_code_sha_map({"a.py": "bad"}, label="m")

    # Identity guards
    base_id = _sample_identity()
    for fn, pat in (
        (lambda x: x.__setitem__("revision", "bad"), "revision: invalid commit"),
        (lambda x: x.__setitem__("tag_object", "bad"), "tag_object: invalid"),
        (lambda x: x["build"].__setitem__("commit", "9" * 40), "must equal revision"),
        (lambda x: x["build"].__setitem__("result_class", "debug"), "must be 'formal'"),
        (lambda x: x["build"].__setitem__("wheel_sha256", "bad"), "wheel_sha256: invalid"),
        (
            lambda x: x["profiles"]["gb10"].__setitem__("sha256", "0" * 64),
            "does not match approved profile",
        ),
        (lambda x: x["registrations"]["execution"].__setitem__("commit", "bad"), "execution"),
    ):
        bad = copy.deepcopy(base_id)
        fn(bad)
        with pytest.raises(entry.CheckError, match=pat):
            entry.validate_identity(bad)

    # _validate_auth_schema guards
    ctx = _build_end_to_end_temp_repo(tmp_path)
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    with pytest.raises(entry.CheckError, match="only 'matrix' and 'fit'"):
        entry._validate_auth_schema("prediction", ctx["matrix_auth"])
    m_bad_ts = copy.deepcopy(ctx["matrix_auth"])
    m_bad_ts["timestamp_utc"] = "not-utc"
    with pytest.raises(entry.CheckError, match="invalid UTC timestamp"):
        entry._validate_auth_schema("matrix", m_bad_ts)
    m_bad_dep = copy.deepcopy(ctx["matrix_auth"])
    m_bad_dep["deployment_sha256"] = "bad"
    with pytest.raises(entry.CheckError, match="invalid sha256"):
        entry._validate_auth_schema("matrix", m_bad_dep)
    f_bad_out = copy.deepcopy(ctx["fit_auth"])
    f_bad_out["output_names"] = ["wrong.json"]
    with pytest.raises(entry.CheckError, match="must match fixed sorted fit outputs"):
        entry._validate_auth_schema("fit", f_bad_out)
    f_bad_dep = copy.deepcopy(ctx["fit_auth"])
    f_bad_dep["deployment_sha256"] = "bad"
    with pytest.raises(entry.CheckError, match="invalid sha256"):
        entry._validate_auth_schema("fit", f_bad_dep)

    # PrivateCoreWheel & FitRuntimePaths guards
    base_fw = copy.deepcopy(ctx["mat_dep_obj"]["runtime"]["formal_wheel"])
    for fn, pat in (
        (lambda w: w.__setitem__("distribution", ""), "expected non-empty str"),
        (lambda w: w.__setitem__("version", ""), "expected non-empty str"),
        (lambda w: w.__setitem__("modules", []), "expected non-empty list"),
        (lambda w: w.__setitem__("modules", [["only_one"]]), "expected 2-element list"),
        (lambda w: w.__setitem__("modules", [["", "a.py"]]), "expected non-empty import name"),
        (lambda w: w.__setitem__("modules", [["z", "z.py"], ["a", "a.py"]]), "strictly sorted"),
    ):
        bad = copy.deepcopy(base_fw)
        fn(bad)
        with pytest.raises(entry.CheckError, match=pat):
            entry._validate_private_core_wheel(bad, label="fw")

    base_rt = copy.deepcopy(ctx["mat_dep_obj"]["runtime"])
    for fn, pat in (
        (lambda rt: rt.__setitem__("runtime_expectation_sha256", "bad"), "invalid sha256"),
        (lambda rt: rt.__setitem__("libraries", {}), "expected object containing 'libm'"),
        (lambda rt: rt["libraries"].__setitem__("", "/tmp/x"), "invalid key"),
        (lambda rt: rt["standard_library"].__setitem__("roots", []), "expected non-empty list"),
        (
            lambda rt: rt["standard_library"].__setitem__("roots", ["/tmp/a", "/tmp/a"]),
            "duplicate entry rejected",
        ),
        (
            lambda rt: rt["standard_library"].__setitem__("roots", ["/tmp/site-packages/x"]),
            "site-packages/dist-packages rejected",
        ),
        (lambda rt: rt.__setitem__("import_paths", []), "expected non-empty list"),
        (
            lambda rt: rt.__setitem__(
                "import_paths", [rt["numpy_root"], rt["numpy_root"], rt["formal_wheel"]["root"]]
            ),
            "duplicate entry rejected",
        ),
        (
            lambda rt: rt["import_paths"].append("/tmp/site-packages/bad"),
            "site-packages/dist-packages rejected",
        ),
        (lambda rt: rt.__setitem__("numpy_root", rt["formal_wheel"]["root"]), "must be distinct"),
        (
            lambda rt: rt.__setitem__("import_paths", [rt["numpy_root"]]),
            "must contain every wheel root once each",
        ),
    ):
        bad = copy.deepcopy(base_rt)
        fn(bad)
        with pytest.raises(entry.CheckError, match=pat):
            entry._validate_fit_runtime_paths(bad, label="rt")

    # Directory identity & deployment overlap guards
    with pytest.raises(entry.CheckError, match="root_id_sha256: invalid sha256"):
        entry._validate_directory_identity({"path": "/tmp/x", "root_id_sha256": "bad"}, label="d")
    with pytest.raises(entry.CheckError, match="must be 'matrix' or 'fit'"):
        entry.load_verified_checker_deployment(
            "/tmp/v03-matrix-deployment.json",
            expected_stage="prediction",
            expected_deployment_sha256="a" * 64,
            expected_checkout=str(repo),
        )
    with pytest.raises(entry.CheckError, match="64 lowercase hex"):
        entry.load_verified_checker_deployment(
            "/tmp/v03-matrix-deployment.json",
            expected_stage="matrix",
            expected_deployment_sha256="bad",
            expected_checkout=str(repo),
        )

    for idx, (mut_fn, pat) in enumerate(
        [
            (
                lambda d: d["output_root"].__setitem__("path", str(repo / "out_in_co")),
                "output_root must be outside checkout",
            ),
            (
                lambda d: d["private_evidence_root"].__setitem__("path", str(repo / "priv_in_co")),
                "private_evidence_root must be outside checkout",
            ),
            (
                lambda d: d["input_roots"]["historical_inputs"].__setitem__(
                    "path", d["output_root"]["path"] + "/h"
                ),
                "must not overlap output_root",
            ),
            (
                lambda d: d["input_roots"]["historical_inputs"].__setitem__(
                    "path", d["private_evidence_root"]["path"] + "/h"
                ),
                "must not overlap private_evidence_root",
            ),
            (
                lambda d: (
                    d["runtime"].__setitem__(
                        "import_paths",
                        [
                            str(repo / "np_in_co") if x == d["runtime"]["numpy_root"] else x
                            for x in d["runtime"]["import_paths"]
                        ],
                    ),
                    d["runtime"].__setitem__("numpy_root", str(repo / "np_in_co")),
                ),
                "must be outside checkout",
            ),
            (
                lambda d: (
                    d["runtime"].__setitem__(
                        "import_paths",
                        [
                            d["output_root"]["path"] + "/np"
                            if x == d["runtime"]["numpy_root"]
                            else x
                            for x in d["runtime"]["import_paths"]
                        ],
                    ),
                    d["runtime"].__setitem__("numpy_root", d["output_root"]["path"] + "/np"),
                ),
                "must be outside output_root",
            ),
            (
                lambda d: d["runtime"].__setitem__(
                    "expectation", str(repo / SPEC_PRIVATE_RUNTIME_FILENAME)
                ),
                "must be outside checkout, output_root, and private_evidence_root",
            ),
        ]
    ):
        bad = copy.deepcopy(ctx["mat_dep_obj"])
        mut_fn(bad)
        p_b = tmp_path / f"dep_ov_{idx}" / "v03-matrix-deployment.json"
        s_b = _write_canonical(p_b, bad)
        with pytest.raises(entry.CheckError, match=pat):
            entry.load_verified_checker_deployment(
                str(p_b),
                expected_stage="matrix",
                expected_deployment_sha256=s_b,
                expected_checkout=str(repo),
            )

    # deployment file inside output_root rejected
    p_in_out = Path(ctx["mat_dep_obj"]["output_root"]["path"]) / "v03-matrix-deployment.json"
    s_in_out = _write_canonical(p_in_out, ctx["mat_dep_obj"])
    with pytest.raises(entry.CheckError, match="must live outside checkout and output_root"):
        entry.load_verified_checker_deployment(
            str(p_in_out),
            expected_stage="matrix",
            expected_deployment_sha256=s_in_out,
            expected_checkout=str(repo),
        )


def test_ex_bootstrap_receipt_and_targets_guards(monkeypatch: pytest.MonkeyPatch):
    """Covers bootstrap arg guards, all failure_list/receipt field guards, and attach_stage2_targets."""
    with pytest.raises(entry.CheckError, match="stage must be 'matrix' or 'fit'"):
        entry.bootstrap_checker_context(
            stage="prediction", deployment_path="/tmp/x", default_sys_path=[]
        )
    with monkeypatch.context() as mp:
        mp.setattr(entry, "verify_isolated_startup_flags", lambda: None)
        mp.setattr(entry, "verify_no_forbidden_preauth_modules", lambda: None)
        mp.setattr(entry, "__file__", "/tmp/wrong_place/other.py")
        with pytest.raises(
            entry.CheckError, match="must reside at <checkout>/validation/v03_check_fit.py"
        ):
            entry.bootstrap_checker_context(
                stage="matrix", deployment_path="/tmp/x", default_sys_path=[]
            )

    # _require_nonnegative_decimal & _validate_difference & _validate_row_key
    with pytest.raises(entry.CheckError, match="invalid decimal string"):
        entry._require_nonnegative_decimal("not_a_dec", label="x")
    with pytest.raises(entry.CheckError, match="official: invalid decimal string"):
        entry._validate_difference(
            {
                "official": "bad",
                "reference": "1",
                "absolute": "0",
                "relative": "0",
                "normalized": "0",
            },
            label="d",
        )
    with pytest.raises(entry.CheckError, match="reference: invalid decimal string"):
        entry._validate_difference(
            {
                "official": "1",
                "reference": "bad",
                "absolute": "0",
                "relative": "0",
                "normalized": "0",
            },
            label="d",
        )
    with pytest.raises(entry.CheckError, match="expected non-empty str"):
        entry._validate_row_key(
            {"source": "gb10-v02-gemm", "case_id": "", "config_id": "c", "cache": "warm"},
            family="gemm",
            label="rk",
        )
    with pytest.raises(entry.CheckError, match="must be 'warm' or 'cold'"):
        entry._validate_row_key(
            {"source": "gb10-v02-gemm", "case_id": "a", "config_id": "c", "cache": "hot"},
            family="gemm",
            label="rk",
        )

    # _validate_failure_list guards
    with pytest.raises(entry.CheckError, match="failures must be a list"):
        entry._validate_failure_list(
            "bad", family="gemm", allowed_rules=frozenset({"coverage"}), label="fl"
        )
    for bad_f, allowed, pat in (
        (
            [{"rule": "coverage", "row_index": 0, "field": None}],
            frozenset({"coverage"}),
            "null row_index and field",
        ),
        (
            [{"rule": "value", "row_index": 99999, "field": "measured_ns"}],
            frozenset({"value"}),
            "row_index in",
        ),
        ([{"rule": "target", "row_index": 0, "field": "wrong"}], frozenset({"target"}), "target"),
        (
            [{"rule": "B_a", "row_index": 0, "field": "coefficients.center[0]"}],
            frozenset({"B_a"}),
            "B_a",
        ),
        (
            [{"rule": "B_b", "row_index": None, "field": "coefficients.scale[99]"}],
            frozenset({"B_b"}),
            "B_b",
        ),
        ([{"rule": "B_c", "row_index": None, "field": "wrong"}], frozenset({"B_c"}), "B_c"),
        (
            [{"rule": "B_d", "row_index": None, "field": "coefficients.weights[99]"}],
            frozenset({"B_d"}),
            "B_d",
        ),
        ([{"rule": "B_e", "row_index": 0, "field": "nonnull"}], frozenset({"B_e"}), "B_e"),
    ):
        with pytest.raises(entry.CheckError, match=pat):
            entry._validate_failure_list(bad_f, family="gemm", allowed_rules=allowed, label="fl")

    # _validate_a_result / _validate_b_result / Stage 1 & Stage 2 receipt field guards
    s1_bad_pass = _base_stage1_receipt()
    s1_bad_pass["families"]["gemm"]["pass"] = 1
    with pytest.raises(entry.CheckError, match="must be bool"):
        entry.validate_stage1_receipt(s1_bad_pass)

    for fn, pat in (
        (lambda r: r.__setitem__("timestamp_utc", "bad"), "invalid UTC"),
        (lambda r: r.__setitem__("status", "UNKNOWN"), "must be PASS or FAIL"),
        (lambda r: r.__setitem__("deployment_sha256", "bad"), "invalid sha256"),
        (lambda r: r.__setitem__("private_environment_sha256", "bad"), "invalid sha256"),
        (lambda r: r.__setitem__("stage", 2), "must be integer 1"),
    ):
        bad = _base_stage1_receipt()
        fn(bad)
        with pytest.raises(entry.CheckError, match=pat):
            entry.validate_stage1_receipt(bad)

    for fn, pat in (
        (lambda r: r["families"]["gemm"]["class_b"].__setitem__("pass", 1), "must be bool"),
        (
            lambda r: r["families"]["gemm"]["class_b"].__setitem__("checked_rows", 10),
            "must equal 3612",
        ),
        (
            lambda r: (
                r.__setitem__("status", "FAIL"),
                r["families"]["gemm"]["class_b"].__setitem__("pass", False),
            ),
            "must equal \\(len\\(failures\\) == 0\\)",
        ),
        (
            lambda r: r["families"]["gemm"]["class_b"]["diagnostics"]["center"].pop(),
            "expected list of length 13",
        ),
        (lambda r: r.__setitem__("timestamp_utc", "bad"), "invalid UTC"),
        (lambda r: r.__setitem__("status", "UNKNOWN"), "must be PASS or FAIL"),
        (lambda r: r.__setitem__("deployment_sha256", "bad"), "invalid sha256"),
        (lambda r: r.__setitem__("private_environment_sha256", "bad"), "invalid sha256"),
        (lambda r: r.__setitem__("stage", 1), "must be integer 2"),
    ):
        bad = _base_stage2_receipt()
        fn(bad)
        with pytest.raises(entry.CheckError, match=pat):
            entry.validate_stage2_receipt(bad)

    # attach_stage2_targets guards
    with pytest.raises(entry.CheckError, match="Stage 1 rows must be a list"):
        entry.attach_stage2_targets({}, [])
    with pytest.raises(entry.CheckError, match="Candidate target array must be a list"):
        entry.attach_stage2_targets([], {})
    with pytest.raises(entry.CheckError, match="Candidate target length"):
        entry.attach_stage2_targets([{"a": 1}], [])
    with pytest.raises(entry.CheckError, match="must be a dict"):
        entry.attach_stage2_targets(["not_dict"], [1.0])
    with pytest.raises(entry.CheckError, match="already contains 'target'"):
        entry.attach_stage2_targets([{"target": 1.0}], [1.0])


def test_ex_remaining_nonredundant_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Closes remaining non-redundant guards (R084, R112, R115, R122, R171, R274, R332, R359, R381, C326, non-ASCII)."""
    # R084: verify_git_pin rejects when _resolve_git_in_path returns non-/usr/bin/git
    with monkeypatch.context() as mp:
        mp.setattr(entry, "_resolve_git_in_path", lambda _p: "/tmp/other_git")
        with pytest.raises(entry.CheckError, match="does not resolve git to /usr/bin/git"):
            entry.verify_git_pin({"executable": REAL_GIT, "sha256": REAL_GIT_SHA256})

    # R112: observe_and_verify_checker_environment rejects '(deleted)' libm mapping in /proc/self/maps
    cur_exe = os.path.realpath(sys.executable)
    cur_env = {
        "git": {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256},
        "python": {
            "implementation": "cpython",
            "version": platform.python_version(),
            "executable_sha256": hashlib.sha256(Path(cur_exe).read_bytes()).hexdigest(),
        },
        "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
        "libraries": _spec_env_libraries(),
        "dependency_wheels": [],
        "openblas_version": "0.3.34.237.2",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
    }
    cur_dep = {
        "runtime": {
            "interpreter": cur_exe,
            "libraries": _spec_dep_libraries(),
            "dependency_wheels": [],
        }
    }
    with monkeypatch.context() as mp:
        mp.setattr(sys, "executable", cur_exe)
        mp.setattr(
            entry,
            "_parse_proc_maps_libm",
            lambda _t: [(NO_SYMLINK_PROBE["libm"] + " (deleted)", 0, 0, 1)],
        )
        with pytest.raises(entry.CheckError, match="marked deleted"):
            entry.observe_and_verify_checker_environment(cur_env, cur_dep)

    # R115: derive_actual_stdlib_roots rejects non-str sysconfig return
    import sysconfig

    with monkeypatch.context() as mp:
        mp.setattr(sysconfig, "get_path", lambda _k: None)
        with pytest.raises(entry.CheckError, match="failed to report stdlib/platstdlib"):
            entry.derive_actual_stdlib_roots()

    # R122: verify_default_sys_path rejects duplicate entry
    d_std = tmp_path / "std_dup"
    d_std.mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(entry, "derive_actual_stdlib_roots", lambda: [str(d_std)])
        with pytest.raises(entry.CheckError, match="duplicate entry rejected"):
            entry.verify_default_sys_path([str(d_std), str(d_std)])

    # R171: _check_optional_real_ref_chain rejects non-directory intermediate segment (.git/refs/remotes/origin file)
    r_mid = tmp_path / "ref_mid_file"
    _init_formal_temp_repo(r_mid)
    _commit_file(r_mid, "a.txt", b"a\n", "c1")
    (r_mid / ".git" / "refs" / "remotes").mkdir(parents=True, exist_ok=True)
    (r_mid / ".git" / "refs" / "remotes" / "origin").write_text("not_a_dir", encoding="utf-8")
    with pytest.raises(entry.CheckError, match="ref parent is not a directory"):
        entry.admit_repository(str(r_mid))

    # R274 & non-ASCII rev-parse/HEAD/rev-list/object parsers
    r_na = tmp_path / "na_repo"
    _init_formal_temp_repo(r_na)
    c1 = _commit_file(r_na, "a.txt", b"a\n", "c1")
    _pin_local_main(r_na, c1)
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    orig_run = entry._run_capped_git
    for bad_args, bad_out, pat in (
        (["rev-parse", "--verify", SPEC_LOCAL_MAIN_PIN_REF], b"BADHEX\n", "Invalid object ID"),
        (["rev-parse", "--verify", SPEC_LOCAL_MAIN_PIN_REF], b"\xff\n", "Non-ASCII object ID"),
        (["rev-parse", "HEAD"], b"\xff\n", "Non-ASCII HEAD revision"),
        (["rev-list", "--first-parent", c1], b"\xff\n", "Non-ASCII commit ID"),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(
                entry,
                "_run_capped_git",
                lambda co, a, ba=bad_args, bo=bad_out: bo if a == ba else orig_run(co, a),
            )
            with pytest.raises(entry.CheckError, match=pat):
                entry.StrictOfflineGitReader(str(r_na), git_pin=git_pin)

    with pytest.raises(entry.CheckError, match="Non-ASCII parent OID"):
        entry._parse_commit_object(b"tree " + b"a" * 40 + b"\nparent \xff\n\n")
    with pytest.raises(entry.CheckError, match="Non-ASCII object header"):
        entry._parse_tag_object(b"object \xff\ntype commit\ntag v1\n\n")
    with pytest.raises(entry.CheckError, match="Invalid UTF-8 tag header"):
        entry._parse_tag_object(b"object " + b"a" * 40 + b"\ntype commit\ntag \xff\n\n")
    with pytest.raises(entry.CheckError, match="Non-ASCII mode"):
        entry._parse_tree_entries(b"\xff a\x00" + b"\x00" * 20)

    # R332 (env expectation tag blob sha mismatch in load_verified_authorizations) & C326 (_validate_auth_schema callsite) & R359 (deployment nonce)
    ctx = _build_end_to_end_temp_repo(tmp_path / "e2e_rem")
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    dep_bad_nonce = copy.deepcopy(ctx["mat_dep_obj"])
    dep_bad_nonce["nonce"] = "bad_nonce"
    p_bn = tmp_path / "bn" / "v03-matrix-deployment.json"
    s_bn = _write_canonical(p_bn, dep_bad_nonce)
    with pytest.raises(entry.CheckError, match="invalid nonce"):
        entry.load_verified_checker_deployment(
            str(p_bn),
            expected_stage="matrix",
            expected_deployment_sha256=s_bn,
            expected_checkout=str(repo),
        )

    _git(repo, "checkout", "main")
    _git(repo, "reset", "--hard", str(ctx["tag_commit"]))
    m_env_bad = copy.deepcopy(ctx["matrix_auth"])
    m_env_bad["environment_expectation"]["sha256"] = "0" * 64
    _commit_file(
        repo, SPEC_AUTH_PATHS["matrix"], _canon_json(m_env_bad), "bad env sha in matrix auth"
    )
    _pin_local_main(repo)
    _git(repo, "checkout", "--detach", str(ctx["tag_commit"]))
    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as rd_e:
        with pytest.raises(
            entry.CheckError, match="environment_expectation: tagged blob SHA-256 mismatch"
        ):
            entry.load_verified_authorizations(rd_e, up_to_stage="matrix")

    _git(repo, "checkout", "main")
    _git(repo, "reset", "--hard", str(ctx["tag_commit"]))
    m_schema_bad = copy.deepcopy(ctx["matrix_auth"])
    m_schema_bad["status"] = "wrong_status"
    _commit_file(
        repo, SPEC_AUTH_PATHS["matrix"], _canon_json(m_schema_bad), "bad schema in matrix auth"
    )
    _pin_local_main(repo)
    _git(repo, "checkout", "--detach", str(ctx["tag_commit"]))
    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as rd_s:
        with pytest.raises(entry.CheckError, match="unexpected status"):
            entry.load_verified_authorizations(rd_s, up_to_stage="matrix")

    # R381: bootstrap_checker_context rejects env file missing 'git'
    env_co = tmp_path / "env_no_git"
    (env_co / "validation").mkdir(parents=True)
    (env_co / "validation" / "v03_fit_checker.py").write_text("# ok\n", encoding="utf-8")
    _write_canonical(env_co / "validation" / "v03-fit-environment.json", {"no_git": 1})
    with monkeypatch.context() as mp:
        mp.setattr(entry, "verify_isolated_startup_flags", lambda: None)
        mp.setattr(entry, "verify_no_forbidden_preauth_modules", lambda: None)
        mp.setattr(entry, "verify_preauth_loaded_modules", lambda _c: {})
        mp.setattr(entry, "verify_default_sys_path", lambda _d, expected_checkout=None: [])
        mp.setattr(entry, "__file__", str(env_co / "validation" / "v03_check_fit.py"))
        with pytest.raises(entry.CheckError, match="missing git pin"):
            entry.bootstrap_checker_context(
                stage="matrix",
                deployment_path="/tmp/v03-matrix-deployment.json",
                default_sys_path=[],
            )


def test_ex_final_survivors_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Close remaining non-redundant guards identified by exhaustive AST mutation scan."""
    # R044..R047: read_strict_json_file argument validation
    with pytest.raises(entry.CheckError, match="file path must be a raw str"):
        entry.read_strict_json_file(123, role="x")  # type: ignore[arg-type]
    with pytest.raises(entry.CheckError, match="role must be a non-empty str"):
        entry.read_strict_json_file("/tmp/a.json", role="")
    with pytest.raises(entry.CheckError, match="require_canonical must be bool"):
        entry.read_strict_json_file("/tmp/a.json", role="x", require_canonical="yes")  # type: ignore[arg-type]
    with pytest.raises(entry.CheckError, match="expected SHA-256 must be 64 lowercase hex"):
        entry.read_strict_json_file("/tmp/a.json", role="x", expected_sha256="bad")

    # R130, R138, R141: verify_checker_import_paths distinct wheel roots & checkout path checks
    fake_stdlib = tmp_path / "fake_stdlib"
    fake_stdlib.mkdir()
    stdlib = [str(fake_stdlib)]
    co_ok = tmp_path / "co_ok"
    co_ok.mkdir()
    np_root = tmp_path / "np_root"
    np_root.mkdir()
    fw_root = tmp_path / "fw_root"
    fw_root.mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(entry, "derive_actual_stdlib_roots", lambda: list(stdlib))
        with pytest.raises(entry.CheckError, match="wheel roots must be distinct"):
            entry.verify_checker_import_paths(
                declared_import_paths=list(stdlib) + [str(np_root), str(np_root), str(co_ok)],
                default_sys_path=list(stdlib),
                stdlib_roots=list(stdlib),
                checkout=str(co_ok),
                numpy_root=str(np_root),
                formal_wheel_root=str(np_root),
            )
        co_sp = tmp_path / "site-packages" / "co"
        co_sp.mkdir(parents=True)
        with pytest.raises(entry.CheckError, match="site-packages/dist-packages rejected"):
            entry.verify_checker_import_paths(
                declared_import_paths=list(stdlib) + [str(np_root), str(fw_root), str(co_sp)],
                default_sys_path=list(stdlib),
                stdlib_roots=list(stdlib),
                checkout=str(co_sp),
                numpy_root=str(np_root),
                formal_wheel_root=str(fw_root),
            )
        co_zip = tmp_path / "other" / "python312.zip"
        co_zip.mkdir(parents=True)
        with pytest.raises(entry.CheckError, match="non-standard or misplaced pythonXY.zip"):
            entry.verify_checker_import_paths(
                declared_import_paths=list(stdlib) + [str(np_root), str(fw_root), str(co_zip)],
                default_sys_path=list(stdlib),
                stdlib_roots=list(stdlib),
                checkout=str(co_zip),
                numpy_root=str(np_root),
                formal_wheel_root=str(fw_root),
            )

    # R147 & R162: _verify_module_whitelist forbidden preauth module & required checker roots
    fake_np = types.ModuleType("numpy")
    fake_main = types.ModuleType("__main__")
    fake_main.__file__ = str(REPO_ROOT / "validation" / "v03_check_fit.py")
    with monkeypatch.context() as mp:
        mp.setattr(sys, "modules", {"__main__": fake_main, "numpy": fake_np})
        with pytest.raises(entry.CheckError, match="Forbidden module loaded: numpy"):
            entry._verify_module_whitelist(
                checkout=str(REPO_ROOT),
                stdlib_roots=list(stdlib),
                allowed_checkout_paths=frozenset(entry.CHECKER_REQUIRED_CODE_PATHS),
                comparison_code_sha256=None,
                tag_blobs_by_path=None,
                require_all_checker_roots=False,
            )
        mp.setattr(sys, "modules", {"__main__": fake_main})
        with pytest.raises(entry.CheckError, match="Required checker root module not loaded"):
            entry._verify_module_whitelist(
                checkout=str(REPO_ROOT),
                stdlib_roots=list(stdlib),
                allowed_checkout_paths=frozenset(entry.CHECKER_REQUIRED_CODE_PATHS),
                comparison_code_sha256=None,
                tag_blobs_by_path=None,
                require_all_checker_roots=True,
            )

    # R237 & R245: non-ASCII tree OID in commit & non-ASCII type header in tag
    with pytest.raises(entry.CheckError, match="Non-ASCII tree OID"):
        entry._parse_commit_object(b"tree \xff" + b"0" * 39 + b"\n\nmsg\n")
    with pytest.raises(entry.CheckError, match="Non-ASCII type header"):
        entry._parse_tag_object(b"object " + b"0" * 40 + b"\ntype \xff\n")

    # R257, F210, F214: StrictOfflineGitReader & _CatFileBatch guards
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    repo = tmp_path / "repo_ex_final"
    _init_formal_temp_repo(repo)
    head_oid = _commit_file(repo, "hello.txt", b"x" * 200 + b"\n", "init")
    _pin_local_main(repo, head_oid)
    real_run_capped = entry._run_capped_git
    with monkeypatch.context() as mp:
        mp.setattr(
            entry,
            "_run_capped_git",
            lambda gp, args, **kw: (
                b"true\n" if "--is-shallow-repository" in args else real_run_capped(gp, args, **kw)
            ),
        )
        with pytest.raises(entry.CheckError, match="Shallow repository rejected"):
            entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)
    # F210 & F214: _CatFileBatch stdout cap in _pump_io and _read_exact
    blob_oid = _git(repo, "rev-parse", "HEAD:hello.txt")
    for lim in (10, 60):
        rd_cap = entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)
        try:
            with monkeypatch.context() as mp:
                mp.setattr(entry, "GIT_STDOUT_LIMIT", lim)
                with pytest.raises(entry.CheckError, match="exceeded 64 MiB limit"):
                    rd_cap._read_batch_object(blob_oid)
        finally:
            try:
                rd_cap.close()
            except entry.CheckError:
                pass

    # R355 & C356: load_verified_checker_deployment arg validation
    with pytest.raises(
        entry.CheckError, match="expected_deployment_sha256 must be 64 lowercase hex"
    ):
        entry.load_verified_checker_deployment(
            str(tmp_path / "v03-matrix-deployment.json"),
            expected_stage="matrix",
            expected_deployment_sha256="not-hex",
            expected_checkout=str(tmp_path),
        )
    with pytest.raises(entry.CheckError, match="non-canonical absolute path"):
        entry.load_verified_checker_deployment(
            str(tmp_path / "v03-matrix-deployment.json"),
            expected_stage="matrix",
            expected_deployment_sha256="0" * 64,
            expected_checkout="relative/checkout",
        )


def test_decisions29_dependency_wheels_and_import_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DECISIONS-29-SHARED: dependency_wheels schema, isolation, full order, and removal of all wheel roots."""
    fake_stdlib = tmp_path / "fake_stdlib"
    fake_stdlib.mkdir()
    stdlib = [str(fake_stdlib)]
    co = tmp_path / "co"
    co.mkdir()
    np_root = tmp_path / "np_root"
    np_root.mkdir()
    fw_root = tmp_path / "fw_root"
    fw_root.mkdir()
    dep_a = tmp_path / "dep_a_root"
    dep_a.mkdir()
    dep_b = tmp_path / "site-packages" / "dep_b_root"
    dep_b.mkdir(parents=True)
    extra_root = tmp_path / "extra_root"
    extra_root.mkdir()

    # 1. verify_checker_import_paths accepts 2 dependency wheel roots in arbitrary middle order,
    #    including a dependency wheel root containing site-packages, and removes all 4 wheel roots.
    with monkeypatch.context() as mp:
        mp.setattr(entry, "derive_actual_stdlib_roots", lambda: list(stdlib))
        mp.setattr(sys, "path", [*stdlib, str(co)])
        derived = entry.verify_checker_import_paths(
            declared_import_paths=[
                *stdlib,
                str(dep_b),
                str(np_root),
                str(dep_a),
                str(fw_root),
                str(co),
            ],
            checkout=str(co),
            default_sys_path=list(stdlib),
            numpy_root=str(np_root),
            formal_wheel_root=str(fw_root),
            dependency_wheel_roots=[str(dep_a), str(dep_b)],
            stdlib_roots=list(stdlib),
        )
        assert derived == [*stdlib, str(co)]

        # Bad dependency_wheel_roots type / non-abs / duplicate across wheel roots
        with pytest.raises(entry.CheckError, match="expected list or tuple"):
            entry.verify_checker_import_paths(
                [*stdlib, str(np_root), str(fw_root), str(co)],
                checkout=str(co),
                default_sys_path=list(stdlib),
                numpy_root=str(np_root),
                formal_wheel_root=str(fw_root),
                dependency_wheel_roots="not-a-list",  # type: ignore[arg-type]
                stdlib_roots=list(stdlib),
            )
        with pytest.raises(entry.CheckError, match="non-canonical absolute path"):
            entry.verify_checker_import_paths(
                [*stdlib, str(np_root), str(fw_root), str(co)],
                checkout=str(co),
                default_sys_path=list(stdlib),
                numpy_root=str(np_root),
                formal_wheel_root=str(fw_root),
                dependency_wheel_roots=["relative/dep"],
                stdlib_roots=list(stdlib),
            )
        with pytest.raises(entry.CheckError, match="wheel roots must be distinct"):
            entry.verify_checker_import_paths(
                [*stdlib, str(np_root), str(fw_root), str(dep_a), str(co)],
                checkout=str(co),
                default_sys_path=list(stdlib),
                numpy_root=str(np_root),
                formal_wheel_root=str(fw_root),
                dependency_wheel_roots=[str(dep_a), str(dep_a)],
                stdlib_roots=list(stdlib),
            )
        with pytest.raises(entry.CheckError, match="wheel roots must be distinct"):
            entry.verify_checker_import_paths(
                [*stdlib, str(np_root), str(fw_root), str(co)],
                checkout=str(co),
                default_sys_path=list(stdlib),
                numpy_root=str(np_root),
                formal_wheel_root=str(fw_root),
                dependency_wheel_roots=[str(np_root)],
                stdlib_roots=list(stdlib),
            )

        # Review 14's two counterexamples applied to a dependency wheel root:
        # (a) dependency wheel root placed before default_sys_path
        with pytest.raises(entry.CheckError, match="must appear contiguously first"):
            entry.verify_checker_import_paths(
                [str(dep_a), *stdlib, str(np_root), str(fw_root), str(dep_b), str(co)],
                checkout=str(co),
                default_sys_path=list(stdlib),
                numpy_root=str(np_root),
                formal_wheel_root=str(fw_root),
                dependency_wheel_roots=[str(dep_a), str(dep_b)],
                stdlib_roots=list(stdlib),
            )
        # (b) dependency wheel root placed after checkout
        with pytest.raises(
            entry.CheckError, match="must appear immediately after default sys.path"
        ):
            entry.verify_checker_import_paths(
                [*stdlib, str(np_root), str(fw_root), str(dep_b), str(co), str(dep_a)],
                checkout=str(co),
                default_sys_path=list(stdlib),
                numpy_root=str(np_root),
                formal_wheel_root=str(fw_root),
                dependency_wheel_roots=[str(dep_a), str(dep_b)],
                stdlib_roots=list(stdlib),
            )
        # (c) omitting a dependency wheel root / replacing it with an unapproved root
        with pytest.raises(entry.CheckError, match="unexpected length"):
            entry.verify_checker_import_paths(
                [*stdlib, str(np_root), str(fw_root), str(dep_a), str(co)],
                checkout=str(co),
                default_sys_path=list(stdlib),
                numpy_root=str(np_root),
                formal_wheel_root=str(fw_root),
                dependency_wheel_roots=[str(dep_a), str(dep_b)],
                stdlib_roots=list(stdlib),
            )
        with pytest.raises(
            entry.CheckError, match="must appear immediately after default sys.path"
        ):
            entry.verify_checker_import_paths(
                [*stdlib, str(np_root), str(fw_root), str(dep_a), str(extra_root), str(co)],
                checkout=str(co),
                default_sys_path=list(stdlib),
                numpy_root=str(np_root),
                formal_wheel_root=str(fw_root),
                dependency_wheel_roots=[str(dep_a), str(dep_b)],
                stdlib_roots=list(stdlib),
            )
        # (d) dependency wheel root present in default_sys_path
        mp.setattr(entry, "derive_actual_stdlib_roots", lambda: [*stdlib, str(dep_a)])
        with pytest.raises(entry.CheckError, match="must not contain checkout or wheel roots"):
            entry.verify_checker_import_paths(
                [*stdlib, str(dep_a), str(np_root), str(fw_root), str(co)],
                checkout=str(co),
                default_sys_path=[*stdlib, str(dep_a)],
                numpy_root=str(np_root),
                formal_wheel_root=str(fw_root),
                dependency_wheel_roots=[str(dep_a)],
                stdlib_roots=[*stdlib, str(dep_a)],
            )

    # 2. _validate_fit_runtime_paths schema checks for dependency_wheels
    rt_base = {
        "interpreter": NO_SYMLINK_PYTHON,
        "numpy_wheel": str(tmp_path / "build" / "numpy.whl"),
        "numpy_root": str(np_root),
        "formal_wheel": {
            "distribution": "virtualgpu",
            "version": "0.3.0",
            "archive": str(tmp_path / "build" / "vgpu.whl"),
            "root": str(fw_root),
            "modules": [["virtualgpu", "virtualgpu/__init__.py"]],
        },
        "dependency_wheels": [
            {
                "distribution": "attrs",
                "wheel": str(tmp_path / "wheels" / "attrs.whl"),
                "root": str(dep_a),
            },
            {
                "distribution": "jsonschema",
                "wheel": str(tmp_path / "wheels" / "jsonschema.whl"),
                "root": str(dep_b),
            },
        ],
        "libraries": _spec_dep_libraries(),
        "standard_library": {"roots": NO_SYMLINK_PROBE["roots"]},
        "import_paths": [
            *NO_SYMLINK_PROBE["sys_path"],
            str(dep_b),
            str(np_root),
            str(fw_root),
            str(dep_a),
            str(co),
        ],
        "expectation": str(tmp_path / SPEC_PRIVATE_RUNTIME_FILENAME),
        "runtime_expectation_sha256": "4" * 64,
    }
    entry._validate_fit_runtime_paths(rt_base, label="rt")

    for mut, msg in (
        (lambda r: r.__setitem__("dependency_wheels", "bad"), "expected list"),
        # Missing distribution (old 2-key format), missing wheel, wrong key, extra key
        (
            lambda r: r.__setitem__(
                "dependency_wheels", [{"wheel": str(tmp_path / "a.whl"), "root": str(dep_a)}]
            ),
            "object keys do not match exact schema",
        ),
        (
            lambda r: r.__setitem__(
                "dependency_wheels", [{"distribution": "attrs", "wheel": str(tmp_path / "a.whl")}]
            ),
            "object keys do not match exact schema",
        ),
        (
            lambda r: r.__setitem__(
                "dependency_wheels",
                [{"dist": "attrs", "wheel": str(tmp_path / "a.whl"), "root": str(dep_a)}],
            ),
            "object keys do not match exact schema",
        ),
        (
            lambda r: r.__setitem__(
                "dependency_wheels",
                [
                    {
                        "distribution": "attrs",
                        "wheel": str(tmp_path / "a.whl"),
                        "root": str(dep_a),
                        "extra": 1,
                    }
                ],
            ),
            "object keys do not match exact schema",
        ),
        (
            lambda r: r.__setitem__(
                "dependency_wheels",
                [{"distribution": "", "wheel": str(tmp_path / "a.whl"), "root": str(dep_a)}],
            ),
            "invalid PEP 508 distribution name",
        ),
        (
            lambda r: r.__setitem__(
                "dependency_wheels",
                [{"distribution": "attrs", "wheel": "rel/a.whl", "root": str(dep_a)}],
            ),
            "non-canonical absolute path",
        ),
        (
            lambda r: r.__setitem__(
                "dependency_wheels",
                [{"distribution": "attrs", "wheel": str(tmp_path / "a.whl"), "root": "rel/root"}],
            ),
            "non-canonical absolute path",
        ),
        (
            lambda r: r.__setitem__(
                "dependency_wheels",
                [
                    {
                        "distribution": "jsonschema",
                        "wheel": str(tmp_path / "b.whl"),
                        "root": str(dep_b),
                    },
                    {"distribution": "attrs", "wheel": str(tmp_path / "a.whl"), "root": str(dep_a)},
                ],
            ),
            "strictly sorted by unique root",
        ),
        (
            lambda r: r.__setitem__(
                "dependency_wheels",
                [
                    {"distribution": "attrs", "wheel": str(tmp_path / "a.whl"), "root": str(dep_a)},
                    {"distribution": "attrs", "wheel": str(tmp_path / "b.whl"), "root": str(dep_b)},
                ],
            ),
            "duplicate distribution",
        ),
        (
            lambda r: r.__setitem__(
                "dependency_wheels",
                [
                    {
                        "distribution": "attrs",
                        "wheel": str(tmp_path / "same.whl"),
                        "root": str(dep_a),
                    },
                    {
                        "distribution": "jsonschema",
                        "wheel": str(tmp_path / "same.whl"),
                        "root": str(dep_b),
                    },
                ],
            ),
            "wheel archive paths must be pairwise distinct",
        ),
        (
            lambda r: r.__setitem__(
                "dependency_wheels",
                [
                    {
                        "distribution": "attrs",
                        "wheel": str(tmp_path / "a.whl"),
                        "root": str(np_root),
                    },
                ],
            ),
            "wheel roots must be distinct",
        ),
        (
            lambda r: r.__setitem__(
                "import_paths",
                [*NO_SYMLINK_PROBE["sys_path"], str(np_root), str(fw_root), str(dep_a), str(co)],
            ),
            "must contain every wheel root once each",
        ),
    ):
        bad_rt = copy.deepcopy(rt_base)
        mut(bad_rt)
        with pytest.raises(entry.CheckError, match=msg):
            entry._validate_fit_runtime_paths(bad_rt, label="rt")

    # 3. load_verified_checker_deployment enforces checkout/output_root isolation on dependency_wheels
    ctx = _build_end_to_end_temp_repo(tmp_path / "d29_dep")
    dep_path = Path(ctx["mat_dep_path"])  # type: ignore[arg-type]
    repo_dir = Path(ctx["repo"])  # type: ignore[arg-type]
    pub_dir = Path(ctx["mat_dep_obj"]["output_root"]["path"])  # type: ignore[index]
    for field_name, bad_val, expected_msg in (
        ("wheel", f"{repo_dir}/dep.whl", "must be outside checkout"),
        ("root", f"{repo_dir}/dep_root", "must be outside checkout"),
        ("wheel", f"{pub_dir}/dep.whl", "must be outside output_root"),
        ("root", f"{pub_dir}/dep_root", "must be outside output_root"),
    ):
        dep_obj = json.loads(dep_path.read_text(encoding="utf-8"))
        dw = {
            "distribution": "jsonschema",
            "wheel": str(tmp_path / "ext_dw" / "jsonschema.whl"),
            "root": str(tmp_path / "ext_dw" / "jsonschema_root"),
        }
        dw[field_name] = bad_val
        dep_obj["runtime"]["dependency_wheels"] = [dw]
        dep_obj["runtime"]["import_paths"] = [
            *dep_obj["runtime"]["import_paths"][:-1],
            dw["root"],
            dep_obj["runtime"]["import_paths"][-1],
        ]
        bad_dep_path = (
            tmp_path
            / f"bad_d29_{field_name}_{'co' if 'checkout' in expected_msg else 'out'}"
            / "v03-matrix-deployment.json"
        )
        bad_sha = _write_canonical(bad_dep_path, dep_obj)
        with pytest.raises(entry.CheckError, match=expected_msg):
            entry.load_verified_checker_deployment(
                str(bad_dep_path),
                expected_stage="matrix",
                expected_deployment_sha256=bad_sha,
                expected_checkout=str(repo_dir),
            )


@contextlib.contextmanager
def _inject_for_caller(
    module: object,
    attr: str,
    caller_name: str,
    action: object,
    when: object = None,
):
    """Replace module.attr only when directly called from caller_name (and when(args, kwargs) holds)."""
    real = getattr(module, attr)

    def wrapper(*args, **kwargs):
        if sys._getframe(1).f_code.co_name == caller_name and (when is None or when(args, kwargs)):
            return action(real, args, kwargs)
        return real(*args, **kwargs)

    setattr(module, attr, wrapper)
    try:
        yield
    finally:
        setattr(module, attr, real)


def _boom_oserror(code: int):
    def _action(_real, _args, _kwargs):
        raise OSError(code, os.strerror(code))

    return _action


class _FaultSelector:
    def __init__(self, real, mode: str, stdin_obj):
        self._real = real
        self._mode = mode
        self._stdin = stdin_obj
        self._unreg_calls = 0

    def register(self, fileobj, *args, **kwargs):
        if self._mode == "register":
            raise ValueError("injected register failure")
        return self._real.register(fileobj, *args, **kwargs)

    def unregister(self, fileobj):
        if self._mode == "unregister_stdin" and fileobj is self._stdin:
            self._unreg_calls += 1
            if self._unreg_calls > 5:
                raise AssertionError(
                    "infinite loop in selector unregister_stdin when guard disabled"
                )
            raise KeyError("injected unregister_stdin failure")
        if self._mode == "unregister_pipe" and fileobj is not self._stdin:
            self._unreg_calls += 1
            if self._unreg_calls > 5:
                raise AssertionError("infinite loop in selector unregister when guard disabled")
            raise KeyError("injected unregister failure")
        return self._real.unregister(fileobj)

    def __getattr__(self, name: str):
        return getattr(self._real, name)


def _make_fake_batch_script(root: Path, body: str) -> Path:
    script = root / "fake_catfile_git"
    script.write_text(
        "#!/usr/bin/python3 -B\nimport os, sys, time, hashlib\nout = sys.stdout.buffer\n" + body,
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


_FAKE_BATCH_GOOD_BODY = (
    "oid = sys.stdin.buffer.readline().strip()\n"
    "out.write(oid + b' blob 3\\nabc\\n'); out.flush()\n"
    "sys.stdin.buffer.read()\n"
)
_FAKE_BATCH_OID = hashlib.sha1(b"blob 3\0abc").hexdigest()


@pytest.mark.parametrize(
    "case_id,expected_msg",
    [
        ("R035", "Cannot open root directory safely"),
        ("R037", "Cannot inspect opened directory"),
        ("R040", "cannot inspect opened file"),
        ("R042", "failed reading regular file"),
        ("R063", "destination inspection failed"),
        ("R065", "publication failed during temporary file creation"),
        ("R077", "failed inspecting PATH directory"),
        ("R079", "failed inspecting git entry in PATH"),
        ("R107", "cannot inspect /proc/self/exe"),
        ("R110", "cannot read /proc/self/maps"),
        ("R155", "Loaded stdlib module failed no-follow check"),
        ("R166", "cannot stat directory"),
        ("R168", "failed opening directory no-follow"),
        ("R169", "cannot inspect ref path component"),
        ("R172", "cannot open ref parent no-follow"),
        ("R174", "cannot list .git/objects/pack directory"),
        ("R176", ".git must be a real non-symlink directory"),
        ("R177", "cannot inspect .git directory"),
        ("R184", ".git/objects must be a real non-symlink directory"),
        ("R188", ".git/refs must be a real non-symlink directory"),
        ("R193", "cannot inspect packed-refs"),
        ("R197", "Failed to launch offline Git subprocess"),
        ("R199", "Failed to launch git cat-file --batch subprocess"),
        ("R207", "failed inspecting forbidden repository entry"),
        ("R268", "Failed inspecting held repository directory descriptors"),
        ("F205", "Failed writing request to git cat-file --batch"),
        ("F206", "Short zero write to git cat-file --batch stdin"),
        ("F208", "I/O error reading from git cat-file --batch"),
        ("F228", "Selector setup error draining git cat-file --batch"),
        ("F230", "I/O error draining git cat-file --batch"),
        ("F231", "Selector error unregistering pipe on close"),
        ("F234", "Failed waiting for git cat-file --batch exit"),
        ("F251", "Selector setup error for git cat-file --batch"),
        ("F257", "Selector error unregistering stdin"),
        ("F259", "Selector error unregistering pipe"),
    ],
)
def test_b1_fault_injection_31_oserror_and_io_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_id: str, expected_msg: str
) -> None:
    """B1 (review 14 r3): caller-scoped fault injection for all 31 OSError/selector/I/O guards."""

    def first_is(v):
        return lambda a, k: bool(a) and a[0] == v

    if case_id == "R035":
        with _inject_for_caller(
            os, "open", "_open_dir_nofollow_parts", _boom_oserror(errno.EIO), first_is("/")
        ):
            with pytest.raises(entry.CheckError, match=expected_msg):
                entry._open_dir_nofollow_parts(("tmp",))
        return

    if case_id == "R037":
        with _inject_for_caller(os, "fstat", "_open_dir_nofollow_parts", _boom_oserror(errno.EIO)):
            with pytest.raises(entry.CheckError, match=expected_msg):
                entry._open_dir_nofollow_parts(("tmp",))
        return

    if case_id in ("R040", "R042"):
        plain = tmp_path / "plain.bin"
        plain.write_bytes(b"abc")
        if case_id == "R040":
            with _inject_for_caller(
                os, "fstat", "_read_regular_at_with_stat", _boom_oserror(errno.EIO)
            ):
                with pytest.raises(entry.CheckError, match=expected_msg):
                    entry.read_regular_bytes(str(plain))
        else:

            class _FailStream:
                def __init__(self, fd: int):
                    self._fd = fd

                def __enter__(self):
                    return self

                def __exit__(self, *_exc):
                    os.close(self._fd)
                    return False

                def read(self):
                    raise OSError(errno.EIO, "injected read failure")

            with _inject_for_caller(
                os, "fdopen", "_read_regular_at_with_stat", lambda _r, a, _k: _FailStream(a[0])
            ):
                with pytest.raises(entry.CheckError, match=expected_msg):
                    entry.read_regular_bytes(str(plain))
        return

    if case_id in ("R063", "R065"):
        pub = tmp_path / "pub"
        pub.mkdir(mode=0o700)
        vd = entry.VerifiedDirectory(str(pub))
        attr = "stat" if case_id == "R063" else "open"
        with _inject_for_caller(os, attr, "publish_canonical_json_once", _boom_oserror(errno.EIO)):
            with pytest.raises(entry.CheckError, match=expected_msg):
                entry.publish_canonical_json_once(vd, "out.json", {"a": 1})
        assert not (pub / "out.json").exists()
        assert not [n for n in os.listdir(pub) if n.endswith(".partial")]
        return

    if case_id == "R077":
        with _inject_for_caller(
            os,
            "lstat",
            "_resolve_git_in_path",
            _boom_oserror(errno.EIO),
            lambda a, k: "dir_fd" not in k,
        ):
            with pytest.raises(entry.CheckError, match=expected_msg):
                entry._resolve_git_in_path(f"{tmp_path}/nodir/bin:/usr/bin")
        return

    if case_id == "R079":
        with _inject_for_caller(
            os,
            "lstat",
            "_resolve_git_in_path",
            _boom_oserror(errno.EACCES),
            lambda a, k: "dir_fd" in k,
        ):
            with pytest.raises(entry.CheckError, match=expected_msg):
                entry._resolve_git_in_path("/usr/bin:/bin")
        return

    if case_id in ("R107", "R110"):
        env_exp = {
            "git": {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256},
            "python": {
                "implementation": "cpython",
                "version": platform.python_version(),
                "executable_sha256": NO_SYMLINK_PYTHON_SHA256,
            },
            "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
            "libraries": _spec_env_libraries(),
            "dependency_wheels": [],
            "openblas_version": "0.3.34.237.2",
            "threads": {"openblas": 1, "omp_num_threads_env": "1"},
        }
        dep = {
            "runtime": {
                "interpreter": NO_SYMLINK_PYTHON,
                "libraries": _spec_dep_libraries(),
                "dependency_wheels": [],
            }
        }
        with monkeypatch.context() as mp:
            mp.setattr(sys, "executable", NO_SYMLINK_PYTHON)
            if case_id == "R107":
                with _inject_for_caller(
                    os,
                    "readlink",
                    "observe_and_verify_checker_environment",
                    _boom_oserror(errno.EIO),
                ):
                    with pytest.raises(entry.CheckError, match=expected_msg):
                        entry.observe_and_verify_checker_environment(env_exp, dep)
            else:
                with _inject_for_caller(
                    builtins,
                    "open",
                    "observe_and_verify_checker_environment",
                    _boom_oserror(errno.EIO),
                    first_is("/proc/self/maps"),
                ):
                    with pytest.raises(entry.CheckError, match=expected_msg):
                        entry.observe_and_verify_checker_environment(env_exp, dep)
        return

    if case_id == "R155":
        fake_stdlib = tmp_path / "fake_stdlib_r155"
        fake_stdlib.mkdir()
        fake_mod_file = fake_stdlib / "fake_std_mod.py"
        fake_mod_file.write_text("x = 1\n", encoding="utf-8")
        fake_mod = types.ModuleType("fake_std_mod")
        fake_mod.__file__ = str(fake_mod_file)
        fake_main = types.ModuleType("__main__")
        fake_main.__file__ = str(REPO_ROOT / "validation" / "v03_check_fit.py")
        with monkeypatch.context() as mp:
            mp.setattr(sys, "modules", {"__main__": fake_main, "fake_std_mod": fake_mod})
            with _inject_for_caller(
                os, "open", "_verify_module_whitelist", _boom_oserror(errno.ELOOP)
            ):
                with pytest.raises(entry.CheckError, match=expected_msg):
                    entry._verify_module_whitelist(
                        checkout=str(REPO_ROOT),
                        stdlib_roots=[str(fake_stdlib)],
                        allowed_checkout_paths=entry.CHECKER_REQUIRED_CODE_PATHS,
                        comparison_code_sha256=None,
                        tag_blobs_by_path=None,
                        require_all_checker_roots=False,
                    )
        return

    if case_id in (
        "R166",
        "R168",
        "R169",
        "R172",
        "R174",
        "R176",
        "R177",
        "R184",
        "R188",
        "R193",
        "R207",
    ):
        repo = tmp_path / f"repo_{case_id}"
        _init_formal_temp_repo(repo)
        c1 = _commit_file(repo, "a.txt", b"a\n", "c1")
        _pin_local_main(repo, c1)
        spec = {
            "R166": ("lstat", "_check_optional_real_dir", errno.EIO, first_is("info")),
            "R168": ("open", "_check_optional_real_dir", errno.EMFILE, first_is("info")),
            "R169": ("lstat", "_check_optional_real_ref_chain", errno.EIO, None),
            "R172": ("open", "_check_optional_real_ref_chain", errno.EMFILE, None),
            "R174": ("listdir", "_check_pack_dir_for_promisor", errno.EIO, None),
            "R176": ("open", "_admit_repository_open", errno.EMFILE, first_is(".git")),
            "R177": ("fstat", "_admit_repository_open", errno.EIO, None),
            "R184": ("open", "_admit_repository_open", errno.EMFILE, first_is("objects")),
            "R188": ("open", "_admit_repository_open", errno.EMFILE, first_is("refs")),
            "R193": ("lstat", "_admit_repository_open", errno.EIO, first_is("packed-refs")),
            "R207": ("lstat", "_check_no_entry", errno.EIO, first_is("alternates")),
        }[case_id]
        attr, caller, code, pred = spec
        with _inject_for_caller(os, attr, caller, _boom_oserror(code), pred):
            with pytest.raises(entry.CheckError, match=expected_msg):
                entry.admit_repository(str(repo))
        return

    if case_id in ("R197", "R268"):
        repo = tmp_path / f"repo_{case_id}"
        _init_formal_temp_repo(repo)
        c1 = _commit_file(repo, "a.txt", b"a\n", "c1")
        _pin_local_main(repo, c1)
        git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
        rd = entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)
        try:
            if case_id == "R197":
                with _inject_for_caller(
                    subprocess, "Popen", "_run_capped_git", _boom_oserror(errno.EAGAIN)
                ):
                    with pytest.raises(entry.CheckError, match=expected_msg):
                        rd.resolve_v03_tag()
            else:
                with _inject_for_caller(
                    os, "fstat", "_recheck_repo_and_git", _boom_oserror(errno.EIO)
                ):
                    with pytest.raises(entry.CheckError, match=expected_msg):
                        rd.resolve_v03_tag()
            assert rd._failed is True
        finally:
            try:
                rd.close()
            except entry.CheckError:
                pass
        return

    if case_id == "R199":
        with _inject_for_caller(subprocess, "Popen", "__init__", _boom_oserror(errno.EAGAIN)):
            with pytest.raises(entry.CheckError, match=expected_msg):
                entry._CatFileBatch(str(tmp_path))
        return

    # _CatFileBatch cases: F205, F206, F208, F228, F230, F231, F234, F251, F257, F259
    if case_id == "F206":
        body = "sys.stdin.buffer.readline()\ntime.sleep(8)\n"
    elif case_id == "F259":
        body = "sys.stdin.buffer.readline()\nsys.exit(0)\n"
    else:
        body = _FAKE_BATCH_GOOD_BODY
    fake_git = _make_fake_batch_script(tmp_path, body)
    with monkeypatch.context() as mp:
        mp.setattr(entry, "FORMAL_GIT_EXECUTABLE", str(fake_git))
        batch = entry._CatFileBatch(str(tmp_path))
        try:
            if case_id == "F251":
                with _inject_for_caller(
                    selectors,
                    "DefaultSelector",
                    "_pump_io",
                    lambda r, _a, _k: _FaultSelector(r(), "register", batch._proc.stdin),
                ):
                    with pytest.raises(entry.CheckError, match=expected_msg):
                        batch.read_object(_FAKE_BATCH_OID)
            elif case_id == "F257":
                with _inject_for_caller(
                    selectors,
                    "DefaultSelector",
                    "_pump_io",
                    lambda r, _a, _k: _FaultSelector(r(), "unregister_stdin", batch._proc.stdin),
                ):
                    with pytest.raises(entry.CheckError, match=expected_msg):
                        batch.read_object(_FAKE_BATCH_OID)
            elif case_id == "F259":
                with _inject_for_caller(
                    selectors,
                    "DefaultSelector",
                    "_pump_io",
                    lambda r, _a, _k: _FaultSelector(r(), "unregister_pipe", batch._proc.stdin),
                ):
                    with pytest.raises(entry.CheckError, match=expected_msg):
                        batch.read_object(_FAKE_BATCH_OID)
            elif case_id == "F205":
                with _inject_for_caller(os, "write", "_pump_io", _boom_oserror(errno.EPIPE)):
                    with pytest.raises(entry.CheckError, match=expected_msg):
                        batch.read_object(_FAKE_BATCH_OID)
            elif case_id == "F206":
                zero_calls = [0]

                def _zero_write(_r, _a, _k):
                    zero_calls[0] += 1
                    if zero_calls[0] > 5:
                        raise AssertionError("infinite loop on zero write when guard disabled")
                    return 0

                with _inject_for_caller(os, "write", "_pump_io", _zero_write):
                    with pytest.raises(entry.CheckError, match=expected_msg):
                        batch.read_object(_FAKE_BATCH_OID)
            elif case_id == "F208":
                with _inject_for_caller(os, "read", "_pump_io", _boom_oserror(errno.EIO)):
                    with pytest.raises(entry.CheckError, match=expected_msg):
                        batch.read_object(_FAKE_BATCH_OID)
            elif case_id == "F228":
                assert batch.read_object(_FAKE_BATCH_OID) == ("blob", b"abc")
                with _inject_for_caller(
                    selectors,
                    "DefaultSelector",
                    "close",
                    lambda r, _a, _k: _FaultSelector(r(), "register", batch._proc.stdin),
                ):
                    with pytest.raises(entry.CheckError, match=expected_msg):
                        batch.close()
            elif case_id == "F230":
                assert batch.read_object(_FAKE_BATCH_OID) == ("blob", b"abc")
                with _inject_for_caller(os, "read", "close", _boom_oserror(errno.EIO)):
                    with pytest.raises(entry.CheckError, match=expected_msg):
                        batch.close()
            elif case_id == "F231":
                assert batch.read_object(_FAKE_BATCH_OID) == ("blob", b"abc")
                with _inject_for_caller(
                    selectors,
                    "DefaultSelector",
                    "close",
                    lambda r, _a, _k: _FaultSelector(r(), "unregister_pipe", batch._proc.stdin),
                ):
                    with pytest.raises(entry.CheckError, match=expected_msg):
                        batch.close()
            elif case_id == "F234":
                assert batch.read_object(_FAKE_BATCH_OID) == ("blob", b"abc")
                real_wait = batch._proc.wait
                fired: list[int] = []

                def _fail_wait(*a, **k):
                    if sys._getframe(1).f_code.co_name == "close" and not fired:
                        fired.append(1)
                        raise OSError(errno.ECHILD, "injected wait failure")
                    return real_wait(*a, **k)

                batch._proc.wait = _fail_wait  # type: ignore[method-assign]
                try:
                    with pytest.raises(entry.CheckError, match=expected_msg):
                        batch.close()
                finally:
                    batch._proc.wait = real_wait  # type: ignore[method-assign]
            assert batch._failed is True
            try:
                batch._proc.wait(timeout=3.0)
            except Exception:
                pass
            assert batch._proc.returncode is not None
        finally:
            try:
                batch.close()
            except entry.CheckError:
                pass


def test_b1_six_dedicated_guards_r067_r154_c267_c060_r061_f202(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1 (review 14 r3): 6 dedicated tests for R067, R154, C267, C060, R061, and F202."""
    # 1. R067: racing writer creates destination between pre-lstat and os.link
    pub = tmp_path / "pub_r067"
    pub.mkdir(mode=0o700)
    vd = entry.VerifiedDirectory(str(pub))

    def _racer_link(real, args, kwargs):
        (pub / "out.json").write_text("RACER", encoding="utf-8")
        return real(*args, **kwargs)

    with _inject_for_caller(os, "link", "publish_canonical_json_once", _racer_link):
        with pytest.raises(entry.CheckError, match="destination already exists"):
            entry.publish_canonical_json_once(vd, "out.json", {"a": 1})
    assert (pub / "out.json").read_text(encoding="utf-8") == "RACER"
    assert not [n for n in os.listdir(pub) if n.endswith(".partial")]

    # 2. R154: loaded module whose __file__ points to a directory inside stdlib
    fake_stdlib = tmp_path / "fake_stdlib_r154"
    (fake_stdlib / "subpkg").mkdir(parents=True)
    fake_mod = types.ModuleType("fake_dir_mod")
    fake_mod.__file__ = str(fake_stdlib / "subpkg")
    fake_main = types.ModuleType("__main__")
    fake_main.__file__ = str(REPO_ROOT / "validation" / "v03_check_fit.py")
    with monkeypatch.context() as mp:
        mp.setattr(sys, "modules", {"__main__": fake_main, "fake_dir_mod": fake_mod})
        with pytest.raises(entry.CheckError, match="is not a regular file"):
            entry._verify_module_whitelist(
                checkout=str(REPO_ROOT),
                stdlib_roots=[str(fake_stdlib)],
                allowed_checkout_paths=entry.CHECKER_REQUIRED_CODE_PATHS,
                comparison_code_sha256=None,
                tag_blobs_by_path=None,
                require_all_checker_roots=False,
            )

    # 3. C267: git pin changes after StrictOfflineGitReader init
    repo = tmp_path / "repo_c267"
    _init_formal_temp_repo(repo)
    c1 = _commit_file(repo, "a.txt", b"a\n", "c1")
    _pin_local_main(repo, c1)
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    rd = entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)
    try:
        rd._git_pin = {"executable": REAL_GIT, "sha256": "0" * 64}
        with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
            rd.resolve_v03_tag()
        assert rd._failed is True
    finally:
        try:
            rd.close()
        except entry.CheckError:
            pass

    # 4 & 5. C060 + R061: publish_canonical_json_once rejects tuple, int key, float subclass, deep nesting
    class _FloatSub(float):
        pass

    deep: dict[str, object] = {}
    cur = deep
    for _ in range(3000):
        nxt: dict[str, object] = {}
        cur["a"] = nxt
        cur = nxt
    pub_c060 = tmp_path / "pub_c060"
    pub_c060.mkdir(mode=0o700)
    vd2 = entry.VerifiedDirectory(str(pub_c060))
    for idx, bad_payload in enumerate(({"a": (1, 2)}, {1: 2}, {"a": _FloatSub(1.5)}, deep)):
        fname = f"bad_{idx}.json"
        with pytest.raises(entry.CheckError, match="payload failed float round-trip check"):
            entry.publish_canonical_json_once(vd2, fname, bad_payload)
        assert not (pub_c060 / fname).exists()
    assert not [n for n in os.listdir(pub_c060) if n.endswith(".partial")]

    # 6. F202: child closes stdout while keeping stderr open and sleeping 8s -> must fail in <2s
    fake_git = _make_fake_batch_script(
        tmp_path, "sys.stdin.buffer.readline()\nos.close(1)\ntime.sleep(8)\n"
    )
    with monkeypatch.context() as mp:
        mp.setattr(entry, "FORMAL_GIT_EXECUTABLE", str(fake_git))
        batch = entry._CatFileBatch(str(tmp_path))
        try:
            t0 = time.monotonic()
            with pytest.raises(
                entry.CheckError, match="Invalid or truncated header from git cat-file --batch"
            ):
                batch.read_object(_FAKE_BATCH_OID)
            elapsed = time.monotonic() - t0
            assert elapsed < 2.0, f"F202 waited too long ({elapsed:.2f}s)"
            assert batch._failed is True
            batch._proc.wait(timeout=3.0)
            assert batch._proc.returncode is not None
        finally:
            try:
                batch.close()
            except entry.CheckError:
                pass


def test_b1_real_state_symlinks_and_unreadable_dirs(tmp_path: Path) -> None:
    """B1 (review 14 r3): real filesystem state tests (no fault injection) for symlinks and 000/500 dirs."""
    # .git, .git/objects, .git/refs symlinks
    for sub, expected_msg in (
        (".git", ".git must be a real non-symlink directory"),
        (".git/objects", ".git/objects must be a real non-symlink directory"),
        (".git/refs", ".git/refs must be a real non-symlink directory"),
    ):
        case_dir = tmp_path / f"sym_{sub.replace('/', '_')}"
        case_dir.mkdir()
        repo = case_dir / "repo"
        _init_formal_temp_repo(repo)
        c1 = _commit_file(repo, "a.txt", b"a\n", "c1")
        _pin_local_main(repo, c1)
        real_dst = case_dir / "moved_real"
        target = repo / sub
        os.rename(target, real_dst)
        os.symlink(real_dst, target)
        with pytest.raises(entry.CheckError, match=expected_msg):
            entry.admit_repository(str(repo))

    # objects/info mode 000 with alternates inside (real state, no injection)
    repo_info = tmp_path / "unreadable_info"
    _init_formal_temp_repo(repo_info)
    c1 = _commit_file(repo_info, "a.txt", b"a\n", "c1")
    _pin_local_main(repo_info, c1)
    info_dir = repo_info / ".git" / "objects" / "info"
    info_dir.mkdir(exist_ok=True)
    (info_dir / "alternates").write_text("/nonexistent/objects\n", encoding="utf-8")
    os.chmod(info_dir, 0)
    try:
        with pytest.raises(entry.CheckError, match="failed opening directory no-follow"):
            entry.admit_repository(str(repo_info))
    finally:
        os.chmod(info_dir, 0o755)

    # objects/pack mode 000 with .promisor inside (real state, no injection)
    repo_pack = tmp_path / "unreadable_pack"
    _init_formal_temp_repo(repo_pack)
    c2 = _commit_file(repo_pack, "a.txt", b"a\n", "c1")
    _pin_local_main(repo_pack, c2)
    pack_dir = repo_pack / ".git" / "objects" / "pack"
    pack_dir.mkdir(exist_ok=True)
    (pack_dir / "pack-x.promisor").write_text("", encoding="utf-8")
    os.chmod(pack_dir, 0)
    try:
        with pytest.raises(entry.CheckError, match="failed opening directory no-follow"):
            entry.admit_repository(str(repo_pack))
    finally:
        os.chmod(pack_dir, 0o755)

    # Readonly publish directory (mode 500, real state)
    pub_ro = tmp_path / "pub_ro"
    pub_ro.mkdir(mode=0o700)
    vd_ro = entry.VerifiedDirectory(str(pub_ro))
    os.chmod(pub_ro, 0o500)
    try:
        with pytest.raises(
            entry.CheckError, match="publication failed during temporary file creation"
        ):
            entry.publish_canonical_json_once(vd_ro, "out.json", {"a": 1})
    finally:
        os.chmod(pub_ro, 0o700)
    assert not (pub_ro / "out.json").exists()


def test_b2_all_bare_check_callsites(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """B2 (review 14 r3): cover all 58 non-entry bare check callsites across v03_check_fit.py."""
    # 1. _read_regular_at_with_stat L479: _validate_path_component(filename, label=role)
    dfd = os.open(str(tmp_path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(
            entry.CheckError, match="x: path component contains disallowed characters"
        ):
            entry._read_regular_at_with_stat(dfd, "../evil", role="x")
    finally:
        os.close(dfd)

    # 2. VerifiedDirectory.recheck L647 (held fd root-id tamper) & L648 (reopened path root-id tamper)
    d1 = tmp_path / "vd_recheck"
    d1.mkdir()
    rid_sha = _write_canonical(
        d1 / SPEC_ROOT_ID_FILENAME,
        {"schema": SPEC_ROOT_ID_SCHEMA, "purpose": "public_output", "nonce": "a" * 32},
    )
    vd = entry.VerifiedDirectory(
        str(d1), expected_purpose="public_output", expected_root_id_sha256=rid_sha
    )
    # Tamper root-id in place -> L647 catches it on held fd
    (d1 / SPEC_ROOT_ID_FILENAME).write_text("{}", encoding="utf-8")
    with pytest.raises(entry.CheckError, match="SHA-256 mismatch|exact schema"):
        vd.recheck()
    # Restore original d1, then swap d1 with a new dir containing a tampered root-id -> L648 catches it before dev/ino check
    _write_canonical(
        d1 / SPEC_ROOT_ID_FILENAME,
        {"schema": SPEC_ROOT_ID_SCHEMA, "purpose": "public_output", "nonce": "a" * 32},
    )
    d1_old = tmp_path / "vd_recheck_old"
    os.rename(d1, d1_old)
    d1.mkdir()
    (d1 / SPEC_ROOT_ID_FILENAME).write_text("{}", encoding="utf-8")
    with pytest.raises(entry.CheckError, match="directory was replaced during operation"):
        vd.recheck()

    # 3. validate_fit_environment_expectation L944: wheel member path check
    env_wr = {
        "git": {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256},
        "python": {
            "implementation": "cpython",
            "version": NO_SYMLINK_PROBE["version"],
            "executable_sha256": NO_SYMLINK_PYTHON_SHA256,
        },
        "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
        "libraries": _spec_env_libraries(
            openblas={"distribution": "numpy", "member": "../outside.so", "sha256": "3" * 64},
        ),
        "dependency_wheels": [],
        "openblas_version": "0.3.34.237.2",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
    }
    with pytest.raises(entry.CheckError, match="environment_expectation.libraries.openblas.member"):
        entry.validate_fit_environment_expectation(env_wr)

    # 4. verify_checker_import_paths L1256..L1258, L1274: non-abs checkout/numpy_root/formal_wheel_root/item
    fake_std = tmp_path / "b2_std"
    fake_std.mkdir()
    np_r = tmp_path / "b2_np"
    np_r.mkdir()
    fw_r = tmp_path / "b2_fw"
    fw_r.mkdir()
    co_r = tmp_path / "b2_co"
    co_r.mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(entry, "derive_actual_stdlib_roots", lambda: [str(fake_std)])
        with pytest.raises(
            entry.CheckError, match="import_paths.checkout: non-canonical absolute path"
        ):
            entry.verify_checker_import_paths(
                [],
                checkout="rel/co",
                default_sys_path=[str(fake_std)],
                numpy_root=str(np_r),
                formal_wheel_root=str(fw_r),
            )
        with pytest.raises(
            entry.CheckError, match="import_paths.numpy_root: non-canonical absolute path"
        ):
            entry.verify_checker_import_paths(
                [],
                checkout=str(co_r),
                default_sys_path=[str(fake_std)],
                numpy_root="rel/np",
                formal_wheel_root=str(fw_r),
            )
        with pytest.raises(
            entry.CheckError, match="import_paths.formal_wheel_root: non-canonical absolute path"
        ):
            entry.verify_checker_import_paths(
                [],
                checkout=str(co_r),
                default_sys_path=[str(fake_std)],
                numpy_root=str(np_r),
                formal_wheel_root="rel/fw",
            )
        with pytest.raises(entry.CheckError, match="import_paths: non-canonical absolute path"):
            entry.verify_checker_import_paths(
                [str(fake_std), "rel/item"],
                checkout=str(co_r),
                default_sys_path=[str(fake_std)],
                numpy_root=str(np_r),
                formal_wheel_root=str(fw_r),
            )

    # 5. StrictOfflineGitReader _ensure_usable() on all 9 methods + validate_repo_relative_path in verify_immutable_first_parent_addition
    repo = tmp_path / "b2_repo"
    _init_formal_temp_repo(repo)
    c1 = _commit_file(repo, "a.txt", b"a\n", "c1")
    _pin_local_main(repo, c1)
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    rd = entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)
    with pytest.raises(entry.CheckError, match="immutable_path: invalid path component"):
        rd.verify_immutable_first_parent_addition("../bad.txt")
    rd.close()
    for closed_call in (
        lambda: rd.checkout,
        lambda: rd.head_commit,
        lambda: rd.first_parent_chain,
        lambda: rd.resolve_v03_tag(),
        lambda: rd.verify_k15_v02_tag_ref(),
        lambda: rd.first_parent_position(c1),
        lambda: rd.tree_entry_at_commit(c1, "a.txt"),
        lambda: rd.read_blob_at_commit(c1, "a.txt"),
        lambda: rd.verify_immutable_first_parent_addition("a.txt"),
    ):
        with pytest.raises(entry.CheckError, match="StrictOfflineGitReader is closed"):
            closed_call()

    # 6. validate_code_sha_map L3006: bad repo-relative key
    with pytest.raises(entry.CheckError, match="cmap.key: invalid path component"):
        entry.validate_code_sha_map({"../outside.py": "0" * 64}, label="cmap")

    # 7. _validate_auth_schema L3128, L3148, L3153, L3163, L3164, L3165, L3170
    ctx = _build_end_to_end_temp_repo(tmp_path / "b2_e2e")
    mat_auth = copy.deepcopy(ctx["matrix_auth"])
    fit_auth = copy.deepcopy(ctx["fit_auth"])
    for stage_name, base_auth, key_path, bad_val, expected_msg in (
        ("matrix", mat_auth, "revision", "not-a-sha", "auth.matrix"),
        (
            "matrix",
            mat_auth,
            "environment_expectation",
            {"path": "wrong.json", "sha256": "0" * 64},
            "auth.matrix.environment_expectation",
        ),
        (
            "matrix",
            mat_auth,
            "build_receipt",
            {"path": "wrong.json", "sha256": "0" * 64},
            "auth.matrix.build_receipt",
        ),
        (
            "fit",
            fit_auth,
            "matrix_run",
            {"path": "wrong.json", "sha256": "0" * 64},
            "auth.fit.matrix_run",
        ),
        ("fit", fit_auth, "matrix", {"path": "wrong.json", "sha256": "0" * 64}, "auth.fit.matrix"),
        (
            "fit",
            fit_auth,
            "row_inventory",
            {"path": "wrong.json", "sha256": "0" * 64},
            "auth.fit.row_inventory",
        ),
        (
            "fit",
            fit_auth,
            "stage1_receipt",
            {"path": "wrong.json", "sha256": "0" * 64},
            "auth.fit.stage1_receipt",
        ),
    ):
        bad_a = copy.deepcopy(base_auth)
        bad_a[key_path] = bad_val
        with pytest.raises(entry.CheckError, match=expected_msg):
            entry._validate_auth_schema(stage_name, bad_a)

    # 8. Deployment / wheel / runtime path checks (L3288, L3296, L3311, L3312, L3324, L3350, L3364)
    with pytest.raises(entry.CheckError, match="d.path: non-canonical absolute path"):
        entry._validate_directory_identity(
            {"path": "relative/../x", "root_id_sha256": "0" * 64}, label="d"
        )
    with pytest.raises(entry.CheckError, match="s.path: non-canonical absolute path"):
        entry._validate_source_root({"path": "../outside"}, label="s")
    fw_base = {
        "distribution": "virtualgpu",
        "version": "0.3.0",
        "archive": "/tmp/a.whl",
        "root": "/tmp/fw_root",
        "modules": [["virtualgpu", "virtualgpu/__init__.py"]],
    }
    for mut, msg in (
        (
            lambda w: w.__setitem__("archive", "rel/a.whl"),
            "fw.archive: non-canonical absolute path",
        ),
        (lambda w: w.__setitem__("root", "rel/root"), "fw.root: non-canonical absolute path"),
        (
            lambda w: w.__setitem__("modules", [["virtualgpu", "../outside.py"]]),
            r"fw\.modules\[0\]\[1\]",
        ),
    ):
        bw = copy.deepcopy(fw_base)
        mut(bw)
        with pytest.raises(entry.CheckError, match=msg):
            entry._validate_private_core_wheel(bw, label="fw")
    rt_base = copy.deepcopy(ctx["mat_dep_obj"]["runtime"])  # type: ignore[index]
    for key in ("interpreter", "numpy_wheel", "numpy_root", "expectation"):
        brt = copy.deepcopy(rt_base)
        brt[key] = "rel/path"
        with pytest.raises(entry.CheckError, match=f"rt\\.{key}: non-canonical absolute path"):
            entry._validate_fit_runtime_paths(brt, label="rt")
    brt_lib = copy.deepcopy(rt_base)
    brt_lib["libraries"]["libm"] = "rel/libm.so"
    with pytest.raises(entry.CheckError, match=r"rt\.libraries\.libm: non-canonical absolute path"):
        entry._validate_fit_runtime_paths(brt_lib, label="rt")

    # 9. _validate_difference & _validate_b_result numerical checks (L3796, L3797, L3805, L3888, L3889, L3890, L3892)
    diff_base = {
        "official": "1.0",
        "reference": "1.0",
        "absolute": "0",
        "normalized": "0",
        "relative": "0",
    }
    for field_name, bad_val in (("absolute", "-1"), ("normalized", "-5"), ("relative", "-0.5")):
        bd = dict(diff_base)
        bd[field_name] = bad_val
        with pytest.raises(entry.CheckError, match=f"diff\\.{field_name}"):
            entry._validate_difference(bd, label="diff")

    s2_base = _base_stage2_receipt()
    b_base = s2_base["families"]["gemm"]["class_b"]
    for mut, msg in (
        (
            lambda b: b["diagnostics"]["center"][0].__setitem__("absolute", "-1"),
            r"br\.diagnostics\.center\[0\]\.absolute",
        ),
        (
            lambda b: b["diagnostics"]["intercept"].__setitem__("normalized", "-2"),
            r"br\.diagnostics\.intercept\.normalized",
        ),
        (lambda b: b["diagnostics"].__setitem__("kappa_inf", "-1"), r"br\.diagnostics\.kappa_inf"),
        (
            lambda b: b["diagnostics"].__setitem__("residual_l2_approx", "-1"),
            r"br\.diagnostics\.residual_l2_approx",
        ),
    ):
        bb = copy.deepcopy(b_base)
        mut(bb)
        with pytest.raises(entry.CheckError, match=msg):
            entry._validate_b_result(bb, family="gemm", label="br")

    # 10. validate_stage1_receipt callsites (identity, authorization, matrix_run, matrix, row_inventory, environment_receipt)
    s1_base = _base_stage1_receipt()
    for field_name, bad_val, msg in (
        ("identity", {**s1_base["identity"], "revision": "bad"}, "stage1_receipt.identity"),
        (
            "authorization",
            {"path": "wrong.json", "commit": "0" * 40, "sha256": "0" * 64},
            "stage1_receipt.authorization",
        ),
        ("matrix_run", {"path": "wrong.json", "sha256": "0" * 64}, "stage1_receipt.matrix_run"),
        ("matrix", {"path": "wrong.json", "sha256": "0" * 64}, "stage1_receipt.matrix"),
        (
            "row_inventory",
            {"path": "wrong.json", "sha256": "0" * 64},
            "stage1_receipt.row_inventory",
        ),
        (
            "environment_receipt",
            {"path": "wrong.json", "sha256": "0" * 64},
            "stage1_receipt.environment_receipt",
        ),
    ):
        bs1 = copy.deepcopy(s1_base)
        bs1[field_name] = bad_val
        with pytest.raises(entry.CheckError, match=msg):
            entry.validate_stage1_receipt(bs1)

    # 11. validate_stage2_receipt callsites (identity, authorization, matrix_run, fit_run, matrix, row_inventory, fits, stage1_receipt, environment_receipt)
    for field_name, bad_val, msg in (
        ("identity", {**s2_base["identity"], "revision": "bad"}, "stage2_receipt.identity"),
        (
            "authorization",
            {"path": "wrong.json", "commit": "0" * 40, "sha256": "0" * 64},
            "stage2_receipt.authorization",
        ),
        ("matrix_run", {"path": "wrong.json", "sha256": "0" * 64}, "stage2_receipt.matrix_run"),
        ("fit_run", {"path": "wrong.json", "sha256": "0" * 64}, "stage2_receipt.fit_run"),
        ("matrix", {"path": "wrong.json", "sha256": "0" * 64}, "stage2_receipt.matrix"),
        (
            "row_inventory",
            {"path": "wrong.json", "sha256": "0" * 64},
            "stage2_receipt.row_inventory",
        ),
        ("fits", {"path": "wrong.json", "sha256": "0" * 64}, "stage2_receipt.fits"),
        (
            "stage1_receipt",
            {"path": "wrong.json", "sha256": "0" * 64},
            "stage2_receipt.stage1_receipt",
        ),
        (
            "environment_receipt",
            {"path": "wrong.json", "sha256": "0" * 64},
            "stage2_receipt.environment_receipt",
        ),
    ):
        bs2 = copy.deepcopy(s2_base)
        bs2[field_name] = bad_val
        with pytest.raises(entry.CheckError, match=msg):
            entry.validate_stage2_receipt(bs2)


def test_b2_assigned_callsites_and_exact_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B2 (review 14 r3): cover all non-redundant assigned check callsites (exact keys, paths, bootstrap)."""
    # 1. Path & helper assigned callsites (A047, A060, A087, A137, A141, A142, A146, A147, A149, C144, C156, A174, A181, A182, A189, A219, A345, A466)
    with pytest.raises(entry.CheckError, match="non-canonical absolute path"):
        entry._read_regular_bytes_with_stat("rel/file.json", role="x")
    with pytest.raises(entry.CheckError, match="non-canonical absolute path"):
        entry.VerifiedDirectory("rel/dir")
    with pytest.raises(entry.CheckError, match="git_pin.PATH: non-canonical absolute path"):
        entry._resolve_git_in_path("rel/bin:/usr/bin")
    with pytest.raises(entry.CheckError, match="non-canonical absolute path"):
        entry._validate_real_stdlib_roots_list(["rel/std"], label="s")
    with pytest.raises(
        entry.CheckError, match="standard_library.roots: non-canonical absolute path"
    ):
        entry.verify_standard_library({"roots": ["rel/std"]})
    with pytest.raises(
        entry.CheckError, match="import_paths.stdlib_zip: non-canonical absolute path"
    ):
        entry._expected_stdlib_zip_path(["rel/std"])
    fake_std = tmp_path / "b2a_std"
    fake_std.mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(entry, "derive_actual_stdlib_roots", lambda: ["rel/obs"])
        with pytest.raises(
            entry.CheckError, match="standard_library.observed: non-canonical absolute path"
        ):
            entry.verify_standard_library({"roots": [str(fake_std)]})
        with pytest.raises(
            entry.CheckError, match="standard_library.observed: non-canonical absolute path"
        ):
            entry.verify_default_sys_path([str(fake_std)])
        mp.setattr(entry, "derive_actual_stdlib_roots", lambda: [str(fake_std)])
        with pytest.raises(
            entry.CheckError, match="standard_library.roots: non-canonical absolute path"
        ):
            entry.verify_default_sys_path([str(fake_std)], expected_stdlib_roots=["rel/std"])
        with pytest.raises(
            entry.CheckError, match="import_paths.default_sys_path: non-canonical absolute path"
        ):
            entry.verify_default_sys_path(["rel/std"])
        with pytest.raises(
            entry.CheckError, match="import_paths.checkout: non-canonical absolute path"
        ):
            entry.verify_default_sys_path([str(fake_std)], expected_checkout="rel/co")
        # A174: second derive_actual_stdlib_roots() inside verify_checker_import_paths
        np_r = tmp_path / "b2a_np"
        np_r.mkdir()
        fw_r = tmp_path / "b2a_fw"
        fw_r.mkdir()
        co_r = tmp_path / "b2a_co"
        co_r.mkdir()
        calls_std = [0]

        def _std_second_bad():
            calls_std[0] += 1
            return [str(fake_std)] if calls_std[0] == 1 else ["rel/obs2"]

        mp.setattr(entry, "derive_actual_stdlib_roots", _std_second_bad)
        with pytest.raises(
            entry.CheckError, match="standard_library.observed: non-canonical absolute path"
        ):
            entry.verify_checker_import_paths(
                [str(fake_std), str(np_r), str(fw_r), str(co_r)],
                checkout=str(co_r),
                default_sys_path=[str(fake_std)],
                numpy_root=str(np_r),
                formal_wheel_root=str(fw_r),
            )

    with pytest.raises(entry.CheckError, match="checkout: non-canonical absolute path"):
        entry._verify_module_whitelist(
            checkout="rel/co",
            stdlib_roots=[str(fake_std)],
            allowed_checkout_paths=entry.CHECKER_REQUIRED_CODE_PATHS,
            comparison_code_sha256=None,
            tag_blobs_by_path=None,
            require_all_checker_roots=False,
        )
    with pytest.raises(entry.CheckError, match="stdlib_roots: non-canonical absolute path"):
        entry._verify_module_whitelist(
            checkout=str(REPO_ROOT),
            stdlib_roots=["rel/std"],
            allowed_checkout_paths=entry.CHECKER_REQUIRED_CODE_PATHS,
            comparison_code_sha256=None,
            tag_blobs_by_path=None,
            require_all_checker_roots=False,
        )
    fake_main = types.ModuleType("__main__")
    fake_main.__file__ = str(REPO_ROOT / "validation" / "v03_check_fit.py")
    fake_rel_mod = types.ModuleType("fake_rel_mod")
    fake_rel_mod.__file__ = "rel/mod.py"
    with monkeypatch.context() as mp:
        mp.setattr(sys, "modules", {"__main__": fake_main, "fake_rel_mod": fake_rel_mod})
        with pytest.raises(entry.CheckError, match="loaded_module: non-canonical absolute path"):
            entry._verify_module_whitelist(
                checkout=str(REPO_ROOT),
                stdlib_roots=[str(fake_std)],
                allowed_checkout_paths=entry.CHECKER_REQUIRED_CODE_PATHS,
                comparison_code_sha256=None,
                tag_blobs_by_path=None,
                require_all_checker_roots=False,
            )

    with pytest.raises(entry.CheckError, match="checkout: non-canonical absolute path"):
        entry._admit_repository_open("rel/repo")
    with pytest.raises(entry.CheckError, match="deployment_path: non-canonical absolute path"):
        entry.load_verified_checker_deployment(
            "rel/v03-matrix-deployment.json",
            expected_stage="matrix",
            expected_deployment_sha256="0" * 64,
            expected_checkout=str(tmp_path),
        )

    repo = tmp_path / "b2a_repo"
    _init_formal_temp_repo(repo)
    c1 = _commit_file(repo, "a.txt", b"a\n", "c1")
    _pin_local_main(repo, c1)
    with entry.StrictOfflineGitReader(
        str(repo), git_pin={"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    ) as rd:
        with pytest.raises(entry.CheckError, match="git_path: invalid path component"):
            rd.tree_entry_at_commit(c1, "../bad.txt")

    # 2. All _require_exact_keys assigned callsites via extra key '__rogue__': 1
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry.validate_root_id_object(
            {
                "schema": SPEC_ROOT_ID_SCHEMA,
                "purpose": "public_output",
                "nonce": "a" * 32,
                "__rogue__": 1,
            },
            expected_purpose="public_output",
        )
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry.verify_git_pin({"executable": REAL_GIT, "sha256": REAL_GIT_SHA256, "__rogue__": 1})
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry.verify_standard_library({"roots": [str(fake_std)], "__rogue__": 1})
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry.validate_ref({"path": "a.json", "sha256": "0" * 64, "__rogue__": 1}, label="r")
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry.validate_authorization_ref(
            {"path": "a.json", "commit": "0" * 40, "sha256": "0" * 64, "__rogue__": 1}, label="ar"
        )
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry._validate_directory_identity(
            {"path": "/tmp/x", "root_id_sha256": "0" * 64, "__rogue__": 1}, label="d"
        )
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry._validate_source_root({"path": "/tmp/x", "__rogue__": 1}, label="s")

    env_base = {
        "git": {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256},
        "python": {
            "implementation": "cpython",
            "version": NO_SYMLINK_PROBE["version"],
            "executable_sha256": NO_SYMLINK_PYTHON_SHA256,
        },
        "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
        "libraries": _spec_env_libraries(
            openblas={
                "distribution": "numpy",
                "member": "numpy.libs/libopenblas.so",
                "sha256": "3" * 64,
            },
        ),
        "dependency_wheels": [],
        "openblas_version": "0.3.34.237.2",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
    }
    for sub_mut in (
        lambda e: e["python"].__setitem__("__rogue__", 1),
        lambda e: e["git"].__setitem__("__rogue__", 1),
        lambda e: e["numpy"].__setitem__("__rogue__", 1),
        lambda e: e["libraries"]["openblas"].__setitem__("__rogue__", 1),
        lambda e: e["threads"].__setitem__("__rogue__", 1),
    ):
        be = copy.deepcopy(env_base)
        sub_mut(be)
        with pytest.raises(entry.CheckError, match="exact schema"):
            entry.validate_fit_environment_expectation(be)
    # A119: observe_and_verify_checker_environment calls validate_fit_environment_expectation
    be_obs = copy.deepcopy(env_base)
    be_obs["__rogue__"] = 1
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry.observe_and_verify_checker_environment(
            be_obs,
            {
                "runtime": {
                    "interpreter": NO_SYMLINK_PYTHON,
                    "libraries": _spec_dep_libraries(),
                }
            },
        )

    # Identity, auth, deployment, runtime assigned callsites
    ctx = _build_end_to_end_temp_repo(tmp_path / "b2a_e2e")
    ident_base = copy.deepcopy(ctx["common_ident"])
    for mut, msg in (
        (lambda x: x.__setitem__("__rogue__", 1), "exact schema"),
        (lambda x: x["build"].__setitem__("__rogue__", 1), "exact schema"),
        (lambda x: x["profiles"].__setitem__("__rogue__", 1), "exact schema"),
        (lambda x: x["profiles"]["gb10"].__setitem__("path", "wrong.json"), r"id\.profiles\.gb10"),
        (lambda x: x["registrations"].__setitem__("__rogue__", 1), "exact schema"),
        (lambda x: x["registrations"]["scope"].__setitem__("__rogue__", 1), "exact schema"),
        (lambda x: x["registrations"]["execution"].__setitem__("__rogue__", 1), "exact schema"),
    ):
        bi = copy.deepcopy(ident_base)
        mut(bi)
        with pytest.raises(entry.CheckError, match=msg):
            entry.validate_identity(bi, label="id")

    ma_rogue = copy.deepcopy(ctx["matrix_auth"])
    ma_rogue["__rogue__"] = 1
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry._validate_auth_schema("matrix", ma_rogue)
    ma_cmp = copy.deepcopy(ctx["matrix_auth"])
    ma_cmp["comparison_code_sha256"] = {"../bad.py": "0" * 64}
    with pytest.raises(entry.CheckError, match="comparison_code_sha256"):
        entry._validate_auth_schema("matrix", ma_cmp)

    rt_base = copy.deepcopy(ctx["mat_dep_obj"]["runtime"])  # type: ignore[index]
    for mut, msg in (
        (lambda r: r.__setitem__("__rogue__", 1), "exact schema"),
        (lambda r: r["standard_library"].__setitem__("__rogue__", 1), "exact schema"),
        (
            lambda r: r["standard_library"].__setitem__("roots", ["rel/std"]),
            r"rt\.standard_library\.roots: non-canonical absolute path",
        ),
        (
            lambda r: r.__setitem__("import_paths", ["rel/p"]),
            r"rt\.import_paths: non-canonical absolute path",
        ),
    ):
        br = copy.deepcopy(rt_base)
        mut(br)
        with pytest.raises(entry.CheckError, match=msg):
            entry._validate_fit_runtime_paths(br, label="rt")

    dep_path = Path(ctx["mat_dep_path"])  # type: ignore[arg-type]
    repo_dir = Path(ctx["repo"])  # type: ignore[arg-type]
    for idx, (mut, msg) in enumerate(
        (
            (lambda d: d.__setitem__("__rogue__", 1), "exact schema"),
            (lambda d: d["output_root"].__setitem__("__rogue__", 1), "exact schema"),
            (lambda d: d["private_evidence_root"].__setitem__("__rogue__", 1), "exact schema"),
            (lambda d: d["input_roots"].__setitem__("__rogue__", 1), "exact schema"),
            (lambda d: d["input_roots"]["build"].__setitem__("__rogue__", 1), "exact schema"),
        )
    ):
        bd = json.loads(dep_path.read_text(encoding="utf-8"))
        mut(bd)
        p = tmp_path / f"bad_dep_a_{idx}" / "v03-matrix-deployment.json"
        sha = _write_canonical(p, bd)
        with pytest.raises(entry.CheckError, match=msg):
            entry.load_verified_checker_deployment(
                str(p),
                expected_stage="matrix",
                expected_deployment_sha256=sha,
                expected_checkout=str(repo_dir),
            )

    # Receipt exact-keys & nested validator callsites (A507, A519, A525, A533, A537, A543, A552, A571, A574, A592, A593, A594)
    s1 = _base_stage1_receipt()
    s1_fams = copy.deepcopy(s1)
    s1_fams["families"]["__rogue__"] = {}
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry.validate_stage1_receipt(s1_fams)

    s2 = _base_stage2_receipt()
    for mut, msg in (
        (lambda r: r.__setitem__("__rogue__", 1), "exact schema"),
        (lambda r: r["families"].__setitem__("__rogue__", {}), "exact schema"),
        (lambda r: r["families"]["gemm"].__setitem__("__rogue__", 1), "exact schema"),
        (lambda r: r["families"]["gemm"]["class_a"].__setitem__("__rogue__", 1), "exact schema"),
        (
            lambda r: r["families"]["gemm"]["class_a"].__setitem__("checked_rows", -1),
            "must equal 3612",
        ),
        (lambda r: r["families"]["gemm"]["class_b"].__setitem__("__rogue__", 1), "exact schema"),
        (
            lambda r: r["families"]["gemm"]["class_b"]["maxima"].__setitem__("__rogue__", "0"),
            "exact schema",
        ),
        (
            lambda r: r["families"]["gemm"]["class_b"]["diagnostics"].__setitem__("__rogue__", 1),
            "exact schema",
        ),
        (
            lambda r: r["families"]["gemm"]["class_b"]["diagnostics"]["intercept"].__setitem__(
                "__rogue__", 1
            ),
            "exact schema",
        ),
    ):
        bs2 = copy.deepcopy(s2)
        mut(bs2)
        with pytest.raises(entry.CheckError, match=msg):
            entry.validate_stage2_receipt(bs2)

    with pytest.raises(entry.CheckError, match="exact schema"):
        entry._validate_failure_list(
            [{"rule": "A1", "row_index": 0, "field": "x", "__rogue__": 1}],
            family="gemm",
            allowed_rules=frozenset({"A1"}),
            label="fl",
        )
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry._validate_row_key(
            {"source": "gemm", "case_id": "c", "config_id": "cfg", "cache": "cold", "__rogue__": 1},
            family="gemm",
            label="rk",
        )

    # A501 & A502: bootstrap_checker_context calls verify_standard_library & verify_checker_import_paths
    mat_dep_obj = copy.deepcopy(ctx["mat_dep_obj"])
    with monkeypatch.context() as mp:
        mp.setattr(entry, "verify_isolated_startup_flags", lambda: None)
        mp.setattr(entry, "verify_no_forbidden_preauth_modules", lambda: None)
        mp.setattr(entry, "verify_preauth_loaded_modules", lambda _c: {})
        mp.setattr(entry, "__file__", str(repo_dir / "validation" / "v03_check_fit.py"))
        mp.setattr(entry, "observe_and_verify_checker_environment", lambda _e, _d: {})
        # A501: bad standard_library in deployment returned by load_verified_checker_deployment
        wrong_std = tmp_path / "wrong_std"
        wrong_std.mkdir()
        mp.setattr(entry, "derive_actual_stdlib_roots", lambda: [str(fake_std)])
        mp.setattr(sys, "path", [str(fake_std), str(repo_dir)])
        dep_bad_std = copy.deepcopy(mat_dep_obj)
        dep_bad_std["runtime"]["standard_library"] = {"roots": [str(wrong_std)]}
        mp.setattr(
            entry, "load_verified_checker_deployment", lambda *a, **k: (dep_bad_std, None, None)
        )
        with pytest.raises(entry.CheckError, match="standard_library"):
            entry.bootstrap_checker_context(
                stage="matrix", deployment_path=str(dep_path), default_sys_path=[str(fake_std)]
            )
        # A502: valid standard_library (mocked) but bad import_paths
        dep_bad_imp = copy.deepcopy(mat_dep_obj)
        dep_bad_imp["runtime"]["import_paths"] = [str(repo_dir)]
        mp.setattr(
            entry, "load_verified_checker_deployment", lambda *a, **k: (dep_bad_imp, None, None)
        )
        mp.setattr(entry, "verify_standard_library", lambda _s: [str(fake_std)])
        with pytest.raises(entry.CheckError, match="import_paths"):
            entry.bootstrap_checker_context(
                stage="matrix", deployment_path=str(dep_path), default_sys_path=[str(fake_std)]
            )


def test_decisions29_v3_dependency_wheels_distribution_and_env_expectation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DECISIONS-29-SHARED-v3: tagged env expectation dependency_wheels schema & distribution set equality."""
    env_valid = {
        "git": {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256},
        "python": {
            "implementation": "cpython",
            "version": platform.python_version(),
            "executable_sha256": NO_SYMLINK_PYTHON_SHA256,
        },
        "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
        "dependency_wheels": [
            {
                "distribution": "attrs",
                "version": "25.3.0",
                "wheel_sha256": "a" * 64,
                "roles": [],
            },
            {
                "distribution": "jsonschema",
                "version": "4.23.0",
                "wheel_sha256": "b" * 64,
                "roles": [
                    {
                        "distribution": "jsonschema",
                        "member": "jsonschema/_native.so",
                        "sha256": "c" * 64,
                    }
                ],
            },
        ],
        "libraries": _spec_env_libraries(),
        "openblas_version": "0.3.34.237.2",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
    }
    entry.validate_fit_environment_expectation(env_valid)

    # 1. Tagged environment expectation dependency_wheels schema rejections
    for mut, msg in (
        (lambda e: e.pop("dependency_wheels"), "exact schema"),
        (lambda e: e.__setitem__("dependency_wheels", "bad"), "expected list"),
        (lambda e: e["dependency_wheels"][0].pop("version"), "exact schema"),
        (lambda e: e["dependency_wheels"][0].__setitem__("extra", 1), "exact schema"),
        (
            lambda e: e["dependency_wheels"][0].__setitem__("distribution", ""),
            "invalid PEP 508 distribution name",
        ),
        (lambda e: e["dependency_wheels"][0].__setitem__("version", ""), "expected non-empty str"),
        (lambda e: e["dependency_wheels"][0].__setitem__("wheel_sha256", "bad"), "invalid sha256"),
        (lambda e: e["dependency_wheels"][0].__setitem__("roles", "bad"), "expected list"),
        (lambda e: e["dependency_wheels"][1]["roles"][0].__setitem__("extra", 1), "exact schema"),
        (
            lambda e: e["dependency_wheels"][1]["roles"][0].__setitem__("distribution", ""),
            r"roles\[0\]\.distribution: must equal parent distribution",
        ),
        (
            lambda e: e["dependency_wheels"][1]["roles"][0].__setitem__("member", "../bad.so"),
            r"roles\[0\]\.member",
        ),
        (
            lambda e: e["dependency_wheels"][1]["roles"][0].__setitem__("sha256", "bad"),
            r"roles\[0\]\.sha256: invalid",
        ),
        (
            lambda e: e.__setitem__("dependency_wheels", list(reversed(e["dependency_wheels"]))),
            "strictly sorted by unique distribution",
        ),
        (
            lambda e: e.__setitem__(
                "dependency_wheels",
                [e["dependency_wheels"][0], copy.deepcopy(e["dependency_wheels"][0])],
            ),
            "strictly sorted by unique distribution",
        ),
    ):
        be = copy.deepcopy(env_valid)
        mut(be)
        with pytest.raises(entry.CheckError, match=msg):
            entry.validate_fit_environment_expectation(be)

    # 2. observe_and_verify_checker_environment exact distribution set equality with FitRuntimePaths.dependency_wheels
    cur_dep = {
        "runtime": {
            "interpreter": NO_SYMLINK_PYTHON,
            "libraries": _spec_dep_libraries(),
            "dependency_wheels": [
                {"distribution": "jsonschema", "wheel": "/tmp/j.whl", "root": "/tmp/a_root"},
                {"distribution": "attrs", "wheel": "/tmp/a.whl", "root": "/tmp/b_root"},
            ],
        }
    }
    with monkeypatch.context() as mp:
        mp.setattr(sys, "executable", NO_SYMLINK_PYTHON)
        # Positive: root-sorted private list has same distribution set {attrs, jsonschema}
        res = entry.observe_and_verify_checker_environment(env_valid, cur_dep)
        assert res["architecture"] == "x86_64"

        # Missing / non-list / invalid entry / duplicate distribution / mismatched set (subset, superset, wrong name)
        for bad_dw, msg in (
            (None, "missing or not a list"),
            ("bad", "missing or not a list"),
            (
                [{"distribution": "", "wheel": "/tmp/a.whl", "root": "/tmp/r"}],
                "invalid deployment dependency_wheels entry",
            ),
            (
                [
                    {"distribution": "attrs", "wheel": "/tmp/a.whl", "root": "/tmp/r1"},
                    {"distribution": "attrs", "wheel": "/tmp/b.whl", "root": "/tmp/r2"},
                ],
                "duplicate distribution",
            ),
            (
                [{"distribution": "attrs", "wheel": "/tmp/a.whl", "root": "/tmp/r"}],
                "distribution set disagrees",
            ),
            (
                [
                    {"distribution": "attrs", "wheel": "/tmp/a.whl", "root": "/tmp/r1"},
                    {"distribution": "jsonschema", "wheel": "/tmp/j.whl", "root": "/tmp/r2"},
                    {"distribution": "referencing", "wheel": "/tmp/f.whl", "root": "/tmp/r3"},
                ],
                "distribution set disagrees",
            ),
            (
                [
                    {"distribution": "attrs", "wheel": "/tmp/a.whl", "root": "/tmp/r1"},
                    {"distribution": "otherpkg", "wheel": "/tmp/o.whl", "root": "/tmp/r2"},
                ],
                "distribution set disagrees",
            ),
        ):
            bad_dep = copy.deepcopy(cur_dep)
            if bad_dw is None:
                bad_dep["runtime"].pop("dependency_wheels")
            else:
                bad_dep["runtime"]["dependency_wheels"] = bad_dw
            with pytest.raises(entry.CheckError, match=msg):
                entry.observe_and_verify_checker_environment(env_valid, bad_dep)


def test_r4_b1_a548_f264_and_decisions29c_wheel_disjointness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 14 r4 B1 (A548, F264) and DECISIONS-29C §1 wheel archive/root disjointness."""
    # 1. A548: maxima.e negative or non-decimal rejected with fixed CheckError message
    s2_base = _base_stage2_receipt()
    for bad_e in ("-1", "-0.5", "abc", "NaN"):
        bs2 = copy.deepcopy(s2_base)
        bs2["families"]["gemm"]["class_b"]["maxima"]["e"] = bad_e
        with pytest.raises(
            entry.CheckError, match=r"stage2_receipt\.families\.gemm\.class_b\.maxima\.e"
        ):
            entry.validate_stage2_receipt(bs2)

    # 2. F264: header declares size over GIT_STDOUT_LIMIT without sending payload -> must fail in <2s
    fake_git = _make_fake_batch_script(
        tmp_path,
        "oid = sys.stdin.buffer.readline().strip()\n"
        "out.write(oid + b' blob 999999\\n'); out.flush()\n"
        "time.sleep(8)\n",
    )
    with monkeypatch.context() as mp:
        mp.setattr(entry, "FORMAL_GIT_EXECUTABLE", str(fake_git))
        mp.setattr(entry, "GIT_STDOUT_LIMIT", 4096)
        batch = entry._CatFileBatch(str(tmp_path))
        try:
            t0 = time.monotonic()
            with pytest.raises(entry.CheckError, match="exceeded 64 MiB limit"):
                batch.read_object("a" * 40)
            elapsed = time.monotonic() - t0
            assert elapsed < 2.0, f"F264 waited too long ({elapsed:.2f}s)"
            assert batch._failed is True
            batch._proc.wait(timeout=3.0)
            assert batch._proc.returncode is not None
        finally:
            try:
                batch.close()
            except entry.CheckError:
                pass

    # 3. DECISIONS-29C §1: normalized component-wise wheel archive uniqueness, root non-overlap, archive-outside-root
    # Positive: sibling names sharing a string prefix (/w/root vs /w/root2, archive /w/root2.whl) are disjoint and accepted
    rt_ok = {
        "interpreter": NO_SYMLINK_PYTHON,
        "numpy_wheel": "/tmp/d29c/root.whl",
        "numpy_root": "/tmp/d29c/root",
        "formal_wheel": {
            "distribution": "virtualgpu",
            "version": "0.3.0",
            "archive": "/tmp/d29c/root2.whl",
            "root": "/tmp/d29c/root2",
            "modules": [["virtualgpu", "virtualgpu/__init__.py"]],
        },
        "dependency_wheels": [
            {"distribution": "attrs", "wheel": "/tmp/d29c/root3.whl", "root": "/tmp/d29c/root3"},
            {
                "distribution": "jsonschema",
                "wheel": "/tmp/d29c/root30.whl",
                "root": "/tmp/d29c/root30",
            },
        ],
        "libraries": _spec_dep_libraries(),
        "standard_library": {"roots": NO_SYMLINK_PROBE["roots"]},
        "import_paths": [
            *NO_SYMLINK_PROBE["sys_path"],
            "/tmp/d29c/root",
            "/tmp/d29c/root2",
            "/tmp/d29c/root3",
            "/tmp/d29c/root30",
            "/tmp/d29c/co",
        ],
        "expectation": f"/tmp/d29c/{SPEC_PRIVATE_RUNTIME_FILENAME}",
        "runtime_expectation_sha256": "4" * 64,
    }
    entry._validate_fit_runtime_paths(rt_ok, label="rt")

    # Negative: pairwise archive collisions
    for mut in (
        lambda r: r["formal_wheel"].__setitem__("archive", r["numpy_wheel"]),
        lambda r: r["dependency_wheels"][0].__setitem__("wheel", r["numpy_wheel"]),
        lambda r: r["dependency_wheels"][0].__setitem__("wheel", r["formal_wheel"]["archive"]),
        lambda r: r["dependency_wheels"][1].__setitem__(
            "wheel", r["dependency_wheels"][0]["wheel"]
        ),
    ):
        bad = copy.deepcopy(rt_ok)
        mut(bad)
        with pytest.raises(entry.CheckError, match="wheel archive paths must be pairwise distinct"):
            entry._validate_fit_runtime_paths(bad, label="rt")

    # Negative: wheel root overlap (nested or equal)
    for mut in (
        lambda r: (
            r["dependency_wheels"][0].__setitem__("root", "/tmp/d29c/root/sub"),
            r.__setitem__(
                "import_paths",
                [
                    *NO_SYMLINK_PROBE["sys_path"],
                    "/tmp/d29c/root",
                    "/tmp/d29c/root2",
                    "/tmp/d29c/root/sub",
                    "/tmp/d29c/root30",
                    "/tmp/d29c/co",
                ],
            ),
        ),
        lambda r: (
            r.__setitem__("numpy_root", "/tmp/d29c/root3/sub"),
            r.__setitem__(
                "import_paths",
                [
                    *NO_SYMLINK_PROBE["sys_path"],
                    "/tmp/d29c/root3/sub",
                    "/tmp/d29c/root2",
                    "/tmp/d29c/root3",
                    "/tmp/d29c/root30",
                    "/tmp/d29c/co",
                ],
            ),
        ),
        lambda r: (
            r["formal_wheel"].__setitem__("root", "/tmp/d29c/root/fw"),
            r.__setitem__(
                "import_paths",
                [
                    *NO_SYMLINK_PROBE["sys_path"],
                    "/tmp/d29c/root",
                    "/tmp/d29c/root/fw",
                    "/tmp/d29c/root3",
                    "/tmp/d29c/root30",
                    "/tmp/d29c/co",
                ],
            ),
        ),
        lambda r: (
            r["dependency_wheels"][1].__setitem__("root", "/tmp/d29c/root3/nested"),
            r.__setitem__(
                "import_paths",
                [
                    *NO_SYMLINK_PROBE["sys_path"],
                    "/tmp/d29c/root",
                    "/tmp/d29c/root2",
                    "/tmp/d29c/root3",
                    "/tmp/d29c/root3/nested",
                    "/tmp/d29c/co",
                ],
            ),
        ),
    ):
        bad = copy.deepcopy(rt_ok)
        mut(bad)
        with pytest.raises(
            entry.CheckError, match="wheel roots must be distinct and non-overlapping"
        ):
            entry._validate_fit_runtime_paths(bad, label="rt")

    # Negative: wheel archive equals or lies inside any wheel root
    for mut in (
        lambda r: r.__setitem__("numpy_wheel", r["numpy_root"]),
        lambda r: r.__setitem__("numpy_wheel", r["numpy_root"] + "/numpy.whl"),
        lambda r: r["formal_wheel"].__setitem__(
            "archive", r["dependency_wheels"][0]["root"] + "/vgpu.whl"
        ),
        lambda r: r["dependency_wheels"][0].__setitem__("wheel", r["dependency_wheels"][0]["root"]),
        lambda r: r["dependency_wheels"][0].__setitem__(
            "wheel", r["formal_wheel"]["root"] + "/attrs.whl"
        ),
    ):
        bad = copy.deepcopy(rt_ok)
        mut(bad)
        with pytest.raises(
            entry.CheckError, match="wheel archive path must not equal or lie inside any wheel root"
        ):
            entry._validate_fit_runtime_paths(bad, label="rt")


def test_decisions29d_dependency_names_pep503_and_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DECISIONS-29D: role ownership/uniqueness, PEP 503 duplicate/reserved refusal, exact pin-vs-private matching."""
    env_ok = {
        "git": {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256},
        "python": {
            "implementation": "cpython",
            "version": platform.python_version(),
            "executable_sha256": NO_SYMLINK_PYTHON_SHA256,
        },
        "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
        "dependency_wheels": [
            {
                "distribution": "jsonschema_specifications",
                "version": "2024.10.1",
                "wheel_sha256": "a" * 64,
                "roles": [],
            },
            {
                "distribution": "rpds_py",
                "version": "0.21.0",
                "wheel_sha256": "b" * 64,
                "roles": [
                    {"distribution": "rpds_py", "member": "rpds/rpds.abi3.so", "sha256": "c" * 64},
                    {"distribution": "rpds_py", "member": "rpds/helper.so", "sha256": "d" * 64},
                ],
            },
        ],
        "libraries": _spec_env_libraries(),
        "openblas_version": "0.3.34.237.2",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
    }
    entry.validate_fit_environment_expectation(env_ok)

    # 1. Tagged expectation role & PEP 503 rejections
    for mut, msg in (
        # Role distribution != parent distribution (other name & PEP 503 variant)
        (
            lambda e: e["dependency_wheels"][1]["roles"][0].__setitem__(
                "distribution", "jsonschema_specifications"
            ),
            "must equal parent distribution",
        ),
        (
            lambda e: e["dependency_wheels"][1]["roles"][0].__setitem__("distribution", "rpds-py"),
            "must equal parent distribution",
        ),
        # Identical duplicate role
        (
            lambda e: e["dependency_wheels"][1]["roles"].append(
                copy.deepcopy(e["dependency_wheels"][1]["roles"][0])
            ),
            "duplicate member rejected",
        ),
        # Same member with different sha256
        (
            lambda e: e["dependency_wheels"][1]["roles"].append(
                {"distribution": "rpds_py", "member": "rpds/rpds.abi3.so", "sha256": "e" * 64}
            ),
            "duplicate member rejected",
        ),
        # PEP 503 duplicates in tagged expectation (sorted as written, equal after normalization)
        (
            lambda e: e.__setitem__(
                "dependency_wheels",
                [
                    {
                        "distribution": "Foo-Bar",
                        "version": "1.0",
                        "wheel_sha256": "a" * 64,
                        "roles": [],
                    },
                    {
                        "distribution": "foo__bar",
                        "version": "1.0",
                        "wheel_sha256": "b" * 64,
                        "roles": [],
                    },
                ],
            ),
            "duplicate distribution after PEP 503 normalization",
        ),
        (
            lambda e: e.__setitem__(
                "dependency_wheels",
                [
                    {
                        "distribution": "a--b",
                        "version": "1.0",
                        "wheel_sha256": "a" * 64,
                        "roles": [],
                    },
                    {
                        "distribution": "a..b",
                        "version": "1.0",
                        "wheel_sha256": "b" * 64,
                        "roles": [],
                    },
                ],
            ),
            "duplicate distribution after PEP 503 normalization",
        ),
        # Reserved names in tagged expectation
        (
            lambda e: e["dependency_wheels"][0].__setitem__("distribution", "NumPy"),
            "reserved distribution name",
        ),
        (
            lambda e: e["dependency_wheels"][0].__setitem__("distribution", "VIRTUALGPU"),
            "reserved distribution name",
        ),
    ):
        be = copy.deepcopy(env_ok)
        mut(be)
        with pytest.raises(entry.CheckError, match=msg):
            entry.validate_fit_environment_expectation(be)

    # 2. Private FitRuntimePaths.dependency_wheels PEP 503 duplicate & reserved rejections
    rt_ok = {
        "interpreter": NO_SYMLINK_PYTHON,
        "numpy_wheel": "/tmp/d29d/np.whl",
        "numpy_root": "/tmp/d29d/np_root",
        "formal_wheel": {
            "distribution": "virtualgpu",
            "version": "0.3.0",
            "archive": "/tmp/d29d/vgpu.whl",
            "root": "/tmp/d29d/fw_root",
            "modules": [["virtualgpu", "virtualgpu/__init__.py"]],
        },
        "dependency_wheels": [
            {"distribution": "rpds_py", "wheel": "/tmp/d29d/r.whl", "root": "/tmp/d29d/a_root"},
            {
                "distribution": "jsonschema_specifications",
                "wheel": "/tmp/d29d/j.whl",
                "root": "/tmp/d29d/b_root",
            },
        ],
        "libraries": _spec_dep_libraries(),
        "standard_library": {"roots": NO_SYMLINK_PROBE["roots"]},
        "import_paths": [
            *NO_SYMLINK_PROBE["sys_path"],
            "/tmp/d29d/np_root",
            "/tmp/d29d/fw_root",
            "/tmp/d29d/a_root",
            "/tmp/d29d/b_root",
            "/tmp/d29d/co",
        ],
        "expectation": f"/tmp/d29d/{SPEC_PRIVATE_RUNTIME_FILENAME}",
        "runtime_expectation_sha256": "4" * 64,
    }
    entry._validate_fit_runtime_paths(rt_ok, label="rt")

    for mut, msg in (
        (
            lambda r: r["dependency_wheels"][1].__setitem__("distribution", "RPDS--py"),
            "duplicate distribution after PEP 503 normalization",
        ),
        (
            lambda r: r["dependency_wheels"][0].__setitem__("distribution", "numpy"),
            "reserved distribution name",
        ),
        (
            lambda r: r["dependency_wheels"][0].__setitem__("distribution", "VirtualGPU"),
            "reserved distribution name",
        ),
    ):
        br = copy.deepcopy(rt_ok)
        mut(br)
        with pytest.raises(entry.CheckError, match=msg):
            entry._validate_fit_runtime_paths(br, label="rt")

    # 3. Exact as-written comparison between pin and private record (PEP 503 equivalent spelling MUST NOT match)
    dep_exact = {
        "runtime": {
            "interpreter": NO_SYMLINK_PYTHON,
            "libraries": _spec_dep_libraries(),
            "dependency_wheels": copy.deepcopy(rt_ok["dependency_wheels"]),
        }
    }
    with monkeypatch.context() as mp:
        mp.setattr(sys, "executable", NO_SYMLINK_PYTHON)
        res = entry.observe_and_verify_checker_environment(env_ok, dep_exact)
        assert res["architecture"] == "x86_64"
        dep_norm_only = copy.deepcopy(dep_exact)
        dep_norm_only["runtime"]["dependency_wheels"][0]["distribution"] = "rpds-py"
        with pytest.raises(entry.CheckError, match="distribution set disagrees"):
            entry.observe_and_verify_checker_environment(env_ok, dep_norm_only)


def test_decisions32_pep508_names_and_required_library_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DECISIONS-32 item 2: PEP 508 ASCII distribution names & 4 required library roles."""
    env_base = {
        "git": {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256},
        "python": {
            "implementation": "cpython",
            "version": platform.python_version(),
            "executable_sha256": NO_SYMLINK_PYTHON_SHA256,
        },
        "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
        "dependency_wheels": [
            {"distribution": "a", "version": "1.0", "wheel_sha256": "a" * 64, "roles": []},
            {
                "distribution": "jsonschema-specifications",
                "version": "2024.10.1",
                "wheel_sha256": "b" * 64,
                "roles": [],
            },
            {
                "distribution": "rpds_py.1",
                "version": "0.21.0",
                "wheel_sha256": "c" * 64,
                "roles": [],
            },
        ],
        "libraries": _spec_env_libraries(),
        "dependency_wheels_unused": None,
        "openblas_version": "0.3.34.237.2",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
    }
    env_base.pop("dependency_wheels_unused")
    # Positive: 4 required library roles and valid PEP 508 names (including single-char)
    entry.validate_fit_environment_expectation(env_base)
    # Positive: extra library role beyond the 4 required is accepted
    env_extra_lib = copy.deepcopy(env_base)
    env_extra_lib["libraries"]["extra_role"] = {
        "distribution": "numpy",
        "member": "numpy.libs/libextra.so",
        "sha256": "6" * 64,
    }
    entry.validate_fit_environment_expectation(env_extra_lib)

    # Positive: observe_and_verify_checker_environment succeeds while observing only libm locally
    dep_ok = {
        "runtime": {
            "interpreter": NO_SYMLINK_PYTHON,
            "libraries": _spec_dep_libraries(),
            "dependency_wheels": [
                {"distribution": "a", "wheel": "/tmp/d32/a.whl", "root": "/tmp/d32/a_root"},
                {
                    "distribution": "jsonschema-specifications",
                    "wheel": "/tmp/d32/j.whl",
                    "root": "/tmp/d32/b_root",
                },
                {
                    "distribution": "rpds_py.1",
                    "wheel": "/tmp/d32/r.whl",
                    "root": "/tmp/d32/c_root",
                },
            ],
        }
    }
    with monkeypatch.context() as mp:
        mp.setattr(sys, "executable", NO_SYMLINK_PYTHON)
        res = entry.observe_and_verify_checker_environment(env_base, dep_ok)
        assert res["architecture"] == "x86_64"

    # Negative: missing any of the 4 required library roles (including libm-only)
    env_only_libm = copy.deepcopy(env_base)
    env_only_libm["libraries"] = {"libm": NO_SYMLINK_PROBE["libm_sha256"]}
    with pytest.raises(entry.CheckError, match="must be object containing required roles"):
        entry.validate_fit_environment_expectation(env_only_libm)
    for req_role in ("libm", "numpy_core", "numpy_linalg", "openblas"):
        env_missing = copy.deepcopy(env_base)
        del env_missing["libraries"][req_role]
        with pytest.raises(entry.CheckError, match="must be object containing required roles"):
            entry.validate_fit_environment_expectation(env_missing)

    # Negative: invalid PEP 508 distribution names in BOTH tagged expectation and private runtime paths
    rt_base = {
        "interpreter": NO_SYMLINK_PYTHON,
        "numpy_wheel": "/tmp/d32/np.whl",
        "numpy_root": "/tmp/d32/np_root",
        "formal_wheel": {
            "distribution": "virtualgpu",
            "version": "0.3.0",
            "archive": "/tmp/d32/vgpu.whl",
            "root": "/tmp/d32/fw_root",
            "modules": [["virtualgpu", "virtualgpu/__init__.py"]],
        },
        "dependency_wheels": [
            {"distribution": "attrs", "wheel": "/tmp/d32/a.whl", "root": "/tmp/d32/a_root"},
        ],
        "libraries": _spec_dep_libraries(),
        "standard_library": {"roots": NO_SYMLINK_PROBE["roots"]},
        "import_paths": [
            *NO_SYMLINK_PROBE["sys_path"],
            "/tmp/d32/np_root",
            "/tmp/d32/fw_root",
            "/tmp/d32/a_root",
            "/tmp/d32/co",
        ],
        "expectation": f"/tmp/d32/{SPEC_PRIVATE_RUNTIME_FILENAME}",
        "runtime_expectation_sha256": "4" * 64,
    }
    entry._validate_fit_runtime_paths(rt_base, label="rt")

    bad_names = (
        "",
        "   ",
        "foo bar",
        "-foo",
        "foo-",
        "_foo",
        "foo_",
        ".foo",
        "foo.",
        "foo\n",
        "café",
        123,
    )
    for bad_name in bad_names:
        be = copy.deepcopy(env_base)
        be["dependency_wheels"] = [
            {"distribution": bad_name, "version": "1.0", "wheel_sha256": "a" * 64, "roles": []}
        ]
        with pytest.raises(entry.CheckError, match="invalid PEP 508 distribution name"):
            entry.validate_fit_environment_expectation(be)

        br = copy.deepcopy(rt_base)
        br["dependency_wheels"] = [
            {"distribution": bad_name, "wheel": "/tmp/d32/a.whl", "root": "/tmp/d32/a_root"}
        ]
        with pytest.raises(entry.CheckError, match="invalid PEP 508 distribution name"):
            entry._validate_fit_runtime_paths(br, label="rt")


def test_decisions32a_input_roots_pairwise_disjointness(tmp_path: Path) -> None:
    """DECISIONS-32A item 1: pairwise bidirectional lexical disjointness across stage input_roots."""
    pub = tmp_path / "pub"
    pub.mkdir()
    priv = tmp_path / "priv"
    priv.mkdir()
    pub_rid = _write_canonical(
        pub / SPEC_ROOT_ID_FILENAME,
        {"schema": SPEC_ROOT_ID_SCHEMA, "purpose": "public_output", "nonce": "a" * 32},
    )
    priv_rid = _write_canonical(
        priv / SPEC_ROOT_ID_FILENAME,
        {"schema": SPEC_ROOT_ID_SCHEMA, "purpose": "private_evidence", "nonce": "b" * 32},
    )
    checkout = str(tmp_path / "checkout")

    def _make_dep(stage_name: str, hist_in: str, hist_ir: str, build_r: str) -> tuple[Path, str]:
        dep_obj = {
            "stage": stage_name,
            "nonce": "c" * 32,
            "output_root": {"path": str(pub), "root_id_sha256": pub_rid},
            "private_evidence_root": {"path": str(priv), "root_id_sha256": priv_rid},
            "checkout": checkout,
            "input_roots": {
                "historical_inputs": {"path": hist_in},
                "historical_ir": {"path": hist_ir},
                "build": {"path": build_r},
            },
            "runtime": {
                "interpreter": NO_SYMLINK_PYTHON,
                "numpy_wheel": f"{build_r}/numpy.whl",
                "numpy_root": str(tmp_path / "np_root"),
                "formal_wheel": {
                    "distribution": "virtualgpu",
                    "version": "0.3.0",
                    "archive": f"{build_r}/virtualgpu-0.3.0.whl",
                    "root": str(tmp_path / "fw_root"),
                    "modules": [["virtualgpu", "virtualgpu/__init__.py"]],
                },
                "dependency_wheels": [],
                "libraries": _spec_dep_libraries(),
                "standard_library": {"roots": NO_SYMLINK_PROBE["roots"]},
                "import_paths": [
                    *NO_SYMLINK_PROBE["sys_path"],
                    str(tmp_path / "np_root"),
                    str(tmp_path / "fw_root"),
                    checkout,
                ],
                "expectation": str(tmp_path / SPEC_PRIVATE_RUNTIME_FILENAME),
                "runtime_expectation_sha256": "4" * 64,
            },
        }
        dep_p = tmp_path / f"dep_{stage_name}" / f"v03-{stage_name}-deployment.json"
        dep_sha = _write_canonical(dep_p, dep_obj)
        return dep_p, dep_sha

    # Positive: sibling names sharing a string prefix (/in, /in2, /in20) are disjoint
    for stage_name in ("matrix", "fit"):
        dp, dsha = _make_dep(stage_name, "/tmp/d32a/in", "/tmp/d32a/in2", "/tmp/d32a/in20")
        rec, out_dir, priv_dir = entry.load_verified_checker_deployment(
            str(dp),
            expected_stage=stage_name,
            expected_deployment_sha256=dsha,
            expected_checkout=checkout,
        )
        assert rec["stage"] == stage_name
        assert rec["input_roots"]["build"]["path"] == "/tmp/d32a/in20"
        out_dir.close()
        priv_dir.close()

    # Negative: all 3 pairs x 3 overlap relations (equal, A inside B, B inside A) x both stages,
    # decided lexically BEFORE opening any root (using nonexistent output_root/private_evidence_root).
    bad_cases = (
        (
            "/tmp/d32a/a",
            "/tmp/d32a/a",
            "/tmp/d32a/c",
            "input_roots.historical_ir: must not overlap input_roots.historical_inputs",
        ),
        (
            "/tmp/d32a/a",
            "/tmp/d32a/a/sub",
            "/tmp/d32a/c",
            "input_roots.historical_ir: must not overlap input_roots.historical_inputs",
        ),
        (
            "/tmp/d32a/a/sub",
            "/tmp/d32a/a",
            "/tmp/d32a/c",
            "input_roots.historical_ir: must not overlap input_roots.historical_inputs",
        ),
        (
            "/tmp/d32a/a",
            "/tmp/d32a/b",
            "/tmp/d32a/a",
            "input_roots.build: must not overlap input_roots.historical_inputs",
        ),
        (
            "/tmp/d32a/a",
            "/tmp/d32a/b",
            "/tmp/d32a/a/sub",
            "input_roots.build: must not overlap input_roots.historical_inputs",
        ),
        (
            "/tmp/d32a/a/sub",
            "/tmp/d32a/b",
            "/tmp/d32a/a",
            "input_roots.build: must not overlap input_roots.historical_inputs",
        ),
        (
            "/tmp/d32a/a",
            "/tmp/d32a/b",
            "/tmp/d32a/b",
            "input_roots.build: must not overlap input_roots.historical_ir",
        ),
        (
            "/tmp/d32a/a",
            "/tmp/d32a/b",
            "/tmp/d32a/b/sub",
            "input_roots.build: must not overlap input_roots.historical_ir",
        ),
        (
            "/tmp/d32a/a",
            "/tmp/d32a/b/sub",
            "/tmp/d32a/b",
            "input_roots.build: must not overlap input_roots.historical_ir",
        ),
    )
    for stage_name in ("matrix", "fit"):
        for hist_in, hist_ir, build_r, expected_msg in bad_cases:
            dp, dsha = _make_dep(stage_name, hist_in, hist_ir, build_r)
            with pytest.raises(entry.CheckError, match=expected_msg):
                entry.load_verified_checker_deployment(
                    str(dp),
                    expected_stage=stage_name,
                    expected_deployment_sha256=dsha,
                    expected_checkout=checkout,
                )


def test_p2_c1_cli_args_and_fixed_error_output(capsys: pytest.CaptureFixture[str]):
    assert entry.parse_cli_args(
        ["stage1", "--deployment", "/opt/v03/v03-matrix-deployment.json"]
    ) == ("stage1", "matrix", "/opt/v03/v03-matrix-deployment.json")
    assert entry.parse_cli_args(["stage2", "--deployment", "/opt/v03/v03-fit-deployment.json"]) == (
        "stage2",
        "fit",
        "/opt/v03/v03-fit-deployment.json",
    )

    bad_argvs = [
        [],
        ["stage1"],
        ["stage1", "--deployment"],
        ["stage1", "--deployment", "/opt/v03/v03-matrix-deployment.json", "--extra"],
        [
            "stage1",
            "--deployment",
            "/opt/v03/v03-matrix-deployment.json",
            "--output-root",
            "/tmp/out",
        ],
        ["--help"],
        ["stage1", "--help"],
        ["stage3", "--deployment", "/opt/v03/v03-matrix-deployment.json"],
        ["stage1", "--dep", "/opt/v03/v03-matrix-deployment.json"],
        ["stage1", "--deployment=/opt/v03/v03-matrix-deployment.json"],
        ["stage1", "--deployment", "relative/v03-matrix-deployment.json"],
        ["stage1", "--deployment", "/opt/v03/../v03-matrix-deployment.json"],
        ["stage1", "--deployment", "/opt/v03/v03-fit-deployment.json"],
        ["stage2", "--deployment", "/opt/v03/v03-matrix-deployment.json"],
        ["stage1", "--deployment", "/opt/v03/other.json"],
        [123, "--deployment", "/opt/v03/v03-matrix-deployment.json"],
        ["stage1", 123, "/opt/v03/v03-matrix-deployment.json"],
    ]
    for bad in bad_argvs:
        with pytest.raises(entry.CheckError):
            entry.parse_cli_args(bad)  # type: ignore[arg-type]

    secret_path = "/secret/private/v03-wrong-deployment.json"
    rc = entry.main(["stage1", "--deployment", secret_path])
    captured = capsys.readouterr()
    assert rc == entry.EXIT_ERROR
    assert captured.out == ""
    assert captured.err == f"{entry.PUBLIC_ERR_INVALID_ARGS}\n"
    assert secret_path not in captured.err


def test_p2_c1_prepare_entry_sys_path_and_main_lifecycle(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr(entry, "__file__", "relative/validation/v03_check_fit.py")
    with pytest.raises(entry.CheckError, match="non-canonical absolute path"):
        entry._resolve_running_checkout()

    monkeypatch.setattr(entry, "__file__", "/tmp/not-the-right-name.py")
    with pytest.raises(entry.CheckError, match="must reside at"):
        entry._resolve_running_checkout()

    fake_checkout = "/tmp/fake-checkout-root"
    monkeypatch.setattr(entry, "__file__", f"{fake_checkout}/validation/v03_check_fit.py")
    assert entry._resolve_running_checkout() == fake_checkout

    # Verify prepare_entry_sys_path calls isolated-flags, forbidden-module, and default_sys_path guards
    with monkeypatch.context() as mp:
        mp.setattr(
            entry,
            "verify_isolated_startup_flags",
            lambda: (_ for _ in ()).throw(entry.CheckError("sentinel_flags")),
        )
        with pytest.raises(entry.CheckError, match="sentinel_flags"):
            entry.prepare_entry_sys_path()

    with monkeypatch.context() as mp:
        mp.setattr(entry, "verify_isolated_startup_flags", lambda: None)
        mp.setattr(
            entry,
            "verify_no_forbidden_preauth_modules",
            lambda: (_ for _ in ()).throw(entry.CheckError("sentinel_forbidden")),
        )
        with pytest.raises(entry.CheckError, match="sentinel_forbidden"):
            entry.prepare_entry_sys_path()

    with monkeypatch.context() as mp:
        mp.setattr(entry, "verify_isolated_startup_flags", lambda: None)
        mp.setattr(entry, "verify_no_forbidden_preauth_modules", lambda: None)
        mp.setattr(
            entry,
            "verify_default_sys_path",
            lambda _p, **_kw: (_ for _ in ()).throw(entry.CheckError("sentinel_default_sp")),
        )
        with pytest.raises(entry.CheckError, match="sentinel_default_sp"):
            entry.prepare_entry_sys_path()

    monkeypatch.setattr(entry, "verify_isolated_startup_flags", lambda: None)
    monkeypatch.setattr(entry, "verify_no_forbidden_preauth_modules", lambda: None)
    monkeypatch.setattr(entry, "verify_default_sys_path", lambda p, **_kw: list(p))
    monkeypatch.setattr(entry, "_verify_no_validation_shadowing", lambda _co: None)
    monkeypatch.setattr(entry, "_get_fit_checker", lambda: object())

    monkeypatch.setattr(sys, "path", ["/usr/lib/python3.12", fake_checkout])
    with pytest.raises(entry.CheckError, match="must not contain checkout"):
        entry.prepare_entry_sys_path()

    monkeypatch.setattr(sys, "path", ["/usr/lib/python3.12", "/usr/lib/python3.12/lib-dynload"])
    got_checkout, got_default = entry.prepare_entry_sys_path()
    assert got_checkout == fake_checkout
    assert got_default == ["/usr/lib/python3.12", "/usr/lib/python3.12/lib-dynload"]
    assert sys.path == ["/usr/lib/python3.12", "/usr/lib/python3.12/lib-dynload", fake_checkout]

    class _FakeDir:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    def _run_main_with(behavior):
        pub = _FakeDir()
        priv = _FakeDir()
        monkeypatch.setattr(
            entry,
            "prepare_entry_sys_path",
            lambda: (fake_checkout, ["/usr/lib/python3.12"]),
        )
        monkeypatch.setattr(
            entry,
            "bootstrap_checker_context",
            lambda **_kw: {"public_dir": pub, "private_dir": priv},
        )
        monkeypatch.setattr(entry, "_run_stage_comparison", behavior)
        return pub, priv

    pub, priv = _run_main_with(lambda sub, _ctx: entry.EXIT_PASS if sub == "stage1" else 99)
    assert entry.main(["stage1", "--deployment", "/opt/v03/v03-matrix-deployment.json"]) == 0
    assert pub.closed and priv.closed
    assert capsys.readouterr() == ("", "")

    pub, priv = _run_main_with(lambda _sub, _ctx: entry.EXIT_FAIL)
    assert entry.main(["stage2", "--deployment", "/opt/v03/v03-fit-deployment.json"]) == 1
    assert pub.closed and priv.closed

    def _boom(_sub, _ctx):
        raise RuntimeError("/secret/internal/path leaked detail")

    pub, priv = _run_main_with(_boom)
    rc = entry.main(["stage1", "--deployment", "/opt/v03/v03-matrix-deployment.json"])
    cap = capsys.readouterr()
    assert rc == entry.EXIT_ERROR
    assert pub.closed and priv.closed
    assert cap.out == ""
    assert cap.err == f"{entry.PUBLIC_ERR_CHECK_FAILED}\n"
    assert "/secret/internal/path" not in cap.err

    def _kb(_sub, _ctx):
        raise KeyboardInterrupt()

    pub, priv = _run_main_with(_kb)
    with pytest.raises(KeyboardInterrupt):
        entry.main(["stage1", "--deployment", "/opt/v03/v03-matrix-deployment.json"])
    assert pub.closed and priv.closed

    def _sysexit(_sub, _ctx):
        raise SystemExit(0)

    pub, priv = _run_main_with(_sysexit)
    rc_se = entry.main(["stage1", "--deployment", "/opt/v03/v03-matrix-deployment.json"])
    cap_se = capsys.readouterr()
    assert rc_se == entry.EXIT_ERROR
    assert cap_se.out == ""
    assert cap_se.err == f"{entry.PUBLIC_ERR_CHECK_FAILED}\n"
    assert pub.closed and priv.closed


def test_p2_c1_real_isolated_file_entry_and_shadowing_guard(tmp_path: Path):
    entry_file = Path(entry.__file__).resolve()
    for py_exe in (sys.executable, "/usr/bin/python3"):
        proc = subprocess.run(
            [py_exe, "-I", "-S", "-B", str(entry_file), "stage1"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == entry.EXIT_ERROR
        assert proc.stdout == ""
        assert proc.stderr == f"{entry.PUBLIC_ERR_INVALID_ARGS}\n"
        assert "ModuleNotFoundError" not in proc.stderr

    # DECISIONS-17A: shadow stdlib files in checkout must NOT be loaded before or after append
    shadow_checkout = tmp_path / "shadow_checkout"
    (shadow_checkout / "validation").mkdir(parents=True)
    shutil.copy2(entry_file, shadow_checkout / "validation" / "v03_check_fit.py")
    shutil.copy2(
        entry_file.parent / "v03_fit_checker.py",
        shadow_checkout / "validation" / "v03_fit_checker.py",
    )
    for mod_name in ("json", "hashlib", "os", "decimal"):
        (shadow_checkout / f"{mod_name}.py").write_text(
            f'raise RuntimeError("SHADOWED:{mod_name}")\n', encoding="utf-8"
        )

    proc_shadow = subprocess.run(
        [
            "/usr/bin/python3",
            "-I",
            "-S",
            "-B",
            str(shadow_checkout / "validation" / "v03_check_fit.py"),
            "stage1",
            "--deployment",
            str(tmp_path / "v03-matrix-deployment.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_shadow.returncode == entry.EXIT_ERROR
    assert proc_shadow.stdout == ""
    assert proc_shadow.stderr == f"{entry.PUBLIC_ERR_CHECK_FAILED}\n"
    assert "SHADOWED" not in proc_shadow.stderr

    # Verify prepare_entry_sys_path inside real -I -S -B subprocess with shadow files
    probe_script = tmp_path / "probe_entry.py"
    probe_script.write_text(
        "\n".join(
            [
                "import importlib.util, json, sys",
                f"spec = importlib.util.spec_from_file_location('v03_check_fit_probe', {str(shadow_checkout / 'validation' / 'v03_check_fit.py')!r})",
                "mod = importlib.util.module_from_spec(spec)",
                "spec.loader.exec_module(mod)",
                "sys.modules['__main__'] = mod",
                "checkout, def_path = mod.prepare_entry_sys_path()",
                "assert checkout == " + repr(str(shadow_checkout)),
                "assert list(sys.path) == [*def_path, checkout]",
                "assert not sys.modules['json'].__file__.startswith(checkout)",
                "assert not sys.modules['hashlib'].__file__.startswith(checkout)",
                "assert 'validation.v03_fit_checker' in sys.modules",
                "for forbid in ('numpy', 'virtualgpu', 'validation.v03_approvals', 'validation.v03_artifacts', 'validation.v03_plan'):",
                "    assert forbid not in sys.modules, forbid",
                "print('OK')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proc_probe = subprocess.run(
        ["/usr/bin/python3", "-I", "-S", "-B", str(probe_script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_probe.returncode == 0, proc_probe.stderr
    assert proc_probe.stdout.strip() == "OK"

    # End-to-end real -I -S -B file entry against verified repo, authorizations & deployment
    ctx = _build_end_to_end_temp_repo(tmp_path, raw_entry=True)
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    mat_dep_path: Path = ctx["mat_dep_path"]  # type: ignore[assignment]
    proc_e2e = subprocess.run(
        [
            NO_SYMLINK_PYTHON,
            "-I",
            "-S",
            "-B",
            str(repo / "validation" / "v03_check_fit.py"),
            "stage1",
            "--deployment",
            str(mat_dep_path),
        ],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
        check=False,
    )
    assert proc_e2e.returncode == entry.EXIT_ERROR
    assert proc_e2e.stdout == ""
    assert proc_e2e.stderr == f"{entry.PUBLIC_ERR_CHECK_FAILED}\n"
    assert str(mat_dep_path) not in proc_e2e.stderr

    # Verify full bootstrap succeeds cleanly in real -I -S -B before _run_stage_comparison
    e2e_probe = tmp_path / "e2e_bootstrap_probe.py"
    e2e_probe.write_text(
        "\n".join(
            [
                "import importlib.util, sys",
                f"spec = importlib.util.spec_from_file_location('v03_check_fit_e2e', {str(repo / 'validation' / 'v03_check_fit.py')!r})",
                "mod = importlib.util.module_from_spec(spec)",
                "spec.loader.exec_module(mod)",
                "sys.modules['__main__'] = mod",
                "seen = []",
                "def _hook(sub, ctx):",
                "    seen.append((sub, ctx['checkout'], set(ctx['verified_modules'].keys())))",
                "    return mod.EXIT_PASS",
                "mod._run_stage_comparison = _hook",
                f"rc = mod.main(['stage1', '--deployment', {str(mat_dep_path)!r}])",
                "assert rc == 0, rc",
                f"assert seen == [('stage1', {str(repo)!r}, {{'validation/v03_check_fit.py', 'validation/v03_fit_checker.py'}})], seen",
                "print('BOOTSTRAP_OK')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proc_boot = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", str(e2e_probe)],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
        check=False,
    )
    assert proc_boot.returncode == 0, proc_boot.stderr
    assert proc_boot.stdout.strip() == "BOOTSTRAP_OK"

    # __main__ KeyboardInterrupt exits 130
    kb_probe = tmp_path / "kb_probe.py"
    kb_probe.write_text(
        "\n".join(
            [
                "import importlib.util, sys",
                f"spec = importlib.util.spec_from_file_location('v03_check_fit_mod', {str(entry_file)!r})",
                "mod = importlib.util.module_from_spec(spec)",
                "spec.loader.exec_module(mod)",
                "def _raise_kb(*_a, **_kw): raise KeyboardInterrupt()",
                "mod.prepare_entry_sys_path = _raise_kb",
                "try:",
                "    raise SystemExit(mod.main(['stage1', '--deployment', '/opt/v03/v03-matrix-deployment.json']))",
                "except KeyboardInterrupt:",
                "    raise SystemExit(mod.EXIT_INTERRUPTED) from None",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proc_kb = subprocess.run(
        ["/usr/bin/python3", "-I", "-S", "-B", str(kb_probe)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_kb.returncode == entry.EXIT_INTERRUPTED
    assert proc_kb.stdout == ""
    assert proc_kb.stderr == ""


def _make_synthetic_family_rows(
    family: str,
) -> tuple[
    list[dict[str, object]], list[dict[str, object]], dict[tuple[str, str, str, str], list[str]]
]:
    """Build exact-count, strictly-sorted MatrixRow[], InventoryRow[], and report SHA map."""
    width = entry.FAMILY_FEATURE_WIDTH[family]
    rows: list[dict[str, object]] = []
    inv_rows: list[dict[str, object]] = []
    inv_map: dict[tuple[str, str, str, str], list[str]] = {}
    sources = sorted(s for s, meta in entry.SOURCE_EXPECTED_META.items() if meta[0] == family)
    for src in sources:
        _, dev, spl = entry.SOURCE_EXPECTED_META[src]
        count = entry.SOURCE_EXPECTED_COUNTS[src]
        for i in range(count // 2):
            cid = f"case-{i:04d}"
            cfg = "cfg-0"
            for cache in ("cold", "warm"):
                rows.append(
                    {
                        "source": src,
                        "device": dev,
                        "original_split": spl,
                        "case_id": cid,
                        "config_id": cfg,
                        "cache": cache,
                        "sample_count": 30,
                        "measured_ns": 100.0 + float(i) + (0.5 if cache == "warm" else 0.0),
                        "tile": {
                            "values": [float(c + 1) + 0.001 * i for c in range(width)],
                            "wave_floor_ns": 50.0,
                            "waves": 2,
                            "launch_ns": 1.0,
                        },
                    }
                )
                rshas = [
                    hashlib.sha256(f"{src}:{cid}:{cache}:{s}".encode()).hexdigest()
                    for s in (1, 2, 3)
                ]
                inv_rows.append(
                    {
                        "source": src,
                        "case_id": cid,
                        "config_id": cfg,
                        "cache": cache,
                        "report_sha256": rshas,
                    }
                )
                inv_map[(src, cid, cfg, cache)] = rshas
    rows.sort(key=lambda r: (r["source"], r["case_id"], r["config_id"], r["cache"]))
    inv_rows.sort(key=lambda r: (r["source"], r["case_id"], r["config_id"], r["cache"]))
    return rows, inv_rows, inv_map


def _build_stage1_synthetic_env(tmp_path: Path) -> dict[str, object]:
    """Construct complete verified public/private dirs and Stage 1 producer artifacts."""
    pub_root = tmp_path / "public_out"
    priv_root = tmp_path / "private_ev"
    build_root = tmp_path / "build_in"
    pub_root.mkdir(parents=True)
    priv_root.mkdir(parents=True)
    build_root.mkdir(parents=True)

    pub_id = {"schema": "v03-root-id-v1", "purpose": "public_output", "nonce": "a" * 32}
    priv_id = {"schema": "v03-root-id-v1", "purpose": "private_evidence", "nonce": "b" * 32}
    pub_id_sha = _write_canonical(pub_root / ".v03-root-id.json", pub_id)
    priv_id_sha = _write_canonical(priv_root / ".v03-root-id.json", priv_id)

    wheel_path = build_root / "virtualgpu-0.3.0-cp312-cp312-linux_x86_64.whl"
    wheel_bytes = b"synthetic-wheel-archive-bytes"
    wheel_path.write_bytes(wheel_bytes)
    wheel_sha = hashlib.sha256(wheel_bytes).hexdigest()

    env_exp = {
        "python": {"implementation": "cpython", "version": "3.12.3", "executable_sha256": "1" * 64},
        "git": {"executable": "/usr/bin/git", "sha256": "2" * 64},
        "numpy": {"version": "2.5.5", "wheel_sha256": "3" * 64},
        "libraries": _spec_env_libraries(libm_sha="4" * 64),
        "openblas_version": "0.3.34.237.2",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
        "dependency_wheels": [],
    }
    env_exp_sha = hashlib.sha256(_canon_json(env_exp)).hexdigest()
    env_exp_ref = {"path": "validation/v03-fit-environment.json", "sha256": env_exp_sha}

    identity = {
        "revision": "c" * 40,
        "tag_object": "d" * 40,
        "build": {
            "commit": "c" * 40,
            "dirty": False,
            "result_class": "formal",
            "wheel_sha256": wheel_sha,
        },
        "profiles": {
            "gb10": {
                "path": entry.APPROVED_PROFILES["gb10"][0],
                "sha256": entry.APPROVED_PROFILES["gb10"][1],
            },
            "rtx4070": {
                "path": entry.APPROVED_PROFILES["rtx4070"][0],
                "sha256": entry.APPROVED_PROFILES["rtx4070"][1],
            },
        },
        "registrations": {
            "scope": {
                "path": entry.SCOPE_REGISTRATION_PATH,
                "commit": entry.SCOPE_REGISTRATION_COMMIT,
                "sha256": entry.SCOPE_REGISTRATION_SHA256,
            },
            "execution": {
                "path": entry.EXECUTION_REGISTRATION_PATH,
                "commit": entry.EXECUTION_REGISTRATION_COMMIT,
                "sha256": entry.EXECUTION_REGISTRATION_SHA256,
            },
        },
    }

    br_obj = {
        "identity": identity,
        "environment_expectation": env_exp_ref,
        "python": env_exp["python"],
        "private_build_sha256": "5" * 64,
    }
    br_sha = _write_canonical(pub_root / entry.BUILD_RECEIPT_FILENAME, br_obj)

    dep_sha = "6" * 64
    runtime_exp_sha = "7" * 64
    fit_code_map = {p: "8" * 64 for p in sorted(entry.FIT_REQUIRED_CODE_PATHS)}
    cmp_code_map = {p: "9" * 64 for p in sorted(entry.CHECKER_REQUIRED_CODE_PATHS)}

    matrix_auth = {
        **identity,
        "status": "matrix_approved",
        "timestamp_utc": "2026-12-04T00:00:00.000000+00:00",
        "output_names": entry.STAGE_OUTPUT_NAMES["matrix"],
        "historical_inputs_sha256": entry.HISTORICAL_INPUTS_SHA256,
        "fit_code_sha256": fit_code_map,
        "comparison_code_sha256": cmp_code_map,
        "environment_expectation": env_exp_ref,
        "build_receipt": {"path": entry.BUILD_RECEIPT_FILENAME, "sha256": br_sha},
        "deployment_sha256": dep_sha,
    }
    matrix_auth_sha = hashlib.sha256(_canon_json(matrix_auth)).hexdigest()
    matrix_auth_ref = {
        "path": entry.AUTH_PATHS["matrix"],
        "commit": "f" * 40,
        "sha256": matrix_auth_sha,
    }

    deployment = {
        "stage": "matrix",
        "nonce": "1" * 32,
        "output_root": {"path": str(pub_root), "root_id_sha256": pub_id_sha},
        "private_evidence_root": {"path": str(priv_root), "root_id_sha256": priv_id_sha},
        "checkout": str(tmp_path / "checkout"),
        "input_roots": {
            "historical_inputs": {"path": str(tmp_path / "hist_in")},
            "historical_ir": {"path": str(tmp_path / "hist_ir")},
            "build": {"path": str(build_root)},
        },
        "runtime": {
            "interpreter": "/usr/bin/python3.12",
            "numpy_wheel": str(tmp_path / "numpy.whl"),
            "numpy_root": str(tmp_path / "numpy_root"),
            "formal_wheel": {
                "distribution": "virtualgpu",
                "version": "0.3.0",
                "archive": str(wheel_path),
                "root": str(tmp_path / "formal_root"),
                "modules": [["virtualgpu", "virtualgpu/__init__.py"]],
            },
            "dependency_wheels": [],
            "libraries": {k: str(tmp_path / f"{k}.so") for k in env_exp["libraries"]},
            "standard_library": {"roots": ["/usr/lib/python3.12"]},
            "import_paths": [
                "/usr/lib/python3.12",
                str(tmp_path / "numpy_root"),
                str(tmp_path / "formal_root"),
                str(tmp_path / "checkout"),
            ],
            "expectation": str(tmp_path / "v03-fit-private-runtime.json"),
            "runtime_expectation_sha256": runtime_exp_sha,
        },
    }
    dep_file = tmp_path / "deployments" / "v03-matrix-deployment.json"
    dep_sha = _write_canonical(dep_file, deployment)
    matrix_auth["deployment_sha256"] = dep_sha
    matrix_auth_sha = hashlib.sha256(_canon_json(matrix_auth)).hexdigest()
    matrix_auth_ref = {
        "path": entry.AUTH_PATHS["matrix"],
        "commit": "f" * 40,
        "sha256": matrix_auth_sha,
    }

    env_rec = {
        "stage": "matrix",
        "expectation": env_exp_ref,
        "python": env_exp["python"],
        "numpy": env_exp["numpy"],
        "libraries": {
            k: (v if k == "libm" else v["sha256"]) for k, v in env_exp["libraries"].items()
        },
        "openblas_version": env_exp["openblas_version"],
        "threads": env_exp["threads"],
        "runtime_expectation_sha256": runtime_exp_sha,
        "private_environment_sha256": "a" * 64,
    }
    env_rec_sha = _write_canonical(pub_root / "v03-matrix-environment-receipt.json", env_rec)

    gemm_rows, gemm_inv, gemm_inv_map = _make_synthetic_family_rows("gemm")
    attn_rows, attn_inv, attn_inv_map = _make_synthetic_family_rows("attention")

    matrix_obj = {
        "identity": identity,
        "historical_inputs_sha256": entry.HISTORICAL_INPUTS_SHA256,
        "fit_code_sha256": fit_code_map,
        "environment_receipt": {
            "path": "v03-matrix-environment-receipt.json",
            "sha256": env_rec_sha,
        },
        "families": {"gemm": gemm_rows, "attention": attn_rows},
    }
    inv_obj = {
        "identity": identity,
        "historical_inputs_sha256": entry.HISTORICAL_INPUTS_SHA256,
        "families": {"gemm": gemm_inv, "attention": attn_inv},
    }
    mat_sha = _write_canonical(pub_root / "v03-fit-matrix.json", matrix_obj)
    inv_sha = _write_canonical(pub_root / "v03-fit-row-inventory.json", inv_obj)

    marker_name = f".v03-matrix-{matrix_auth_sha}.started.json"
    marker_obj = {
        "status": "started",
        "stage": "matrix",
        "timestamp_utc": "2026-12-04T00:01:00.000000+00:00",
        "identity": identity,
        "authorization": matrix_auth_ref,
        "deployment_sha256": dep_sha,
    }
    marker_sha = _write_canonical(pub_root / marker_name, marker_obj)

    artifacts = sorted(
        [
            {"path": marker_name, "sha256": marker_sha},
            {"path": "v03-fit-matrix.json", "sha256": mat_sha},
            {"path": "v03-fit-row-inventory.json", "sha256": inv_sha},
            {"path": "v03-matrix-environment-receipt.json", "sha256": env_rec_sha},
        ],
        key=lambda x: x["path"],
    )
    run_obj = {
        "status": "complete",
        "stage": "matrix",
        "timestamp_utc": "2026-12-04T00:02:00.000000+00:00",
        "identity": identity,
        "authorization": matrix_auth_ref,
        "deployment_sha256": dep_sha,
        "artifacts": artifacts,
    }
    _write_canonical(pub_root / "v03-matrix-run.json", run_obj)

    checker_env = {
        "python": {
            "path": "/usr/bin/python3.12",
            "implementation": "cpython",
            "version": "3.12.3",
            "sha256": "1" * 64,
        },
        "libm": {"path": "/lib/x86_64-linux-gnu/libm.so.6", "sha256": "4" * 64},
        "architecture": "x86_64",
    }

    verified_dep, pub_dir, priv_dir = entry.load_verified_checker_deployment(
        str(dep_file),
        expected_stage="matrix",
        expected_deployment_sha256=dep_sha,
        expected_checkout=str(tmp_path / "checkout"),
    )
    ctx = {
        "checkout": str(tmp_path / "checkout"),
        "main_pin": "f" * 40,
        "head_commit": "c" * 40,
        "tag_commit": "c" * 40,
        "git_pin": env_exp["git"],
        "env_expectation": env_exp,
        "authorizations": {"matrix": (matrix_auth, matrix_auth_ref)},
        "deployment": verified_dep,
        "public_dir": pub_dir,
        "private_dir": priv_dir,
        "checker_environment": checker_env,
        "default_sys_path": ["/usr/lib/python3.12"],
        "stdlib_roots": ["/usr/lib/python3.12"],
        "checker_sys_path": ["/usr/lib/python3.12", str(tmp_path / "checkout")],
        "tag_blobs": {},
        "verified_modules": cmp_code_map,
    }
    reference_data = {
        "families": {
            "gemm": copy.deepcopy(gemm_rows),
            "attention": copy.deepcopy(attn_rows),
        },
        "inventory_sha256": {
            "gemm": dict(gemm_inv_map),
            "attention": dict(attn_inv_map),
        },
    }
    return {
        "ctx": ctx,
        "pub_root": pub_root,
        "priv_root": priv_root,
        "reference_data": reference_data,
        "matrix_obj": matrix_obj,
        "inv_obj": inv_obj,
        "env_rec": env_rec,
        "env_exp": env_exp,
        "matrix_auth": matrix_auth,
        "matrix_auth_ref": matrix_auth_ref,
        "deployment": deployment,
    }


def test_p2_c2_stage1_pass_fail_coverage_and_write_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. Full PASS path + write-once non-overwrite
    env1 = _build_stage1_synthetic_env(tmp_path / "pass_case")
    ctx1 = env1["ctx"]  # type: ignore[assignment]
    monkeypatch.setattr(entry, "_recheck_checker_runtime_after", lambda c: c["checker_environment"])
    monkeypatch.setattr(
        entry, "build_independent_historical_reference", lambda _c: env1["reference_data"]
    )
    try:
        rc = entry.evaluate_and_publish_stage1(ctx1)
        assert rc == entry.EXIT_PASS

        priv_file = env1["priv_root"] / entry.STAGE1_PRIVATE_ENV_FILENAME  # type: ignore[operator]
        pub_file = env1["pub_root"] / entry.STAGE1_RECEIPT_FILENAME  # type: ignore[operator]
        assert priv_file.is_file() and pub_file.is_file()
        priv_obj = json.loads(priv_file.read_text(encoding="utf-8"))
        pub_obj = json.loads(pub_file.read_text(encoding="utf-8"))
        assert priv_obj["stage"] == "stage1"
        assert priv_obj["before"] == priv_obj["after"] == ctx1["checker_environment"]
        assert pub_obj["status"] == "PASS"
        assert pub_obj["stage"] == 1
        assert (
            pub_obj["private_environment_sha256"]
            == hashlib.sha256(priv_file.read_bytes()).hexdigest()
        )
        assert pub_obj["families"]["gemm"]["checked_rows"] == 3612
        assert pub_obj["families"]["attention"]["checked_rows"] == 1128
        assert entry.validate_stage1_receipt(pub_obj) == pub_obj

        # Write-once: re-running refuses to overwrite existing private/public outputs
        with pytest.raises(entry.CheckError, match="already exists"):
            entry.evaluate_and_publish_stage1(ctx1)
    finally:
        ctx1["private_dir"].close()
        ctx1["public_dir"].close()

    # 2. FAIL path: Class A bit-level value diff (-0.0 vs +0.0 and >20 uncapped failures) + coverage FAIL
    env2 = _build_stage1_synthetic_env(tmp_path / "fail_case")
    ctx2 = env2["ctx"]  # type: ignore[assignment]
    ref2 = env2["reference_data"]  # type: ignore[assignment]
    # Mutate gemm row 0 key in reference -> triggers Stage 1 coverage FAIL on gemm only
    ref2["families"]["gemm"][0]["case_id"] = "case-different"
    # Mutate 25 attention rows -> verifies >20 uncapped Class A failures + signed-zero bit diff
    for i in range(25):
        ref2["families"]["attention"][i]["tile"]["launch_ns"] = -0.0 if i == 0 else 2.0
    ref2["families"]["attention"][0]["tile"]["launch_ns"] = -0.0
    env2["matrix_obj"]["families"]["attention"][0]["tile"]["launch_ns"] = 0.0
    # Re-write matrix & run artifacts to keep SHA binding valid for signed-zero test
    # (Instead, flip ref2 to 0.0 vs -0.0 on a fresh row where official has 1.0 -> flip measured_ns)
    ref2["families"]["attention"][0]["measured_ns"] = 999.0
    monkeypatch.setattr(entry, "build_independent_historical_reference", lambda _c: ref2)
    try:
        rc2 = entry.evaluate_and_publish_stage1(ctx2)
        assert rc2 == entry.EXIT_FAIL
        pub_obj2 = json.loads(
            (env2["pub_root"] / entry.STAGE1_RECEIPT_FILENAME).read_text(encoding="utf-8")  # type: ignore[operator]
        )
        assert pub_obj2["status"] == "FAIL"
        assert pub_obj2["families"]["gemm"] == {
            "pass": False,
            "checked_rows": 3612,
            "failures": [{"rule": "coverage", "row_index": None, "field": None}],
        }
        assert pub_obj2["families"]["attention"]["pass"] is False
        assert len(pub_obj2["families"]["attention"]["failures"]) >= 25
        assert entry.validate_stage1_receipt(pub_obj2) == pub_obj2
    finally:
        ctx2["private_dir"].close()
        ctx2["public_dir"].close()

    # 3. Commander ruling 4b: row_inventory report_sha256 mismatch is an input gate (no receipt)
    env3 = _build_stage1_synthetic_env(tmp_path / "inv_gate")
    ctx3 = env3["ctx"]  # type: ignore[assignment]
    ref3 = env3["reference_data"]  # type: ignore[assignment]
    first_key = next(iter(ref3["inventory_sha256"]["gemm"]))
    ref3["inventory_sha256"]["gemm"][first_key] = ["0" * 64, "1" * 64, "2" * 64]
    monkeypatch.setattr(entry, "build_independent_historical_reference", lambda _c: ref3)
    try:
        with pytest.raises(entry.CheckError, match="report_sha256 mismatch"):
            entry.evaluate_and_publish_stage1(ctx3)
        assert not (env3["priv_root"] / entry.STAGE1_PRIVATE_ENV_FILENAME).exists()  # type: ignore[operator]
        assert not (env3["pub_root"] / entry.STAGE1_RECEIPT_FILENAME).exists()  # type: ignore[operator]
    finally:
        ctx3["private_dir"].close()
        ctx3["public_dir"].close()


def test_p2_c2_input_gates_and_historical_primitives(tmp_path: Path):
    # 1. Build receipt & producer environment & run index negative gates
    env = _build_stage1_synthetic_env(tmp_path / "gates")
    ctx = env["ctx"]  # type: ignore[assignment]
    try:
        # Wheel outside build root rejected
        bad_dep = copy.deepcopy(env["deployment"])
        bad_dep["runtime"]["formal_wheel"]["archive"] = str(tmp_path / "outside.whl")
        with pytest.raises(entry.CheckError, match="inside input_roots.build"):
            entry.verify_build_receipt(
                ctx["public_dir"],
                matrix_auth=env["matrix_auth"],
                env_expectation=env["env_exp"],
                deployment=bad_dep,
            )

        # Producer environment receipt wrong library SHA rejected
        bad_env_rec = copy.deepcopy(env["env_rec"])
        bad_env_rec["libraries"]["libm"] = "0" * 64
        with pytest.raises(entry.CheckError, match="libraries.libm"):
            entry.validate_producer_environment_receipt(
                bad_env_rec,
                expected_stage="matrix",
                matrix_auth=env["matrix_auth"],
                env_expectation=env["env_exp"],
                deployment=env["deployment"],
            )

        # Matrix with target field rejected at input gate
        bad_mat = copy.deepcopy(env["matrix_obj"])
        bad_mat["families"]["gemm"][0]["target"] = 1.0
        with pytest.raises(entry.CheckError, match="object keys do not match exact schema"):
            entry.validate_official_matrix_and_inventory(
                bad_mat,
                env["inv_obj"],
                matrix_auth=env["matrix_auth"],
                expected_env_receipt_ref=env["matrix_obj"]["environment_receipt"],
            )

        # Inventory with extra device field rejected at input gate
        bad_inv = copy.deepcopy(env["inv_obj"])
        bad_inv["families"]["gemm"][0]["device"] = "gb10"
        with pytest.raises(entry.CheckError, match="object keys do not match exact schema"):
            entry.validate_official_matrix_and_inventory(
                env["matrix_obj"],
                bad_inv,
                matrix_auth=env["matrix_auth"],
                expected_env_receipt_ref=env["matrix_obj"]["environment_receipt"],
            )

        # Out-of-order matrix rows rejected
        bad_order = copy.deepcopy(env["matrix_obj"])
        bad_order["families"]["attention"][0], bad_order["families"]["attention"][1] = (
            bad_order["families"]["attention"][1],
            bad_order["families"]["attention"][0],
        )
        with pytest.raises(entry.CheckError, match="strictly increasing"):
            entry.validate_official_matrix_and_inventory(
                bad_order,
                env["inv_obj"],
                matrix_auth=env["matrix_auth"],
                expected_env_receipt_ref=env["matrix_obj"]["environment_receipt"],
            )
    finally:
        ctx["private_dir"].close()
        ctx["public_dir"].close()

    # 2. K05 Phase 2 UUID order-independent rule
    entry.check_k05_phase2_uuids(["GPU-1", "GPU-1", "GPU-1"])
    entry.check_k05_phase2_uuids(["", None, ""])
    for bad_uuids in ([], ["", "GPU-1"], ["GPU-1", ""], ["GPU-1", "GPU-2"]):
        with pytest.raises(entry.CheckError):
            entry.check_k05_phase2_uuids(bad_uuids)

    # 3. DECISIONS-21 §1 attention launch_failed reconciliation
    cfgs = {f"cfg-{i}" for i in range(45)}
    sess = [
        {c: {"status": "launch_failed" if i < 40 else "ok"} for i, c in enumerate(sorted(cfgs))}
        for _ in range(3)
    ]
    elig, excl = entry.reconcile_attention_launch_failed(sess, expected_configs=cfgs)
    assert len(elig) == 5 and len(excl) == 40
    # Inconsistent status across sessions rejected
    sess_bad = copy.deepcopy(sess)
    sess_bad[1]["cfg-0"] = {"status": "ok"}
    with pytest.raises(entry.CheckError, match="inconsistent status"):
        entry.reconcile_attention_launch_failed(sess_bad, expected_configs=cfgs)
    # Wrong excluded count rejected
    sess_39 = copy.deepcopy(sess)
    for s in sess_39:
        s["cfg-0"] = {"status": "ok"}
    with pytest.raises(entry.CheckError, match="expected 40 launch_failed"):
        entry.reconcile_attention_launch_failed(sess_39, expected_configs=cfgs)

    # 4. R05 artifact / TTGIR / MMA match
    ir_obj = {
        "metadata": {
            "toolchain": {
                "artifact_hash_version": "2",
                "ptx_sha256": "a" * 64,
                "ttgir_sha256": "b" * 64,
                "compiler": "triton",
                "compiler_version": "3.9.0",
                "assembler": "ptxas",
                "assembler_version": "12.8",
                "target_sm_compiled": "sm_89",
            },
            "config": {"enable_fp_fusion": True, "ptx_options": None},
        },
        "resources": {"registers_per_thread": 64, "static_smem_bytes": 4096},
        "launch": {"grid": [16, 1, 1], "dynamic_smem_bytes": 1024},
        "body": {"pipeline_loop": {"ops": [{"kind": "mma", "inst_mnk": [16, 8, 16]}]}},
    }
    jit_obj = {
        "status": "ok",
        "artifact_hash_version": "2",
        "ptx_sha256": "a" * 64,
        "ttgir_sha256": "b" * 64,
        "grid": [16],
        "registers_per_thread": 64,
        "shared_bytes": 5120,
        "compiler": "triton",
        "compiler_version": "3.9.0",
        "assembler": "ptxas",
        "assembler_version": "12.8",
        "target_sm_compiled": "sm_89",
        "enable_fp_fusion": True,
        "ptx_options": None,
        "disable_ptxas_opt": False,
        "mma_shapes": ["16x8x16"],
    }
    assert entry.check_r05_artifact_match(jit_obj, ir_obj) == (["16x8x16"], 64, 5120)
    bad_jit = dict(jit_obj, ttgir_sha256="c" * 64)
    with pytest.raises(entry.CheckError, match="ttgir_sha256"):
        entry.check_r05_artifact_match(bad_jit, ir_obj)
    bad_jit2 = dict(jit_obj, mma_shapes=["16x8x8"])
    with pytest.raises(entry.CheckError, match="mma_shapes"):
        entry.check_r05_artifact_match(bad_jit2, ir_obj)

    # 5. OLD-INDEX-SCHEMA.md exact-key parser
    old_idx = {
        "features_sha256": "1" * 64,
        "profile_sha256": {
            "rtx4070": entry.HISTORICAL_OLD_PROFILE_SHAS["profiles/rtx4070.json"],
            "gb10": entry.HISTORICAL_OLD_PROFILE_SHAS["profiles/gb10.json"],
        },
        "historical_file_sha256": {"results/m2/a.json": "4" * 64},
        "rows": [
            {
                "source": "rtx4070-m2-development",
                "device": "rtx4070",
                "original_split": "development",
                "case_id": "c1",
                "config_id": "cfg1",
                "cache": "warm",
                "split": "development",
                "sample_count": 30,
                "measured_ns": 10,
                "tile": {
                    "values": [0.0] * 13,
                    "wave_floor_ns": 5.0,
                    "waves": 1,
                    "launch_ns": 1.0,
                },
            }
        ],
    }
    parsed_old = entry.parse_old_training_index(
        (json.dumps(old_idx, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"),
        family="gemm",
    )
    assert len(parsed_old["rows"]) == 1
    bad_old = copy.deepcopy(old_idx)
    bad_old["extra"] = 1
    with pytest.raises(entry.CheckError, match="object keys do not match exact schema"):
        entry.parse_old_training_index(
            (json.dumps(bad_old, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"),
            family="gemm",
        )

    # 6. Class A signed-zero bit-level diff and isolated device/original_split/sample_count checks
    o_row = {
        "source": "gb10-v02-gemm",
        "device": "gb10",
        "original_split": "holdout",
        "case_id": "c0",
        "config_id": "k0",
        "cache": "warm",
        "sample_count": 30,
        "measured_ns": 10.0,
        "tile": {"values": [0.0] * 13, "wave_floor_ns": 5.0, "waves": 1, "launch_ns": 0.0},
    }
    r_row = copy.deepcopy(o_row)
    r_row["device"] = "rtx4070"
    r_row["original_split"] = "development"
    r_row["sample_count"] = 29
    r_row["tile"]["launch_ns"] = -0.0
    r_row["tile"]["values"][0] = -0.0
    diffs = entry._compare_class_a_pair(o_row, r_row, row_index=0, width=13, compare_target=False)
    diff_fields = {d["field"] for d in diffs}
    assert diff_fields == {
        "device",
        "original_split",
        "sample_count",
        "tile.launch_ns",
        "tile.values[0]",
    }


def _make_stage2_synthetic_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mutate_bundle=None,
) -> dict[str, object]:
    """Build Stage 1 PASS + Stage 2 producer artifacts (fit run, env receipt, fit bundle)."""
    s1 = _build_stage1_synthetic_env(tmp_path)
    ctx1 = s1["ctx"]  # type: ignore[assignment]
    pub_root: Path = s1["pub_root"]  # type: ignore[assignment]
    ref_data = s1["reference_data"]  # type: ignore[assignment]

    # Create a full-rank, well-conditioned synthetic feature set for both families so Decimal Cholesky solves cleanly
    for fam in ("gemm", "attention"):
        width = entry.FAMILY_FEATURE_WIDTH[fam]
        for idx, row in enumerate(s1["matrix_obj"]["families"][fam]):
            vals = [
                float(((idx + 1) * (c + 3) + (idx // (c + 2)) * 7) % 19) + 0.1 * c
                for c in range(width)
            ]
            row["tile"]["values"] = vals
            ref_data["families"][fam][idx]["tile"]["values"] = list(vals)
    # Re-write matrix & matrix_run after updating features so SHA bindings match
    mat_sha = _write_canonical(pub_root / "v03-fit-matrix.json", s1["matrix_obj"])
    inv_sha = hashlib.sha256((pub_root / "v03-fit-row-inventory.json").read_bytes()).hexdigest()
    mat_env_sha = hashlib.sha256(
        (pub_root / "v03-matrix-environment-receipt.json").read_bytes()
    ).hexdigest()
    mat_auth_sha = s1["matrix_auth_ref"]["sha256"]
    marker_name = f".v03-matrix-{mat_auth_sha}.started.json"
    marker_sha = hashlib.sha256((pub_root / marker_name).read_bytes()).hexdigest()
    run_obj = {
        "status": "complete",
        "stage": "matrix",
        "timestamp_utc": "2026-12-04T00:02:00.000000+00:00",
        "identity": entry.extract_identity_from_auth(s1["matrix_auth"]),
        "authorization": s1["matrix_auth_ref"],
        "deployment_sha256": s1["matrix_auth"]["deployment_sha256"],
        "artifacts": sorted(
            [
                {"path": marker_name, "sha256": marker_sha},
                {"path": "v03-fit-matrix.json", "sha256": mat_sha},
                {"path": "v03-fit-row-inventory.json", "sha256": inv_sha},
                {"path": "v03-matrix-environment-receipt.json", "sha256": mat_env_sha},
            ],
            key=lambda x: x["path"],
        ),
    }
    matrix_run_sha = _write_canonical(pub_root / "v03-matrix-run.json", run_obj)

    # Publish Stage 1 PASS receipt
    monkeypatch.setattr(entry, "_recheck_checker_runtime_after", lambda c: c["checker_environment"])
    monkeypatch.setattr(entry, "build_independent_historical_reference", lambda _c: ref_data)
    rc1 = entry.evaluate_and_publish_stage1(ctx1)
    assert rc1 == entry.EXIT_PASS
    s1_sha = hashlib.sha256((pub_root / entry.STAGE1_RECEIPT_FILENAME).read_bytes()).hexdigest()

    # Build exact reference targets & coefficients for both families
    fits_section: dict[str, object] = {}
    for fam in ("gemm", "attention"):
        ref_rows_t = copy.deepcopy(ref_data["families"][fam])
        targets = []
        for r in ref_rows_t:
            t = checker.compute_target(r["measured_ns"], r["tile"])
            r["target"] = t
            targets.append(t)
        rf = checker.solve_reference_decimal(ref_rows_t)
        dref = rf["_dec"]
        fits_section[fam] = {
            "target": targets,
            "coefficients": {
                "center": [float(x) for x in dref["center"]],
                "scale": [float(x) for x in dref["scale"]],
                "weights": [float(x) for x in dref["weights"]],
                "intercept": float(dref["intercept"]),
            },
        }

    fit_priv_root = tmp_path / "fit_private_ev"
    fit_priv_root.mkdir(parents=True)
    fit_priv_id = {"schema": "v03-root-id-v1", "purpose": "private_evidence", "nonce": "c" * 32}
    fit_priv_id_sha = _write_canonical(fit_priv_root / ".v03-root-id.json", fit_priv_id)
    fit_dep = copy.deepcopy(s1["deployment"])
    fit_dep["stage"] = "fit"
    fit_dep["private_evidence_root"] = {
        "path": str(fit_priv_root),
        "root_id_sha256": fit_priv_id_sha,
    }
    fit_dep_file = tmp_path / "deployments" / "v03-fit-deployment.json"
    fit_dep_sha = _write_canonical(fit_dep_file, fit_dep)

    identity = entry.extract_identity_from_auth(s1["matrix_auth"])
    fit_auth = {
        **identity,
        "status": "fit_approved",
        "timestamp_utc": "2026-12-04T01:00:00.000000+00:00",
        "output_names": entry.STAGE_OUTPUT_NAMES["fit"],
        "matrix_run": {"path": "v03-matrix-run.json", "sha256": matrix_run_sha},
        "matrix": {"path": "v03-fit-matrix.json", "sha256": mat_sha},
        "row_inventory": {"path": "v03-fit-row-inventory.json", "sha256": inv_sha},
        "stage1_receipt": {"path": entry.STAGE1_RECEIPT_FILENAME, "sha256": s1_sha},
        "deployment_sha256": fit_dep_sha,
    }
    fit_auth_sha = hashlib.sha256(_canon_json(fit_auth)).hexdigest()
    fit_auth_ref = {
        "path": entry.AUTH_PATHS["fit"],
        "commit": "e" * 40,
        "sha256": fit_auth_sha,
    }

    fit_env_rec = copy.deepcopy(s1["env_rec"])
    fit_env_rec["stage"] = "fit"
    fit_env_sha = _write_canonical(pub_root / entry.FIT_ENV_RECEIPT_FILENAME, fit_env_rec)

    sources_summary = {
        src: {
            "family": meta[0],
            "device": meta[1],
            "original_split": meta[2],
            "rows": entry.SOURCE_EXPECTED_COUNTS[src],
        }
        for src, meta in entry.SOURCE_EXPECTED_META.items()
    }
    bundle_obj = {
        "identity": identity,
        "historical_inputs_sha256": entry.HISTORICAL_INPUTS_SHA256,
        "fit_code_sha256": s1["matrix_auth"]["fit_code_sha256"],
        "matrix": fit_auth["matrix"],
        "row_inventory": fit_auth["row_inventory"],
        "environment_receipt": {"path": entry.FIT_ENV_RECEIPT_FILENAME, "sha256": fit_env_sha},
        "build_receipt": s1["matrix_auth"]["build_receipt"],
        "sources": sources_summary,
        "settings": {
            "target": entry.BUNDLE_TARGET_FORMULA,
            "normalization": entry.BUNDLE_NORMALIZATION,
            "ridge_penalty": entry.BUNDLE_RIDGE_PENALTY,
        },
        "fits": fits_section,
    }
    if mutate_bundle is not None:
        mutate_bundle(bundle_obj)
    bundle_sha = _write_canonical(pub_root / entry.FIT_BUNDLE_FILENAME, bundle_obj)

    fit_marker_name = f".v03-fit-{fit_auth_sha}.started.json"
    fit_marker_obj = {
        "status": "started",
        "stage": "fit",
        "timestamp_utc": "2026-12-04T01:01:00.000000+00:00",
        "identity": identity,
        "authorization": fit_auth_ref,
        "deployment_sha256": fit_dep_sha,
    }
    fit_marker_sha = _write_canonical(pub_root / fit_marker_name, fit_marker_obj)

    fit_run_obj = {
        "status": "complete",
        "stage": "fit",
        "timestamp_utc": "2026-12-04T01:02:00.000000+00:00",
        "identity": identity,
        "authorization": fit_auth_ref,
        "deployment_sha256": fit_dep_sha,
        "artifacts": sorted(
            [
                {"path": fit_marker_name, "sha256": fit_marker_sha},
                {"path": entry.FIT_BUNDLE_FILENAME, "sha256": bundle_sha},
                {"path": entry.FIT_ENV_RECEIPT_FILENAME, "sha256": fit_env_sha},
            ],
            key=lambda x: x["path"],
        ),
    }
    _write_canonical(pub_root / "v03-fit-run.json", fit_run_obj)

    ctx1["private_dir"].close()
    ctx1["public_dir"].close()
    verified_fit_dep, fit_pub_dir, fit_priv_dir = entry.load_verified_checker_deployment(
        str(fit_dep_file),
        expected_stage="fit",
        expected_deployment_sha256=fit_dep_sha,
        expected_checkout=str(tmp_path / "checkout"),
    )
    ctx2 = dict(ctx1)
    ctx2["authorizations"] = {
        "matrix": (s1["matrix_auth"], s1["matrix_auth_ref"]),
        "fit": (fit_auth, fit_auth_ref),
    }
    ctx2["deployment"] = verified_fit_dep
    ctx2["public_dir"] = fit_pub_dir
    ctx2["private_dir"] = fit_priv_dir
    return {
        "ctx": ctx2,
        "pub_root": pub_root,
        "fit_priv_root": fit_priv_root,
        "reference_data": ref_data,
        "bundle_obj": bundle_obj,
        "fit_auth": fit_auth,
        "matrix_auth": s1["matrix_auth"],
        "fit_env_ref": {"path": entry.FIT_ENV_RECEIPT_FILENAME, "sha256": fit_env_sha},
    }


def test_p2_c3_stage2_pass_fail_arithmetic_and_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. Stage 2 PASS + write-once
    env_pass = _make_stage2_synthetic_env(tmp_path / "s2_pass", monkeypatch)
    ctx = env_pass["ctx"]  # type: ignore[assignment]
    monkeypatch.setattr(
        entry, "build_independent_historical_reference", lambda _c: env_pass["reference_data"]
    )
    try:
        rc = entry.evaluate_and_publish_stage2(ctx)
        assert rc == entry.EXIT_PASS
        priv_f = env_pass["fit_priv_root"] / entry.STAGE2_PRIVATE_ENV_FILENAME  # type: ignore[operator]
        pub_f = env_pass["pub_root"] / entry.STAGE2_RECEIPT_FILENAME  # type: ignore[operator]
        assert priv_f.is_file() and pub_f.is_file()
        pub_obj = json.loads(pub_f.read_text(encoding="utf-8"))
        assert pub_obj["status"] == "PASS"
        assert pub_obj["stage"] == 2
        assert (
            pub_obj["private_environment_sha256"] == hashlib.sha256(priv_f.read_bytes()).hexdigest()
        )
        assert entry.validate_stage2_receipt(pub_obj) == pub_obj

        # Write-once non-overwrite
        with pytest.raises(entry.CheckError, match="already exists"):
            entry.evaluate_and_publish_stage2(ctx)
    finally:
        ctx["private_dir"].close()
        ctx["public_dir"].close()

    # 2. Stage 2 FAIL: target diff + B_a/B_b/B_c/B_d/B_e + arithmetic overflow -> maxima.e=None, e_worst_row=None
    def _mutate_fail(b: dict[str, object]) -> None:
        gemm = b["fits"]["gemm"]  # type: ignore[index]
        gemm["target"][0] = gemm["target"][0] + 0.5
        gemm["coefficients"]["center"][0] += 1.0
        gemm["coefficients"]["scale"][0] *= 2.0
        gemm["coefficients"]["intercept"] += 0.5
        gemm["coefficients"]["weights"][0] += 0.5
        # Overflow attention predict_ns_f64 -> triggers arithmetic failure with maxima.e = None
        attn = b["fits"]["attention"]  # type: ignore[index]
        attn["coefficients"]["intercept"] = 1000.0

    env_fail = _make_stage2_synthetic_env(
        tmp_path / "s2_fail", monkeypatch, mutate_bundle=_mutate_fail
    )
    ctx_f = env_fail["ctx"]  # type: ignore[assignment]
    monkeypatch.setattr(
        entry, "build_independent_historical_reference", lambda _c: env_fail["reference_data"]
    )
    try:
        rc_f = entry.evaluate_and_publish_stage2(ctx_f)
        assert rc_f == entry.EXIT_FAIL
        pub_f = json.loads(
            (env_fail["pub_root"] / entry.STAGE2_RECEIPT_FILENAME).read_text(encoding="utf-8")  # type: ignore[operator]
        )
        assert pub_f["status"] == "FAIL"
        g_res = pub_f["families"]["gemm"]
        assert g_res["class_a"]["pass"] is False
        assert any(
            f["rule"] == "target" and f["row_index"] == 0 for f in g_res["class_a"]["failures"]
        )
        g_b_rules = {f["rule"] for f in g_res["class_b"]["failures"]}
        assert {"B_a", "B_b", "B_c", "B_d", "B_e"}.issubset(g_b_rules)
        a_res = pub_f["families"]["attention"]
        assert a_res["class_b"]["maxima"]["e"] is None
        assert a_res["class_b"]["e_worst_row"] is None
        assert any(f["rule"] == "arithmetic" for f in a_res["class_b"]["failures"])
        assert entry.validate_stage2_receipt(pub_f) == pub_f
    finally:
        ctx_f["private_dir"].close()
        ctx_f["public_dir"].close()

    # 3. Stage 2 input gates: key mismatch, nonpositive scale, non-PASS stage1 receipt -> no receipt
    env_gate = _make_stage2_synthetic_env(tmp_path / "s2_gate", monkeypatch)
    ctx_g = env_gate["ctx"]  # type: ignore[assignment]
    try:
        bad_bundle = copy.deepcopy(env_gate["bundle_obj"])
        bad_bundle["fits"]["gemm"]["coefficients"]["scale"][0] = 0.0
        with pytest.raises(entry.CheckError, match="strictly positive"):
            entry.validate_fit_bundle(
                bad_bundle,
                matrix_auth=env_gate["matrix_auth"],
                fit_auth=env_gate["fit_auth"],
                fit_env_receipt_ref=env_gate["fit_env_ref"],
            )

        bad_ref = copy.deepcopy(env_gate["reference_data"])
        bad_ref["families"]["gemm"][0]["case_id"] = "mismatch-key"
        monkeypatch.setattr(entry, "build_independent_historical_reference", lambda _c: bad_ref)
        with pytest.raises(entry.CheckError, match="keys disagree at input gate"):
            entry.evaluate_and_publish_stage2(ctx_g)
        assert not (env_gate["fit_priv_root"] / entry.STAGE2_PRIVATE_ENV_FILENAME).exists()  # type: ignore[operator]
        assert not (env_gate["pub_root"] / entry.STAGE2_RECEIPT_FILENAME).exists()  # type: ignore[operator]
    finally:
        ctx_g["private_dir"].close()
        ctx_g["public_dir"].close()


def test_p2_c4_private_failure_evidence_and_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    pub_root = tmp_path / "pub"
    priv_root = tmp_path / "priv"
    pub_root.mkdir()
    priv_root.mkdir()
    pub_id_sha = _write_canonical(
        pub_root / ".v03-root-id.json",
        {"schema": "v03-root-id-v1", "purpose": "public_output", "nonce": "a" * 32},
    )
    priv_id_sha = _write_canonical(
        priv_root / ".v03-root-id.json",
        {"schema": "v03-root-id-v1", "purpose": "private_evidence", "nonce": "b" * 32},
    )

    # 1. Failure BEFORE verified deployment: nothing written anywhere, fixed terminal error only
    monkeypatch.setattr(
        entry, "prepare_entry_sys_path", lambda: ("/tmp/co", ["/usr/lib/python3.12"])
    )
    monkeypatch.setattr(
        entry,
        "bootstrap_checker_context",
        lambda **_kw: (_ for _ in ()).throw(entry.CheckError("secret /preauth/path failure")),
    )
    rc_pre = entry.main(["stage1", "--deployment", "/opt/v03/v03-matrix-deployment.json"])
    cap_pre = capsys.readouterr()
    assert rc_pre == entry.EXIT_ERROR
    assert cap_pre.out == ""
    assert cap_pre.err == f"{entry.PUBLIC_ERR_CHECK_FAILED}\n"
    assert "/preauth/path" not in cap_pre.err
    assert not (priv_root / "v03-fit-stage1-failure.json").exists()
    assert not (pub_root / "v03-fit-stage1-failure.json").exists()

    # 2. Failure AFTER verified deployment: writes canonical failure JSON once in private_dir only
    def _open_dirs():
        return {
            "public_dir": entry.VerifiedDirectory(
                str(pub_root), expected_purpose="public_output", expected_root_id_sha256=pub_id_sha
            ),
            "private_dir": entry.VerifiedDirectory(
                str(priv_root),
                expected_purpose="private_evidence",
                expected_root_id_sha256=priv_id_sha,
            ),
        }

    def _chained_boom(_sub, _ctx):
        try:
            raise ValueError("root-cause /secret/private/detail")
        except ValueError as inner:
            raise entry.CheckError("outer-wrapper failure") from inner

    monkeypatch.setattr(entry, "bootstrap_checker_context", lambda **_kw: _open_dirs())
    monkeypatch.setattr(entry, "_run_stage_comparison", _chained_boom)

    rc_s1 = entry.main(["stage1", "--deployment", "/opt/v03/v03-matrix-deployment.json"])
    cap_s1 = capsys.readouterr()
    assert rc_s1 == entry.EXIT_ERROR
    assert cap_s1.out == ""
    assert cap_s1.err == f"{entry.PUBLIC_ERR_CHECK_FAILED}\n"
    assert "/secret/private/detail" not in cap_s1.err

    f1 = priv_root / "v03-fit-stage1-failure.json"
    assert f1.is_file()
    assert not (pub_root / "v03-fit-stage1-failure.json").exists()
    raw1 = f1.read_bytes()
    obj1, _ = entry.parse_strict_json_bytes(raw1, role="s1_fail", require_canonical=True)
    assert set(obj1.keys()) == {"stage", "public_reason", "exception"}
    assert obj1["stage"] == "stage1"
    assert obj1["public_reason"] == entry.PUBLIC_ERR_CHECK_FAILED
    exc_text = "".join(obj1["exception"])
    assert "root-cause /secret/private/detail" in exc_text
    assert "outer-wrapper failure" in exc_text

    # 3. Write-once: second failure does NOT overwrite existing failure file or change terminal output
    monkeypatch.setattr(
        entry,
        "_run_stage_comparison",
        lambda _sub, _ctx: (_ for _ in ()).throw(RuntimeError("second-different-error")),
    )
    rc_s1_again = entry.main(["stage1", "--deployment", "/opt/v03/v03-matrix-deployment.json"])
    cap_s1_again = capsys.readouterr()
    assert rc_s1_again == entry.EXIT_ERROR
    assert cap_s1_again.err == f"{entry.PUBLIC_ERR_CHECK_FAILED}\n"
    assert f1.read_bytes() == raw1

    # 4. Stage 2 failure filename & DECISIONS-39 §2: KeyboardInterrupt after verified deployment
    #    tries once to record failure evidence and still re-raises KeyboardInterrupt
    monkeypatch.setattr(
        entry,
        "_run_stage_comparison",
        lambda _sub, _ctx: (_ for _ in ()).throw(KeyboardInterrupt("s2-kb-after-auth")),
    )
    with pytest.raises(KeyboardInterrupt, match="s2-kb-after-auth"):
        entry.main(["stage2", "--deployment", "/opt/v03/v03-fit-deployment.json"])
    f2 = priv_root / "v03-fit-stage2-failure.json"
    assert f2.is_file()
    raw2 = f2.read_bytes()
    obj2 = json.loads(raw2.decode("utf-8"))
    assert obj2["stage"] == "stage2"
    assert "KeyboardInterrupt: s2-kb-after-auth" in "".join(obj2["exception"])

    # Subsequent failure does not overwrite the recorded stage2 failure evidence
    monkeypatch.setattr(entry, "_run_stage_comparison", _chained_boom)
    rc_s2 = entry.main(["stage2", "--deployment", "/opt/v03/v03-fit-deployment.json"])
    assert rc_s2 == entry.EXIT_ERROR
    assert f2.read_bytes() == raw2


def test_p2_c5_checker_closure_scanner_and_launch_registry(tmp_path: Path):
    # 1. Real checker roots pass with exact two-file closure and both registered Popen sites
    real_closure = entry.scan_checker_closure(str(REPO_ROOT))
    assert list(real_closure.keys()) == [
        "validation/v03_check_fit.py",
        "validation/v03_fit_checker.py",
    ]
    assert (
        entry.scan_checker_closure(str(REPO_ROOT), expected_file_shas=real_closure) == real_closure
    )

    # Missing or mismatched expected_file_shas rejected
    with pytest.raises(entry.CheckError, match="SHA-256 mismatch or unexpected file"):
        entry.scan_checker_closure(
            str(REPO_ROOT),
            expected_file_shas={
                "validation/v03_check_fit.py": real_closure["validation/v03_check_fit.py"]
            },
        )
    with pytest.raises(entry.CheckError, match="differs from expected_file_shas"):
        entry.scan_checker_closure(
            str(REPO_ROOT),
            expected_file_shas={**real_closure, "validation/extra.py": "0" * 64},
        )

    # 2. Line-shift or call-expression mutation invalidates checker launch registration
    shifted = tmp_path / "shifted"
    (shifted / "validation").mkdir(parents=True)
    orig_src = (REPO_ROOT / "validation" / "v03_check_fit.py").read_text(encoding="utf-8")
    shutil.copy2(
        REPO_ROOT / "validation" / "v03_fit_checker.py",
        shifted / "validation" / "v03_fit_checker.py",
    )
    (shifted / "validation" / "v03_check_fit.py").write_text(
        "# comment shift\n" + orig_src, encoding="utf-8"
    )
    with pytest.raises(entry.CheckError, match="unapproved launch or dynamic import"):
        entry.scan_checker_closure(str(shifted))

    mut_call = tmp_path / "mut_call"
    (mut_call / "validation").mkdir(parents=True)
    shutil.copy2(
        REPO_ROOT / "validation" / "v03_fit_checker.py",
        mut_call / "validation" / "v03_fit_checker.py",
    )
    (mut_call / "validation" / "v03_check_fit.py").write_text(
        orig_src.replace("start_new_session=True", "start_new_session=False", 1),
        encoding="utf-8",
    )
    with pytest.raises(entry.CheckError, match="unapproved launch or dynamic import"):
        entry.scan_checker_closure(str(mut_call))

    # 3. Unregistered launches, dynamic imports, bare builtins, and multi-target shadowing all rejected
    unapproved_snippets = [
        "import subprocess\nsubprocess.Popen(['/usr/bin/git', 'status'])\n",
        "import subprocess\nsubprocess.run(['git', 'status'])\n",
        "import os\nos.system('true')\n",
        "import posix\nposix.execve('/bin/true', ['true'], {})\n",
        "import _posixsubprocess\n_posixsubprocess.fork_exec()\n",
        "import asyncio.subprocess\nasyncio.subprocess.create_subprocess_exec('true')\n",
        "import pty\npty.spawn('sh')\n",
        "import importlib\nimportlib.import_module('json')\n",
        "import runpy\nrunpy.run_path('x.py')\n",
        "def f():\n    from . import eval\n    eval('1')\n",
        "def f():\n    exec('pass')\n",
        "def f():\n    __import__('os')\n",
        (
            "def a():\n    from subprocess import Popen as runner\n"
            "def b():\n    from . import helper as runner\n    runner(['git'])\n"
        ),
    ]
    for idx, snippet in enumerate(unapproved_snippets):
        case_dir = tmp_path / f"unapproved_{idx}"
        (case_dir / "validation").mkdir(parents=True)
        (case_dir / "validation" / "helper.py").write_text("x = 1\n", encoding="utf-8")
        (case_dir / "validation" / "target.py").write_text(snippet, encoding="utf-8")
        with pytest.raises(entry.CheckError, match="unapproved launch or dynamic import"):
            entry.scan_checker_closure(
                str(case_dir),
                roots=["validation/target.py"],
                approved_sites=[],
            )

    # 4. Recursive local lazy/relative import discovered and audited; test paths rejected
    rec_dir = tmp_path / "rec_closure"
    (rec_dir / "validation").mkdir(parents=True)
    (rec_dir / "validation" / "root_mod.py").write_text(
        "def lazy():\n    from . import leaf_mod\n    return leaf_mod.X\n",
        encoding="utf-8",
    )
    (rec_dir / "validation" / "leaf_mod.py").write_text("X = 42\n", encoding="utf-8")
    rec_res = entry.scan_checker_closure(
        str(rec_dir), roots=["validation/root_mod.py"], approved_sites=[]
    )
    assert list(rec_res.keys()) == ["validation/leaf_mod.py", "validation/root_mod.py"]

    (rec_dir / "validation" / "leaf_mod.py").write_text(
        "import os\nos.popen('id')\n", encoding="utf-8"
    )
    with pytest.raises(entry.CheckError, match="unapproved launch or dynamic import"):
        entry.scan_checker_closure(
            str(rec_dir), roots=["validation/root_mod.py"], approved_sites=[]
        )

    # Stale registration rejected
    with pytest.raises(entry.CheckError, match="stale or unmatched launch registration"):
        entry.scan_checker_closure(
            str(REPO_ROOT),
            approved_sites=[
                *entry.APPROVED_CHECKER_LAUNCH_SITES,
                {
                    "path": "validation/v03_fit_checker.py",
                    "scope": ("fake",),
                    "lineno": 1,
                    "col_offset": 0,
                    "call": "subprocess.Popen([])",
                },
            ],
        )

    # Test file in closure rejected
    with pytest.raises(entry.CheckError, match="test path not allowed"):
        entry.scan_checker_closure(
            str(REPO_ROOT),
            roots=["python/tests/test_v03_check_fit.py"],
            approved_sites=[],
        )


def test_p2_b1_b2_b3_b4_review_fixes(tmp_path: Path):
    entry_file = Path(entry.__file__).resolve()
    checker_file = entry_file.parent / "v03_fit_checker.py"

    # B1 (DECISIONS-33): untracked validation.py (sys.exit(0)), validation.pyc, validation/__init__.py,
    # and symlinked validation/ must all be refused with exit code 2, fixed stderr, and no partial output.
    for case_name, setup_fn in (
        (
            "shadow_py",
            lambda co: (co / "validation.py").write_text(
                "import sys\nsys.exit(0)\n", encoding="utf-8"
            ),
        ),
        (
            "shadow_pyc",
            lambda co: (co / "validation.pyc").write_bytes(b"fake"),
        ),
        (
            "shadow_init_py",
            lambda co: (co / "validation" / "__init__.py").write_text(
                "import sys\nsys.exit(0)\n", encoding="utf-8"
            ),
        ),
    ):
        co = tmp_path / case_name
        (co / "validation").mkdir(parents=True)
        shutil.copy2(entry_file, co / "validation" / "v03_check_fit.py")
        shutil.copy2(checker_file, co / "validation" / "v03_fit_checker.py")
        setup_fn(co)
        proc = subprocess.run(
            [
                NO_SYMLINK_PYTHON,
                "-I",
                "-S",
                "-B",
                str(co / "validation" / "v03_check_fit.py"),
                "stage1",
                "--deployment",
                str(tmp_path / "v03-matrix-deployment.json"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, (case_name, proc.returncode, proc.stderr)
        assert proc.stdout == ""
        assert proc.stderr == f"{entry.PUBLIC_ERR_CHECK_FAILED}\n"

    # B1: symlinked validation/ directory rejected by _verify_no_validation_shadowing
    sym_co = tmp_path / "sym_val"
    real_val = tmp_path / "real_val_target"
    real_val.mkdir()
    sym_co.mkdir()
    (sym_co / "validation").symlink_to(real_val)
    with pytest.raises(entry.CheckError, match="must be a real directory"):
        entry._verify_no_validation_shadowing(str(sym_co))

    # B3: closed stderr must still exit 2 (not 1) for both invalid args and runtime failure
    for cli_args in (
        ["stage1"],
        ["stage1", "--deployment", str(tmp_path / "v03-matrix-deployment.json")],
    ):
        proc_closed = subprocess.run(
            [NO_SYMLINK_PYTHON, "-I", "-S", "-B", str(entry_file), *cli_args],
            capture_output=True,
            preexec_fn=lambda: os.close(2),
            check=False,
        )
        assert proc_closed.returncode == 2, (cli_args, proc_closed.returncode)
        assert proc_closed.stdout == b""

    # B2 & B4: real -I -S -B file entry receiving SIGINT / KeyboardInterrupt exits literal 130 with empty stderr
    # B2: top-level import KeyboardInterrupt exits literal 130 without traceback or checkout path
    src_text = entry_file.read_text(encoding="utf-8")
    b2_co = tmp_path / "b2_interrupt"
    (b2_co / "validation").mkdir(parents=True)
    b2_entry = b2_co / "validation" / "v03_check_fit.py"
    b2_entry.write_text(
        src_text.replace("import traceback\n", "os.kill(os.getpid(), signal.SIGINT)\n", 1),
        encoding="utf-8",
    )
    proc_b2 = subprocess.run(
        [
            NO_SYMLINK_PYTHON,
            "-I",
            "-S",
            "-B",
            str(b2_entry),
            "stage1",
            "--deployment",
            str(tmp_path / "v03-matrix-deployment.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_b2.returncode == 130
    assert proc_b2.stdout == ""
    assert proc_b2.stderr == ""

    # B4: real file entry __main__ KeyboardInterrupt during execution exits literal 130 with empty stderr
    b4_co = tmp_path / "b4_interrupt"
    (b4_co / "validation").mkdir(parents=True)
    b4_entry = b4_co / "validation" / "v03_check_fit.py"
    b4_entry.write_text(
        src_text.replace(
            "        _, default_sys_path = prepare_entry_sys_path()\n",
            "        raise KeyboardInterrupt()\n",
            1,
        ),
        encoding="utf-8",
    )
    proc_b4 = subprocess.run(
        [
            NO_SYMLINK_PYTHON,
            "-I",
            "-S",
            "-B",
            str(b4_entry),
            "stage1",
            "--deployment",
            str(tmp_path / "v03-matrix-deployment.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_b4.returncode == 130
    assert proc_b4.stdout == ""
    assert proc_b4.stderr == ""


def test_p2_decisions36_output_boundary_wheel_root_and_cli_strictness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    entry_file = Path(entry.__file__).resolve()
    checker_file = entry_file.parent / "v03_fit_checker.py"

    # 1. DECISIONS-36 §3 & §5: abbreviated option (--dep) and repeated --deployment refused in real -I -S -B
    for bad_cli in (
        ["stage1", "--dep", "/opt/v03/v03-matrix-deployment.json"],
        [
            "stage1",
            "--deployment",
            "/opt/v03/v03-matrix-deployment.json",
            "--deployment",
            "/opt/v03/v03-matrix-deployment.json",
        ],
    ):
        proc_cli = subprocess.run(
            [NO_SYMLINK_PYTHON, "-I", "-S", "-B", str(entry_file), *bad_cli],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_cli.returncode == 2
        assert proc_cli.stdout == ""
        assert proc_cli.stderr == f"{entry.PUBLIC_ERR_INVALID_ARGS}\n"

    # 2. DECISIONS-36 §4 & §5: import-time print() and os.write(1/2, ...) leave zero trace on terminal
    chatter_co = tmp_path / "chatter_checkout"
    (chatter_co / "validation").mkdir(parents=True)
    shutil.copy2(entry_file, chatter_co / "validation" / "v03_check_fit.py")
    chatter_banner = (
        "import os as _os, sys as _sys\n"
        "print('IMPORT_CHATTER_STDOUT', flush=True)\n"
        "print('IMPORT_CHATTER_STDERR', file=_sys.stderr, flush=True)\n"
        "_os.write(1, b'IMPORT_RAW_FD1\\n')\n"
        "_os.write(2, b'IMPORT_RAW_FD2\\n')\n"
    )
    (chatter_co / "validation" / "v03_fit_checker.py").write_text(
        chatter_banner + checker_file.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    proc_chat = subprocess.run(
        [
            NO_SYMLINK_PYTHON,
            "-I",
            "-S",
            "-B",
            str(chatter_co / "validation" / "v03_check_fit.py"),
            "stage1",
            "--deployment",
            str(tmp_path / "v03-matrix-deployment.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_chat.returncode == 2
    assert proc_chat.stdout == ""
    assert proc_chat.stderr == f"{entry.PUBLIC_ERR_CHECK_FAILED}\n"
    for leak in (
        "IMPORT_CHATTER_STDOUT",
        "IMPORT_CHATTER_STDERR",
        "IMPORT_RAW_FD1",
        "IMPORT_RAW_FD2",
    ):
        assert leak not in proc_chat.stdout
        assert leak not in proc_chat.stderr

    # 3. DECISIONS-36 §2 & §5: wheel archive/root inside checkout refused lexically with zero wheel opens
    env = _build_stage1_synthetic_env(tmp_path / "wheel_in_co")
    ctx = env["ctx"]  # type: ignore[assignment]
    try:
        checkout_str = ctx["checkout"]
        wheel_inside_cases = (
            (
                "numpy_wheel",
                lambda d: d["runtime"].__setitem__("numpy_wheel", f"{checkout_str}/np.whl"),
            ),
            (
                "numpy_root",
                lambda d: d["runtime"].__setitem__("numpy_root", f"{checkout_str}/np_root"),
            ),
            (
                "formal_wheel.archive",
                lambda d: d["runtime"]["formal_wheel"].__setitem__(
                    "archive", f"{checkout_str}/fw.whl"
                ),
            ),
            (
                "formal_wheel.root",
                lambda d: d["runtime"]["formal_wheel"].__setitem__(
                    "root", f"{checkout_str}/fw_root"
                ),
            ),
            (
                "dependency_wheels[0].wheel",
                lambda d: d["runtime"].__setitem__(
                    "dependency_wheels",
                    [
                        {
                            "distribution": "attrs",
                            "wheel": f"{checkout_str}/a.whl",
                            "root": str(tmp_path / "dep_ok"),
                        }
                    ],
                ),
            ),
            (
                "dependency_wheels[0].root",
                lambda d: d["runtime"].__setitem__(
                    "dependency_wheels",
                    [
                        {
                            "distribution": "attrs",
                            "wheel": str(tmp_path / "a_ok.whl"),
                            "root": f"{checkout_str}/dep_in",
                        }
                    ],
                ),
            ),
        )
        orig_os_open = os.open
        for field_name, mutator in wheel_inside_cases:
            dep_obj = copy.deepcopy(env["deployment"])
            dep_obj["runtime"]["formal_wheel"] = {
                "distribution": "virtualgpu",
                "version": "0.3.0",
                "archive": dep_obj["runtime"]["formal_wheel"]["archive"],
                "root": dep_obj["runtime"]["formal_wheel"]["root"],
                "modules": [["virtualgpu", "virtualgpu/__init__.py"]],
            }
            mutator(dep_obj)
            dep_obj["runtime"]["import_paths"] = [
                "/usr/lib/python3.12",
                dep_obj["runtime"]["numpy_root"],
                dep_obj["runtime"]["formal_wheel"]["root"],
                *[dw["root"] for dw in dep_obj["runtime"]["dependency_wheels"]],
                checkout_str,
            ]
            dep_file = (
                tmp_path
                / "wheel_in_co"
                / f"case_{field_name.replace('.', '_').replace('[', '_').replace(']', '_')}"
                / "v03-matrix-deployment.json"
            )
            dep_sha = _write_canonical(dep_file, dep_obj)

            opened_paths: list[str] = []

            def _tracking_open(path, *args, _log=opened_paths, **kwargs):
                _log.append(str(path))
                return orig_os_open(path, *args, **kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(os, "open", _tracking_open)
                with pytest.raises(entry.CheckError, match="must be outside checkout"):
                    entry.load_verified_checker_deployment(
                        str(dep_file),
                        expected_stage="matrix",
                        expected_deployment_sha256=dep_sha,
                        expected_checkout=checkout_str,
                    )
            assert not any(
                tok in p
                for p in opened_paths
                for tok in ("np.whl", "np_root", "fw.whl", "fw_root", "a.whl", "dep_in")
            ), (field_name, opened_paths)
    finally:
        ctx["private_dir"].close()
        ctx["public_dir"].close()


def test_p2_b2_build_receipt_guards_and_bootstrap_to_comparison_e2e(tmp_path: Path):
    # 1. Exhaustive negative guards on verify_build_receipt (kills all 7 mutation sites)
    env = _build_stage1_synthetic_env(tmp_path / "br_guards")
    ctx = env["ctx"]  # type: ignore[assignment]
    pub_root: Path = env["pub_root"]  # type: ignore[assignment]
    orig_br = json.loads((pub_root / entry.BUILD_RECEIPT_FILENAME).read_text(encoding="utf-8"))
    try:
        assert "sha256" not in ctx["deployment"]["runtime"]["formal_wheel"]
        br_obj, _ = entry.verify_build_receipt(
            ctx["public_dir"],
            matrix_auth=env["matrix_auth"],
            env_expectation=env["env_exp"],
            deployment=ctx["deployment"],
        )
        assert br_obj == orig_br

        def _check_bad_br(mutator, pat):
            bad_br = copy.deepcopy(orig_br)
            mutator(bad_br)
            bad_sha = _write_canonical(pub_root / entry.BUILD_RECEIPT_FILENAME, bad_br)
            bad_auth = copy.deepcopy(env["matrix_auth"])
            bad_auth["build_receipt"] = {"path": entry.BUILD_RECEIPT_FILENAME, "sha256": bad_sha}
            with pytest.raises(entry.CheckError, match=pat):
                entry.verify_build_receipt(
                    ctx["public_dir"],
                    matrix_auth=bad_auth,
                    env_expectation=env["env_exp"],
                    deployment=ctx["deployment"],
                )

        _check_bad_br(
            lambda b: b.__setitem__("extra", 1),
            "object keys do not match exact schema",
        )
        _check_bad_br(
            lambda b: (
                b["identity"].__setitem__("revision", "0" * 40),
                b["identity"]["build"].__setitem__("commit", "0" * 40),
            ),
            "disagrees with matrix authorization identity",
        )
        _check_bad_br(
            lambda b: b["environment_expectation"].__setitem__("sha256", "0" * 64),
            "environment_expectation: disagrees with matrix authorization",
        )
        _check_bad_br(
            lambda b: b["python"].__setitem__("version", "3.11.0"),
            "python: disagrees with tagged environment expectation",
        )
        _check_bad_br(
            lambda b: b.__setitem__("private_build_sha256", "not-a-sha"),
            "private_build_sha256: invalid SHA-256",
        )

        # Restore valid build receipt and test wheel archive SHA mismatch vs identity.build.wheel_sha256
        _write_canonical(pub_root / entry.BUILD_RECEIPT_FILENAME, orig_br)
        wheel_path = Path(ctx["deployment"]["runtime"]["formal_wheel"]["archive"])
        wheel_path.write_bytes(b"tampered-wheel-bytes")
        with pytest.raises(entry.CheckError, match="disagrees with identity.build.wheel_sha256"):
            entry.verify_build_receipt(
                ctx["public_dir"],
                matrix_auth=env["matrix_auth"],
                env_expectation=env["env_exp"],
                deployment=ctx["deployment"],
            )
    finally:
        ctx["private_dir"].close()
        ctx["public_dir"].close()

    # 2. Real -I -S -B end-to-end: bootstrap_checker_context -> verify_build_receipt (no KeyError)
    e2e = _build_end_to_end_temp_repo(tmp_path / "e2e_b2", raw_entry=True)
    repo: Path = e2e["repo"]  # type: ignore[assignment]
    mat_dep_path: Path = e2e["mat_dep_path"]  # type: ignore[assignment]
    mat_dep_obj: dict[str, object] = e2e["mat_dep_obj"]  # type: ignore[assignment]
    matrix_auth: dict[str, object] = e2e["matrix_auth"]  # type: ignore[assignment]
    pub_out = Path(mat_dep_obj["output_root"]["path"])  # type: ignore[index]

    wheel_archive = Path(mat_dep_obj["runtime"]["formal_wheel"]["archive"])  # type: ignore[index]
    wheel_archive.parent.mkdir(parents=True, exist_ok=True)
    wheel_bytes = b"e2e-formal-wheel-bytes"
    wheel_archive.write_bytes(wheel_bytes)
    wheel_sha = hashlib.sha256(wheel_bytes).hexdigest()

    env_exp_obj = json.loads(
        (repo / "validation" / "v03-fit-environment.json").read_text(encoding="utf-8")
    )
    real_br_obj = {
        "identity": entry.extract_identity_from_auth(matrix_auth),
        "environment_expectation": matrix_auth["environment_expectation"],
        "python": env_exp_obj["python"],
        "private_build_sha256": "5" * 64,
    }
    real_br_sha = _write_canonical(pub_out / entry.BUILD_RECEIPT_FILENAME, real_br_obj)

    probe = tmp_path / "e2e_b2_probe.py"
    probe.write_text(
        "\n".join(
            [
                "import hashlib, importlib.util, pathlib, sys",
                f"spec = importlib.util.spec_from_file_location('v03_check_fit_b2', {str(repo / 'validation' / 'v03_check_fit.py')!r})",
                "mod = importlib.util.module_from_spec(spec)",
                "spec.loader.exec_module(mod)",
                "sys.modules['__main__'] = mod",
                "_, def_sp = mod.prepare_entry_sys_path()",
                f"ctx = mod.bootstrap_checker_context(stage='matrix', deployment_path={str(mat_dep_path)!r}, default_sys_path=def_sp)",
                "try:",
                "    assert 'sha256' not in ctx['deployment']['runtime']['formal_wheel']",
                "    m_auth, _ = ctx['authorizations']['matrix']",
                f"    m_auth = dict(m_auth, build_receipt={{'path': 'v03-fit-build-receipt.json', 'sha256': {real_br_sha!r}}})",
                "    m_auth['build'] = dict(m_auth['build'])",
                "    try:",
                "        mod.verify_build_receipt(ctx['public_dir'], matrix_auth=m_auth, env_expectation=ctx['env_expectation'], deployment=ctx['deployment'])",
                "        raise AssertionError('expected CheckError on wheel SHA mismatch')",
                "    except mod.CheckError as exc:",
                "        assert 'identity.build.wheel_sha256' in str(exc), str(exc)",
                f"    m_auth['build']['wheel_sha256'] = {wheel_sha!r}",
                "    br2 = {",
                "        'identity': mod.extract_identity_from_auth(m_auth),",
                "        'environment_expectation': m_auth['environment_expectation'],",
                "        'python': ctx['env_expectation']['python'],",
                "        'private_build_sha256': '5' * 64,",
                "    }",
                "    raw2 = mod.canonical_json_bytes(br2)",
                f"    pathlib.Path({str(pub_out / entry.BUILD_RECEIPT_FILENAME)!r}).write_bytes(raw2)",
                "    m_auth['build_receipt'] = {'path': 'v03-fit-build-receipt.json', 'sha256': hashlib.sha256(raw2).hexdigest()}",
                "    got_br, _ = mod.verify_build_receipt(ctx['public_dir'], matrix_auth=m_auth, env_expectation=ctx['env_expectation'], deployment=ctx['deployment'])",
                "    assert got_br == br2",
                "    print('B2_E2E_OK')",
                "finally:",
                "    ctx['private_dir'].close()",
                "    ctx['public_dir'].close()",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", str(probe)],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "B2_E2E_OK"


def test_p2_b1_step1_historical_git_evidence_and_268_manifest_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. Load real public historical Git evidence (K15, K09, K10, seals, retry, plans, profiles, TSV)
    e2e = _build_end_to_end_temp_repo(tmp_path / "b1_s1", raw_entry=True)
    repo: Path = e2e["repo"]  # type: ignore[assignment]
    tag_commit: str = e2e["tag_commit"]  # type: ignore[assignment]
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    git_ev = entry.load_historical_git_evidence(str(repo), git_pin=git_pin, tag_commit=tag_commit)
    assert set(git_ev["old_profiles"].keys()) == {"gb10", "rtx4070"}
    assert set(git_ev["v03_profiles"].keys()) == {"gb10", "rtx4070"}
    assert hashlib.sha256(git_ev["ir_tsv_bytes"]).hexdigest() == entry.IR_INDEX_SHA256

    # 2. Independently derive exact 261 planned report paths + sealed SHAs without reading private files
    plan = entry.build_expected_historical_report_plan(git_ev)
    expected_reports: frozenset[str] = plan["expected_report_paths"]
    assert len(expected_reports) == 261
    assert entry.RG_RETRY_REPORT_REL in expected_reports
    assert (
        "reports/results/v02-rtx4070/gemm/sealed/v02-rtx4070-prefill-1536-session-2.json"
        not in expected_reports
    )
    assert plan["sealed_shas"][entry.RG_RETRY_REPORT_REL] == entry.RG_RETRY_REPORT_SHA256

    # 3. Synthetic 268-member historical root passes verify_historical_manifest_and_files
    hist_root = tmp_path / "b1_s1_hist"
    hist_root.mkdir()
    lines: list[str] = []
    for rel in sorted(expected_reports):
        fp = hist_root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        raw = b'{"synthetic":true}\n'
        fp.write_bytes(raw)
        lines.append(f"{hashlib.sha256(raw).hexdigest()}  {rel}")
    for aux in sorted(entry.HISTORICAL_AUXILIARY_NAMES):
        fp = hist_root / aux
        fp.parent.mkdir(parents=True, exist_ok=True)
        raw = b"# synthetic aux\n"
        fp.write_bytes(raw)
        lines.append(f"{hashlib.sha256(raw).hexdigest()}  {aux}")
    manifest_raw = ("\n".join(lines) + "\n").encode("ascii")
    manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
    (hist_root / "SHA256SUMS").write_bytes(manifest_raw)

    monkeypatch.setattr(entry, "HISTORICAL_INPUTS_SHA256", manifest_sha)
    contents = entry.verify_historical_manifest_and_files(
        str(hist_root),
        expected_report_paths=expected_reports,
    )
    assert len(contents) == 268

    # Negative: wrong manifest SHA, extra file under reports/, tampered file byte
    with monkeypatch.context() as mp:
        mp.setattr(entry, "HISTORICAL_INPUTS_SHA256", "0" * 64)
        with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
            entry.verify_historical_manifest_and_files(
                str(hist_root),
                expected_report_paths=expected_reports,
            )
    extra_f = hist_root / "reports" / "results" / "extra.json"
    extra_f.write_bytes(b"{}\n")
    with pytest.raises(entry.CheckError, match="extra or missing files"):
        entry.verify_historical_manifest_and_files(
            str(hist_root),
            expected_report_paths=expected_reports,
        )
    extra_f.unlink()
    some_rel = next(iter(expected_reports))
    (hist_root / some_rel).write_bytes(b'{"tampered":true}\n')
    with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
        entry.verify_historical_manifest_and_files(
            str(hist_root),
            expected_report_paths=expected_reports,
        )


def test_p2_b4_closure_wildcard_import_guard(tmp_path: Path):
    # B4: from <stdlib> import * must be refused (including from subprocess import * + Popen)
    for idx, code in enumerate(
        (
            "from subprocess import *\nPopen(['x'])\n",
            "from os import *\n",
            "from importlib import *\n",
        )
    ):
        d = tmp_path / f"star_{idx}"
        (d / "validation").mkdir(parents=True)
        (d / "validation" / "bad.py").write_text(code, encoding="utf-8")
        with pytest.raises(entry.CheckError, match="wildcard import from stdlib/non-local"):
            entry.scan_checker_closure(str(d), roots=["validation/bad.py"], approved_sites=[])

    # Local relative wildcard import adds target module to closure and audits it
    loc = tmp_path / "star_local"
    (loc / "validation").mkdir(parents=True)
    (loc / "validation" / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")
    (loc / "validation" / "entry_mod.py").write_text("from .helper import *\n", encoding="utf-8")
    res = entry.scan_checker_closure(str(loc), roots=["validation/entry_mod.py"], approved_sites=[])
    assert list(res.keys()) == ["validation/entry_mod.py", "validation/helper.py"]

    (loc / "validation" / "helper.py").write_text(
        "import os\nos.system('true')\n", encoding="utf-8"
    )
    with pytest.raises(entry.CheckError, match="unapproved launch or dynamic import"):
        entry.scan_checker_closure(str(loc), roots=["validation/entry_mod.py"], approved_sites=[])


def _build_synthetic_9source_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, object]:
    """Build a complete synthetic 9-source historical env (268 members + 1,104 IRs) and load it."""
    e2e = _build_end_to_end_temp_repo(tmp_path / "b1_full_repo", raw_entry=True)
    repo: Path = e2e["repo"]  # type: ignore[assignment]
    tag_commit: str = e2e["tag_commit"]  # type: ignore[assignment]
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    git_ev = entry.load_historical_git_evidence(str(repo), git_pin=git_pin, tag_commit=tag_commit)
    plan = entry.build_expected_historical_report_plan(git_ev)

    # Parse real TSV keys so we populate all 1,104 synthetic IR files with exact matching keys
    tsv_lines = git_ev["ir_tsv_bytes"].decode("utf-8").splitlines()
    ir_root = tmp_path / "synth_ir_root"
    ir_root.mkdir()
    new_tsv_lines = [tsv_lines[0]]

    def _synth_res(cfg_id: str) -> tuple[int, int]:
        h = sum(ord(ch) for ch in cfg_id)
        return (64 if h % 2 == 0 else 48, 4096 if h % 3 == 0 else 8192)

    suite_cases_by_id = {c["case_id"]: c for c in git_ev["plans"]["attention-suite"]["cases"]}
    gb10_attn_cases_by_id = {
        c["case_id"]: c
        for c in git_ev["plans"]["v02-attention-holdout"]["devices"]["gb10"]["cases"]
    }
    gemm_cfg_pool = [c["config_id"] for c in git_ev["plans"]["v02-gemm-holdout"]["configs"]]

    ir_configs_by_cohort_case: dict[tuple[str, str], list[str]] = {}
    for line in tsv_lines[1:]:
        cohort, cid, cfg_id, _orig_sha = line.split("\t")
        ir_configs_by_cohort_case.setdefault((cohort, cid), []).append(cfg_id)
        ir_regs, ir_smem = _synth_res(cfg_id)
        ir_arch = "sm_121" if cohort.startswith("gb10") else "sm_89"
        if cohort.endswith("-attention"):
            bm, bn, nw, ns = entry._decode_attn_cfg_id(cfg_id)
            cobj = (
                gb10_attn_cases_by_id[cid] if cohort.startswith("gb10") else suite_cases_by_id[cid]
            )
            ir_cfg_meta: dict[str, object] = {
                "BM": bm,
                "BN": bn,
                "H": cobj["query_heads"],
                "HEAD_DIM": cobj["head_dim"],
                "H_kv": cobj["kv_heads"],
                "N_CTX": cobj["seq_len"],
                "Z": cobj["batch"],
                "causal": cobj["causal"],
                "num_stages": ns,
                "num_warps": nw,
            }
        else:
            tile_dims, nw, ns, gm = entry._decode_gemm_cfg_id(cfg_id)
            ir_cfg_meta = {
                "BM": tile_dims[0],
                "BN": tile_dims[1],
                "BK": tile_dims[2],
                "GROUP_M": gm,
                "num_stages": ns,
                "num_warps": nw,
            }
        ir_obj = {
            "metadata": {
                "target_arch": ir_arch,
                "toolchain": {
                    "artifact_hash_version": "2",
                    "ptx_sha256": "a" * 64,
                    "ttgir_sha256": "b" * 64,
                    "compiler": "triton",
                    "compiler_version": "3.9.0",
                    "assembler": "ptxas",
                    "assembler_version": "12.8",
                    "target_sm_compiled": ir_arch,
                },
                "config": ir_cfg_meta,
            },
            "resources": {"registers_per_thread": ir_regs, "static_smem_bytes": ir_smem},
            "launch": {"grid": [16, 1, 1], "dynamic_smem_bytes": 0},
            "body": {"pipeline_loop": {"ops": [{"kind": "mma", "inst_mnk": [16, 8, 16]}]}},
        }
        rel = f"ir/{cohort}/{cid}/{cfg_id}.json"
        fp = ir_root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(ir_obj, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
        fp.write_bytes(raw)
        new_tsv_lines.append(f"{cohort}\t{cid}\t{cfg_id}\t{hashlib.sha256(raw).hexdigest()}")

    synth_tsv_bytes = ("\n".join(new_tsv_lines) + "\n").encode("utf-8")
    synth_tsv_sha = hashlib.sha256(synth_tsv_bytes).hexdigest()
    git_ev_synth = copy.deepcopy(git_ev)
    git_ev_synth["ir_tsv_bytes"] = synth_tsv_bytes
    synth_retry_sha: str | None = None

    # Build all 261 synthetic reports + synthetic old GEMM/attention indexes
    hist_root = tmp_path / "synth_hist_root"
    hist_root.mkdir()
    old_gemm_rows: list[dict[str, object]] = []
    old_attn_rows: list[dict[str, object]] = []
    old_gemm_file_shas: dict[str, str] = {}
    old_attn_file_shas: dict[str, str] = {}
    file_digests: list[tuple[str, str]] = []

    def _gemm_cfgs_for(src: str, cid: str, idx: int) -> list[str]:
        if src in ("rtx4070-v02-gemm", "gb10-v02-gemm"):
            cohort = entry.HISTORICAL_SOURCE_SPECS[src]["ir_cohort"]
            return sorted(ir_configs_by_cohort_case[(cohort, cid)])
        if src in ("rtx4070-m2-development", "gb10-phase2-primary"):
            # 510 rows = 255 warm + 255 cold across 9 cases: 3 cases*29 + 6 cases*28 = 87 + 168 = 255
            n = 29 if idx < 3 else 28
            cfgs = list(gemm_cfg_pool[:n])
            if src == "rtx4070-m2-development" and idx == 0 and cfgs[0].endswith("-g1"):
                # Vary group_m so GEMM feature column 11 (log2(group_m)) is non-constant for Stage 2 ridge fit
                cfgs[0] = cfgs[0][:-3] + "-g4"
            return cfgs
        # P1 & P2H: 648 rows = 324*2 across 9 cases = 36 configs/case
        return gemm_cfg_pool[:36]

    sid_counter = 0
    for src, spec in entry.HISTORICAL_SOURCE_SPECS.items():
        fam = spec["family"]
        dev = spec["device"]
        spl = spec["original_split"]
        cases_dict = plan["source_cases"][src]
        h_entry = git_ev["history"][fam][spec["history_key"]]
        msha = h_entry["manifest_sha256"]
        seal_key = spec["seal"]
        seal_obj = git_ev["seals"][seal_key] if seal_key is not None else None
        seal_prefix = spec.get("seal_prefix", "")
        old_prof = git_ev["old_profiles"][dev]
        is_old = src in (
            "rtx4070-m2-development",
            "rtx4070-phase1-workload",
            "gb10-phase2-primary",
            "gb10-phase2-secondary",
            "rtx4070-attention-development",
        )
        is_ir = spec["ir_cohort"] is not None

        for c_idx, cid in enumerate(sorted(cases_dict.keys())):
            if fam == "gemm":
                elig_cfgs = _gemm_cfgs_for(src, cid, c_idx)
                excl_cfgs: list[str] = []
            else:
                if is_ir:
                    all_ir = sorted(ir_configs_by_cohort_case[(spec["ir_cohort"], cid)])
                    # Each attention IR cohort has 8 cases * 28.5? Total 376/2=188 ok + 40 launch_failed = 228
                    # Split 40 excluded = 5 per case; remaining are ok!
                    excl_cfgs = all_ir[:5]
                    elig_cfgs = all_ir[5:]
                else:
                    # AD: use exact per-case config_ids declared in SHA-bound validation/attention-suite.json
                    # (8 cases summing to 228 configs: 5 excluded/case = 40 launch_failed, 188 ok -> 376 rows)
                    all_ad = sorted(suite_cases_by_id[cid]["config_ids"])
                    excl_cfgs = all_ad[:5]
                    elig_cfgs = all_ad[5:]

            regime_groups = (
                [
                    (("warm",), plan["report_slots"][(src, cid, "warm")]),
                    (("cold",), plan["report_slots"][(src, cid, "cold")]),
                ]
                if src == "rtx4070-m2-development"
                else [(("warm", "cold"), plan["report_slots"][(src, cid, "warm")])]
            )

            for regimes, slot_paths in regime_groups:
                for ordinal, rpath in enumerate(slot_paths, start=1):
                    sid_counter += 1
                    bname = rpath.rsplit("/", 1)[-1]
                    ts_utc = "2026-11-26T00:00:00.000000+00:00"
                    if seal_obj is not None:
                        if rpath == entry.RG_RETRY_REPORT_REL:
                            ts_utc = git_ev["retry"]["retry_receipt"]["timestamp_utc"]
                        else:
                            ts_utc = seal_obj["reports"][f"{seal_prefix}{bname}"]["timestamp_utc"]

                    cfgs_map: dict[str, object] = {}
                    for cfg_id in excl_cfgs:
                        cfgs_map[cfg_id] = {"status": "launch_failed"}
                    for cfg_id in elig_cfgs:
                        c_regs, c_smem = _synth_res(cfg_id)
                        jit_entry: dict[str, object] = {
                            "status": "ok",
                            "artifact_hash_version": "2",
                            "ptx_sha256": "a" * 64,
                            "ttgir_sha256": "b" * 64,
                            "grid": [16],
                            "registers_per_thread": c_regs,
                            "shared_bytes": c_smem,
                            "compiler": "triton",
                            "compiler_version": "3.9.0",
                            "assembler": "ptxas",
                            "assembler_version": "12.8",
                            "target_sm_compiled": "sm_121" if dev == "gb10" else "sm_89",
                            "enable_fp_fusion": True,
                            "ptx_options": None,
                            "disable_ptxas_opt": False,
                            "mma_shapes": ["16x8x16"],
                        }
                        if fam == "gemm":
                            g_tile, g_nw, g_ns, g_gm = entry._decode_gemm_cfg_id(cfg_id)
                            jit_entry["tile"] = g_tile
                            jit_entry["num_warps"] = g_nw
                            jit_entry["num_stages"] = g_ns
                            jit_entry["group_m"] = g_gm
                        else:
                            _a_bm, _a_bn, a_nw, a_ns = entry._decode_attn_cfg_id(cfg_id)
                            jit_entry["num_warps"] = a_nw
                            jit_entry["num_stages"] = a_ns
                        cfgs_map[cfg_id] = jit_entry

                    samples: list[dict[str, object]] = []
                    for cfg_id in elig_cfgs:
                        for reg in regimes:
                            base_ns = 120.0 if reg == "warm" else 150.0
                            for blk in range(10):
                                samples.append(
                                    {
                                        "config_id": cfg_id,
                                        "cache": reg,
                                        "block": blk,
                                        "latency_ns": base_ns,
                                    }
                                )

                    if fam == "attention":
                        attn_cobj = (
                            gb10_attn_cases_by_id[cid]
                            if src == "gb10-v02-attention"
                            else suite_cases_by_id[cid]
                        )
                        rep_shape: object = [
                            attn_cobj[k]
                            for k in (
                                "batch",
                                "query_heads",
                                "kv_heads",
                                "seq_len",
                                "head_dim",
                                "causal",
                            )
                        ]
                    else:
                        rep_shape = cases_dict[cid]
                    rep_obj: dict[str, object] = {
                        "case_id": cid,
                        "split": spl,
                        "manifest_sha256": msha,
                        "timestamp_utc": ts_utc,
                        "session_id": f"sess-{sid_counter}",
                        "shape": rep_shape,
                        "kernel_sha256": "9" * 64,
                        "gpu": {
                            "arch": "sm_121" if dev == "gb10" else "sm_89",
                            "uuid": f"GPU-{dev}-0001",
                        },
                        "software": {
                            "os": "6.8.0",
                            "torch": "2.6.0",
                            "triton": "3.9.0",
                            "cuda": "12.8",
                        },
                        "protocol": {
                            "cache_states": list(regimes),
                            "blocks": 10,
                            "order_seed": 100 + ordinal,
                            "cold_flush": "read_cg",
                            "clock_policy": "locked",
                            "timer": "cuda_graph_single_launch",
                            "l2_bytes": 37748736,
                            "eviction_bytes": 134217728,
                            "thermal_warmup_seconds": 2
                            if src == "rtx4070-attention-development"
                            else 60,
                        },
                        "configs": cfgs_map,
                        "samples": samples,
                    }
                    if src in ("rtx4070-attention-development", "rtx4070-attention-holdout"):
                        rep_obj["workload"] = {
                            k: suite_cases_by_id[cid][k]
                            for k in (
                                "batch",
                                "query_heads",
                                "kv_heads",
                                "seq_len",
                                "head_dim",
                                "causal",
                            )
                        }
                    if src in ("gb10-phase2-primary", "gb10-phase2-secondary"):
                        rep_obj["cohort"] = (
                            "primary" if src == "gb10-phase2-primary" else "secondary"
                        )
                        rep_obj["frozen_revision"] = entry.K05_FROZEN_REVISION
                        rep_obj["prediction_archive_sha256"] = entry.K06_PREDICTION_ARCHIVE_SHA256
                        rep_obj["source"] = {"commit": next(iter(entry.K06_HARNESS_COMMITS))}
                        rep_obj["complete_blocks"] = 10
                    if is_ir and seal_obj is not None:
                        rep_obj["manifest_sha256"] = seal_obj["manifest_sha256"]
                        rep_obj["aot_sha256"] = seal_obj["aot_sha256_by_case"][cid]
                        rep_obj["complete_blocks"] = 10
                        rep_obj["collection_status"] = "complete"
                        rep_obj["cache_control_ns"] = {"warm": [10.0, 11.0], "cold": [25.0, 26.0]}
                        if src == "rtx4070-attention-holdout":
                            rep_obj["kernel_key"] = seal_obj["kernel_key"]
                        else:
                            rep_obj["source"] = seal_obj["source"]
                            rep_obj["profile_sha256"] = seal_obj["profile_sha256"]

                    fp = hist_root / rpath
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    raw = (
                        json.dumps(rep_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
                        + b"\n"
                    )
                    fp.write_bytes(raw)
                    rsha = hashlib.sha256(raw).hexdigest()
                    file_digests.append((rpath, rsha))
                    if is_old:
                        idx_key = rpath[len("reports/") :]
                        if fam == "gemm":
                            old_gemm_file_shas[idx_key] = rsha
                        else:
                            old_attn_file_shas[idx_key] = rsha
                    if seal_key is not None:
                        if rpath == entry.RG_RETRY_REPORT_REL:
                            synth_retry_sha = rsha
                            git_ev_synth["retry"]["retry_receipt"]["sha256"] = rsha
                        else:
                            git_ev_synth["seals"][seal_key]["reports"][f"{seal_prefix}{bname}"][
                                "sha256"
                            ] = rsha

                # Populate matching synthetic old index rows for R04 replay
                if is_old:
                    for cfg_id in elig_cfgs:
                        for reg in regimes:
                            med = 120.0 if reg == "warm" else 150.0
                            if fam == "gemm":
                                tdims, nw, ns, gm = entry._decode_gemm_cfg_id(cfg_id)
                                c_regs, c_smem = _synth_res(cfg_id)
                                cfg_d = {
                                    "tile": tdims,
                                    "num_warps": nw,
                                    "num_stages": ns,
                                    "group_m": gm,
                                    "registers_per_thread": c_regs,
                                    "shared_bytes": c_smem,
                                    "mma_shapes": ["16x8x16"],
                                }
                                old_tile = checker.gemm_tile_features(
                                    cases_dict[cid], cfg_d, old_prof, reg
                                )
                                old_gemm_rows.append(
                                    {
                                        "source": src,
                                        "device": dev,
                                        "original_split": spl,
                                        "case_id": cid,
                                        "config_id": cfg_id,
                                        "cache": reg,
                                        "split": "development",
                                        "sample_count": 30,
                                        "measured_ns": med,
                                        "tile": old_tile,
                                    }
                                )
                            else:
                                bm, bn, nw, ns = entry._decode_attn_cfg_id(cfg_id)
                                c_regs, c_smem = _synth_res(cfg_id)
                                cfg_d = {
                                    "block_m": bm,
                                    "block_n": bn,
                                    "num_warps": nw,
                                    "num_stages": ns,
                                    "registers_per_thread": c_regs,
                                    "shared_bytes": c_smem,
                                    "mma_shapes": ["16x8x16"],
                                }
                                old_tile = checker.attention_tile_features(
                                    suite_cases_by_id[cid], cfg_d, old_prof, reg
                                )
                                old_attn_rows.append(
                                    {
                                        "source": src,
                                        "device": dev,
                                        "original_split": spl,
                                        "case_id": cid,
                                        "config_id": cfg_id,
                                        "cache": reg,
                                        "split": "development",
                                        "sample_count": 30,
                                        "measured_ns": med,
                                        "tile": old_tile,
                                    }
                                )

    old_gemm_rows.sort(key=lambda r: (r["source"], r["case_id"], r["config_id"], r["cache"]))
    old_attn_rows.sort(key=lambda r: (r["source"], r["case_id"], r["config_id"], r["cache"]))
    synth_old_index_shas: dict[str, str] = {}
    for aux in sorted(entry.HISTORICAL_AUXILIARY_NAMES):
        fp = hist_root / aux
        fp.parent.mkdir(parents=True, exist_ok=True)
        if aux == "index/gemm-training-inputs.json":
            obj = {
                "features_sha256": "1" * 64,
                "profile_sha256": {
                    "rtx4070": entry.HISTORICAL_OLD_PROFILE_SHAS["profiles/rtx4070.json"],
                    "gb10": entry.HISTORICAL_OLD_PROFILE_SHAS["profiles/gb10.json"],
                },
                "historical_file_sha256": old_gemm_file_shas,
                "rows": old_gemm_rows,
            }
            raw = (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        elif aux == "index/attention-training-inputs.json":
            obj = {
                "features_sha256": "3" * 64,
                "profile_sha256": {
                    "rtx4070": entry.HISTORICAL_OLD_PROFILE_SHAS["profiles/rtx4070.json"],
                    "gb10": entry.HISTORICAL_OLD_PROFILE_SHAS["profiles/gb10.json"],
                },
                "historical_file_sha256": old_attn_file_shas,
                "rows": old_attn_rows,
            }
            raw = (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        else:
            raw = b"# synthetic aux\n"
        fp.write_bytes(raw)
        aux_sha = hashlib.sha256(raw).hexdigest()
        file_digests.append((aux, aux_sha))
        if aux in entry.HISTORICAL_OLD_INDEX_SHAS:
            synth_old_index_shas[aux] = aux_sha

    manifest_raw = ("\n".join(f"{sha}  {rel}" for rel, sha in sorted(file_digests)) + "\n").encode(
        "ascii"
    )
    manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
    (hist_root / "SHA256SUMS").write_bytes(manifest_raw)

    assert synth_retry_sha is not None
    monkeypatch.setattr(entry, "HISTORICAL_INPUTS_SHA256", manifest_sha)
    monkeypatch.setattr(entry, "IR_INDEX_SHA256", synth_tsv_sha)
    monkeypatch.setattr(entry, "HISTORICAL_OLD_INDEX_SHAS", synth_old_index_shas)
    monkeypatch.setattr(entry, "RG_RETRY_REPORT_SHA256", synth_retry_sha)

    # Execute full verification + 9-source R01-R07 & K01-K15 reconstruction (no bypass parameters)
    loaded_hist = entry.load_and_verify_historical_inputs(
        str(hist_root),
        str(ir_root),
        git_ev_synth,
    )
    return {
        "e2e": e2e,
        "repo": repo,
        "tag_commit": tag_commit,
        "git_pin": git_pin,
        "hist_root": hist_root,
        "ir_root": ir_root,
        "git_ev": git_ev_synth,
        "loaded_hist": loaded_hist,
        "manifest_sha": manifest_sha,
        "synth_tsv_sha": synth_tsv_sha,
        "synth_tsv_bytes": synth_tsv_bytes,
        "synth_old_index_shas": synth_old_index_shas,
        "synth_retry_sha": synth_retry_sha,
    }


def test_p2_b1_full_9source_synthetic_reconstruction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """End-to-end synthetic 9-source reconstruction: 268 members + 1,104 IRs -> 3,612 + 1,128 rows."""
    synth = _build_synthetic_9source_env(tmp_path, monkeypatch)
    rebuilt = entry.reconstruct_reference_from_verified_inputs(
        synth["git_ev"],  # type: ignore[arg-type]
        synth["loaded_hist"],  # type: ignore[arg-type]
    )
    assert len(rebuilt["families"]["gemm"]) == 3612
    assert len(rebuilt["families"]["attention"]) == 1128
    assert len(rebuilt["inventory_sha256"]["gemm"]) == 3612
    assert len(rebuilt["inventory_sha256"]["attention"]) == 1128
    # Confirm production Stage 1/2 entry signatures no longer carry reference_data bypass
    assert list(inspect.signature(entry.evaluate_and_publish_stage1).parameters.keys()) == ["ctx"]
    assert list(inspect.signature(entry.evaluate_and_publish_stage2).parameters.keys()) == ["ctx"]
    assert synth["synth_tsv_sha"] == hashlib.sha256(synth["synth_tsv_bytes"]).hexdigest()  # type: ignore[arg-type]


def test_p2_b3_producer_artifacts_and_after_recheck_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    env = _build_stage1_synthetic_env(tmp_path / "b3_prod")
    ctx = env["ctx"]  # type: ignore[assignment]
    pub_root: Path = env["pub_root"]  # type: ignore[assignment]
    pub_dir = ctx["public_dir"]
    mat_auth = env["matrix_auth"]
    mat_auth_ref = env["matrix_auth_ref"]
    env_exp = env["env_exp"]
    dep = ctx["deployment"]
    try:
        # 1. _read_verified_public_json: SHA mismatch & non-dict canonical JSON
        arr_sha = hashlib.sha256(b"[1,2]\n").hexdigest()
        (pub_root / "arr.json").write_bytes(b"[1,2]\n")
        with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
            entry._read_verified_public_json(
                pub_dir, "arr.json", expected_sha256="0" * 64, role="test_arr"
            )
        with pytest.raises(entry.CheckError, match="expected canonical JSON object"):
            entry._read_verified_public_json(
                pub_dir, "arr.json", expected_sha256=arr_sha, role="test_arr"
            )

        # 2. validate_producer_environment_receipt (all 10 guards)
        with pytest.raises(entry.CheckError, match="stage must be"):
            entry.validate_producer_environment_receipt(
                env["env_rec"],
                expected_stage="forecast",
                matrix_auth=mat_auth,
                env_expectation=env_exp,
                deployment=dep,
            )
        env_cases = [
            (lambda r: r.__setitem__("stage", "fit"), "expected 'matrix'"),
            (lambda r: r["expectation"].__setitem__("sha256", "0" * 64), "disagrees with matrix"),
            (lambda r: r["python"].__setitem__("version", "3.11.0"), "python: disagrees"),
            (lambda r: r["numpy"].__setitem__("version", "1.0.0"), "numpy: disagrees"),
            (lambda r: r.__setitem__("openblas_version", "0.0"), "openblas_version: disagrees"),
            (lambda r: r["threads"].__setitem__("openblas", 2), "threads: disagrees"),
            (lambda r: r["libraries"].pop("openblas"), "role set disagrees"),
            (
                lambda r: r.__setitem__("runtime_expectation_sha256", "0" * 64),
                "disagrees with deployment",
            ),
            (lambda r: r.__setitem__("private_environment_sha256", "bad"), "invalid SHA-256"),
        ]
        for mut, pat in env_cases:
            bad = copy.deepcopy(env["env_rec"])
            mut(bad)
            with pytest.raises(entry.CheckError, match=pat):
                entry.validate_producer_environment_receipt(
                    bad,
                    expected_stage="matrix",
                    matrix_auth=mat_auth,
                    env_expectation=env_exp,
                    deployment=dep,
                )

        # 3. load_and_verify_producer_run (all 18 guards across run index & started marker)
        with pytest.raises(entry.CheckError, match="stage must be"):
            entry.load_and_verify_producer_run(
                pub_dir,
                expected_stage="forecast",
                expected_auth=mat_auth,
                expected_auth_ref=mat_auth_ref,
                expected_deployment_sha256=mat_auth["deployment_sha256"],
            )
        orig_run = json.loads((pub_root / "v03-matrix-run.json").read_text(encoding="utf-8"))
        marker_name = f".v03-matrix-{mat_auth_ref['sha256']}.started.json"
        orig_marker = json.loads((pub_root / marker_name).read_text(encoding="utf-8"))

        run_cases = [
            (lambda r: r.__setitem__("status", "started"), "expected 'complete'"),
            (lambda r: r.__setitem__("stage", "fit"), "expected 'matrix'"),
            (lambda r: r.__setitem__("timestamp_utc", "bad"), "invalid UTC"),
            (
                lambda r: (
                    r["identity"].__setitem__("revision", "0" * 40),
                    r["identity"]["build"].__setitem__("commit", "0" * 40),
                ),
                "identity: disagrees",
            ),
            (
                lambda r: r["authorization"].__setitem__("commit", "0" * 40),
                "authorization: disagrees",
            ),
            (
                lambda r: r.__setitem__("deployment_sha256", "0" * 64),
                "deployment_sha256: disagrees",
            ),
            (lambda r: r.__setitem__("artifacts", []), "expected non-empty list"),
            (
                lambda r: r["artifacts"].append(dict(r["artifacts"][0])),
                "duplicate artifact path",
            ),
            (
                lambda r: r["artifacts"].reverse(),
                "must be sorted and match stage outputs",
            ),
        ]
        for mut, pat in run_cases:
            bad_r = copy.deepcopy(orig_run)
            mut(bad_r)
            _write_canonical(pub_root / "v03-matrix-run.json", bad_r)
            with pytest.raises(entry.CheckError, match=pat):
                entry.load_and_verify_producer_run(
                    pub_dir,
                    expected_stage="matrix",
                    expected_auth=mat_auth,
                    expected_auth_ref=mat_auth_ref,
                    expected_deployment_sha256=mat_auth["deployment_sha256"],
                )
        _write_canonical(pub_root / "v03-matrix-run.json", orig_run)

        marker_cases = [
            (lambda m: m.__setitem__("status", "complete"), "expected 'started'"),
            (lambda m: m.__setitem__("stage", "fit"), "expected 'matrix'"),
            (lambda m: m.__setitem__("timestamp_utc", "bad"), "invalid UTC"),
            (
                lambda m: (
                    m["identity"].__setitem__("revision", "0" * 40),
                    m["identity"]["build"].__setitem__("commit", "0" * 40),
                ),
                "identity: disagrees",
            ),
            (
                lambda m: m["authorization"].__setitem__("commit", "0" * 40),
                "authorization: disagrees",
            ),
            (
                lambda m: m.__setitem__("deployment_sha256", "0" * 64),
                "deployment_sha256: disagrees",
            ),
        ]
        for mut, pat in marker_cases:
            bad_m = copy.deepcopy(orig_marker)
            mut(bad_m)
            bad_m_sha = _write_canonical(pub_root / marker_name, bad_m)
            patched_run = copy.deepcopy(orig_run)
            for item in patched_run["artifacts"]:
                if item["path"] == marker_name:
                    item["sha256"] = bad_m_sha
            _write_canonical(pub_root / "v03-matrix-run.json", patched_run)
            with pytest.raises(entry.CheckError, match=pat):
                entry.load_and_verify_producer_run(
                    pub_dir,
                    expected_stage="matrix",
                    expected_auth=mat_auth,
                    expected_auth_ref=mat_auth_ref,
                    expected_deployment_sha256=mat_auth["deployment_sha256"],
                )
        _write_canonical(pub_root / marker_name, orig_marker)
        _write_canonical(pub_root / "v03-matrix-run.json", orig_run)

        # 4. Matrix & inventory family row gates + top-level gates + load_and_verify refs
        mat_row_cases = [
            (lambda rows: rows.pop(), "expected 3612 rows"),
            (lambda rows: rows[0].__setitem__("source", "unregistered"), "invalid source"),
            (
                lambda rows: rows[0].__setitem__("source", "gb10-v02-attention"),
                "does not belong to gemm",
            ),
            (lambda rows: rows[0].__setitem__("device", "rtx4070"), "device: mismatch"),
            (
                lambda rows: rows[0].__setitem__("original_split", "holdout"),
                "original_split: mismatch",
            ),
            (lambda rows: rows[0].__setitem__("case_id", ""), "case_id: expected non-empty str"),
            (
                lambda rows: rows[0].__setitem__("config_id", ""),
                "config_id: expected non-empty str",
            ),
            (lambda rows: rows[0].__setitem__("cache", "hot"), "cache: expected 'cold' or 'warm'"),
            (
                lambda rows: rows[0].__setitem__("sample_count", 29),
                "sample_count: expected int == 30",
            ),
            (
                lambda rows: rows[0].__setitem__("measured_ns", 0.0),
                "measured_ns: expected positive",
            ),
            (lambda rows: rows[0]["tile"]["values"].pop(), "expected list of 13 floats"),
            (
                lambda rows: rows[0]["tile"]["values"].__setitem__(0, float("nan")),
                "expected finite float",
            ),
            (
                lambda rows: rows[0]["tile"].__setitem__("wave_floor_ns", 0.0),
                "wave_floor_ns: expected positive",
            ),
            (lambda rows: rows[0]["tile"].__setitem__("waves", 0), "waves: expected positive int"),
            (
                lambda rows: rows[0]["tile"].__setitem__("launch_ns", -1.0),
                "launch_ns: expected nonnegative",
            ),
        ]
        for mut, pat in mat_row_cases:
            rows = copy.deepcopy(env["matrix_obj"]["families"]["gemm"])
            mut(rows)
            with pytest.raises(entry.CheckError, match=pat):
                entry._validate_matrix_family_rows(rows, family="gemm")

        # Per-source count mismatch despite correct total (swap one row from primary to secondary)
        bad_counts = copy.deepcopy(env["matrix_obj"]["families"]["gemm"])
        bad_counts[0]["source"] = "gb10-phase2-secondary"
        bad_counts[0]["original_split"] = "holdout"
        bad_counts[0]["case_id"] = "case-zzzz"
        bad_counts.sort(key=lambda r: (r["source"], r["case_id"], r["config_id"], r["cache"]))
        with pytest.raises(entry.CheckError, match="per-source row counts disagree"):
            entry._validate_matrix_family_rows(bad_counts, family="gemm")

        inv_row_cases = [
            (lambda rows: rows.pop(), "expected 3612 rows"),
            (
                lambda rows: rows[0].__setitem__("source", "gb10-v02-attention"),
                "invalid source for gemm",
            ),
            (lambda rows: rows[0].__setitem__("case_id", ""), "case_id: expected non-empty str"),
            (
                lambda rows: rows[0].__setitem__("config_id", ""),
                "config_id: expected non-empty str",
            ),
            (lambda rows: rows[0].__setitem__("cache", "hot"), "cache: expected 'cold' or 'warm'"),
            (lambda rows: rows[0].__setitem__("report_sha256", ["0" * 64]), "list of 3 SHA-256"),
            (lambda rows: rows.__setitem__(0, copy.deepcopy(rows[1])), "strictly increasing"),
        ]
        for mut, pat in inv_row_cases:
            irows = copy.deepcopy(env["inv_obj"]["families"]["gemm"])
            mut(irows)
            with pytest.raises(entry.CheckError, match=pat):
                entry._validate_inventory_family_rows(irows, family="gemm")

        env_rec_ref = env["matrix_obj"]["environment_receipt"]
        top_cases = [
            (
                lambda m, _i: (
                    m["identity"].__setitem__("revision", "0" * 40),
                    m["identity"]["build"].__setitem__("commit", "0" * 40),
                ),
                "matrix.identity: disagrees",
            ),
            (
                lambda _m, i: (
                    i["identity"].__setitem__("revision", "0" * 40),
                    i["identity"]["build"].__setitem__("commit", "0" * 40),
                ),
                "row_inventory.identity: disagrees",
            ),
            (
                lambda m, _i: m.__setitem__("historical_inputs_sha256", "0" * 64),
                "matrix.historical_inputs_sha256",
            ),
            (
                lambda _m, i: i.__setitem__("historical_inputs_sha256", "0" * 64),
                "row_inventory.historical_inputs_sha256",
            ),
            (lambda m, _i: m.__setitem__("fit_code_sha256", {}), "matrix.fit_code_sha256"),
            (
                lambda m, _i: m["environment_receipt"].__setitem__("sha256", "0" * 64),
                "matrix.environment_receipt",
            ),
            (
                lambda m, _i: m["families"]["gemm"][0].__setitem__("case_id", "case-000"),
                "ordered keys disagree",
            ),
        ]
        for mut, pat in top_cases:
            m_copy = copy.deepcopy(env["matrix_obj"])
            i_copy = copy.deepcopy(env["inv_obj"])
            mut(m_copy, i_copy)
            with pytest.raises(entry.CheckError, match=pat):
                entry.validate_official_matrix_and_inventory(
                    m_copy, i_copy, matrix_auth=mat_auth, expected_env_receipt_ref=env_rec_ref
                )

        run_arts = {a["path"]: a["sha256"] for a in orig_run["artifacts"]}
        with pytest.raises(entry.CheckError, match="matrix: reference disagrees"):
            entry.load_and_verify_official_matrix_and_inventory(
                pub_dir,
                matrix_auth=mat_auth,
                matrix_run_artifacts=run_arts,
                expected_env_receipt_ref=env_rec_ref,
                expected_matrix_ref={"path": "v03-fit-matrix.json", "sha256": "0" * 64},
            )
        with pytest.raises(entry.CheckError, match="row_inventory: reference disagrees"):
            entry.load_and_verify_official_matrix_and_inventory(
                pub_dir,
                matrix_auth=mat_auth,
                matrix_run_artifacts=run_arts,
                expected_env_receipt_ref=env_rec_ref,
                expected_inventory_ref={"path": "v03-fit-row-inventory.json", "sha256": "0" * 64},
            )

        # 5. _recheck_checker_runtime_after (all 4 guards exercised directly, not mocked away)
        with monkeypatch.context() as mp:
            bad_after = copy.deepcopy(ctx["checker_environment"])
            bad_after["architecture"] = "aarch64"
            mp.setattr(entry, "observe_and_verify_checker_environment", lambda _e, _d: bad_after)
            with pytest.raises(entry.CheckError, match="after observation disagrees"):
                entry._recheck_checker_runtime_after(ctx)

        with monkeypatch.context() as mp:
            mp.setattr(
                entry,
                "observe_and_verify_checker_environment",
                lambda _e, _d: ctx["checker_environment"],
            )
            mp.setattr(entry, "verify_standard_library", lambda _s: ["/other/stdlib"])
            with pytest.raises(entry.CheckError, match="after stdlib roots disagree"):
                entry._recheck_checker_runtime_after(ctx)

        with monkeypatch.context() as mp:
            mp.setattr(
                entry,
                "observe_and_verify_checker_environment",
                lambda _e, _d: ctx["checker_environment"],
            )
            mp.setattr(entry, "verify_standard_library", lambda _s: ctx["stdlib_roots"])
            mp.setattr(
                entry,
                "verify_checker_import_paths",
                lambda *_a, **_kw: (_ for _ in ()).throw(entry.CheckError("sentinel_after_ip")),
            )
            with pytest.raises(entry.CheckError, match="sentinel_after_ip"):
                entry._recheck_checker_runtime_after(ctx)

        with monkeypatch.context() as mp:
            mp.setattr(
                entry,
                "observe_and_verify_checker_environment",
                lambda _e, _d: ctx["checker_environment"],
            )
            mp.setattr(entry, "verify_standard_library", lambda _s: ctx["stdlib_roots"])
            mp.setattr(entry, "verify_checker_import_paths", lambda *_a, **_kw: [])
            mp.setattr(
                entry,
                "verify_loaded_checker_modules",
                lambda **_kw: (_ for _ in ()).throw(entry.CheckError("sentinel_after_mods")),
            )
            with pytest.raises(entry.CheckError, match="sentinel_after_mods"):
                entry._recheck_checker_runtime_after(ctx)

        with monkeypatch.context() as mp:
            mp.setattr(
                entry,
                "observe_and_verify_checker_environment",
                lambda _e, _d: ctx["checker_environment"],
            )
            mp.setattr(entry, "verify_standard_library", lambda _s: ctx["stdlib_roots"])
            mp.setattr(entry, "verify_checker_import_paths", lambda *_a, **_kw: [])
            mp.setattr(entry, "verify_loaded_checker_modules", lambda **_kw: {})
            assert entry._recheck_checker_runtime_after(ctx) == ctx["checker_environment"]

        # 6. _run_stage_comparison unknown subcommand
        with pytest.raises(entry.CheckError, match="unknown subcommand"):
            entry._run_stage_comparison("stage99", ctx)
    finally:
        ctx["private_dir"].close()
        ctx["public_dir"].close()


def test_p2_b3_stage2_bundle_and_v9_crosscheck_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    env = _make_stage2_synthetic_env(tmp_path / "b3_s2", monkeypatch)
    ctx = env["ctx"]  # type: ignore[assignment]
    pub_root: Path = env["pub_root"]  # type: ignore[assignment]
    pub_dir = ctx["public_dir"]
    mat_auth = env["matrix_auth"]
    fit_auth = env["fit_auth"]
    fit_env_ref = env["fit_env_ref"]
    orig_s1 = json.loads((pub_root / entry.STAGE1_RECEIPT_FILENAME).read_text(encoding="utf-8"))
    try:
        # 1. load_and_verify_stage1_pass_receipt (all 7 guards)
        s1_cases = [
            (
                lambda r: (
                    r.__setitem__("status", "FAIL"),
                    r["families"]["gemm"].__setitem__("pass", False),
                    r["families"]["gemm"].__setitem__(
                        "failures", [{"rule": "coverage", "row_index": None, "field": None}]
                    ),
                ),
                "requires Stage 1 status == 'PASS'",
            ),
            (
                lambda r: (
                    r["identity"].__setitem__("revision", "0" * 40),
                    r["identity"]["build"].__setitem__("commit", "0" * 40),
                ),
                "stage1_receipt.identity: disagrees",
            ),
            (
                lambda r: r["comparison_code_sha256"].__setitem__(
                    "validation/v03_check_fit.py", "0" * 64
                ),
                "comparison_code_sha256: disagrees",
            ),
            (
                lambda r: r["matrix_run"].__setitem__("sha256", "0" * 64),
                "stage1_receipt.matrix_run: disagrees",
            ),
            (
                lambda r: r["matrix"].__setitem__("sha256", "0" * 64),
                "stage1_receipt.matrix: disagrees",
            ),
            (
                lambda r: r["row_inventory"].__setitem__("sha256", "0" * 64),
                "stage1_receipt.row_inventory: disagrees",
            ),
        ]
        os.chmod(pub_root / entry.STAGE1_RECEIPT_FILENAME, 0o644)
        for mut, pat in s1_cases:
            bad_s1 = copy.deepcopy(orig_s1)
            mut(bad_s1)
            bad_sha = _write_canonical(pub_root / entry.STAGE1_RECEIPT_FILENAME, bad_s1)
            fa = copy.deepcopy(fit_auth)
            fa["stage1_receipt"] = {"path": entry.STAGE1_RECEIPT_FILENAME, "sha256": bad_sha}
            with pytest.raises(entry.CheckError, match=pat):
                entry.load_and_verify_stage1_pass_receipt(
                    pub_dir, matrix_auth=mat_auth, fit_auth=fa
                )
        _write_canonical(pub_root / entry.STAGE1_RECEIPT_FILENAME, orig_s1)

        # 2. validate_fit_bundle (all 16 guards)
        bundle_cases = [
            (
                lambda b: (
                    b["identity"].__setitem__("revision", "0" * 40),
                    b["identity"]["build"].__setitem__("commit", "0" * 40),
                ),
                "fit_bundle.identity: disagrees",
            ),
            (
                lambda b: b.__setitem__("historical_inputs_sha256", "0" * 64),
                "fit_bundle.historical_inputs_sha256",
            ),
            (lambda b: b.__setitem__("fit_code_sha256", {}), "fit_bundle.fit_code_sha256"),
            (lambda b: b["matrix"].__setitem__("sha256", "0" * 64), "fit_bundle.matrix: disagrees"),
            (
                lambda b: b["row_inventory"].__setitem__("sha256", "0" * 64),
                "fit_bundle.row_inventory: disagrees",
            ),
            (
                lambda b: b["environment_receipt"].__setitem__("sha256", "0" * 64),
                "fit_bundle.environment_receipt: disagrees",
            ),
            (
                lambda b: b["build_receipt"].__setitem__("sha256", "0" * 64),
                "fit_bundle.build_receipt: must byte-bind",
            ),
            (
                lambda b: b["sources"]["gb10-v02-gemm"].__setitem__("rows", 999),
                "metadata or row count mismatch",
            ),
            (lambda b: b["settings"].__setitem__("target", "wrong"), "settings.target: mismatch"),
            (
                lambda b: b["settings"].__setitem__("normalization", "wrong"),
                "settings.normalization: mismatch",
            ),
            (lambda b: b["settings"].__setitem__("ridge_penalty", 1), "expected float 1.0"),
            (lambda b: b["fits"]["gemm"]["target"].pop(), "target: wrong length"),
            (
                lambda b: b["fits"]["gemm"]["target"].__setitem__(0, -1.0),
                "expected finite nonnegative float",
            ),
            (lambda b: b["fits"]["gemm"]["coefficients"]["center"].pop(), "center: wrong length"),
            (
                lambda b: b["fits"]["gemm"]["coefficients"]["weights"].__setitem__(0, float("inf")),
                "expected finite float",
            ),
            (
                lambda b: b["fits"]["gemm"]["coefficients"].__setitem__("intercept", float("nan")),
                "intercept: expected finite float",
            ),
        ]
        for mut, pat in bundle_cases:
            bb = copy.deepcopy(env["bundle_obj"])
            mut(bb)
            with pytest.raises(entry.CheckError, match=pat):
                entry.validate_fit_bundle(
                    bb, matrix_auth=mat_auth, fit_auth=fit_auth, fit_env_receipt_ref=fit_env_ref
                )

        # 3. compare_stage1_family & compare_stage2_family v9 cross-check conflict guards
        ref_rows = env["reference_data"]["families"]["attention"]
        ref_inv_map = env["reference_data"]["inventory_sha256"]["attention"]
        off_inv = [
            {
                "source": r["source"],
                "case_id": r["case_id"],
                "config_id": r["config_id"],
                "cache": r["cache"],
                "report_sha256": ref_inv_map[
                    (r["source"], r["case_id"], r["config_id"], r["cache"])
                ],
            }
            for r in ref_rows
        ]
        cand_attn = env["bundle_obj"]["fits"]["attention"]

        with pytest.raises(entry.CheckError, match="invalid family"):
            entry.compare_stage1_family(ref_rows, off_inv, ref_rows, ref_inv_map, family="bad")
        with pytest.raises(entry.CheckError, match="row count must equal"):
            entry.compare_stage1_family(
                ref_rows[:-1], off_inv, ref_rows, ref_inv_map, family="attention"
            )

        with monkeypatch.context() as mp:
            mp.setattr(
                checker,
                "compare_feature_matrices",
                lambda *_a, **_kw: {"checked_rows": 0, "pass": True},
            )
            with pytest.raises(entry.CheckError, match="v9 checked_rows implementation conflict"):
                entry.compare_stage1_family(
                    ref_rows, off_inv, ref_rows, ref_inv_map, family="attention"
                )
        with monkeypatch.context() as mp:
            mp.setattr(
                checker,
                "compare_feature_matrices",
                lambda *_a, **_kw: {"checked_rows": 1128, "pass": False},
            )
            with pytest.raises(entry.CheckError, match="v9 pass/fail implementation conflict"):
                entry.compare_stage1_family(
                    ref_rows, off_inv, ref_rows, ref_inv_map, family="attention"
                )

        with pytest.raises(entry.CheckError, match="invalid family"):
            entry.compare_stage2_family(
                ref_rows, off_inv, ref_rows, ref_inv_map, cand_attn, family="bad"
            )
        with pytest.raises(entry.CheckError, match="row count must equal"):
            entry.compare_stage2_family(
                ref_rows[:-1], off_inv, ref_rows, ref_inv_map, cand_attn, family="attention"
            )
        bad_inv_map = dict(ref_inv_map)
        first_k = next(iter(bad_inv_map))
        bad_inv_map[first_k] = ["0" * 64, "1" * 64, "2" * 64]
        with pytest.raises(entry.CheckError, match="report_sha256 mismatch"):
            entry.compare_stage2_family(
                ref_rows, off_inv, ref_rows, bad_inv_map, cand_attn, family="attention"
            )

        with monkeypatch.context() as mp:
            mp.setattr(
                checker, "compute_target", lambda *_a: (_ for _ in ()).throw(ValueError("boom"))
            )
            with pytest.raises(entry.CheckError, match="unable to compute reference target"):
                entry.compare_stage2_family(
                    ref_rows, off_inv, ref_rows, ref_inv_map, cand_attn, family="attention"
                )
        with monkeypatch.context() as mp:
            mp.setattr(checker, "compute_target", lambda *_a: -1.0)
            with pytest.raises(entry.CheckError, match="invalid computed reference target"):
                entry.compare_stage2_family(
                    ref_rows, off_inv, ref_rows, ref_inv_map, cand_attn, family="attention"
                )
        with monkeypatch.context() as mp:
            mp.setattr(
                checker,
                "compare_feature_matrices",
                lambda *_a, **_kw: {"checked_rows": 0, "pass": True},
            )
            with pytest.raises(entry.CheckError, match="Class A v9 cross-check conflict"):
                entry.compare_stage2_family(
                    ref_rows, off_inv, ref_rows, ref_inv_map, cand_attn, family="attention"
                )
        with monkeypatch.context() as mp:
            mp.setattr(
                checker,
                "solve_reference_decimal",
                lambda *_a: (_ for _ in ()).throw(ValueError("singular")),
            )
            with pytest.raises(entry.CheckError, match="reference Decimal solver failed"):
                entry.compare_stage2_family(
                    ref_rows, off_inv, ref_rows, ref_inv_map, cand_attn, family="attention"
                )

        orig_eval = checker.evaluate_candidate_fit
        for patch_eval, pat in (
            (lambda c, r: {"metrics_a_to_e": None}, "returned invalid metrics"),
            (
                lambda c, r: {
                    **orig_eval(c, r),
                    "metrics_a_to_e": {
                        **orig_eval(c, r)["metrics_a_to_e"],
                        "a_center_max_over_scale": "999",
                    },
                },
                "a..d maxima cross-check conflict",
            ),
            (
                lambda c, r: {
                    **orig_eval(c, r),
                    "metrics_a_to_e": {**orig_eval(c, r)["metrics_a_to_e"], "e_rows_checked": 0},
                },
                "e_rows_checked conflict",
            ),
            (
                lambda c, r: {**orig_eval(c, r), "failed_checks": ["B_a_center"]},
                "failed_checks conflict",
            ),
            (
                lambda c, r: {**orig_eval(c, r), "pass": False},
                "Class B pass/fail conflict",
            ),
            (
                lambda c, r: {
                    **orig_eval(c, r),
                    "metrics_a_to_e": {
                        **orig_eval(c, r)["metrics_a_to_e"],
                        "e_predict_max_rel": "999",
                    },
                },
                "e_predict_max_rel conflict",
            ),
            (
                lambda c, r: {
                    **orig_eval(c, r),
                    "metrics_a_to_e": {
                        **orig_eval(c, r)["metrics_a_to_e"],
                        "e_worst_row": {"row_idx": 9999},
                    },
                },
                "e_worst_row conflict",
            ),
            (
                lambda c, r: {
                    **orig_eval(c, r),
                    "descriptive_parameters": {"kappa_inf_ref": "bad"},
                },
                "kappa_inf_ref",
            ),
        ):
            with monkeypatch.context() as mp:
                mp.setattr(checker, "evaluate_candidate_fit", patch_eval)
                with pytest.raises(entry.CheckError, match=pat):
                    entry.compare_stage2_family(
                        ref_rows, off_inv, ref_rows, ref_inv_map, cand_attn, family="attention"
                    )
    finally:
        ctx["private_dir"].close()
        ctx["public_dir"].close()


def test_p2_b3_historical_ir_r05_old_index_and_closure_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. verify_ir_index_and_files guards
    ir_root = tmp_path / "ir_g"
    ir_root.mkdir()
    tsv_bad_utf8 = b"\xff\xfe"
    with monkeypatch.context() as mp:
        mp.setattr(entry, "IR_INDEX_SHA256", hashlib.sha256(tsv_bad_utf8).hexdigest())
        mp.setattr(entry, "IR_EXPECTED_COUNT", 0)
        with pytest.raises(entry.CheckError, match="invalid UTF-8"):
            entry.verify_ir_index_and_files(str(ir_root), tsv_bad_utf8)
    for bad_tsv, pat in (
        (b"wrong\theader\n", "invalid header"),
        (b"cohort\tcase\tconfiguration\tir_sha256\na\tb\n", "malformed row"),
        (b"cohort\tcase\tconfiguration\tir_sha256\na\tb\tc\tnotsha\n", "invalid field in row"),
        (
            f"cohort\tcase\tconfiguration\tir_sha256\na\tb\tc\t{'1' * 64}\na\tb\tc\t{'1' * 64}\n".encode(),
            "duplicate",
        ),
        (
            f"cohort\tcase\tconfiguration\tir_sha256\na\tb\tc\t{'1' * 64}\n".encode(),
            "expected 2 entries",
        ),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(entry, "IR_INDEX_SHA256", hashlib.sha256(bad_tsv).hexdigest())
            mp.setattr(entry, "IR_EXPECTED_COUNT", 2)
            with pytest.raises(entry.CheckError, match=pat):
                entry.verify_ir_index_and_files(str(ir_root), bad_tsv)

    # 2. parse_old_training_index guards
    with pytest.raises(entry.CheckError, match="invalid family"):
        entry.parse_old_training_index(b"{}", family="bad")

    # 3. reconcile_attention_launch_failed guards
    with pytest.raises(entry.CheckError, match="expected exactly 3 sessions"):
        entry.reconcile_attention_launch_failed([{}], expected_configs={"c0"})
    with pytest.raises(entry.CheckError, match="invalid config record"):
        entry.reconcile_attention_launch_failed(
            [{"c0": "bad"}, {"c0": {}}, {"c0": {}}], expected_configs={"c0"}
        )
    with pytest.raises(entry.CheckError, match="disallowed status"):
        entry.reconcile_attention_launch_failed(
            [{"c0": {"status": "unknown"}}, {"c0": {"status": "ok"}}, {"c0": {"status": "ok"}}],
            expected_configs={"c0"},
        )

    # 4. scan_checker_closure guards (empty roots, duplicate approved sites, syntax error)
    with pytest.raises(entry.CheckError, match="roots must be non-empty"):
        entry.scan_checker_closure(str(REPO_ROOT), roots=[])
    with pytest.raises(entry.CheckError, match="duplicate entry"):
        entry.scan_checker_closure(
            str(REPO_ROOT),
            approved_sites=[
                entry.APPROVED_CHECKER_LAUNCH_SITES[0],
                entry.APPROVED_CHECKER_LAUNCH_SITES[0],
            ],
        )
    syn_dir = tmp_path / "syn_err"
    (syn_dir / "validation").mkdir(parents=True)
    (syn_dir / "validation" / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    with pytest.raises(entry.CheckError, match="failed to parse"):
        entry.scan_checker_closure(str(syn_dir), roots=["validation/broken.py"], approved_sites=[])


def test_p2_b6_b7_decisions33a_marker_shadowing_stdio_and_early_sigint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    entry_file = Path(entry.__file__).resolve()
    checker_file = entry_file.parent / "v03_fit_checker.py"
    ext_suffix = entry.importlib.machinery.EXTENSION_SUFFIXES[0]

    # 1. B6 & DECISIONS-33A §1/§3: planted files write a marker if executed; assert marker absent
    shadow_cases = (
        (
            "root_py",
            lambda co, mk: (co / "validation.py").write_text(
                f"from pathlib import Path\nPath({str(mk)!r}).write_text('RAN')\n",
                encoding="utf-8",
            ),
            "shadowing entry at checkout root rejected",
        ),
        (
            "root_pyc",
            lambda co, _mk: (co / "validation.pyc").write_bytes(b"badpyc"),
            "shadowing entry at checkout root rejected",
        ),
        (
            "root_ext",
            lambda co, _mk: (co / f"validation{ext_suffix}").write_bytes(b"badso"),
            "shadowing entry at checkout root rejected",
        ),
        (
            "init_py",
            lambda co, mk: (co / "validation" / "__init__.py").write_text(
                f"from pathlib import Path\nPath({str(mk)!r}).write_text('RAN')\n",
                encoding="utf-8",
            ),
            "shadowing validation/__init__ rejected",
        ),
        (
            "preauth_pkg_dir",
            lambda co, mk: (
                (co / "validation" / "v03_fit_checker").mkdir(),
                (co / "validation" / "v03_fit_checker" / "__init__.py").write_text(
                    f"from pathlib import Path\nPath({str(mk)!r}).write_text('RAN')\n",
                    encoding="utf-8",
                ),
            ),
            "shadowing directory/entry validation/v03_fit_checker rejected",
        ),
        (
            "preauth_pyc",
            lambda co, _mk: (co / "validation" / "v03_fit_checker.pyc").write_bytes(b"badpyc"),
            "shadowing pre-auth module file validation/v03_fit_checker.pyc rejected",
        ),
        (
            "preauth_ext",
            lambda co, _mk: (co / "validation" / f"v03_fit_checker{ext_suffix}").write_bytes(
                b"badso"
            ),
            "shadowing pre-auth module file",
        ),
    )
    for cname, plant_fn, exp_pat in shadow_cases:
        co = tmp_path / f"sh_{cname}"
        (co / "validation").mkdir(parents=True)
        shutil.copy2(entry_file, co / "validation" / "v03_check_fit.py")
        shutil.copy2(checker_file, co / "validation" / "v03_fit_checker.py")
        marker = tmp_path / f"marker_{cname}.txt"
        plant_fn(co, marker)

        # Direct unit assertion on _verify_no_validation_shadowing
        with pytest.raises(entry.CheckError, match=exp_pat):
            entry._verify_no_validation_shadowing(str(co))

        # Real -I -S -B file entry: refused, exit 2, marker NOT created (never imported)
        proc = subprocess.run(
            [
                os.path.realpath("/usr/bin/python3"),
                "-I",
                "-S",
                "-B",
                str(co / "validation" / "v03_check_fit.py"),
                "stage1",
                "--deployment",
                str(tmp_path / "v03-matrix-deployment.json"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, (cname, proc.returncode, proc.stderr)
        assert proc.stdout == ""
        assert proc.stderr == f"{entry.PUBLIC_ERR_CHECK_FAILED}\n"
        assert not marker.exists(), f"Planted file was executed for {cname}"

    # T02: bootstrap_checker_context itself calls _verify_no_validation_shadowing
    t02_co = tmp_path / "t02_co"
    (t02_co / "validation").mkdir(parents=True)
    (t02_co / "validation" / "v03_fit_checker.py").write_text("# ok\n", encoding="utf-8")
    (t02_co / "validation.py").write_text("# shadow\n", encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(entry, "verify_isolated_startup_flags", lambda: None)
        mp.setattr(entry, "verify_no_forbidden_preauth_modules", lambda: None)
        mp.setattr(entry, "__file__", str(t02_co / "validation" / "v03_check_fit.py"))
        mp.setattr(entry, "verify_default_sys_path", lambda p, **_kw: list(p))
        with pytest.raises(entry.CheckError, match="shadowing entry at checkout root rejected"):
            entry.bootstrap_checker_context(
                stage="matrix",
                deployment_path="/opt/v03/v03-matrix-deployment.json",
                default_sys_path=["/usr/lib/python3.12"],
            )

    # T08: lstat OSError (non-FileNotFoundError) at checkout root fails closed
    t08_co = tmp_path / "t08_co"
    (t08_co / "validation").mkdir(parents=True)
    orig_lstat = os.lstat

    def _perm_lstat(path, *args, **kwargs):
        if str(path).startswith("validation."):
            raise PermissionError("denied")
        return orig_lstat(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(os, "lstat", _perm_lstat)
        with pytest.raises(entry.CheckError, match="lstat failed"):
            entry._verify_no_validation_shadowing(str(t08_co))

    # 2. T14-T16 & DECISIONS-33A §3: real -I -S -B chatter module MUST actually import (marker exists!)
    # and all 4 outputs (print stdout, print stderr, os.write fd 1, os.write fd 2) must leave zero trace
    chat_co = tmp_path / "chat_verified"
    (chat_co / "validation").mkdir(parents=True)
    shutil.copy2(entry_file, chat_co / "validation" / "v03_check_fit.py")
    imported_marker = tmp_path / "chat_imported.marker"
    chat_code = (
        "import os as _os, sys as _sys\n"
        f"open({str(imported_marker)!r}, 'w').write('IMPORTED')\n"
        "print('NOISE_PRINT_STDOUT', flush=True)\n"
        "print('NOISE_PRINT_STDERR', file=_sys.stderr, flush=True)\n"
        "_os.write(1, b'NOISE_RAW_FD1\\n')\n"
        "_os.write(2, b'NOISE_RAW_FD2\\n')\n"
    )
    orig_checker_src = checker_file.read_text(encoding="utf-8")
    future_hdr = "from __future__ import annotations\n"
    assert future_hdr in orig_checker_src
    (chat_co / "validation" / "v03_fit_checker.py").write_text(
        orig_checker_src.replace(future_hdr, future_hdr + chat_code, 1),
        encoding="utf-8",
    )
    real_sys_py = os.path.realpath("/usr/bin/python3")
    proc_chat = subprocess.run(
        [
            real_sys_py,
            "-I",
            "-S",
            "-B",
            str(chat_co / "validation" / "v03_check_fit.py"),
            "stage1",
            "--deployment",
            str(tmp_path / "v03-matrix-deployment.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_chat.returncode == 2
    assert imported_marker.exists(), "v03_fit_checker must actually have been imported"
    assert "NOISE_PRINT_STDOUT" not in proc_chat.stdout
    assert "NOISE_RAW_FD1" not in proc_chat.stdout
    assert "NOISE_PRINT_STDERR" not in proc_chat.stderr
    assert "NOISE_RAW_FD2" not in proc_chat.stderr
    assert proc_chat.stdout == ""
    assert proc_chat.stderr == f"{entry.PUBLIC_ERR_CHECK_FAILED}\n"

    # 3. T18 & T19: sys.stderr is None and broken saved_stderr_fd both ignored safely
    with monkeypatch.context() as mp:
        mp.setattr(sys, "stderr", None)
        entry._write_public_error("ignored")
        assert entry.main(["stage1"]) == 2
    entry._write_public_error("ignored", stderr_fd=999999, use_saved_fd=True)

    # 4. B7 & DECISIONS-33A §2: SIGINT during late module-level body exits 130 with empty stderr
    src_text = entry_file.read_text(encoding="utf-8")
    b7_co = tmp_path / "b7_late_sigint"
    (b7_co / "validation").mkdir(parents=True)
    b7_entry = b7_co / "validation" / "v03_check_fit.py"
    needle = 'FORMAL_GIT_EXECUTABLE = "/usr/bin/git"\n'
    assert needle in src_text
    b7_entry.write_text(
        src_text.replace(needle, needle + "os.kill(os.getpid(), signal.SIGINT)\n", 1),
        encoding="utf-8",
    )
    proc_b7 = subprocess.run(
        [
            NO_SYMLINK_PYTHON,
            "-I",
            "-S",
            "-B",
            str(b7_entry),
            "stage1",
            "--deployment",
            str(tmp_path / "v03-matrix-deployment.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_b7.returncode == 130
    assert proc_b7.stdout == ""
    assert proc_b7.stderr == ""


def test_p2_b5_decision_logic_23_mutations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 1. Class A isolated per-field mutations (A05, A06, A07, A08, A09, A13, A14, A18)
    base_row = {
        "source": "gb10-v02-gemm",
        "device": "gb10",
        "original_split": "holdout",
        "case_id": "c0",
        "config_id": "k0",
        "cache": "warm",
        "sample_count": 30,
        "measured_ns": 10.0,
        "tile": {
            "values": [float(i) for i in range(13)],
            "wave_floor_ns": 5.0,
            "waves": 2,
            "launch_ns": 1.0,
        },
    }
    a_single_cases = (
        ("A05", lambda r: r.__setitem__("sample_count", 30.0), "sample_count"),
        ("A06", lambda r: r.__setitem__("measured_ns", 10.5), "measured_ns"),
        ("A07", lambda r: r.__setitem__("measured_ns", -0.0), "measured_ns"),
        ("A08", lambda r: r["tile"].__setitem__("waves", 3), "tile.waves"),
        ("A09", lambda r: r["tile"].__setitem__("wave_floor_ns", 5.5), "tile.wave_floor_ns"),
        ("A13", lambda r: r["tile"]["values"].__setitem__(5, 99.0), "tile.values[5]"),
        ("A14", lambda r: r["tile"]["values"].__setitem__(12, 99.0), "tile.values[12]"),
    )
    for tag, mut, exp_field in a_single_cases:
        o = copy.deepcopy(base_row)
        r = copy.deepcopy(base_row)
        if tag == "A07":
            o["measured_ns"] = 0.0
        mut(r)
        diffs = entry._compare_class_a_pair(o, r, row_index=3, width=13, compare_target=False)
        assert diffs == [{"rule": "value", "row_index": 3, "field": exp_field}], (tag, diffs)

    # 2. S09 (Stage 1 only attention fails) & S11 (Stage 1 calls _recheck_checker_runtime_after)
    env_s1 = _build_stage1_synthetic_env(tmp_path / "b5_s1_attn_only")
    ctx_s1 = env_s1["ctx"]  # type: ignore[assignment]
    ref_s1 = copy.deepcopy(env_s1["reference_data"])
    ref_s1["families"]["attention"][0]["measured_ns"] = 777.0
    monkeypatch.setattr(entry, "build_independent_historical_reference", lambda _c: ref_s1)
    try:
        # S11: real _recheck_checker_runtime_after failure prevents publication
        with monkeypatch.context() as mp:
            bad_env = copy.deepcopy(ctx_s1["checker_environment"])
            bad_env["architecture"] = "wrong"
            mp.setattr(entry, "observe_and_verify_checker_environment", lambda _e, _d: bad_env)
            with pytest.raises(entry.CheckError, match="after observation disagrees"):
                entry.evaluate_and_publish_stage1(ctx_s1)
            assert not (env_s1["pub_root"] / entry.STAGE1_RECEIPT_FILENAME).exists()  # type: ignore[operator]

        # S09: gemm PASS, attention FAIL -> receipt FAIL, exit 1
        with monkeypatch.context() as mp:
            mp.setattr(
                entry,
                "observe_and_verify_checker_environment",
                lambda _e, _d: ctx_s1["checker_environment"],
            )
            mp.setattr(entry, "verify_standard_library", lambda _s: ctx_s1["stdlib_roots"])
            mp.setattr(entry, "verify_checker_import_paths", lambda *_a, **_kw: [])
            mp.setattr(entry, "verify_loaded_checker_modules", lambda **_kw: {})
            rc_s1 = entry.evaluate_and_publish_stage1(ctx_s1)
        assert rc_s1 == entry.EXIT_FAIL
        s1_pub = json.loads(
            (env_s1["pub_root"] / entry.STAGE1_RECEIPT_FILENAME).read_text(encoding="utf-8")
        )  # type: ignore[operator]
        assert s1_pub["status"] == "FAIL"
        assert s1_pub["families"]["gemm"]["pass"] is True
        assert s1_pub["families"]["attention"]["pass"] is False
    finally:
        ctx_s1["private_dir"].close()
        ctx_s1["public_dir"].close()

    # 3. Class B mutations: B01, B09, B10, B13 (b/c/d), B15, B19, B20, B22, B24, B26
    dec = entry.Decimal
    # B24: _make_difference sets relative=None when reference == 0
    diff_zero, _ = entry._make_difference(
        dec("0.5"), dec("0"), norm_denom=None, dec_str_fn=checker._dec_str
    )
    assert diff_zero["relative"] is None

    env_s2 = _make_stage2_synthetic_env(tmp_path / "b5_s2", monkeypatch)
    ctx_s2 = env_s2["ctx"]  # type: ignore[assignment]
    ref_rows = env_s2["reference_data"]["families"]["attention"]
    ref_inv_map = env_s2["reference_data"]["inventory_sha256"]["attention"]
    off_inv = [
        {
            "source": r["source"],
            "case_id": r["case_id"],
            "config_id": r["config_id"],
            "cache": r["cache"],
            "report_sha256": ref_inv_map[(r["source"], r["case_id"], r["config_id"], r["cache"])],
        }
        for r in ref_rows
    ]
    cand_attn = env_s2["bundle_obj"]["fits"]["attention"]
    try:
        # B01 & B09: exact epsilon (1e-6) must PASS (not >=); B10: tied maxima picks earliest row
        ref_t = copy.deepcopy(ref_rows)
        for r in ref_t:
            r["target"] = checker.compute_target(r["measured_ns"], r["tile"])
        rf = checker.solve_reference_decimal(ref_t)
        dref = rf["_dec"]
        # Force exact equality |c_off[0] - c_ref[0]| / s_ref[0] == Decimal('0.000001') using mocked ref_fit
        with monkeypatch.context() as mp:
            rf_exact = copy.deepcopy(rf)
            rf_exact["_dec"]["scale"][0] = dec("1")
            rf_exact["_dec"]["center"][0] = dec.from_float(
                cand_attn["coefficients"]["center"][0]
            ) - dec("0.000001")
            mp.setattr(checker, "solve_reference_decimal", lambda _rows: rf_exact)
            res_eps = entry.compare_stage2_family(
                ref_rows, off_inv, ref_rows, ref_inv_map, cand_attn, family="attention"
            )
            assert not any(f["rule"] == "B_a" for f in res_eps["class_b"]["failures"])

        # B09 & B10: exact epsilon on B_e passes, and tied positive maxima selects row 0 (earliest)
        with monkeypatch.context() as mp:
            orig_pred_dec = checker.predict_ns_dec

            def _tie_pred_dec(tile, c, s, i, w):
                # Reference side uses dref["intercept"]; official side uses Decimal.from_float(...)
                if i == dref["intercept"]:
                    return dec("1000000")
                return dec("1000001")  # rel_diff == 1 / 1000000 == exact 0.000001 on every row!

            mp.setattr(checker, "predict_ns_dec", _tie_pred_dec)
            res_tie = entry.compare_stage2_family(
                ref_rows, off_inv, ref_rows, ref_inv_map, cand_attn, family="attention"
            )
            assert res_tie["class_b"]["pass"] is True
            assert res_tie["class_b"]["maxima"]["e"] == "0.000001"
            assert res_tie["class_b"]["e_worst_row"] == {
                "source": ref_rows[0]["source"],
                "case_id": ref_rows[0]["case_id"],
                "config_id": ref_rows[0]["config_id"],
                "cache": ref_rows[0]["cache"],
            }
            mp.setattr(checker, "predict_ns_dec", orig_pred_dec)

        # B13: v9 b/c/d maxima cross-check conflicts
        orig_eval = checker.evaluate_candidate_fit
        for metric_k in ("b_scale_max_rel", "c_intercept_abs", "d_weights_max_abs"):
            with monkeypatch.context() as mp:
                mp.setattr(
                    checker,
                    "evaluate_candidate_fit",
                    lambda c, r, _k=metric_k: {
                        **orig_eval(c, r),
                        "metrics_a_to_e": {**orig_eval(c, r)["metrics_a_to_e"], _k: "999"},
                    },
                )
                with pytest.raises(entry.CheckError, match="a..d maxima cross-check conflict"):
                    entry.compare_stage2_family(
                        ref_rows, off_inv, ref_rows, ref_inv_map, cand_attn, family="attention"
                    )

        # B15: Decimal prediction non-positive triggers arithmetic failure with maxima.e = None
        with monkeypatch.context() as mp:
            mp.setattr(checker, "predict_ns_dec", lambda *_a: dec("0"))
            res_nonpos = entry.compare_stage2_family(
                ref_rows, off_inv, ref_rows, ref_inv_map, cand_attn, family="attention"
            )
            assert res_nonpos["class_b"]["pass"] is False
            assert res_nonpos["class_b"]["maxima"]["e"] is None
            assert res_nonpos["class_b"]["e_worst_row"] is None
            assert any(f["rule"] == "arithmetic" for f in res_nonpos["class_b"]["failures"])

        # B26: invalid residual_l2_approx coerced to None
        with monkeypatch.context() as mp:
            mp.setattr(
                checker,
                "evaluate_candidate_fit",
                lambda c, r: {
                    **orig_eval(c, r),
                    "exact_official_equation_residual": {"l2_residual_80digit_approx": "not-a-dec"},
                },
            )
            res_bad_resid = entry.compare_stage2_family(
                ref_rows, off_inv, ref_rows, ref_inv_map, cand_attn, family="attention"
            )
            assert res_bad_resid["class_b"]["diagnostics"]["residual_l2_approx"] is None
    finally:
        ctx_s2["private_dir"].close()
        ctx_s2["public_dir"].close()

    # B19 (Stage 2 class_a PASS, class_b FAIL -> FAIL) & B20 (class_a FAIL, class_b PASS -> FAIL)
    env_b19 = _make_stage2_synthetic_env(
        tmp_path / "b5_b19",
        monkeypatch,
        mutate_bundle=lambda b: b["fits"]["gemm"]["coefficients"].__setitem__("intercept", 5.0),
    )
    ctx_b19 = env_b19["ctx"]  # type: ignore[assignment]
    monkeypatch.setattr(
        entry, "build_independent_historical_reference", lambda _c: env_b19["reference_data"]
    )
    try:
        assert entry.evaluate_and_publish_stage2(ctx_b19) == entry.EXIT_FAIL
        p19 = json.loads(
            (env_b19["pub_root"] / entry.STAGE2_RECEIPT_FILENAME).read_text(encoding="utf-8")
        )  # type: ignore[operator]
        assert p19["status"] == "FAIL"
        assert p19["families"]["gemm"]["class_a"]["pass"] is True
        assert p19["families"]["gemm"]["class_b"]["pass"] is False
    finally:
        ctx_b19["private_dir"].close()
        ctx_b19["public_dir"].close()

    env_b20 = _make_stage2_synthetic_env(
        tmp_path / "b5_b20",
        monkeypatch,
        mutate_bundle=lambda b: b["fits"]["gemm"]["target"].__setitem__(
            0, b["fits"]["gemm"]["target"][0] + 0.25
        ),
    )
    ctx_b20 = env_b20["ctx"]  # type: ignore[assignment]
    monkeypatch.setattr(
        entry, "build_independent_historical_reference", lambda _c: env_b20["reference_data"]
    )
    try:
        assert entry.evaluate_and_publish_stage2(ctx_b20) == entry.EXIT_FAIL
        p20 = json.loads(
            (env_b20["pub_root"] / entry.STAGE2_RECEIPT_FILENAME).read_text(encoding="utf-8")
        )  # type: ignore[operator]
        assert p20["status"] == "FAIL"
        assert p20["families"]["gemm"]["class_a"]["pass"] is False
        assert p20["families"]["gemm"]["class_b"]["pass"] is True
    finally:
        ctx_b20["private_dir"].close()
        ctx_b20["public_dir"].close()

    # B22: evaluate_and_publish_stage2 refuses non-PASS Stage 1 receipt
    env_b22 = _make_stage2_synthetic_env(tmp_path / "b5_b22", monkeypatch)
    ctx_b22 = env_b22["ctx"]  # type: ignore[assignment]
    try:
        s1_path = env_b22["pub_root"] / entry.STAGE1_RECEIPT_FILENAME  # type: ignore[operator]
        os.chmod(s1_path, 0o644)
        s1_fail = json.loads(s1_path.read_text(encoding="utf-8"))
        s1_fail["status"] = "FAIL"
        s1_fail["families"]["gemm"]["pass"] = False
        s1_fail["families"]["gemm"]["failures"] = [
            {"rule": "coverage", "row_index": None, "field": None}
        ]
        s1_fail_sha = _write_canonical(s1_path, s1_fail)
        ctx_b22["authorizations"]["fit"][0]["stage1_receipt"]["sha256"] = s1_fail_sha
        with pytest.raises(entry.CheckError, match="requires Stage 1 status == 'PASS'"):
            entry.evaluate_and_publish_stage2(ctx_b22)
    finally:
        ctx_b22["private_dir"].close()
        ctx_b22["public_dir"].close()

    # 4. C03, C11, C12: scanner controlled targets os.execv, os.spawnv, os.posix_spawn
    for idx, code in enumerate(
        (
            "import os\nos.execv('/bin/true', ['true'])\n",
            "import os\nos.spawnv(os.P_WAIT, '/bin/true', ['true'])\n",
            "import os\nos.posix_spawn('/bin/true', ['true'], {})\n",
        )
    ):
        d = tmp_path / f"b5_scan_{idx}"
        (d / "validation").mkdir(parents=True)
        (d / "validation" / "m.py").write_text(code, encoding="utf-8")
        with pytest.raises(entry.CheckError, match="unapproved launch or dynamic import"):
            entry.scan_checker_closure(str(d), roots=["validation/m.py"], approved_sites=[])


def test_p2_decisions39_failure_evidence_interrupts_and_sysexit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """DECISIONS-39: evidence write never replaces first error; post-auth KI/SystemExit recorded."""

    def _make_roots(label: str) -> tuple[Path, Path, str, str]:
        base = tmp_path / label
        pub = base / "public"
        priv = base / "private"
        pub.mkdir(parents=True)
        priv.mkdir(parents=True)
        pub_sha = _write_canonical(
            pub / ".v03-root-id.json",
            {
                "schema": "v03-root-id-v1",
                "purpose": "public_output",
                "nonce": hashlib.sha256(f"pub-{label}".encode()).hexdigest()[:32],
            },
        )
        priv_sha = _write_canonical(
            priv / ".v03-root-id.json",
            {
                "schema": "v03-root-id-v1",
                "purpose": "private_evidence",
                "nonce": hashlib.sha256(f"priv-{label}".encode()).hexdigest()[:32],
            },
        )
        return pub, priv, pub_sha, priv_sha

    def _open_ctx(pub: Path, priv: Path, pub_sha: str, priv_sha: str) -> dict[str, object]:
        return {
            "public_dir": entry.VerifiedDirectory(
                str(pub),
                expected_purpose="public_output",
                expected_root_id_sha256=pub_sha,
            ),
            "private_dir": entry.VerifiedDirectory(
                str(priv),
                expected_purpose="private_evidence",
                expected_root_id_sha256=priv_sha,
            ),
        }

    monkeypatch.setattr(
        entry, "prepare_entry_sys_path", lambda: (str(REPO_ROOT), ["/usr/lib/python3.12"])
    )

    # 1. Inject SystemExit into evidence write: swallowed, first error preserved, exit 2, 1 write attempt
    for idx, first_exc in enumerate(
        (RuntimeError("first-runtime-secret"), SystemExit(0)),
    ):
        pub, priv, pub_sha, priv_sha = _make_roots(f"write_sysexit_{idx}")
        attempts: list[dict[str, object]] = []

        def _write_raises_sysexit(
            _d: object,
            _fn: str,
            payload: dict[str, object],
            *,
            role: str,
            _attempts: list[dict[str, object]] = attempts,
        ) -> str:
            _attempts.append(payload)
            raise SystemExit(0)

        monkeypatch.setattr(
            entry,
            "bootstrap_checker_context",
            lambda _p=pub, _r=priv, _ps=pub_sha, _rs=priv_sha, **_kw: _open_ctx(_p, _r, _ps, _rs),
        )
        monkeypatch.setattr(
            entry,
            "_run_stage_comparison",
            lambda _sub, _ctx, _e=first_exc: (_ for _ in ()).throw(_e),
        )
        monkeypatch.setattr(entry, "publish_canonical_json_once", _write_raises_sysexit)

        rc = entry.main(["stage1", "--deployment", "/opt/v03/v03-matrix-deployment.json"])
        cap = capsys.readouterr()
        assert rc == entry.EXIT_ERROR
        assert cap.out == ""
        assert cap.err == f"{entry.PUBLIC_ERR_CHECK_FAILED}\n"
        assert len(attempts) == 1
        recorded_exc = "".join(attempts[0]["exception"])  # type: ignore[arg-type]
        assert type(first_exc).__name__ in recorded_exc
        if isinstance(first_exc, RuntimeError):
            assert "first-runtime-secret" in recorded_exc

    # 2. Inject KeyboardInterrupt into evidence write: re-raised with __cause__ = first_err, 1 write attempt
    for idx, first_exc in enumerate(
        (RuntimeError("first-before-ki"), SystemExit(7)),
    ):
        pub, priv, pub_sha, priv_sha = _make_roots(f"write_ki_{idx}")
        attempts = []

        def _write_raises_ki(
            _d: object,
            _fn: str,
            payload: dict[str, object],
            *,
            role: str,
            _attempts: list[dict[str, object]] = attempts,
        ) -> str:
            _attempts.append(payload)
            raise KeyboardInterrupt("ki-during-write")

        monkeypatch.setattr(
            entry,
            "bootstrap_checker_context",
            lambda _p=pub, _r=priv, _ps=pub_sha, _rs=priv_sha, **_kw: _open_ctx(_p, _r, _ps, _rs),
        )
        monkeypatch.setattr(
            entry,
            "_run_stage_comparison",
            lambda _sub, _ctx, _e=first_exc: (_ for _ in ()).throw(_e),
        )
        monkeypatch.setattr(entry, "publish_canonical_json_once", _write_raises_ki)

        with pytest.raises(KeyboardInterrupt, match="ki-during-write") as exc_info:
            entry.main(["stage1", "--deployment", "/opt/v03/v03-matrix-deployment.json"])
        cap = capsys.readouterr()
        assert exc_info.value.__cause__ is first_exc
        assert cap.out == ""
        assert cap.err == ""
        assert len(attempts) == 1
        assert type(first_exc).__name__ in "".join(attempts[0]["exception"])  # type: ignore[arg-type]

    # Restore real publish_canonical_json_once for real file-write assertions below
    monkeypatch.undo()
    real_publish = entry.publish_canonical_json_once
    monkeypatch.setattr(
        entry, "prepare_entry_sys_path", lambda: (str(REPO_ROOT), ["/usr/lib/python3.12"])
    )

    # 3. Post-auth SystemExit and KeyboardInterrupt in stage1 & stage2: recorded once in failure file
    for sub, dep_name, fail_name in (
        ("stage1", "v03-matrix-deployment.json", "v03-fit-stage1-failure.json"),
        ("stage2", "v03-fit-deployment.json", "v03-fit-stage2-failure.json"),
    ):
        # 3a. Post-auth SystemExit -> exit 2, fixed public line, 1 write attempt, SystemExit recorded
        pub_s, priv_s, pub_s_sha, priv_s_sha = _make_roots(f"post_sysexit_{sub}")
        write_count_s = 0

        def _counting_publish_s(*args: object, **kwargs: object) -> str:
            nonlocal write_count_s
            write_count_s += 1
            return real_publish(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(
            entry,
            "bootstrap_checker_context",
            lambda _p=pub_s, _r=priv_s, _ps=pub_s_sha, _rs=priv_s_sha, **_kw: _open_ctx(
                _p, _r, _ps, _rs
            ),
        )
        monkeypatch.setattr(
            entry,
            "_run_stage_comparison",
            lambda _sub, _ctx: (_ for _ in ()).throw(SystemExit("post-auth-sysexit")),
        )
        monkeypatch.setattr(entry, "publish_canonical_json_once", _counting_publish_s)

        rc_s = entry.main([sub, "--deployment", f"/opt/v03/{dep_name}"])
        cap_s = capsys.readouterr()
        assert rc_s == entry.EXIT_ERROR
        assert cap_s.out == ""
        assert cap_s.err == f"{entry.PUBLIC_ERR_CHECK_FAILED}\n"
        assert write_count_s == 1
        f_s = priv_s / fail_name
        assert f_s.is_file()
        obj_s = json.loads(f_s.read_text(encoding="utf-8"))
        assert obj_s["stage"] == sub
        assert obj_s["public_reason"] == entry.PUBLIC_ERR_CHECK_FAILED
        assert "SystemExit: post-auth-sysexit" in "".join(obj_s["exception"])

        # 3b. Post-auth KeyboardInterrupt -> re-raises KI, empty public output, 1 write attempt, KI recorded
        pub_k, priv_k, pub_k_sha, priv_k_sha = _make_roots(f"post_ki_{sub}")
        write_count_k = 0

        def _counting_publish_k(*args: object, **kwargs: object) -> str:
            nonlocal write_count_k
            write_count_k += 1
            return real_publish(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(
            entry,
            "bootstrap_checker_context",
            lambda _p=pub_k, _r=priv_k, _ps=pub_k_sha, _rs=priv_k_sha, **_kw: _open_ctx(
                _p, _r, _ps, _rs
            ),
        )
        monkeypatch.setattr(
            entry,
            "_run_stage_comparison",
            lambda _sub, _ctx: (_ for _ in ()).throw(KeyboardInterrupt("post-auth-ki")),
        )
        monkeypatch.setattr(entry, "publish_canonical_json_once", _counting_publish_k)

        with pytest.raises(KeyboardInterrupt, match="post-auth-ki"):
            entry.main([sub, "--deployment", f"/opt/v03/{dep_name}"])
        cap_k = capsys.readouterr()
        assert cap_k.out == ""
        assert cap_k.err == ""
        assert write_count_k == 1
        f_k = priv_k / fail_name
        assert f_k.is_file()
        obj_k = json.loads(f_k.read_text(encoding="utf-8"))
        assert obj_k["stage"] == sub
        assert "KeyboardInterrupt: post-auth-ki" in "".join(obj_k["exception"])

    # 3c. Post-auth KeyboardInterrupt + SystemExit during evidence write -> original KI still re-raised
    pub_ks, priv_ks, pub_ks_sha, priv_ks_sha = _make_roots("post_ki_write_sysexit")
    first_ki = KeyboardInterrupt("original-ki-preserved")
    write_count_ks = 0

    def _write_sysexit_on_ki(*_args: object, **_kwargs: object) -> str:
        nonlocal write_count_ks
        write_count_ks += 1
        raise SystemExit(0)

    monkeypatch.setattr(
        entry,
        "bootstrap_checker_context",
        lambda **_kw: _open_ctx(pub_ks, priv_ks, pub_ks_sha, priv_ks_sha),
    )
    monkeypatch.setattr(
        entry,
        "_run_stage_comparison",
        lambda _sub, _ctx: (_ for _ in ()).throw(first_ki),
    )
    monkeypatch.setattr(entry, "publish_canonical_json_once", _write_sysexit_on_ki)

    with pytest.raises(KeyboardInterrupt) as ks_info:
        entry.main(["stage1", "--deployment", "/opt/v03/v03-matrix-deployment.json"])
    assert ks_info.value is first_ki
    assert write_count_ks == 1
    assert capsys.readouterr() == ("", "")

    # 3d. Post-auth KeyboardInterrupt + second KeyboardInterrupt during write -> ki2.__cause__ is first_ki
    pub_kk, priv_kk, pub_kk_sha, priv_kk_sha = _make_roots("post_ki_write_ki")
    second_ki = KeyboardInterrupt("second-ki-during-write")
    write_count_kk = 0

    def _write_ki_on_ki(*_args: object, **_kwargs: object) -> str:
        nonlocal write_count_kk
        write_count_kk += 1
        raise second_ki

    monkeypatch.setattr(
        entry,
        "bootstrap_checker_context",
        lambda **_kw: _open_ctx(pub_kk, priv_kk, pub_kk_sha, priv_kk_sha),
    )
    monkeypatch.setattr(
        entry,
        "_run_stage_comparison",
        lambda _sub, _ctx: (_ for _ in ()).throw(first_ki),
    )
    monkeypatch.setattr(entry, "publish_canonical_json_once", _write_ki_on_ki)

    with pytest.raises(KeyboardInterrupt) as kk_info:
        entry.main(["stage1", "--deployment", "/opt/v03/v03-matrix-deployment.json"])
    assert kk_info.value is second_ki
    assert kk_info.value.__cause__ is first_ki
    assert write_count_kk == 1
    assert capsys.readouterr() == ("", "")

    # 4. Control: KeyboardInterrupt / SystemExit BEFORE auth & deployment verified -> 0 write attempts
    pre_attempts = 0

    def _never_write(*_args: object, **_kwargs: object) -> str:
        nonlocal pre_attempts
        pre_attempts += 1
        return "unused"

    monkeypatch.setattr(entry, "publish_canonical_json_once", _never_write)
    monkeypatch.setattr(
        entry,
        "bootstrap_checker_context",
        lambda **_kw: (_ for _ in ()).throw(KeyboardInterrupt("pre-auth-ki")),
    )
    with pytest.raises(KeyboardInterrupt, match="pre-auth-ki"):
        entry.main(["stage1", "--deployment", "/opt/v03/v03-matrix-deployment.json"])
    assert pre_attempts == 0
    assert capsys.readouterr() == ("", "")

    monkeypatch.setattr(
        entry,
        "bootstrap_checker_context",
        lambda **_kw: (_ for _ in ()).throw(SystemExit(0)),
    )
    rc_pre_se = entry.main(["stage1", "--deployment", "/opt/v03/v03-matrix-deployment.json"])
    cap_pre_se = capsys.readouterr()
    assert rc_pre_se == entry.EXIT_ERROR
    assert cap_pre_se.out == ""
    assert cap_pre_se.err == f"{entry.PUBLIC_ERR_CHECK_FAILED}\n"
    assert pre_attempts == 0

    # 5. Real -I -S -B subprocess checks for CLI exit 130 (KI during write & KI after auth)
    sys_py = os.path.realpath("/usr/bin/python3")
    entry_file = Path(entry.__file__).resolve()

    # 5a. KI during evidence write -> CLI exits 130, empty stdout/stderr, 1 write attempt
    pub_sub1, priv_sub1, pub_sub1_sha, priv_sub1_sha = _make_roots("subproc_write_ki")
    marker_sub1 = tmp_path / "subproc_write_ki_count.txt"
    driver_sub1 = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('v03_check_fit_d39', {str(entry_file)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "def _boot(**_kw):\n"
        "    return {\n"
        f"        'public_dir': mod.VerifiedDirectory({str(pub_sub1)!r}, expected_purpose='public_output', expected_root_id_sha256={pub_sub1_sha!r}),\n"
        f"        'private_dir': mod.VerifiedDirectory({str(priv_sub1)!r}, expected_purpose='private_evidence', expected_root_id_sha256={priv_sub1_sha!r}),\n"
        "    }\n"
        "mod.bootstrap_checker_context = _boot\n"
        "def _boom(_sub, _ctx):\n"
        "    raise RuntimeError('subproc-first-err')\n"
        "mod._run_stage_comparison = _boom\n"
        "def _ki_write(*_a, **_kw):\n"
        f"    open({str(marker_sub1)!r}, 'a', encoding='utf-8').write('1\\n')\n"
        "    raise KeyboardInterrupt('subproc-write-ki')\n"
        "mod.publish_canonical_json_once = _ki_write\n"
        f"sys.argv = [{str(entry_file)!r}, 'stage1', '--deployment', '/opt/v03/v03-matrix-deployment.json']\n"
        "try:\n"
        "    raise SystemExit(mod.main())\n"
        "except KeyboardInterrupt:\n"
        "    raise SystemExit(mod.EXIT_INTERRUPTED) from None\n"
    )
    proc_sub1 = subprocess.run(
        [sys_py, "-I", "-S", "-B", "-c", driver_sub1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_sub1.returncode == entry.EXIT_INTERRUPTED
    assert proc_sub1.stdout == ""
    assert proc_sub1.stderr == ""
    assert marker_sub1.read_text(encoding="utf-8").splitlines() == ["1"]

    # 5b. KI after auth -> CLI exits 130, empty stdout/stderr, stage1 failure file records KI
    pub_sub2, priv_sub2, pub_sub2_sha, priv_sub2_sha = _make_roots("subproc_post_ki")
    driver_sub2 = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('v03_check_fit_d39', {str(entry_file)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "def _boot(**_kw):\n"
        "    return {\n"
        f"        'public_dir': mod.VerifiedDirectory({str(pub_sub2)!r}, expected_purpose='public_output', expected_root_id_sha256={pub_sub2_sha!r}),\n"
        f"        'private_dir': mod.VerifiedDirectory({str(priv_sub2)!r}, expected_purpose='private_evidence', expected_root_id_sha256={priv_sub2_sha!r}),\n"
        "    }\n"
        "mod.bootstrap_checker_context = _boot\n"
        "def _ki_stage(_sub, _ctx):\n"
        "    raise KeyboardInterrupt('subproc-post-auth-ki')\n"
        "mod._run_stage_comparison = _ki_stage\n"
        f"sys.argv = [{str(entry_file)!r}, 'stage1', '--deployment', '/opt/v03/v03-matrix-deployment.json']\n"
        "try:\n"
        "    raise SystemExit(mod.main())\n"
        "except KeyboardInterrupt:\n"
        "    raise SystemExit(mod.EXIT_INTERRUPTED) from None\n"
    )
    proc_sub2 = subprocess.run(
        [sys_py, "-I", "-S", "-B", "-c", driver_sub2],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_sub2.returncode == entry.EXIT_INTERRUPTED
    assert proc_sub2.stdout == ""
    assert proc_sub2.stderr == ""
    f_sub2 = priv_sub2 / "v03-fit-stage1-failure.json"
    assert f_sub2.is_file()
    obj_sub2 = json.loads(f_sub2.read_text(encoding="utf-8"))
    assert obj_sub2["stage"] == "stage1"
    assert "KeyboardInterrupt: subproc-post-auth-ki" in "".join(obj_sub2["exception"])


def test_p2_a2_n1_n5_builtin_early_sigint_and_no_bypass_params(
    monkeypatch: pytest.MonkeyPatch,
):
    """A2: only builtin modules before early SIGINT install; N1: no bypass params; N5: main restores SIGINT."""
    import _signal

    # A2: every import before the __main__ early SIGINT handler install must be a C builtin (or __future__)
    src = Path(entry.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    install_lineno: int | None = None
    for stmt in tree.body:
        if isinstance(stmt, ast.If) and "_early_sigint_handler" in ast.unparse(stmt):
            install_lineno = stmt.lineno
            break
    assert install_lineno is not None
    pre_install_imports: list[str] = []
    for stmt in tree.body:
        if stmt.lineno >= install_lineno:
            break
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                pre_install_imports.append(alias.name)
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            pre_install_imports.append(stmt.module)
    assert pre_install_imports == ["__future__", "_signal", "posix"]
    for mod_name in pre_install_imports:
        if mod_name != "__future__":
            assert mod_name in sys.builtin_module_names

    # N1: load_and_verify_historical_inputs has no bypass parameters
    assert list(inspect.signature(entry.load_and_verify_historical_inputs).parameters.keys()) == [
        "hist_root",
        "ir_root",
        "git_ev",
    ]

    # N5: main() restores default_int_handler when _early_sigint_handler was installed
    prev_handler = _signal.getsignal(_signal.SIGINT)
    observed_handler: list[object] = []
    monkeypatch.setattr(
        entry, "prepare_entry_sys_path", lambda: (str(REPO_ROOT), ["/usr/lib/python3.12"])
    )
    monkeypatch.setattr(
        entry,
        "bootstrap_checker_context",
        lambda **_kw: {"public_dir": None, "private_dir": None},
    )

    def _check_handler(_sub: str, _ctx: object) -> int:
        observed_handler.append(_signal.getsignal(_signal.SIGINT))
        raise KeyboardInterrupt("restored-default-int")

    monkeypatch.setattr(entry, "_run_stage_comparison", _check_handler)
    try:
        _signal.signal(_signal.SIGINT, entry._early_sigint_handler)
        with pytest.raises(KeyboardInterrupt, match="restored-default-int"):
            entry.main(["stage1", "--deployment", "/opt/v03/v03-matrix-deployment.json"])
        assert observed_handler == [_signal.default_int_handler]
        assert _signal.getsignal(_signal.SIGINT) is _signal.default_int_handler
    finally:
        _signal.signal(_signal.SIGINT, prev_handler)


def test_p2_a1_20_historical_bad_inputs_and_n7(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A1 (20 bad inputs from Review 14 r3) + N7 (AD session 2 resource mismatch)."""
    synth = _build_synthetic_9source_env(tmp_path, monkeypatch)
    git_ev: dict[str, object] = synth["git_ev"]  # type: ignore[assignment]
    base_loaded: dict[str, object] = synth["loaded_hist"]  # type: ignore[assignment]
    plan: dict[str, object] = base_loaded["plan"]  # type: ignore[assignment]
    slots: dict[tuple[str, str, str], list[str]] = plan["report_slots"]  # type: ignore[assignment]
    src_cases: dict[str, dict[str, object]] = plan["source_cases"]  # type: ignore[assignment]

    def _first_slot(src: str, regime: str = "warm", sess_idx: int = 0) -> str:
        cid = sorted(src_cases[src].keys())[0]
        return slots[(src, cid, regime)][sess_idx]

    def _mutated_report(rel: str, mutator) -> dict[str, object]:
        cloned = {
            "plan": base_loaded["plan"],
            "contents": dict(base_loaded["contents"]),  # type: ignore[arg-type]
            "old_indexes": copy.deepcopy(base_loaded["old_indexes"]),
            "ir_entries": base_loaded["ir_entries"],
        }
        obj = json.loads(cloned["contents"][rel].decode("utf-8"))
        mutator(obj)
        raw = (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        cloned["contents"][rel] = raw
        idx_key = rel[len("reports/") :]
        rsha = hashlib.sha256(raw).hexdigest()
        for fam_k in ("gemm", "attention"):
            if idx_key in cloned["old_indexes"][fam_k]["historical_file_sha256"]:
                cloned["old_indexes"][fam_k]["historical_file_sha256"][idx_key] = rsha
        return cloned

    # 1-4: Shape mismatches on P1, RG, GA, AD
    for src, pattern in (
        ("rtx4070-phase1-workload", r"r03\.p1\..*shape mismatch"),
        ("rtx4070-v02-gemm", r"k11\.rtx4070-v02-gemm\..*shape mismatch"),
        ("gb10-v02-attention", r"k11\.gb10-v02-attention\..*shape mismatch"),
        ("rtx4070-attention-development", r"k08\.ad\..*shape mismatch"),
    ):
        rel = _first_slot(src)
        bad = _mutated_report(rel, lambda o: o.__setitem__("shape", {"M": 1, "N": 1, "K": 1}))
        with pytest.raises(entry.CheckError, match=pattern):
            entry.reconstruct_reference_from_verified_inputs(git_ev, bad)

    # 5-6: M2 kernel_sha256 & GPU mismatch across sessions
    m2_s2_warm = _first_slot("rtx4070-m2-development", "warm", 1)
    bad_m2_ksha = _mutated_report(m2_s2_warm, lambda o: o.__setitem__("kernel_sha256", "0" * 64))
    with pytest.raises(
        entry.CheckError, match=r"k01\.m2\..*inconsistent GPU, software, or kernel_sha256"
    ):
        entry.reconstruct_reference_from_verified_inputs(git_ev, bad_m2_ksha)

    bad_m2_gpu = _mutated_report(
        m2_s2_warm, lambda o: o.__setitem__("gpu", {"arch": "sm_89", "uuid": "GPU-DIFF"})
    )
    with pytest.raises(
        entry.CheckError, match=r"k01\.m2\..*inconsistent GPU, software, or kernel_sha256"
    ):
        entry.reconstruct_reference_from_verified_inputs(git_ev, bad_m2_gpu)

    # 7-10: M2 clock_policy, timer, l2_bytes within regime; cold eviction_bytes across sessions
    for field, val in (
        ("clock_policy", "unlocked"),
        ("timer", "cuda_event"),
        ("l2_bytes", 16777216),
    ):
        bad_m2_proto = _mutated_report(
            m2_s2_warm, lambda o, f=field, v=val: o["protocol"].__setitem__(f, v)
        )
        with pytest.raises(entry.CheckError, match=r"k02\.m2\..*inconsistent session protocol"):
            entry.reconstruct_reference_from_verified_inputs(git_ev, bad_m2_proto)

    m2_s2_cold = _first_slot("rtx4070-m2-development", "cold", 1)
    bad_m2_ev = _mutated_report(
        m2_s2_cold, lambda o: o["protocol"].__setitem__("eviction_bytes", 200 * 1024 * 1024)
    )
    with pytest.raises(entry.CheckError, match=r"k02\.m2\..*inconsistent session protocol"):
        entry.reconstruct_reference_from_verified_inputs(git_ev, bad_m2_ev)

    # 11: M2 session 2 has an extra ok config not in session 1
    bad_m2_extra_cfg = _mutated_report(
        m2_s2_warm,
        lambda o: o["configs"].__setitem__(
            "extra_unexpected_cfg",
            {"status": "ok", "registers_per_thread": 64, "shared_bytes": 4096},
        ),
    )
    with pytest.raises(entry.CheckError, match=r"inconsistent status across sessions"):
        entry.reconstruct_reference_from_verified_inputs(git_ev, bad_m2_extra_cfg)

    # 12: P1 session 2 artifact_hash_version != "2"
    p1_s2 = _first_slot("rtx4070-phase1-workload", "warm", 1)
    bad_p1_ahv = _mutated_report(
        p1_s2,
        lambda o: next(iter(o["configs"].values())).__setitem__("artifact_hash_version", "1"),
    )
    with pytest.raises(entry.CheckError, match=r"k04\.p1\..*invalid JIT artifact hash"):
        entry.reconstruct_reference_from_verified_inputs(git_ev, bad_p1_ahv)

    # 13-15: P2D timer, cache_states, complete_blocks
    p2d_s1 = _first_slot("gb10-phase2-primary", "warm", 0)
    for mut in (
        lambda o: o["protocol"].__setitem__("timer", "cuda_event"),
        lambda o: o["protocol"].__setitem__("cache_states", ["warm"]),
        lambda o: o.__setitem__("complete_blocks", 9),
    ):
        bad_p2d = _mutated_report(p2d_s1, mut)
        with pytest.raises(
            entry.CheckError, match=r"k07\.gb10-phase2-primary\..*protocol check failed"
        ):
            entry.reconstruct_reference_from_verified_inputs(git_ev, bad_p2d)

    # 16-17: GG timer, cache_states
    gg_s1 = _first_slot("gb10-v02-gemm", "warm", 0)
    for mut in (
        lambda o: o["protocol"].__setitem__("timer", "wall_clock"),
        lambda o: o["protocol"].__setitem__("cache_states", ["warm"]),
    ):
        bad_gg = _mutated_report(gg_s1, mut)
        with pytest.raises(entry.CheckError, match=r"k14\.gb10-v02-gemm\..*protocol policy failed"):
            entry.reconstruct_reference_from_verified_inputs(git_ev, bad_gg)

    # 18: GG session 2 ptx_sha256 disagrees with IR
    gg_s2 = _first_slot("gb10-v02-gemm", "warm", 1)
    bad_gg_ptx = _mutated_report(
        gg_s2,
        lambda o: next(iter(o["configs"].values())).__setitem__("ptx_sha256", "f" * 64),
    )
    with pytest.raises(entry.CheckError, match=r"r05\.artifact.*ptx_sha256"):
        entry.reconstruct_reference_from_verified_inputs(git_ev, bad_gg_ptx)

    # 19: GA session 3 registers_per_thread disagrees with IR
    ga_s3 = _first_slot("gb10-v02-attention", "warm", 2)

    def _mutate_first_ok_regs(o: dict[str, object]) -> None:
        for v in o["configs"].values():  # type: ignore[union-attr]
            if v.get("status") == "ok":
                v["registers_per_thread"] = 128
                return

    bad_ga_regs = _mutated_report(ga_s3, _mutate_first_ok_regs)
    with pytest.raises(entry.CheckError, match=r"r05\.artifact.*registers_per_thread"):
        entry.reconstruct_reference_from_verified_inputs(git_ev, bad_ga_regs)

    # 20: Old GEMM index has an extra row not in reconstructed reports
    cloned_extra_old = {
        "plan": base_loaded["plan"],
        "contents": base_loaded["contents"],
        "old_indexes": {
            "gemm": {
                **base_loaded["old_indexes"]["gemm"],  # type: ignore[index]
                "rows": [
                    *base_loaded["old_indexes"]["gemm"]["rows"],  # type: ignore[index]
                    {
                        **base_loaded["old_indexes"]["gemm"]["rows"][0],  # type: ignore[index]
                        "config_id": "extra_old_index_cfg",
                    },
                ],
            },
            "attention": base_loaded["old_indexes"]["attention"],  # type: ignore[index]
        },
        "ir_entries": base_loaded["ir_entries"],
    }
    with pytest.raises(
        entry.CheckError, match=r"r04\.gemm: old training index contains 1 unexpected extra"
    ):
        entry.reconstruct_reference_from_verified_inputs(git_ev, cloned_extra_old)

    # N7: AD session 2 registers_per_thread differs from session 1
    ad_s2 = _first_slot("rtx4070-attention-development", "warm", 1)
    bad_ad_regs = _mutated_report(ad_s2, _mutate_first_ok_regs)
    with pytest.raises(
        entry.CheckError, match=r"r04\.rtx4070-attention-development\..*inconsistent resources"
    ):
        entry.reconstruct_reference_from_verified_inputs(git_ev, bad_ad_regs)


def test_p2_b2_real_reconstruction_to_stage1_stage2_e2e_and_12_entry_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """B2: real in-process entry -> build_independent_historical_reference -> Stage 1/2 PASS + 12 entry gates."""
    # Part 1: Real build_independent_historical_reference -> Stage 1 PASS -> Stage 2 PASS (NO monkeypatch of rebuild)
    real_ir_sha = entry.IR_INDEX_SHA256
    real_retry_sha = entry.RG_RETRY_REPORT_SHA256
    synth = _build_synthetic_9source_env(tmp_path / "e2e_real", monkeypatch)
    real_ref = entry.reconstruct_reference_from_verified_inputs(
        synth["git_ev"],  # type: ignore[arg-type]
        synth["loaded_hist"],  # type: ignore[arg-type]
    )

    s1 = _build_stage1_synthetic_env(tmp_path / "e2e_s1")
    ctx1: dict[str, object] = s1["ctx"]  # type: ignore[assignment]
    pub_root: Path = s1["pub_root"]  # type: ignore[assignment]
    try:
        # Point ctx1 at the real synthetic repo, real git pin, real synthetic historical & IR roots
        ctx1["checkout"] = str(synth["repo"])
        ctx1["running_checkout"] = str(synth["repo"])
        ctx1["deployment"]["checkout"] = str(synth["repo"])  # type: ignore[index]
        ctx1["deployment"]["input_roots"]["historical_inputs"]["path"] = str(synth["hist_root"])  # type: ignore[index]
        ctx1["deployment"]["input_roots"]["historical_ir"]["path"] = str(synth["ir_root"])  # type: ignore[index]
        ctx1["env_expectation"]["git"] = synth["git_pin"]  # type: ignore[index]
        ctx1["git_pin"] = synth["git_pin"]
        ctx1["tag_commit"] = synth["tag_commit"]
        ctx1["authorizations"]["matrix"][0]["revision"] = synth["tag_commit"]  # type: ignore[index]
        ctx1["authorizations"]["matrix"][0]["build"]["commit"] = synth["tag_commit"]  # type: ignore[index]
        real_load_git_ev = entry.load_historical_git_evidence

        def _load_real_git_with_synth_digests(
            checkout: str, *, git_pin: dict[str, str], tag_commit: str
        ) -> dict[str, object]:
            # Execute the real offline Git evidence loader against real tagged blobs, then bind synthetic digests
            orig_ir = entry.IR_INDEX_SHA256
            orig_retry = entry.RG_RETRY_REPORT_SHA256
            entry.IR_INDEX_SHA256 = real_ir_sha
            entry.RG_RETRY_REPORT_SHA256 = real_retry_sha
            try:
                _ = real_load_git_ev(checkout, git_pin=git_pin, tag_commit=tag_commit)
            finally:
                entry.IR_INDEX_SHA256 = orig_ir
                entry.RG_RETRY_REPORT_SHA256 = orig_retry
            return synth["git_ev"]  # type: ignore[return-value]

        monkeypatch.setattr(
            entry, "load_historical_git_evidence", _load_real_git_with_synth_digests
        )

        # Re-sign build_receipt, matrix_auth, env_receipt, matrix_obj, inventory, and run_index
        mat_auth = ctx1["authorizations"]["matrix"][0]  # type: ignore[index]
        env_exp_sha = hashlib.sha256(_canon_json(ctx1["env_expectation"])).hexdigest()  # type: ignore[arg-type]
        mat_auth["environment_expectation"]["sha256"] = env_exp_sha
        mat_auth["historical_inputs_sha256"] = synth["manifest_sha"]
        ident = entry.extract_identity_from_auth(mat_auth)

        # Update build receipt to match new revision/commit/env_exp_sha
        build_rec = json.loads(
            (pub_root / entry.BUILD_RECEIPT_FILENAME).read_text(encoding="utf-8")
        )
        build_rec["identity"] = ident
        build_rec["environment_expectation"]["sha256"] = env_exp_sha
        br_sha = _write_canonical(pub_root / entry.BUILD_RECEIPT_FILENAME, build_rec)
        mat_auth["build_receipt"]["sha256"] = br_sha

        mat_auth_ref = {
            **ctx1["authorizations"]["matrix"][1],  # type: ignore[index]
            "sha256": hashlib.sha256(_canon_json(mat_auth)).hexdigest(),
        }
        ctx1["authorizations"]["matrix"] = (mat_auth, mat_auth_ref)  # type: ignore[index]

        mat_env_rec = json.loads(
            (pub_root / "v03-matrix-environment-receipt.json").read_text(encoding="utf-8")
        )
        mat_env_rec["expectation"]["sha256"] = env_exp_sha
        mat_env_sha = _write_canonical(
            pub_root / "v03-matrix-environment-receipt.json", mat_env_rec
        )
        mat_env_ref = {"path": "v03-matrix-environment-receipt.json", "sha256": mat_env_sha}

        # Update existing matrix & row inventory with real 3,612 + 1,128 reconstructed rows
        mat_obj = json.loads((pub_root / "v03-fit-matrix.json").read_text(encoding="utf-8"))
        mat_obj["identity"] = ident
        mat_obj["environment_receipt"] = mat_env_ref
        mat_obj["historical_inputs_sha256"] = synth["manifest_sha"]
        mat_obj["families"] = {
            "gemm": real_ref["families"]["gemm"],
            "attention": real_ref["families"]["attention"],
        }
        mat_sha = _write_canonical(pub_root / "v03-fit-matrix.json", mat_obj)

        inv_fams: dict[str, list[dict[str, object]]] = {}
        for fam in ("gemm", "attention"):
            inv_rows = []
            for row in real_ref["families"][fam]:
                rk = (row["source"], row["case_id"], row["config_id"], row["cache"])
                inv_rows.append(
                    {
                        "source": row["source"],
                        "case_id": row["case_id"],
                        "config_id": row["config_id"],
                        "cache": row["cache"],
                        "report_sha256": real_ref["inventory_sha256"][fam][rk],
                    }
                )
            inv_fams[fam] = inv_rows
        inv_obj = json.loads((pub_root / "v03-fit-row-inventory.json").read_text(encoding="utf-8"))
        inv_obj["identity"] = ident
        inv_obj["historical_inputs_sha256"] = synth["manifest_sha"]
        inv_obj["families"] = inv_fams
        inv_sha = _write_canonical(pub_root / "v03-fit-row-inventory.json", inv_obj)

        marker_name = f".v03-matrix-{mat_auth_ref['sha256']}.started.json"
        marker_obj = {
            "status": "started",
            "stage": "matrix",
            "timestamp_utc": "2026-12-04T00:01:00.000000+00:00",
            "identity": ident,
            "authorization": mat_auth_ref,
            "deployment_sha256": mat_auth["deployment_sha256"],
        }
        marker_sha = _write_canonical(pub_root / marker_name, marker_obj)
        run_obj = {
            "status": "complete",
            "stage": "matrix",
            "timestamp_utc": "2026-12-04T00:02:00.000000+00:00",
            "identity": ident,
            "authorization": mat_auth_ref,
            "deployment_sha256": mat_auth["deployment_sha256"],
            "artifacts": sorted(
                [
                    {"path": marker_name, "sha256": marker_sha},
                    {"path": "v03-matrix-environment-receipt.json", "sha256": mat_env_sha},
                    {"path": "v03-fit-matrix.json", "sha256": mat_sha},
                    {"path": "v03-fit-row-inventory.json", "sha256": inv_sha},
                ],
                key=lambda x: x["path"],
            ),
        }
        _write_canonical(pub_root / "v03-matrix-run.json", run_obj)

        # Real Stage 1 entry call WITHOUT monkeypatching build_independent_historical_reference.
        # Unavoidable patches in this in-process pytest run:
        #   1) load_historical_git_evidence wrapper: runs the real offline Git loader on real tagged
        #      blobs first, then returns synth["git_ev"] because synthetic historical reports have
        #      synthetic SHA-256s (we do not touch real private historical copies).
        #   2) _recheck_checker_runtime_after: pytest is not launched with -I -S -B, so runtime
        #      flags/loaded-module recheck would reject pytest itself.
        monkeypatch.setattr(
            entry, "_recheck_checker_runtime_after", lambda c: c["checker_environment"]
        )
        rc1 = entry.evaluate_and_publish_stage1(ctx1)
        assert rc1 == entry.EXIT_PASS
        s1_rec = json.loads((pub_root / entry.STAGE1_RECEIPT_FILENAME).read_text(encoding="utf-8"))
        assert s1_rec["status"] == "PASS"
        assert s1_rec["families"]["gemm"]["checked_rows"] == 3612
        assert s1_rec["families"]["attention"]["checked_rows"] == 1128

        # Real Stage 2 entry call WITHOUT monkeypatching build_independent_historical_reference
        s1_sha = hashlib.sha256((pub_root / entry.STAGE1_RECEIPT_FILENAME).read_bytes()).hexdigest()
        matrix_run_sha = hashlib.sha256((pub_root / "v03-matrix-run.json").read_bytes()).hexdigest()
        fits_section: dict[str, object] = {}
        for fam in ("gemm", "attention"):
            ref_rows_t = copy.deepcopy(real_ref["families"][fam])
            targets = []
            for r in ref_rows_t:
                t = checker.compute_target(r["measured_ns"], r["tile"])
                r["target"] = t
                targets.append(t)
            rf = checker.solve_reference_decimal(ref_rows_t)
            dref = rf["_dec"]
            fits_section[fam] = {
                "target": targets,
                "coefficients": {
                    "center": [float(x) for x in dref["center"]],
                    "scale": [float(x) for x in dref["scale"]],
                    "weights": [float(x) for x in dref["weights"]],
                    "intercept": float(dref["intercept"]),
                },
            }

        fit_priv_root = tmp_path / "e2e_s2_priv"
        fit_priv_root.mkdir(parents=True)
        fit_priv_id = {"schema": "v03-root-id-v1", "purpose": "private_evidence", "nonce": "d" * 32}
        fit_priv_id_sha = _write_canonical(fit_priv_root / ".v03-root-id.json", fit_priv_id)
        fit_dep = copy.deepcopy(ctx1["deployment"])
        fit_dep["stage"] = "fit"  # type: ignore[index]
        fit_dep["private_evidence_root"] = {  # type: ignore[index]
            "path": str(fit_priv_root),
            "root_id_sha256": fit_priv_id_sha,
        }
        fit_dep_file = tmp_path / "e2e_s2_dep" / "v03-fit-deployment.json"
        fit_dep_file.parent.mkdir(parents=True)
        fit_dep_sha = _write_canonical(fit_dep_file, fit_dep)

        fit_auth = {
            **ident,
            "status": "fit_approved",
            "timestamp_utc": "2026-12-04T01:00:00.000000+00:00",
            "output_names": entry.STAGE_OUTPUT_NAMES["fit"],
            "matrix_run": {"path": "v03-matrix-run.json", "sha256": matrix_run_sha},
            "matrix": {"path": "v03-fit-matrix.json", "sha256": mat_sha},
            "row_inventory": {"path": "v03-fit-row-inventory.json", "sha256": inv_sha},
            "stage1_receipt": {"path": entry.STAGE1_RECEIPT_FILENAME, "sha256": s1_sha},
            "deployment_sha256": fit_dep_sha,
        }
        fit_auth_sha = hashlib.sha256(_canon_json(fit_auth)).hexdigest()
        fit_auth_ref = {
            "path": entry.AUTH_PATHS["fit"],
            "commit": "f" * 40,
            "sha256": fit_auth_sha,
        }

        fit_env_rec = copy.deepcopy(mat_env_rec)
        fit_env_rec["stage"] = "fit"
        fit_env_sha = _write_canonical(pub_root / entry.FIT_ENV_RECEIPT_FILENAME, fit_env_rec)

        sources_summary = {
            src: {
                "family": meta[0],
                "device": meta[1],
                "original_split": meta[2],
                "rows": entry.SOURCE_EXPECTED_COUNTS[src],
            }
            for src, meta in entry.SOURCE_EXPECTED_META.items()
        }
        bundle_obj = {
            "identity": ident,
            "historical_inputs_sha256": synth["manifest_sha"],
            "fit_code_sha256": mat_auth["fit_code_sha256"],
            "matrix": fit_auth["matrix"],
            "row_inventory": fit_auth["row_inventory"],
            "environment_receipt": {"path": entry.FIT_ENV_RECEIPT_FILENAME, "sha256": fit_env_sha},
            "build_receipt": mat_auth["build_receipt"],
            "sources": sources_summary,
            "settings": {
                "target": entry.BUNDLE_TARGET_FORMULA,
                "normalization": entry.BUNDLE_NORMALIZATION,
                "ridge_penalty": entry.BUNDLE_RIDGE_PENALTY,
            },
            "fits": fits_section,
        }
        bundle_sha = _write_canonical(pub_root / entry.FIT_BUNDLE_FILENAME, bundle_obj)

        fit_marker_name = f".v03-fit-{fit_auth_sha}.started.json"
        fit_marker_obj = {
            "status": "started",
            "stage": "fit",
            "timestamp_utc": "2026-12-04T01:01:00.000000+00:00",
            "identity": ident,
            "authorization": fit_auth_ref,
            "deployment_sha256": fit_dep_sha,
        }
        fit_marker_sha = _write_canonical(pub_root / fit_marker_name, fit_marker_obj)
        fit_run_obj = {
            "status": "complete",
            "stage": "fit",
            "timestamp_utc": "2026-12-04T01:02:00.000000+00:00",
            "identity": ident,
            "authorization": fit_auth_ref,
            "deployment_sha256": fit_dep_sha,
            "artifacts": sorted(
                [
                    {"path": fit_marker_name, "sha256": fit_marker_sha},
                    {"path": entry.FIT_BUNDLE_FILENAME, "sha256": bundle_sha},
                    {"path": entry.FIT_ENV_RECEIPT_FILENAME, "sha256": fit_env_sha},
                ],
                key=lambda x: x["path"],
            ),
        }
        _write_canonical(pub_root / "v03-fit-run.json", fit_run_obj)

        verified_fit_dep, fit_pub_dir, fit_priv_dir = entry.load_verified_checker_deployment(
            str(fit_dep_file),
            expected_stage="fit",
            expected_deployment_sha256=fit_dep_sha,
            expected_checkout=str(synth["repo"]),
        )
        ctx2 = dict(ctx1)
        ctx2["authorizations"] = {
            "matrix": (mat_auth, mat_auth_ref),
            "fit": (fit_auth, fit_auth_ref),
        }
        ctx2["deployment"] = verified_fit_dep
        ctx2["public_dir"] = fit_pub_dir
        ctx2["private_dir"] = fit_priv_dir
        try:
            rc2 = entry.evaluate_and_publish_stage2(ctx2)
            assert rc2 == entry.EXIT_PASS
            s2_rec = json.loads(
                (pub_root / entry.STAGE2_RECEIPT_FILENAME).read_text(encoding="utf-8")
            )
            assert s2_rec["status"] == "PASS"
            assert s2_rec["stage"] == 2
            assert entry.validate_stage2_receipt(s2_rec) == s2_rec
        finally:
            fit_priv_dir.close()
            fit_pub_dir.close()
    finally:
        ctx1["private_dir"].close()  # type: ignore[union-attr]
        ctx1["public_dir"].close()  # type: ignore[union-attr]

    # Part 2: All 12 Stage 1/2 entry-level gate counterexamples (B2 table)
    # C292: Stage 1 rejects tampered build receipt
    env_c292 = _build_stage1_synthetic_env(tmp_path / "b2_c292")
    try:
        monkeypatch.setattr(
            entry, "build_independent_historical_reference", lambda _c: env_c292["reference_data"]
        )
        p_br = env_c292["pub_root"] / entry.BUILD_RECEIPT_FILENAME  # type: ignore[operator]
        br = json.loads(p_br.read_text(encoding="utf-8"))
        br["identity"]["build"]["wheel_sha256"] = "0" * 64
        _write_canonical(p_br, br)
        with pytest.raises(entry.CheckError, match="build_receipt"):
            entry.evaluate_and_publish_stage1(env_c292["ctx"])  # type: ignore[arg-type]
        assert not (env_c292["pub_root"] / entry.STAGE1_RECEIPT_FILENAME).exists()  # type: ignore[operator]
    finally:
        env_c292["ctx"]["private_dir"].close()  # type: ignore[index]
        env_c292["ctx"]["public_dir"].close()  # type: ignore[index]

    # C293: Stage 1 rejects invalid matrix environment receipt
    env_c293 = _build_stage1_synthetic_env(tmp_path / "b2_c293")
    try:
        monkeypatch.setattr(
            entry, "build_independent_historical_reference", lambda _c: env_c293["reference_data"]
        )
        p_er = env_c293["pub_root"] / "v03-matrix-environment-receipt.json"  # type: ignore[operator]
        er = json.loads(p_er.read_text(encoding="utf-8"))
        er["stage"] = "fit"
        new_er_sha = _write_canonical(p_er, er)
        p_run = env_c293["pub_root"] / "v03-matrix-run.json"  # type: ignore[operator]
        rn = json.loads(p_run.read_text(encoding="utf-8"))
        for a in rn["artifacts"]:
            if a["path"] == "v03-matrix-environment-receipt.json":
                a["sha256"] = new_er_sha
        _write_canonical(p_run, rn)
        with pytest.raises(entry.CheckError, match="matrix_environment_receipt"):
            entry.evaluate_and_publish_stage1(env_c293["ctx"])  # type: ignore[arg-type]
        assert not (env_c293["pub_root"] / entry.STAGE1_RECEIPT_FILENAME).exists()  # type: ignore[operator]
    finally:
        env_c293["ctx"]["private_dir"].close()  # type: ignore[index]
        env_c293["ctx"]["public_dir"].close()  # type: ignore[index]

    # C103: Stage 1 rejects invalid official matrix/inventory (tampered matrix_sha256 in inventory)
    env_c103 = _build_stage1_synthetic_env(tmp_path / "b2_c103")
    try:
        monkeypatch.setattr(
            entry, "build_independent_historical_reference", lambda _c: env_c103["reference_data"]
        )
        p_inv = env_c103["pub_root"] / "v03-fit-row-inventory.json"  # type: ignore[operator]
        inv_bad = json.loads(p_inv.read_text(encoding="utf-8"))
        inv_bad["historical_inputs_sha256"] = "0" * 64
        new_inv_sha = _write_canonical(p_inv, inv_bad)
        p_run = env_c103["pub_root"] / "v03-matrix-run.json"  # type: ignore[operator]
        rn = json.loads(p_run.read_text(encoding="utf-8"))
        for a in rn["artifacts"]:
            if a["path"] == "v03-fit-row-inventory.json":
                a["sha256"] = new_inv_sha
        _write_canonical(p_run, rn)
        with pytest.raises(entry.CheckError, match="inventory"):
            entry.evaluate_and_publish_stage1(env_c103["ctx"])  # type: ignore[arg-type]
        assert not (env_c103["pub_root"] / entry.STAGE1_RECEIPT_FILENAME).exists()  # type: ignore[operator]
    finally:
        env_c103["ctx"]["private_dir"].close()  # type: ignore[index]
        env_c103["ctx"]["public_dir"].close()  # type: ignore[index]

    # C294: Stage 1 invokes validate_stage1_receipt before publishing
    env_c294 = _build_stage1_synthetic_env(tmp_path / "b2_c294")
    try:
        monkeypatch.setattr(
            entry, "build_independent_historical_reference", lambda _c: env_c294["reference_data"]
        )
        monkeypatch.setattr(
            entry,
            "validate_stage1_receipt",
            lambda _r: (_ for _ in ()).throw(entry.CheckError("injected-c294-self-check")),
        )
        with pytest.raises(entry.CheckError, match="injected-c294-self-check"):
            entry.evaluate_and_publish_stage1(env_c294["ctx"])  # type: ignore[arg-type]
        assert not (env_c294["pub_root"] / entry.STAGE1_RECEIPT_FILENAME).exists()  # type: ignore[operator]
    finally:
        env_c294["ctx"]["private_dir"].close()  # type: ignore[index]
        env_c294["ctx"]["public_dir"].close()  # type: ignore[index]

    # Restore validate_stage1_receipt for Stage 2 gate tests
    monkeypatch.undo()
    monkeypatch.setattr(entry, "_recheck_checker_runtime_after", lambda _ctx: None)

    # C295: load_and_verify_stage1_pass_receipt invokes validate_stage1_receipt
    env_c295 = _make_stage2_synthetic_env(tmp_path / "b2_c295", monkeypatch)
    try:
        p_s1 = env_c295["pub_root"] / entry.STAGE1_RECEIPT_FILENAME  # type: ignore[operator]
        os.chmod(p_s1, 0o644)
        s1_extra = json.loads(p_s1.read_text(encoding="utf-8"))
        s1_extra["unexpected_extra_field"] = True
        s1_extra_sha = _write_canonical(p_s1, s1_extra)
        env_c295["ctx"]["authorizations"]["fit"][0]["stage1_receipt"]["sha256"] = s1_extra_sha  # type: ignore[index]
        with pytest.raises(entry.CheckError, match="object keys do not match exact schema"):
            entry.evaluate_and_publish_stage2(env_c295["ctx"])  # type: ignore[arg-type]
        assert not (env_c295["pub_root"] / entry.STAGE2_RECEIPT_FILENAME).exists()  # type: ignore[operator]
    finally:
        env_c295["ctx"]["private_dir"].close()  # type: ignore[index]
        env_c295["ctx"]["public_dir"].close()  # type: ignore[index]

    # C338: Stage 2 rejects tampered build receipt
    env_c338 = _make_stage2_synthetic_env(tmp_path / "b2_c338", monkeypatch)
    try:
        p_br2 = env_c338["pub_root"] / entry.BUILD_RECEIPT_FILENAME  # type: ignore[operator]
        br2 = json.loads(p_br2.read_text(encoding="utf-8"))
        br2["identity"]["build"]["wheel_sha256"] = "0" * 64
        _write_canonical(p_br2, br2)
        with pytest.raises(entry.CheckError, match="build_receipt"):
            entry.evaluate_and_publish_stage2(env_c338["ctx"])  # type: ignore[arg-type]
        assert not (env_c338["pub_root"] / entry.STAGE2_RECEIPT_FILENAME).exists()  # type: ignore[operator]
    finally:
        env_c338["ctx"]["private_dir"].close()  # type: ignore[index]
        env_c338["ctx"]["public_dir"].close()  # type: ignore[index]

    # R339: Stage 2 rejects Stage 1 receipt environment_receipt disagreeing with matrix run index
    env_r339 = _make_stage2_synthetic_env(tmp_path / "b2_r339", monkeypatch)
    try:
        p_s1 = env_r339["pub_root"] / entry.STAGE1_RECEIPT_FILENAME  # type: ignore[operator]
        os.chmod(p_s1, 0o644)
        s1_bad = json.loads(p_s1.read_text(encoding="utf-8"))
        s1_bad["environment_receipt"]["sha256"] = "0" * 64
        s1_bad_sha = _write_canonical(p_s1, s1_bad)
        env_r339["ctx"]["authorizations"]["fit"][0]["stage1_receipt"]["sha256"] = s1_bad_sha  # type: ignore[index]
        with pytest.raises(entry.CheckError, match="environment_receipt"):
            entry.evaluate_and_publish_stage2(env_r339["ctx"])  # type: ignore[arg-type]
    finally:
        env_r339["ctx"]["private_dir"].close()  # type: ignore[index]
        env_r339["ctx"]["public_dir"].close()  # type: ignore[index]

    # C340: Stage 2 rejects invalid matrix environment receipt
    env_c340 = _make_stage2_synthetic_env(tmp_path / "b2_c340", monkeypatch)
    try:
        p_mer = env_c340["pub_root"] / "v03-matrix-environment-receipt.json"  # type: ignore[operator]
        mer = json.loads(p_mer.read_text(encoding="utf-8"))
        mer["stage"] = "fit"
        new_mer_sha = _write_canonical(p_mer, mer)
        p_mrun = env_c340["pub_root"] / "v03-matrix-run.json"  # type: ignore[operator]
        mr = json.loads(p_mrun.read_text(encoding="utf-8"))
        for a in mr["artifacts"]:
            if a["path"] == "v03-matrix-environment-receipt.json":
                a["sha256"] = new_mer_sha
        new_mrun_sha = _write_canonical(p_mrun, mr)
        env_c340["ctx"]["authorizations"]["fit"][0]["matrix_run"]["sha256"] = new_mrun_sha  # type: ignore[index]
        p_s1 = env_c340["pub_root"] / entry.STAGE1_RECEIPT_FILENAME  # type: ignore[operator]
        os.chmod(p_s1, 0o644)
        s1_u = json.loads(p_s1.read_text(encoding="utf-8"))
        s1_u["environment_receipt"]["sha256"] = new_mer_sha
        s1_u["matrix_run"]["sha256"] = new_mrun_sha
        s1_u_sha = _write_canonical(p_s1, s1_u)
        env_c340["ctx"]["authorizations"]["fit"][0]["stage1_receipt"]["sha256"] = s1_u_sha  # type: ignore[index]
        with pytest.raises(entry.CheckError, match="matrix_environment_receipt"):
            entry.evaluate_and_publish_stage2(env_c340["ctx"])  # type: ignore[arg-type]
    finally:
        env_c340["ctx"]["private_dir"].close()  # type: ignore[index]
        env_c340["ctx"]["public_dir"].close()  # type: ignore[index]

    # C341: Stage 2 rejects invalid fit environment receipt
    env_c341 = _make_stage2_synthetic_env(tmp_path / "b2_c341", monkeypatch)
    try:
        p_fer = env_c341["pub_root"] / "v03-fit-environment-receipt.json"  # type: ignore[operator]
        fer = json.loads(p_fer.read_text(encoding="utf-8"))
        fer["stage"] = "matrix"
        new_fer_sha = _write_canonical(p_fer, fer)
        p_frun = env_c341["pub_root"] / "v03-fit-run.json"  # type: ignore[operator]
        fr = json.loads(p_frun.read_text(encoding="utf-8"))
        for a in fr["artifacts"]:
            if a["path"] == "v03-fit-environment-receipt.json":
                a["sha256"] = new_fer_sha
        _write_canonical(p_frun, fr)
        with pytest.raises(entry.CheckError, match="fit_environment_receipt"):
            entry.evaluate_and_publish_stage2(env_c341["ctx"])  # type: ignore[arg-type]
    finally:
        env_c341["ctx"]["private_dir"].close()  # type: ignore[index]
        env_c341["ctx"]["public_dir"].close()  # type: ignore[index]

    # R342: Stage 2 rejects mismatched runtime_expectation_sha256 between matrix & fit env receipts
    env_r342 = _make_stage2_synthetic_env(tmp_path / "b2_r342", monkeypatch)
    try:
        real_val_env = entry.validate_producer_environment_receipt
        monkeypatch.setattr(entry, "validate_producer_environment_receipt", lambda *_a, **_kw: None)
        p_fer = env_r342["pub_root"] / "v03-fit-environment-receipt.json"  # type: ignore[operator]
        fer = json.loads(p_fer.read_text(encoding="utf-8"))
        fer["runtime_expectation_sha256"] = "0" * 64
        new_fer_sha = _write_canonical(p_fer, fer)
        p_frun = env_r342["pub_root"] / "v03-fit-run.json"  # type: ignore[operator]
        fr = json.loads(p_frun.read_text(encoding="utf-8"))
        for a in fr["artifacts"]:
            if a["path"] == "v03-fit-environment-receipt.json":
                a["sha256"] = new_fer_sha
        _write_canonical(p_frun, fr)
        with pytest.raises(entry.CheckError, match="runtime_expectation_sha256"):
            entry.evaluate_and_publish_stage2(env_r342["ctx"])  # type: ignore[arg-type]
        monkeypatch.setattr(entry, "validate_producer_environment_receipt", real_val_env)
    finally:
        env_r342["ctx"]["private_dir"].close()  # type: ignore[index]
        env_r342["ctx"]["public_dir"].close()  # type: ignore[index]

    # C343: Stage 2 rejects invalid fit bundle
    env_c343 = _make_stage2_synthetic_env(tmp_path / "b2_c343", monkeypatch)
    try:
        p_fb = env_c343["pub_root"] / "v03-fit-bundle.json"  # type: ignore[operator]
        fb = json.loads(p_fb.read_text(encoding="utf-8"))
        fb["schema_version"] = 99
        new_fb_sha = _write_canonical(p_fb, fb)
        p_frun = env_c343["pub_root"] / "v03-fit-run.json"  # type: ignore[operator]
        fr = json.loads(p_frun.read_text(encoding="utf-8"))
        for a in fr["artifacts"]:
            if a["path"] == "v03-fit-bundle.json":
                a["sha256"] = new_fb_sha
        _write_canonical(p_frun, fr)
        with pytest.raises(entry.CheckError, match="fit_bundle"):
            entry.evaluate_and_publish_stage2(env_c343["ctx"])  # type: ignore[arg-type]
    finally:
        env_c343["ctx"]["private_dir"].close()  # type: ignore[index]
        env_c343["ctx"]["public_dir"].close()  # type: ignore[index]

    # C344: Stage 2 invokes validate_stage2_receipt before publishing
    env_c344 = _make_stage2_synthetic_env(tmp_path / "b2_c344", monkeypatch)
    try:
        monkeypatch.setattr(
            entry,
            "validate_stage2_receipt",
            lambda _r: (_ for _ in ()).throw(entry.CheckError("injected-c344-self-check")),
        )
        with pytest.raises(entry.CheckError, match="injected-c344-self-check"):
            entry.evaluate_and_publish_stage2(env_c344["ctx"])  # type: ignore[arg-type]
        assert not (env_c344["pub_root"] / entry.STAGE2_RECEIPT_FILENAME).exists()  # type: ignore[operator]
    finally:
        env_c344["ctx"]["private_dir"].close()  # type: ignore[index]
        env_c344["ctx"]["public_dir"].close()  # type: ignore[index]


def test_p2_b3_and_n8_remaining_8_guards_and_error_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """B3 (all 8 remaining unguarded checks) + N8 (_verify_no_validation_shadowing & closure path errors)."""
    from decimal import ROUND_HALF_EVEN, Decimal, localcontext

    # 1-2. C053 & C063: run index & start marker exact-key checks
    s1_keys = _build_stage1_synthetic_env(tmp_path / "b3_keys")
    pub_r: Path = s1_keys["pub_root"]  # type: ignore[assignment]
    try:
        mat_auth = s1_keys["matrix_auth"]  # type: ignore[assignment]
        mat_auth_ref = s1_keys["matrix_auth_ref"]  # type: ignore[assignment]
        p_run = pub_r / "v03-matrix-run.json"
        orig_run = p_run.read_bytes()
        run_extra = json.loads(orig_run.decode("utf-8"))
        run_extra["extra_key"] = 1
        _write_canonical(p_run, run_extra)
        with pytest.raises(entry.CheckError, match="object keys do not match exact schema"):
            entry.load_and_verify_producer_run(
                s1_keys["ctx"]["public_dir"],  # type: ignore[index]
                expected_stage="matrix",
                expected_auth=mat_auth,  # type: ignore[arg-type]
                expected_auth_ref=mat_auth_ref,  # type: ignore[arg-type]
                expected_deployment_sha256=mat_auth["deployment_sha256"],  # type: ignore[index]
            )
        p_run.write_bytes(orig_run)

        marker_name = f".v03-matrix-{mat_auth_ref['sha256']}.started.json"  # type: ignore[index]
        p_mk = pub_r / marker_name
        mk_extra = json.loads(p_mk.read_text(encoding="utf-8"))
        mk_extra["extra_marker_key"] = 1
        new_mk_sha = _write_canonical(p_mk, mk_extra)
        rn2 = json.loads(orig_run.decode("utf-8"))
        for a in rn2["artifacts"]:
            if a["path"] == marker_name:
                a["sha256"] = new_mk_sha
        _write_canonical(p_run, rn2)
        with pytest.raises(entry.CheckError, match="object keys do not match exact schema"):
            entry.load_and_verify_producer_run(
                s1_keys["ctx"]["public_dir"],  # type: ignore[index]
                expected_stage="matrix",
                expected_auth=mat_auth,  # type: ignore[arg-type]
                expected_auth_ref=mat_auth_ref,  # type: ignore[arg-type]
                expected_deployment_sha256=mat_auth["deployment_sha256"],  # type: ignore[index]
            )
    finally:
        s1_keys["ctx"]["private_dir"].close()  # type: ignore[index]
        s1_keys["ctx"]["public_dir"].close()  # type: ignore[index]

    # 3-6. R328, R330, R335, B01 in compare_stage2_family
    env_s2 = _make_stage2_synthetic_env(tmp_path / "b3_s2", monkeypatch)
    try:
        mat_obj = json.loads(
            (env_s2["pub_root"] / "v03-fit-matrix.json").read_text(encoding="utf-8")
        )  # type: ignore[operator]
        inv_obj = json.loads(
            (env_s2["pub_root"] / "v03-fit-row-inventory.json").read_text(encoding="utf-8")
        )  # type: ignore[operator]
        bundle = json.loads(
            (env_s2["pub_root"] / "v03-fit-bundle.json").read_text(encoding="utf-8")
        )  # type: ignore[operator]
        ref_data = env_s2["reference_data"]  # type: ignore[index]
        g_rows = mat_obj["families"]["gemm"]
        g_inv = inv_obj["families"]["gemm"]
        g_ref_rows = ref_data["families"]["gemm"]
        g_ref_inv = ref_data["inventory_sha256"]["gemm"]
        g_bundle = bundle["fits"]["gemm"]

        real_solve = checker.solve_reference_decimal
        real_eval = checker.evaluate_candidate_fit

        # R328: wrong v9 snapshot row count
        def _solve_short(rows):
            res = real_solve(rows)
            res["_dec"]["rows"] = res["_dec"]["rows"][:-1]
            return res

        monkeypatch.setattr(checker, "solve_reference_decimal", _solve_short)
        with pytest.raises(entry.CheckError, match="reference snapshot row count mismatch"):
            entry.compare_stage2_family(
                g_rows, g_inv, g_ref_rows, g_ref_inv, g_bundle, family="gemm"
            )

        # R330: v9 snapshot row key disagrees with official matrix position
        def _solve_bad_key(rows):
            res = real_solve(rows)
            res["_dec"]["rows"][0] = {**res["_dec"]["rows"][0], "case_id": "wrong-case-id"}
            return res

        monkeypatch.setattr(checker, "solve_reference_decimal", _solve_bad_key)
        with pytest.raises(entry.CheckError, match="solver snapshot key mismatch"):
            entry.compare_stage2_family(
                g_rows, g_inv, g_ref_rows, g_ref_inv, g_bundle, family="gemm"
            )
        monkeypatch.setattr(checker, "solve_reference_decimal", real_solve)

        # R335: v9 reports non-null e_worst_row when maxima.e == "0"
        def _solve_exact_zero_e(rows):
            res = real_solve(rows)
            res["_dec"]["center"] = [
                Decimal.from_float(x) for x in g_bundle["coefficients"]["center"]
            ]
            res["_dec"]["scale"] = [
                Decimal.from_float(x) for x in g_bundle["coefficients"]["scale"]
            ]
            res["_dec"]["intercept"] = Decimal.from_float(g_bundle["coefficients"]["intercept"])
            res["_dec"]["weights"] = [
                Decimal.from_float(x) for x in g_bundle["coefficients"]["weights"]
            ]
            return res

        def _eval_bad_worst(cand, rfit):
            res = real_eval(cand, rfit)
            res["metrics_a_to_e"]["e_worst_row"] = {"row_idx": 0}
            return res

        monkeypatch.setattr(checker, "solve_reference_decimal", _solve_exact_zero_e)
        monkeypatch.setattr(checker, "evaluate_candidate_fit", _eval_bad_worst)
        with pytest.raises(entry.CheckError, match=r"v9 e_worst_row conflict \(expected null\)"):
            entry.compare_stage2_family(
                g_rows, g_inv, g_ref_rows, g_ref_inv, g_bundle, family="gemm"
            )
        monkeypatch.setattr(checker, "solve_reference_decimal", real_solve)
        monkeypatch.setattr(checker, "evaluate_candidate_fit", real_eval)

        # B01: B_a exact epsilon passes (norm_v == FORMAL_EPSILON_DEC); strictly above fails
        exact_ba = copy.deepcopy(g_bundle)
        c0_orig = exact_ba["coefficients"]["center"][0]
        exact_ba["coefficients"]["center"][0] = c0_orig + 1e-6
        ref_with_t = []
        for r in g_ref_rows:
            rc = copy.deepcopy(r)
            rc["target"] = float(checker.compute_target(r["measured_ns"], r["tile"]))
            ref_with_t.append(rc)
        rfit = real_solve(ref_with_t)
        with localcontext() as dctx:
            dctx.prec = checker.DECIMAL_PREC
            dctx.rounding = ROUND_HALF_EVEN
            exact_ba_norm = (
                abs(
                    Decimal.from_float(exact_ba["coefficients"]["center"][0])
                    - rfit["_dec"]["center"][0]
                )
                / rfit["_dec"]["scale"][0]
            )
        # Exact epsilon boundary: norm == eps -> PASS (B_a must use '>', not '>=')
        monkeypatch.setattr(entry, "FORMAL_EPSILON_DEC", exact_ba_norm)
        monkeypatch.setattr(checker, "CANDIDATE_EPS_DEC", exact_ba_norm)
        res_exact = entry.compare_stage2_family(
            g_rows, g_inv, g_ref_rows, g_ref_inv, exact_ba, family="gemm"
        )
        assert res_exact["class_b"]["pass"] is True
        # Slightly smaller epsilon -> FAIL on B_a
        smaller_eps = exact_ba_norm - Decimal("1e-30")
        monkeypatch.setattr(entry, "FORMAL_EPSILON_DEC", smaller_eps)
        monkeypatch.setattr(checker, "CANDIDATE_EPS_DEC", smaller_eps)
        res_above = entry.compare_stage2_family(
            g_rows, g_inv, g_ref_rows, g_ref_inv, exact_ba, family="gemm"
        )
        assert res_above["class_b"]["pass"] is False
        assert any(f["rule"] == "B_a" for f in res_above["class_b"]["failures"])
        monkeypatch.setattr(entry, "FORMAL_EPSILON_DEC", Decimal("1e-6"))
        monkeypatch.setattr(checker, "CANDIDATE_EPS_DEC", Decimal("1e-6"))
    finally:
        env_s2["ctx"]["private_dir"].close()  # type: ignore[index]
        env_s2["ctx"]["public_dir"].close()  # type: ignore[index]

    # 7. R021 / D14: validation/v03_fit_checker.py must be regular file (symlink rejected)
    co_sym = tmp_path / "b3_sym_co"
    (co_sym / "validation").mkdir(parents=True)
    target_py = tmp_path / "real_checker.py"
    target_py.write_text("# ok\n", encoding="utf-8")
    (co_sym / "validation" / "v03_fit_checker.py").symlink_to(target_py)
    with pytest.raises(entry.CheckError, match="must be a regular file"):
        entry._verify_no_validation_shadowing(str(co_sym))

    # 8. D06: _write_private_failure_once swallows ordinary RuntimeError without replacing first error
    priv_d06 = tmp_path / "b3_d06_priv"
    priv_d06.mkdir()
    priv_d06_sha = _write_canonical(
        priv_d06 / ".v03-root-id.json",
        {"schema": "v03-root-id-v1", "purpose": "private_evidence", "nonce": "d" * 32},
    )
    vd = entry.VerifiedDirectory(
        str(priv_d06), expected_purpose="private_evidence", expected_root_id_sha256=priv_d06_sha
    )
    try:
        monkeypatch.setattr(
            entry,
            "publish_canonical_json_once",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("ordinary-write-crash")),
        )
        # Must swallow RuntimeError cleanly and return None
        entry._write_private_failure_once(
            vd,
            stage_label="stage1",
            public_reason=entry.PUBLIC_ERR_CHECK_FAILED,
            exc=ValueError("first-err"),
        )
    finally:
        vd.close()

    # N8: _verify_no_validation_shadowing OSError branches (R015, R017, R018, R020, R022, R024) + closure C346/C349
    # R015: missing validation/ dir
    co_n8 = tmp_path / "n8_missing_val"
    co_n8.mkdir()
    with pytest.raises(entry.CheckError, match="checkout/validation directory missing"):
        entry._verify_no_validation_shadowing(str(co_n8))

    # R020: missing validation/v03_fit_checker.py
    (co_n8 / "validation").mkdir()
    with pytest.raises(entry.CheckError, match="missing pre-auth module"):
        entry._verify_no_validation_shadowing(str(co_n8))

    # R017: os.open OSError on validation/
    (co_n8 / "validation" / "v03_fit_checker.py").write_text("# ok\n", encoding="utf-8")
    real_open = os.open

    def _fail_open_val(p: str, flags: int, *a: object, **kw: object) -> int:
        if p == "validation" and kw.get("dir_fd") is not None:
            raise PermissionError("injected open err")
        return real_open(p, flags, *a, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", _fail_open_val)
    with pytest.raises(entry.CheckError, match="failed no-follow open"):
        entry._verify_no_validation_shadowing(str(co_n8))
    monkeypatch.setattr(os, "open", real_open)

    # R018, R022, R024: os.lstat PermissionError on __init__.py, v03_fit_checker, v03_fit_checker.pyc
    real_lstat = os.lstat
    for suffix_target, expected_pat in (
        ("__init__.py", r"lstat failed for validation/__init__"),
        ("v03_fit_checker", r"lstat failed for validation/v03_fit_checker"),
        ("v03_fit_checker.pyc", r"lstat failed for validation/v03_fit_checker\.pyc"),
    ):

        def _fail_lstat(p: str, *a: object, _t: str = suffix_target, **kw: object):
            if p == _t and kw.get("dir_fd") is not None:
                raise PermissionError("injected lstat err")
            return real_lstat(p, *a, **kw)  # type: ignore[arg-type]

        monkeypatch.setattr(os, "lstat", _fail_lstat)
        with pytest.raises(entry.CheckError, match=expected_pat):
            entry._verify_no_validation_shadowing(str(co_n8))
    monkeypatch.setattr(os, "lstat", real_lstat)

    # C346 & C349: scan_checker_closure rejects non-canonical checkout and bad root relative path
    with pytest.raises(entry.CheckError, match="closure.checkout"):
        entry.scan_checker_closure("relative/checkout/path")
    with pytest.raises(entry.CheckError, match="closure.path"):
        entry.scan_checker_closure(str(REPO_ROOT), roots=["../escape.py"], approved_sites=[])


def test_p2_b1_unit_reconstruction_primitives_and_git_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """B1: cover all surviving rejection points in reconstruction primitives, Git evidence, and plan/input loaders."""
    # 1. _validate_historical_rel_path (R104)
    for bad_rel in ("reports/results/v03/a.json", "reports/results/V0.3/a.json"):
        with pytest.raises(entry.CheckError, match="unapproved v0.3 path rejected"):
            entry._validate_historical_rel_path(bad_rel)

    # 2. verify_historical_manifest_and_files (R106-R114)
    def _write_manifest(root: Path, raw: bytes) -> str:
        root.mkdir(parents=True, exist_ok=True)
        (root / "SHA256SUMS").write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    # R106: non-ASCII manifest
    m_nonascii = tmp_path / "m_r106"
    raw_na = b"\xff  reports/results/a.json\n"
    with monkeypatch.context() as mp:
        mp.setattr(entry, "HISTORICAL_INPUTS_SHA256", _write_manifest(m_nonascii, raw_na))
        with pytest.raises(entry.CheckError, match="non-ASCII"):
            entry.verify_historical_manifest_and_files(
                str(m_nonascii),
                expected_report_paths=frozenset(),
            )

    # R107: malformed line
    m_badline = tmp_path / "m_r107"
    raw_bl = b"not-a-valid-sha-line\n"
    with monkeypatch.context() as mp:
        mp.setattr(entry, "HISTORICAL_INPUTS_SHA256", _write_manifest(m_badline, raw_bl))
        with pytest.raises(entry.CheckError, match="malformed line"):
            entry.verify_historical_manifest_and_files(
                str(m_badline),
                expected_report_paths=frozenset(),
            )

    # R108: duplicate member path
    m_dup = tmp_path / "m_r108"
    raw_dup = f"{'a' * 64}  reports/results/a.json\n{'a' * 64}  reports/results/a.json\n".encode(
        "ascii"
    )
    with monkeypatch.context() as mp:
        mp.setattr(entry, "HISTORICAL_INPUTS_SHA256", _write_manifest(m_dup, raw_dup))
        with pytest.raises(entry.CheckError, match="duplicate entry"):
            entry.verify_historical_manifest_and_files(
                str(m_dup),
                expected_report_paths=frozenset(),
            )

    # R109: bad report path shape (not reports/results/...json)
    m_badrep = tmp_path / "m_r109"
    raw_br = f"{'a' * 64}  reports/other/a.txt\n".encode("ascii")
    with monkeypatch.context() as mp:
        mp.setattr(entry, "HISTORICAL_INPUTS_SHA256", _write_manifest(m_badrep, raw_br))
        with pytest.raises(entry.CheckError, match="invalid report path"):
            entry.verify_historical_manifest_and_files(
                str(m_badrep),
                expected_report_paths=frozenset(),
            )

    # R110: wrong expected_report_paths count
    m_cnt = tmp_path / "m_r110"
    raw_ok = b""
    with monkeypatch.context() as mp:
        mp.setattr(entry, "HISTORICAL_INPUTS_SHA256", _write_manifest(m_cnt, raw_ok))
        with pytest.raises(entry.CheckError, match="must equal 261"):
            entry.verify_historical_manifest_and_files(
                str(m_cnt),
                expected_report_paths=frozenset({"reports/results/a.json"}),
            )

    # R111, R112, C113, R114: use a valid 268-member synthetic manifest
    exp_261 = frozenset(f"reports/results/c/r{i:03d}.json" for i in range(261))
    m_base = tmp_path / "m_base268"
    m_base.mkdir()
    lines_268: list[str] = []
    for rel in sorted(exp_261 | set(entry.HISTORICAL_AUXILIARY_NAMES)):
        fp = m_base / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        b = b"{}\n"
        fp.write_bytes(b)
        lines_268.append(f"{hashlib.sha256(b).hexdigest()}  {rel}")
    raw_268 = ("\n".join(lines_268) + "\n").encode("ascii")
    sha_268 = _write_manifest(m_base, raw_268)

    # R111: missing one auxiliary member in manifest
    raw_267 = ("\n".join(lines_268[:-1]) + "\n").encode("ascii")
    m_r111 = tmp_path / "m_r111"
    with monkeypatch.context() as mp:
        mp.setattr(entry, "HISTORICAL_INPUTS_SHA256", _write_manifest(m_r111, raw_267))
        with pytest.raises(entry.CheckError, match="member set disagrees with independent plan"):
            entry.verify_historical_manifest_and_files(
                str(m_r111),
                expected_report_paths=exp_261,
            )

    # R112: reports/ is a symlink
    m_r112 = tmp_path / "m_r112"
    m_r112.mkdir()
    (m_r112 / "SHA256SUMS").write_bytes(raw_268)
    (m_r112 / "reports").symlink_to(m_base / "reports")
    with monkeypatch.context() as mp:
        mp.setattr(entry, "HISTORICAL_INPUTS_SHA256", sha_268)
        with pytest.raises(entry.CheckError, match="reports directory invalid or symlink"):
            entry.verify_historical_manifest_and_files(str(m_r112), expected_report_paths=exp_261)

    # C113: unlisted file with v03 in name inside reports/
    (m_base / "reports" / "results" / "v03_sneaky.json").write_bytes(b"{}\n")
    with monkeypatch.context() as mp:
        mp.setattr(entry, "HISTORICAL_INPUTS_SHA256", sha_268)
        with pytest.raises(entry.CheckError, match="unapproved v0.3 path rejected"):
            entry.verify_historical_manifest_and_files(str(m_base), expected_report_paths=exp_261)
    (m_base / "reports" / "results" / "v03_sneaky.json").unlink()

    # R114: non-regular entry (symlink) inside reports/
    (m_base / "reports" / "results" / "sneaky_link.json").symlink_to(m_base / "SHA256SUMS")
    with monkeypatch.context() as mp:
        mp.setattr(entry, "HISTORICAL_INPUTS_SHA256", sha_268)
        with pytest.raises(entry.CheckError, match="non-regular entry in reports"):
            entry.verify_historical_manifest_and_files(str(m_base), expected_report_paths=exp_261)
    (m_base / "reports" / "results" / "sneaky_link.json").unlink()

    # 3. verify_ir_index_and_files (C117, R118, C125, R126, R127)
    ir_dir = tmp_path / "ir_unit"
    ir_dir.mkdir()
    # C117: relative ir_root rejected
    with pytest.raises(entry.CheckError, match="historical_ir.root"):
        entry.verify_ir_index_and_files("relative/ir", b"")
    # R118: TSV SHA mismatch
    with pytest.raises(entry.CheckError, match="TSV SHA-256 mismatch"):
        entry.verify_ir_index_and_files(str(ir_dir), b"x\n")

    # Build a minimal valid TSV with expected_count=1 to test C125, R126, R127
    hdr = "cohort\tcase\tconfiguration\tir_sha256"
    ir_good_bytes = b'{"ok":true}\n'
    ir_good_sha = hashlib.sha256(ir_good_bytes).hexdigest()
    fp0 = ir_dir / "ir/c0/case0/cfg0000.json"
    fp0.parent.mkdir(parents=True, exist_ok=True)
    fp0.write_bytes(ir_good_bytes)

    # C125: bad relative path in TSV ('..' segment)
    bad_tsv_c125 = f"{hdr}\nc0\t..\tcfg0000\t{ir_good_sha}\n".encode("ascii")
    with monkeypatch.context() as mp:
        mp.setattr(entry, "IR_INDEX_SHA256", hashlib.sha256(bad_tsv_c125).hexdigest())
        mp.setattr(entry, "IR_EXPECTED_COUNT", 1)
        with pytest.raises(entry.CheckError, match="historical_ir.entry"):
            entry.verify_ir_index_and_files(str(ir_dir), bad_tsv_c125)

    # R126: IR file SHA mismatch
    good_tsv = f"{hdr}\nc0\tcase0\tcfg0000\t{ir_good_sha}\n".encode("ascii")
    good_tsv_sha = hashlib.sha256(good_tsv).hexdigest()
    fp0.write_bytes(b'{"tampered":true}\n')
    with monkeypatch.context() as mp:
        mp.setattr(entry, "IR_INDEX_SHA256", good_tsv_sha)
        mp.setattr(entry, "IR_EXPECTED_COUNT", 1)
        with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
            entry.verify_ir_index_and_files(str(ir_dir), good_tsv)

    # R127: IR file JSON is a list (not dict)
    list_bytes = b"[1,2,3]\n"
    list_sha = hashlib.sha256(list_bytes).hexdigest()
    fp0.write_bytes(list_bytes)
    list_tsv = f"{hdr}\nc0\tcase0\tcfg0000\t{list_sha}\n".encode("ascii")
    with monkeypatch.context() as mp:
        mp.setattr(entry, "IR_INDEX_SHA256", hashlib.sha256(list_tsv).hexdigest())
        mp.setattr(entry, "IR_EXPECTED_COUNT", 1)
        with pytest.raises(entry.CheckError, match="expected JSON object"):
            entry.verify_ir_index_and_files(str(ir_dir), list_tsv)

    # 4. check_r05_artifact_match (R131-R145)
    valid_jit = {
        "status": "ok",
        "artifact_hash_version": "2",
        "ptx_sha256": "a" * 64,
        "ttgir_sha256": "b" * 64,
        "grid": [16],
        "registers_per_thread": 64,
        "shared_bytes": 4096,
        "compiler": "triton",
        "compiler_version": "3.9.0",
        "assembler": "ptxas",
        "assembler_version": "12.8",
        "target_sm_compiled": "sm_89",
        "enable_fp_fusion": True,
        "ptx_options": None,
        "disable_ptxas_opt": False,
        "mma_shapes": ["16x8x16"],
    }
    valid_ir = {
        "metadata": {
            "toolchain": {
                "artifact_hash_version": "2",
                "ptx_sha256": "a" * 64,
                "ttgir_sha256": "b" * 64,
                "compiler": "triton",
                "compiler_version": "3.9.0",
                "assembler": "ptxas",
                "assembler_version": "12.8",
                "target_sm_compiled": "sm_89",
                "disable_ptxas_opt": False,
            },
            "config": {"enable_fp_fusion": True, "ptx_options": None},
        },
        "resources": {"registers_per_thread": 64, "static_smem_bytes": 4096},
        "launch": {"grid": [16, 1, 1], "dynamic_smem_bytes": 0},
        "body": {"pipeline_loop": {"ops": [{"kind": "mma", "inst_mnk": [16, 8, 16]}]}},
    }
    assert entry.check_r05_artifact_match(valid_jit, valid_ir) == (["16x8x16"], 64, 4096)
    # R131
    with pytest.raises(entry.CheckError, match="expected dict"):
        entry.check_r05_artifact_match("bad", valid_ir)  # type: ignore[arg-type]
    # R132
    with pytest.raises(entry.CheckError, match="status must be 'ok'"):
        entry.check_r05_artifact_match({**valid_jit, "status": "launch_failed"}, valid_ir)
    # R133
    with pytest.raises(entry.CheckError, match="malformed IR top-level sections"):
        entry.check_r05_artifact_match(valid_jit, {**valid_ir, "resources": "bad"})
    # R134
    ir_r134 = copy.deepcopy(valid_ir)
    ir_r134["metadata"]["toolchain"] = "bad"
    with pytest.raises(entry.CheckError, match="malformed IR metadata.toolchain/config"):
        entry.check_r05_artifact_match(valid_jit, ir_r134)
    # R135
    ir_r135 = copy.deepcopy(valid_ir)
    ir_r135["metadata"]["toolchain"]["artifact_hash_version"] = "1"
    with pytest.raises(entry.CheckError, match="IR artifact_hash_version must be '2'"):
        entry.check_r05_artifact_match(valid_jit, ir_r135)
    # R136 & R137
    ir_r136 = copy.deepcopy(valid_ir)
    ir_r136["metadata"]["toolchain"]["ptx_sha256"] = ""
    with pytest.raises(entry.CheckError, match="missing or empty IR ptx_sha256"):
        entry.check_r05_artifact_match(valid_jit, ir_r136)
    ir_r137 = copy.deepcopy(valid_ir)
    ir_r137["metadata"]["toolchain"]["ttgir_sha256"] = ""
    with pytest.raises(entry.CheckError, match="missing or empty IR ttgir_sha256"):
        entry.check_r05_artifact_match(valid_jit, ir_r137)
    # R139: nested toolchain dict invalid
    with pytest.raises(entry.CheckError, match="JIT toolchain must be a mapping"):
        entry.check_r05_artifact_match({**valid_jit, "toolchain": "bad"}, valid_ir)
    # R140: invalid JIT grid
    with pytest.raises(entry.CheckError, match="JIT grid must be a list"):
        entry.check_r05_artifact_match({**valid_jit, "grid": "bad"}, valid_ir)
    # R141: non-int IR resources
    ir_r141 = copy.deepcopy(valid_ir)
    ir_r141["resources"]["registers_per_thread"] = True
    with pytest.raises(entry.CheckError, match="IR resource fields must be integers"):
        entry.check_r05_artifact_match(valid_jit, ir_r141)
    # R142: mismatched field (e.g. compiler_version)
    with pytest.raises(entry.CheckError, match="mismatch for compiler_version"):
        entry.check_r05_artifact_match({**valid_jit, "compiler_version": "0.0.0"}, valid_ir)
    # R143: missing IR body.pipeline_loop.ops
    ir_r143 = copy.deepcopy(valid_ir)
    ir_r143["body"]["pipeline_loop"] = "bad"
    with pytest.raises(entry.CheckError, match="pipeline_loop"):
        entry.check_r05_artifact_match(valid_jit, ir_r143)
    # R144: invalid inst_mnk
    ir_r144 = copy.deepcopy(valid_ir)
    ir_r144["body"]["pipeline_loop"]["ops"] = [{"kind": "mma", "inst_mnk": [16, 0, 16]}]
    with pytest.raises(entry.CheckError, match="inst_mnk"):
        entry.check_r05_artifact_match(valid_jit, ir_r144)
    # R145: no MMA ops
    ir_r145 = copy.deepcopy(valid_ir)
    ir_r145["body"]["pipeline_loop"]["ops"] = [{"kind": "load"}]
    with pytest.raises(entry.CheckError, match="MMA"):
        entry.check_r05_artifact_match(valid_jit, ir_r145)

    # 5. parse_old_training_index (R148-R159 + N3 profile_sha256 mismatch)
    valid_old_row = {
        "source": "rtx4070-m2-development",
        "device": "rtx4070",
        "original_split": "development",
        "case_id": "c0",
        "config_id": "cfg0",
        "cache": "warm",
        "split": "development",
        "sample_count": 30,
        "measured_ns": 100.0,
        "tile": {
            "waves": 1,
            "wave_floor_ns": 10.0,
            "launch_ns": 5.0,
            "values": [1.0] * entry.FAMILY_FEATURE_WIDTH["gemm"],
        },
    }
    valid_old_idx = {
        "features_sha256": "1" * 64,
        "profile_sha256": {
            "rtx4070": entry.HISTORICAL_OLD_PROFILE_SHAS["profiles/rtx4070.json"],
            "gb10": entry.HISTORICAL_OLD_PROFILE_SHAS["profiles/gb10.json"],
        },
        "historical_file_sha256": {"results/a.json": "2" * 64},
        "rows": [valid_old_row],
    }

    def _parse_old(obj: dict[str, object]) -> None:
        raw = (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        entry.parse_old_training_index(raw, family="gemm")

    _parse_old(valid_old_idx)
    # R148
    with pytest.raises(entry.CheckError, match="features_sha256"):
        _parse_old({**valid_old_idx, "features_sha256": "bad"})
    # R149 & N3 profile_sha256
    with pytest.raises(entry.CheckError, match="profile_sha256.rtx4070: invalid"):
        _parse_old(
            {
                **valid_old_idx,
                "profile_sha256": {**valid_old_idx["profile_sha256"], "rtx4070": "bad"},
            }
        )  # type: ignore[dict-item]
    with pytest.raises(entry.CheckError, match="disagrees with pinned old profile"):
        _parse_old(
            {
                **valid_old_idx,
                "profile_sha256": {**valid_old_idx["profile_sha256"], "rtx4070": "0" * 64},
            }
        )  # type: ignore[dict-item]
    # R150 & R151
    with pytest.raises(entry.CheckError, match="historical_file_sha256: expected non-empty"):
        _parse_old({**valid_old_idx, "historical_file_sha256": {}})
    with pytest.raises(entry.CheckError, match="historical_file_sha256: invalid entry"):
        _parse_old({**valid_old_idx, "historical_file_sha256": {"a": "bad"}})
    # R152
    with pytest.raises(entry.CheckError, match="rows: expected non-empty"):
        _parse_old({**valid_old_idx, "rows": []})
    # R153-R158
    for row_mut, pat in (
        ({"split": "holdout"}, r"split: expected 'development'"),
        ({"cache": "hot"}, r"invalid cache or device"),
        ({"sample_count": 29}, r"sample_count: expected 30"),
        ({"measured_ns": 0.0}, r"measured_ns: expected positive"),
        ({"tile": {**valid_old_row["tile"], "values": [1.0]}}, r"tile\.values: wrong width"),  # type: ignore[dict-item]
        (
            {
                "tile": {
                    **valid_old_row["tile"],
                    "values": ["x"] * entry.FAMILY_FEATURE_WIDTH["gemm"],
                }
            },
            r"non-numeric",
        ),  # type: ignore[dict-item]
    ):
        with pytest.raises(entry.CheckError, match=pat):
            _parse_old({**valid_old_idx, "rows": [{**valid_old_row, **row_mut}]})
    # R159: unsorted / duplicate rows
    with pytest.raises(entry.CheckError, match="strictly sorted"):
        _parse_old({**valid_old_idx, "rows": [valid_old_row, valid_old_row]})

    # 6. _parse_json_blob (R165)
    with pytest.raises(entry.CheckError, match="expected JSON object"):
        entry._parse_json_blob(b"[1,2]\n", role="blob_test")

    # 7. _decode_gemm_cfg_id (R209), _decode_attn_cfg_id (R210)
    with pytest.raises(entry.CheckError, match="invalid config_id"):
        entry._decode_gemm_cfg_id("bad-cfg")
    with pytest.raises(entry.CheckError, match="invalid config_id"):
        entry._decode_attn_cfg_id("bad-cfg")

    # 8. _check_cache_control_probe (R211-R214)
    with pytest.raises(entry.CheckError, match="missing or invalid cache_control_ns"):
        entry._check_cache_control_probe("bad", label="p")
    with pytest.raises(entry.CheckError, match="empty warm/cold cache_control_ns"):
        entry._check_cache_control_probe({"warm": [], "cold": [1.0]}, label="p")
    with pytest.raises(entry.CheckError, match="non-positive or non-finite"):
        entry._check_cache_control_probe({"warm": [0.0], "cold": [1.0]}, label="p")
    with pytest.raises(entry.CheckError, match="cold probe median must exceed warm"):
        entry._check_cache_control_probe({"warm": [10.0], "cold": [5.0]}, label="p")

    # 9. _extract_session_samples (R215-R221 + N6 measured_ns-only rejected)
    base_samples = [
        {"config_id": "c0", "cache": "warm", "block": b, "latency_ns": 10.0} for b in range(10)
    ]
    assert (
        len(
            entry._extract_session_samples(
                {"samples": base_samples}, eligible_configs={"c0"}, regimes=("warm",), label="s"
            )[("c0", "warm")]
        )
        == 10
    )
    with pytest.raises(entry.CheckError, match="missing or empty samples"):
        entry._extract_session_samples(
            {"samples": []}, eligible_configs={"c0"}, regimes=("warm",), label="s"
        )
    with pytest.raises(entry.CheckError, match="sample entry must be dict"):
        entry._extract_session_samples(
            {"samples": ["bad"]}, eligible_configs={"c0"}, regimes=("warm",), label="s"
        )
    with pytest.raises(entry.CheckError, match="unexpected config_id"):
        entry._extract_session_samples(
            {"samples": [{"config_id": "unknown", "cache": "warm", "block": 0, "latency_ns": 1.0}]},
            eligible_configs={"c0"},
            regimes=("warm",),
            label="s",
        )
    with pytest.raises(entry.CheckError, match="sample block must be int"):
        entry._extract_session_samples(
            {"samples": [{"config_id": "c0", "cache": "warm", "block": 10, "latency_ns": 1.0}]},
            eligible_configs={"c0"},
            regimes=("warm",),
            label="s",
        )
    with pytest.raises(entry.CheckError, match="sample latency must be positive"):
        entry._extract_session_samples(
            {"samples": [{"config_id": "c0", "cache": "warm", "block": 0, "measured_ns": 1.0}]},
            eligible_configs={"c0"},
            regimes=("warm",),
            label="s",
        )
    with pytest.raises(entry.CheckError, match="duplicate sample block"):
        entry._extract_session_samples(
            {"samples": [base_samples[0], base_samples[0]]},
            eligible_configs={"c0"},
            regimes=("warm",),
            label="s",
        )
    with pytest.raises(entry.CheckError, match="missing blocks"):
        entry._extract_session_samples(
            {"samples": base_samples[:9]},
            eligible_configs={"c0"},
            regimes=("warm",),
            label="s",
        )

    # 10. _legacy_tile_numeric_equal (R222-R225)
    t_ok = {"waves": 2, "wave_floor_ns": 10.0, "launch_ns": 3.0, "values": [1.0, 2.0]}
    entry._legacy_tile_numeric_equal(t_ok, t_ok, label="lt")
    with pytest.raises(entry.CheckError, match="legacy waves replay mismatch"):
        entry._legacy_tile_numeric_equal(t_ok, {**t_ok, "waves": 3}, label="lt")
    with pytest.raises(entry.CheckError, match="legacy wave_floor_ns replay mismatch"):
        entry._legacy_tile_numeric_equal(t_ok, {**t_ok, "wave_floor_ns": 11.0}, label="lt")
    with pytest.raises(entry.CheckError, match="legacy feature width mismatch"):
        entry._legacy_tile_numeric_equal(t_ok, {**t_ok, "values": [1.0]}, label="lt")
    with pytest.raises(entry.CheckError, match=r"legacy feature\[1\]"):
        entry._legacy_tile_numeric_equal(t_ok, {**t_ok, "values": [1.0, 9.0]}, label="lt")

    # 11. _verify_k09_k10_v02_seals_and_retry (R166-R190 + N3 K09/K10/K15) & build_expected_historical_report_plan (R203-R206)
    e2e = _build_end_to_end_temp_repo(tmp_path / "b1_git_ev", raw_entry=True)
    repo: Path = e2e["repo"]  # type: ignore[assignment]
    tag_commit: str = e2e["tag_commit"]  # type: ignore[assignment]
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    git_ev = entry.load_historical_git_evidence(str(repo), git_pin=git_pin, tag_commit=tag_commit)

    def _call_k09(
        *,
        seals=None,
        seal_shas=None,
        retry=None,
        retry_sha="a" * 64,
        freeze=None,
        plan_shas=None,
    ) -> None:
        entry._verify_k09_k10_v02_seals_and_retry(
            copy.deepcopy(git_ev["seals"]) if seals is None else seals,
            copy.deepcopy(git_ev["seal_shas"]) if seal_shas is None else seal_shas,
            copy.deepcopy(git_ev["retry"]) if retry is None else retry,
            retry_sha,
            copy.deepcopy(git_ev["freeze"]) if freeze is None else freeze,
            copy.deepcopy(git_ev["plan_shas"]) if plan_shas is None else plan_shas,
        )

    _call_k09()
    # K15 freeze UTC & SHA fields (N3) + R166-R170
    with pytest.raises(entry.CheckError, match="invalid recorded_utc"):
        _call_k09(freeze={**git_ev["freeze"], "recorded_utc": "bad"})
    with pytest.raises(entry.CheckError, match="invalid fit_sha256"):
        _call_k09(freeze={**git_ev["freeze"], "fit_sha256": "bad"})
    with pytest.raises(entry.CheckError, match="cohort_inputs keys mismatch"):
        _call_k09(freeze={**git_ev["freeze"], "cohort_inputs": {}})
    f_r167 = copy.deepcopy(git_ev["freeze"])
    f_r167["cohort_inputs"]["rtx4070-gemm"] = "bad"
    with pytest.raises(entry.CheckError, match="expected dict"):
        _call_k09(freeze=f_r167)
    f_n3p = copy.deepcopy(git_ev["freeze"])
    f_n3p["cohort_inputs"]["rtx4070-gemm"]["profile_sha256"] = "0" * 64
    with pytest.raises(entry.CheckError, match="seal profile_sha256 disagrees"):
        _call_k09(freeze=f_n3p)
    f_r168 = copy.deepcopy(git_ev["freeze"])
    f_r168["cohort_inputs"]["rtx4070-gemm"]["seal_sha256"] = "0" * 64
    with pytest.raises(entry.CheckError, match="seal SHA disagrees"):
        _call_k09(freeze=f_r168)
    s_r169 = copy.deepcopy(git_ev["seals"])
    s_r169["v02-rtx4070-gemm-seal"]["manifest_sha256"] = "0" * 64
    with pytest.raises(entry.CheckError, match="seal manifest_sha256 disagrees"):
        _call_k09(seals=s_r169)
    p_r170 = copy.deepcopy(git_ev["plan_shas"])
    p_r170["v02-gemm-holdout"] = "0" * 64
    with pytest.raises(entry.CheckError, match="disagrees with tagged plan"):
        _call_k09(plan_shas=p_r170)

    # R171-R176: seal pending, reports, receipt fields
    s_r171 = copy.deepcopy(git_ev["seals"])
    s_r171["v02-rtx4070-gemm-seal"]["pending"] = ["x"]
    with pytest.raises(entry.CheckError, match="pending or unreported"):
        _call_k09(seals=s_r171)
    s_r172 = copy.deepcopy(git_ev["seals"])
    s_r172["v02-rtx4070-gemm-seal"]["reports"] = {}
    with pytest.raises(entry.CheckError, match="missing seal reports"):
        _call_k09(seals=s_r172)
    first_rg_rep = next(iter(git_ev["seals"]["v02-rtx4070-gemm-seal"]["reports"].keys()))
    for r_mut, pat in (
        ("bad", r"invalid receipt"),
        ({"status": "incomplete"}, r"receipt status not complete"),
        (
            {
                "status": "complete",
                "complete_blocks": 9,
                "sha256": "a" * 64,
                "timestamp_utc": "2026-11-26T00:00:00+00:00",
            },
            r"incomplete receipt blocks",
        ),
        (
            {
                "status": "complete",
                "complete_blocks": 10,
                "sha256": "bad",
                "timestamp_utc": "2026-11-26T00:00:00+00:00",
            },
            r"invalid receipt sha256",
        ),
    ):
        s_rm = copy.deepcopy(git_ev["seals"])
        s_rm["v02-rtx4070-gemm-seal"]["reports"][first_rg_rep] = r_mut
        with pytest.raises(entry.CheckError, match=pat):
            _call_k09(seals=s_rm)

    # R177-R190 + N3 K09/K10 retry linkage
    s_r177 = copy.deepcopy(git_ev["seals"])
    s_r177["v02-rtx4070-gemm-seal"]["failed_reports"] = []
    with pytest.raises(entry.CheckError, match="failed_reports must be dict"):
        _call_k09(seals=s_r177)
    s_n3fr = copy.deepcopy(git_ev["seals"])
    s_n3fr["v02-rtx4070-gemm-seal"]["failed_reports"] = {}
    with pytest.raises(entry.CheckError, match="failed_reports disagrees"):
        _call_k09(seals=s_n3fr)

    for retry_patch, pat in (
        ({"original_report": "wrong.json"}, r"unexpected retry original_report"),
        ({"case_id": "wrong"}, r"unexpected retry case_id/session"),
        ({"order_seed": 999}, r"unexpected retry order_seed/attempt"),
        ({"manifest_sha256": "0" * 64}, r"retry manifest_sha256 disagrees"),
        ({"profile_sha256": "0" * 64}, r"retry profile_sha256 disagrees"),
        ({"aot_sha256": "0" * 64}, r"retry aot_sha256 disagrees"),
        ({"original_seal_sha256": "bad"}, r"invalid retry original_seal_sha256"),
        ({"wave_boundary_sha256": "0" * 64}, r"wave_boundary_sha256 disagrees"),
        ({"capture_revision": ""}, r"invalid retry capture_revision"),
        ({"original_receipt": "bad"}, r"missing original_receipt"),
        (
            {"original_receipt": {**git_ev["retry"]["original_receipt"], "status": "complete"}},
            r"must record protocol_failed",
        ),
        (
            {"retry_receipt": {**git_ev["retry"]["retry_receipt"], "complete_blocks": 9}},
            r"retry_receipt incomplete",
        ),
        (
            {"retry_receipt": {**git_ev["retry"]["retry_receipt"], "timestamp_utc": "bad"}},
            r"invalid receipt timestamp_utc",
        ),
        (
            {
                "retry_receipt": {
                    **git_ev["retry"]["retry_receipt"],
                    "timestamp_utc": git_ev["retry"]["original_receipt"]["timestamp_utc"],
                }
            },
            r"strictly later",
        ),
    ):
        with pytest.raises(entry.CheckError, match=pat):
            _call_k09(retry={**git_ev["retry"], **retry_patch})

    s_r189 = copy.deepcopy(git_ev["seals"])
    s_r189["v02-rtx4070-gemm-seal"]["reports"]["v02-rtx4070-prefill-1536-session-2.json"][
        "sha256"
    ] = "0" * 64
    with pytest.raises(entry.CheckError, match="seal effective receipt SHA disagrees"):
        _call_k09(seals=s_r189)
    with pytest.raises(entry.CheckError, match="invalid retry file SHA"):
        _call_k09(retry_sha="bad")

    # 12. load_historical_git_evidence (C191-C202 via monkeypatching reader / constants)
    with monkeypatch.context() as mp:
        mp.setattr(
            entry.StrictOfflineGitReader,
            "verify_k15_v02_tag_ref",
            lambda _s: (_ for _ in ()).throw(entry.CheckError("c191-tag")),
        )
        with pytest.raises(entry.CheckError, match="c191-tag"):
            entry.load_historical_git_evidence(str(repo), git_pin=git_pin, tag_commit=tag_commit)
    for const_name, bad_val, pat in (
        ("K15_FREEZE_AMENDMENT_INTRO", "0" * 40, r"introduction commit mismatch"),
        ("K15_FREEZE_AMENDMENT_BLOB", "0" * 40, r"blob OID mismatch"),
        (
            "HISTORICAL_BUILDER_SHAS",
            {next(iter(entry.HISTORICAL_BUILDER_SHAS)): "0" * 64},
            r"k15\.builder\.",
        ),
        (
            "HISTORICAL_OLD_PROFILE_SHAS",
            {**entry.HISTORICAL_OLD_PROFILE_SHAS, "profiles/gb10.json": "0" * 64},
            r"k15\.old_profile\.",
        ),
        (
            "APPROVED_PROFILES",
            {**entry.APPROVED_PROFILES, "gb10": (entry.APPROVED_PROFILES["gb10"][0], "0" * 64)},
            r"v03_profile\.",
        ),
        ("IR_INDEX_SHA256", "0" * 64, r"tagged TSV SHA-256 mismatch"),
        ("K05_FROZEN_REVISION", "nonexistent-rev-marker", r"frozen_revision constant mismatch"),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(entry, const_name, bad_val)
            with pytest.raises(entry.CheckError, match=pat):
                entry.load_historical_git_evidence(
                    str(repo), git_pin=git_pin, tag_commit=tag_commit
                )

    # R194: freeze amendment formal metadata mismatch (e.g. draws != 32)
    real_parse_blob = entry._parse_json_blob
    with monkeypatch.context() as mp:

        def _bad_freeze_meta(raw, *, role):
            obj = real_parse_blob(raw, role=role)
            if role == "k15.v02_freeze_amendment":
                obj["draws"] = 99
            return obj

        mp.setattr(entry, "_parse_json_blob", _bad_freeze_meta)
        with pytest.raises(entry.CheckError, match="formal metadata mismatch"):
            entry.load_historical_git_evidence(str(repo), git_pin=git_pin, tag_commit=tag_commit)

    # R200, R201, C202
    real_read_blob = entry.StrictOfflineGitReader.read_blob_at_commit
    with monkeypatch.context() as mp:

        def _diff_seal(self, oid, path):
            raw, sha = real_read_blob(self, oid, path)
            if path == "validation/v02-rtx4070-gemm-seal.json" and oid != entry.K15_V02_TAG_COMMIT:
                return raw + b" ", "0" * 64
            return raw, sha

        mp.setattr(entry.StrictOfflineGitReader, "read_blob_at_commit", _diff_seal)
        with pytest.raises(entry.CheckError, match="v0.2 tag and pinned main bytes differ"):
            entry.load_historical_git_evidence(str(repo), git_pin=git_pin, tag_commit=tag_commit)

    with monkeypatch.context() as mp:

        def _diff_retry(self, oid, path):
            raw, sha = real_read_blob(self, oid, path)
            if path == "validation/v02-rtx4070-gemm-retry.json" and oid != entry.K15_V02_TAG_COMMIT:
                return raw + b" ", "0" * 64
            return raw, sha

        mp.setattr(entry.StrictOfflineGitReader, "read_blob_at_commit", _diff_retry)
        with pytest.raises(entry.CheckError, match="bytes differ"):
            entry.load_historical_git_evidence(str(repo), git_pin=git_pin, tag_commit=tag_commit)

    with monkeypatch.context() as mp:
        mp.setattr(
            entry,
            "_verify_k09_k10_v02_seals_and_retry",
            lambda *_a, **_kw: (_ for _ in ()).throw(entry.CheckError("c202-k09")),
        )
        with pytest.raises(entry.CheckError, match="c202-k09"):
            entry.load_historical_git_evidence(str(repo), git_pin=git_pin, tag_commit=tag_commit)

    # 13. build_expected_historical_report_plan (R203-R206 + N3 K09 aot/reports keys)
    m2_hkey = entry.HISTORICAL_SOURCE_SPECS["rtx4070-m2-development"]["history_key"]
    ge_r203 = copy.deepcopy(git_ev)
    ge_r203["history"]["gemm"][m2_hkey] = "bad"
    with pytest.raises(entry.CheckError, match="missing public history cases"):
        entry.build_expected_historical_report_plan(ge_r203)
    ge_r204 = copy.deepcopy(git_ev)
    ge_r204["history"]["gemm"][m2_hkey]["cases"].pop(
        next(iter(ge_r204["history"]["gemm"][m2_hkey]["cases"]))
    )
    with pytest.raises(entry.CheckError, match="expected 9 cases"):
        entry.build_expected_historical_report_plan(ge_r204)
    p1_skey = entry.HISTORICAL_SOURCE_SPECS["rtx4070-phase1-workload"]["seal"]
    ge_r205 = copy.deepcopy(git_ev)
    p1_rep0 = next(iter(ge_r205["seals"][p1_skey]["reports"]))
    ge_r205["seals"][p1_skey]["reports"][p1_rep0] = {"sha256": "bad"}
    with pytest.raises(entry.CheckError, match="missing seal SHA"):
        entry.build_expected_historical_report_plan(ge_r205)
    with monkeypatch.context() as mp:
        mp.setattr(entry, "HISTORICAL_REPORT_COUNT", 999)
        with pytest.raises(entry.CheckError, match="expected 999 unique report paths"):
            entry.build_expected_historical_report_plan(git_ev)
    # N3 K09 aot_sha256_by_case & reports keys
    ge_k09_aot = copy.deepcopy(git_ev)
    ge_k09_aot["seals"]["v02-rtx4070-gemm-seal"]["aot_sha256_by_case"]["extra-case"] = "a" * 64
    with pytest.raises(entry.CheckError, match="aot_sha256_by_case keys/SHAs disagree"):
        entry.build_expected_historical_report_plan(ge_k09_aot)
    ge_k09_rep = copy.deepcopy(git_ev)
    ge_k09_rep["seals"]["v02-rtx4070-gemm-seal"]["reports"]["extra-session.json"] = {
        "sha256": "a" * 64
    }
    with pytest.raises(entry.CheckError, match="seal reports keys disagree"):
        entry.build_expected_historical_report_plan(ge_k09_rep)

    # 14. load_and_verify_historical_inputs (R207, R208)
    synth = _build_synthetic_9source_env(tmp_path / "b1_r207_208", monkeypatch)
    with monkeypatch.context() as mp:
        mp.setattr(
            entry,
            "HISTORICAL_OLD_INDEX_SHAS",
            {**synth["synth_old_index_shas"], "index/gemm-training-inputs.json": "0" * 64},
        )  # type: ignore[arg-type]
        with pytest.raises(entry.CheckError, match="SHA-256 mismatch against pinned index"):
            entry.load_and_verify_historical_inputs(
                str(synth["hist_root"]), str(synth["ir_root"]), synth["git_ev"]
            )  # type: ignore[arg-type]
    with monkeypatch.context() as mp:
        mp.setattr(entry, "RG_RETRY_REPORT_SHA256", "0" * 64)
        with pytest.raises(entry.CheckError, match="SHA-256 disagrees with public seal/retry"):
            entry.load_and_verify_historical_inputs(
                str(synth["hist_root"]), str(synth["ir_root"]), synth["git_ev"]
            )  # type: ignore[arg-type]


def test_p2_b1_reconstruct_reference_all_57_rejection_points_and_n3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """B1 (R226-R282 in reconstruct_reference_from_verified_inputs) + N3 (R01/R02/R04/R07/K14)."""
    synth = _build_synthetic_9source_env(tmp_path, monkeypatch)
    base_git_ev: dict[str, object] = synth["git_ev"]  # type: ignore[assignment]
    base_loaded: dict[str, object] = synth["loaded_hist"]  # type: ignore[assignment]
    plan: dict[str, object] = base_loaded["plan"]  # type: ignore[assignment]
    slots: dict[tuple[str, str, str], list[str]] = plan["report_slots"]  # type: ignore[assignment]
    src_cases: dict[str, dict[str, object]] = plan["source_cases"]  # type: ignore[assignment]

    def _slot(src: str, regime: str = "warm", sess_idx: int = 0, case_idx: int = 0) -> str:
        cid = sorted(src_cases[src].keys())[case_idx]
        return slots[(src, cid, regime)][sess_idx]

    def _run_with_rep_mut(rel: str, mutator, *, git_ev=None) -> None:
        cloned = {
            "plan": base_loaded["plan"],
            "contents": dict(base_loaded["contents"]),  # type: ignore[arg-type]
            "old_indexes": copy.deepcopy(base_loaded["old_indexes"]),
            "ir_entries": base_loaded["ir_entries"],
        }
        obj = json.loads(cloned["contents"][rel].decode("utf-8"))
        mutator(obj)
        raw = (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        cloned["contents"][rel] = raw
        idx_key = rel[len("reports/") :]
        rsha = hashlib.sha256(raw).hexdigest()
        for fam_k in ("gemm", "attention"):
            if idx_key in cloned["old_indexes"][fam_k]["historical_file_sha256"]:
                cloned["old_indexes"][fam_k]["historical_file_sha256"][idx_key] = rsha
        entry.reconstruct_reference_from_verified_inputs(
            base_git_ev if git_ev is None else git_ev, cloned
        )

    def _run_with_all_3_mut(src: str, mutator, *, regime: str = "warm") -> None:
        cid = sorted(src_cases[src].keys())[0]
        cloned = {
            "plan": base_loaded["plan"],
            "contents": dict(base_loaded["contents"]),  # type: ignore[arg-type]
            "old_indexes": copy.deepcopy(base_loaded["old_indexes"]),
            "ir_entries": base_loaded["ir_entries"],
        }
        for rel in slots[(src, cid, regime)]:
            obj = json.loads(cloned["contents"][rel].decode("utf-8"))
            mutator(obj)
            raw = (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            cloned["contents"][rel] = raw
            idx_key = rel[len("reports/") :]
            rsha = hashlib.sha256(raw).hexdigest()
            for fam_k in ("gemm", "attention"):
                if idx_key in cloned["old_indexes"][fam_k]["historical_file_sha256"]:
                    cloned["old_indexes"][fam_k]["historical_file_sha256"][idx_key] = rsha
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned)

    # R226-R233: generic + M2
    m2_w1 = _slot("rtx4070-m2-development", "warm", 0)
    m2_w2 = _slot("rtx4070-m2-development", "warm", 1)
    m2_c1 = _slot("rtx4070-m2-development", "cold", 0)
    for rel, mut, pat in (
        (m2_w1, lambda o: o.__setitem__("case_id", "wrong-cid"), r"report case_id mismatch"),
        (m2_w1, lambda o: o.__setitem__("protocol", "bad"), r"missing protocol dict"),
        (
            m2_w1,
            lambda o: o.__setitem__("split", "holdout"),
            r"k01\.m2\..*split or manifest_sha256",
        ),
        (m2_w1, lambda o: o.__setitem__("shape", {"M": 1}), r"k01\.m2\..*shape mismatch"),
        (m2_w2, lambda o: o.__setitem__("session_id", ""), r"missing or duplicate session_id"),
        (
            m2_w1,
            lambda o: o["protocol"].__setitem__("cache_states", ["cold"]),
            r"cache_states missing",
        ),
        (m2_w1, lambda o: o["protocol"].__setitem__("blocks", 9), r"protocol\.blocks != 10"),
        (
            m2_c1,
            lambda o: o["protocol"].__setitem__("cold_flush", "none"),
            r"invalid cold eviction",
        ),
    ):
        with pytest.raises(entry.CheckError, match=pat):
            _run_with_rep_mut(rel, mut)

    # R234-R237: P1
    p1_s1 = _slot("rtx4070-phase1-workload", "warm", 0)
    p1_s2 = _slot("rtx4070-phase1-workload", "warm", 1)
    for rel, mut, pat in (
        (
            p1_s1,
            lambda o: o.__setitem__("timestamp_utc", "2020-01-01T00:00:00+00:00"),
            r"k03\.p1\..*timestamp_utc",
        ),
        (
            p1_s1,
            lambda o: o.__setitem__("split", "development"),
            r"k03\.p1\..*split or manifest_sha256",
        ),
        (
            p1_s2,
            lambda o: o["protocol"].__setitem__("clock_policy", "unlocked"),
            r"k04\.p1\..*inconsistent session",
        ),
    ):
        with pytest.raises(entry.CheckError, match=pat):
            _run_with_rep_mut(rel, mut)
    # R236: P1 manifest_sha256 disagrees with novelty history (while matching seal)
    ge_r236 = copy.deepcopy(base_git_ev)
    p1_skey = entry.HISTORICAL_SOURCE_SPECS["rtx4070-phase1-workload"]["seal"]
    ge_r236["seals"][p1_skey]["manifest_sha256"] = "0" * 64  # type: ignore[index]
    with pytest.raises(entry.CheckError, match=r"k03\.p1\..*disagrees with novelty history"):
        _run_with_rep_mut(
            p1_s1, lambda o: o.__setitem__("manifest_sha256", "0" * 64), git_ev=ge_r236
        )

    # R238-R247: P2
    p2_s1 = _slot("gb10-phase2-primary", "warm", 0)
    ge_r238 = copy.deepcopy(base_git_ev)
    p2_skey = entry.HISTORICAL_SOURCE_SPECS["gb10-phase2-primary"]["seal"]
    ge_r238["seals"][p2_skey]["device"] = "RTX4070"  # type: ignore[index]
    with pytest.raises(entry.CheckError, match=r"k05\.p2: seal device must be GB10"):
        entry.reconstruct_reference_from_verified_inputs(ge_r238, base_loaded)
    for mut, pat in (
        (
            lambda o: o.__setitem__("timestamp_utc", "2020-01-01T00:00:00+00:00"),
            r"k05\..*timestamp_utc",
        ),
        (lambda o: o.__setitem__("split", "holdout"), r"k05\..*split or manifest_sha256"),
        (lambda o: o.__setitem__("shape", {"M": 1}), r"k05\..*shape mismatch"),
        (lambda o: o.__setitem__("frozen_revision", "bad-rev"), r"k05\..*frozen_revision"),
        (
            lambda o: o.__setitem__("gpu", {"arch": "sm_89", "uuid": "x"}),
            r"k05\..*invalid GPU dict",
        ),
        (lambda o: o.__setitem__("session_id", ""), r"k05\..*missing or duplicate session_id"),
        (
            lambda o: o.__setitem__("prediction_archive_sha256", "0" * 64),
            r"k06\..*prediction_archive_sha256",
        ),
        (lambda o: o.__setitem__("source", {"commit": "0" * 40}), r"k06\..*source\.commit"),
        (
            lambda o: o["protocol"].__setitem__("thermal_warmup_seconds", 1),
            r"k07\..*protocol check failed",
        ),
    ):
        with pytest.raises(entry.CheckError, match=pat):
            _run_with_rep_mut(p2_s1, mut)

    # R248-R249: AD
    ad_s1 = _slot("rtx4070-attention-development", "warm", 0)
    with pytest.raises(entry.CheckError, match=r"k08\.ad\..*split or suite SHA"):
        _run_with_rep_mut(ad_s1, lambda o: o.__setitem__("split", "holdout"))
    with pytest.raises(entry.CheckError, match=r"k08\.ad\..*seed/blocks/warmup"):
        _run_with_rep_mut(ad_s1, lambda o: o["protocol"].__setitem__("thermal_warmup_seconds", 0))

    # R250-R262: IR sources (RG, RA)
    rg_s1 = _slot("rtx4070-v02-gemm", "warm", 0)
    rg_s2 = _slot("rtx4070-v02-gemm", "warm", 1)
    ra_s1 = _slot("rtx4070-attention-holdout", "warm", 0)
    for rel, mut, pat in (
        (
            rg_s1,
            lambda o: o.__setitem__("timestamp_utc", "2020-01-01T00:00:00+00:00"),
            r"k11\..*timestamp_utc",
        ),
        (
            rg_s1,
            lambda o: o.__setitem__("split", "development"),
            r"k11\..*split or manifest_sha256",
        ),
        (rg_s1, lambda o: o.__setitem__("aot_sha256", "0" * 64), r"k11\..*aot_sha256"),
        (
            rg_s1,
            lambda o: o.__setitem__("gpu", {"arch": "sm_121", "uuid": "x"}),
            r"k11\..*invalid GPU arch",
        ),
        (
            rg_s2,
            lambda o: o["gpu"].__setitem__("uuid", "GPU-DIFFERENT"),
            r"k11\..*inconsistent per-device GPU UUID",
        ),
        (
            rg_s1,
            lambda o: o.__setitem__("session_id", ""),
            r"k11\..*duplicate or missing session_id",
        ),
        (ra_s1, lambda o: o.__setitem__("kernel_key", "wrong-key"), r"k13\.ra\..*kernel_key"),
        (ra_s1, lambda o: o.__setitem__("complete_blocks", 9), r"k13\.ra\..*incomplete report"),
        (rg_s1, lambda o: o.__setitem__("source", "wrong-src"), r"k12\..*source disagrees"),
        (
            rg_s1,
            lambda o: o.__setitem__("profile_sha256", "0" * 64),
            r"k12\..*profile_sha256 disagrees",
        ),
        (rg_s1, lambda o: o.__setitem__("complete_blocks", 9), r"k14\..*incomplete modern report"),
        (
            rg_s1,
            lambda o: o["protocol"].__setitem__("order_seed", 999),
            r"k14\..*protocol policy failed",
        ),
        (
            rg_s1,
            lambda o: o.__setitem__("cache_control_ns", {"warm": [50.0], "cold": [10.0]}),
            r"cold probe median",
        ),
    ):
        with pytest.raises(entry.CheckError, match=pat):
            _run_with_rep_mut(rel, mut)

    # R263-R268: configs mapping, attention reconcile, excluded IR absent, GEMM inconsistent status, P1 JIT
    with pytest.raises(entry.CheckError, match=r"missing configs mapping"):
        _run_with_rep_mut(m2_w1, lambda o: o.__setitem__("configs", "bad"))
    with pytest.raises(entry.CheckError, match=r"disallowed status"):
        _run_with_rep_mut(
            ad_s1, lambda o: next(iter(o["configs"].values())).__setitem__("status", "weird")
        )
    with pytest.raises(entry.CheckError, match=r"inconsistent status across sessions"):
        _run_with_rep_mut(
            ad_s1,
            lambda o: next(iter(o["configs"].values())).__setitem__(
                "status",
                "launch_failed" if next(iter(o["configs"].values()))["status"] == "ok" else "ok",
            ),
        )
    # R266: excluded attention IR config absent from ir_entries
    ra_cid0 = sorted(src_cases["rtx4070-attention-holdout"].keys())[0]
    ra_rep0 = json.loads(base_loaded["contents"][ra_s1].decode("utf-8"))  # type: ignore[index]
    ra_excl_cfg = next(k for k, v in ra_rep0["configs"].items() if v["status"] == "launch_failed")
    cloned_r266 = {
        **base_loaded,
        "ir_entries": {
            k: v
            for k, v in base_loaded["ir_entries"].items()  # type: ignore[union-attr]
            if k != ("rtx4070-attention", ra_cid0, ra_excl_cfg)
        },
    }
    with pytest.raises(entry.CheckError, match=r"excluded config absent from IR index"):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_r266)
    # R267: GEMM inconsistent status across sessions
    with pytest.raises(entry.CheckError, match=r"inconsistent status across sessions"):
        _run_with_rep_mut(
            m2_w1,
            lambda o: next(iter(o["configs"].values())).__setitem__("status", "launch_failed"),
        )
    # R268: P1 missing ptx_sha256
    with pytest.raises(entry.CheckError, match=r"k04\.p1\..*invalid JIT artifact hash"):
        _run_with_rep_mut(
            p1_s1, lambda o: next(iter(o["configs"].values())).__setitem__("ptx_sha256", "")
        )

    # R269-R278: GEMM IR missing entry / manifest config mismatch, GEMM non-IR mma/regs, old index missing/mismatch, Attn IR missing / non-IR regs / old index missing/mismatch
    rg_cid0 = sorted(src_cases["rtx4070-v02-gemm"].keys())[0]
    rg_rep0 = json.loads(base_loaded["contents"][rg_s1].decode("utf-8"))  # type: ignore[index]
    rg_cfg0 = sorted(rg_rep0["configs"].keys())[0]
    cloned_r269 = {
        **base_loaded,
        "ir_entries": {
            k: v
            for k, v in base_loaded["ir_entries"].items()  # type: ignore[union-attr]
            if k != ("rtx4070-gemm", rg_cid0, rg_cfg0)
        },
    }
    with pytest.raises(entry.CheckError, match=r"r05\.rtx4070-v02-gemm\..*missing IR entry"):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_r269)

    # R270: GEMM manifest config mismatch
    ge_r270 = copy.deepcopy(base_git_ev)
    for c in ge_r270["plans"]["v02-gemm-holdout"]["configs"]:  # type: ignore[index]
        if c["config_id"] == rg_cfg0:
            c["num_warps"] = 999
            break
    with pytest.raises(entry.CheckError, match=r"manifest config mismatch"):
        entry.reconstruct_reference_from_verified_inputs(ge_r270, base_loaded)

    # R271 & R272: GEMM non-IR mma_shapes != ['16x8x16'] & missing integer resources
    with pytest.raises(entry.CheckError, match=r"mma_shapes must be"):
        _run_with_rep_mut(
            m2_w1, lambda o: next(iter(o["configs"].values())).__setitem__("mma_shapes", ["bad"])
        )
    with pytest.raises(entry.CheckError, match=r"missing integer resources"):
        _run_with_rep_mut(
            m2_w1,
            lambda o: next(iter(o["configs"].values())).__setitem__("registers_per_thread", "bad"),
        )

    # R273 & R274: old GEMM index missing row / measured_ns mismatch
    cloned_r273 = {
        **base_loaded,
        "old_indexes": {
            "gemm": {
                **base_loaded["old_indexes"]["gemm"],  # type: ignore[index]
                "rows": base_loaded["old_indexes"]["gemm"]["rows"][1:],  # type: ignore[index]
            },
            "attention": base_loaded["old_indexes"]["attention"],  # type: ignore[index]
        },
    }
    with pytest.raises(entry.CheckError, match=r"absent from old GEMM index"):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_r273)

    old_g_rows_mut = copy.deepcopy(base_loaded["old_indexes"]["gemm"]["rows"])  # type: ignore[index]
    old_g_rows_mut[0]["measured_ns"] = 999999.0
    cloned_r274 = {
        **base_loaded,
        "old_indexes": {
            "gemm": {**base_loaded["old_indexes"]["gemm"], "rows": old_g_rows_mut},  # type: ignore[index]
            "attention": base_loaded["old_indexes"]["attention"],  # type: ignore[index]
        },
    }
    with pytest.raises(entry.CheckError, match=r"measured_ns disagrees with old index"):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_r274)

    # R275: attention IR eligible config missing from ir_entries
    ra_ok_cfg = next(k for k, v in ra_rep0["configs"].items() if v["status"] == "ok")
    cloned_r275 = {
        **base_loaded,
        "ir_entries": {
            k: v
            for k, v in base_loaded["ir_entries"].items()  # type: ignore[union-attr]
            if k != ("rtx4070-attention", ra_cid0, ra_ok_cfg)
        },
    }
    with pytest.raises(
        entry.CheckError, match=r"r05\.rtx4070-attention-holdout\..*missing IR entry"
    ):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_r275)

    # R276: attention non-IR missing integer resources
    def _bad_ad_int_res(o: dict[str, object]) -> None:
        for v in o["configs"].values():  # type: ignore[union-attr]
            if v.get("status") == "ok":
                v["shared_bytes"] = "bad"
                return

    with pytest.raises(entry.CheckError, match=r"missing integer resources"):
        _run_with_rep_mut(ad_s1, _bad_ad_int_res)

    # R277 & R278: old attention index missing row / measured_ns mismatch
    cloned_r277 = {
        **base_loaded,
        "old_indexes": {
            "gemm": base_loaded["old_indexes"]["gemm"],  # type: ignore[index]
            "attention": {
                **base_loaded["old_indexes"]["attention"],  # type: ignore[index]
                "rows": base_loaded["old_indexes"]["attention"]["rows"][1:],  # type: ignore[index]
            },
        },
    }
    with pytest.raises(entry.CheckError, match=r"absent from old attention index"):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_r277)

    old_a_rows_mut = copy.deepcopy(base_loaded["old_indexes"]["attention"]["rows"])  # type: ignore[index]
    old_a_rows_mut[0]["measured_ns"] = 999999.0
    cloned_r278 = {
        **base_loaded,
        "old_indexes": {
            "gemm": base_loaded["old_indexes"]["gemm"],  # type: ignore[index]
            "attention": {**base_loaded["old_indexes"]["attention"], "rows": old_a_rows_mut},  # type: ignore[index]
        },
    }
    with pytest.raises(entry.CheckError, match=r"measured_ns disagrees with old index"):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_r278)

    # R279: attention excluded total != 40 (flip 1 launch_failed config to ok across all 3 sessions)
    def _drop_one_excl(o: dict[str, object]) -> None:
        for k, v in list(o["configs"].items()):  # type: ignore[union-attr]
            if v.get("status") == "launch_failed":
                del o["configs"][k]  # type: ignore[index]
                return

    with pytest.raises(entry.CheckError, match=r"expected 40 launch_failed configs"):
        _run_with_all_3_mut("rtx4070-attention-holdout", _drop_one_excl)

    # C281: K05 Phase 2 UUID pool check invoked (put 1 mismatched UUID -> 53 vs 1 rejected)
    with pytest.raises(entry.CheckError, match=r"k05\.uuid: unequal truthy GPU UUIDs"):
        _run_with_rep_mut(p2_s1, lambda o: o["gpu"].__setitem__("uuid", "GPU-gb10-DIFF"))

    # R280: P2 UUID count != 54 (add a 4th valid session slot to one P2 case -> 55 UUIDs)
    p2_cid0 = sorted(src_cases["gb10-phase2-primary"].keys())[0]
    p2_rep0 = json.loads(base_loaded["contents"][p2_s1].decode("utf-8"))  # type: ignore[index]
    p2_rep4 = copy.deepcopy(p2_rep0)
    p2_rep4["session_id"] = "sess-extra-p2-4"
    p2_rep4["protocol"]["order_seed"] = 104
    extra_p2_rel = p2_s1.replace("session-1.json", "session-4.json")
    ge_r280 = copy.deepcopy(base_git_ev)
    p2_bname4 = extra_p2_rel.rsplit("/", 1)[-1]
    p2_prefix = entry.HISTORICAL_SOURCE_SPECS["gb10-phase2-primary"].get("seal_prefix", "")
    ge_r280["seals"][p2_skey]["reports"][f"{p2_prefix}{p2_bname4}"] = {  # type: ignore[index]
        "timestamp_utc": p2_rep4["timestamp_utc"],
        "sha256": "a" * 64,
    }
    cloned_r280_plan = copy.deepcopy(base_loaded["plan"])
    cloned_r280_plan["expected_report_paths"] = base_loaded["plan"]["expected_report_paths"] | {
        extra_p2_rel
    }  # type: ignore[index]
    cloned_r280_plan["report_slots"][("gb10-phase2-primary", p2_cid0, "warm")].append(extra_p2_rel)  # type: ignore[index]
    extra_p2_raw = (json.dumps(p2_rep4, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )
    cloned_r280_old_idx = copy.deepcopy(base_loaded["old_indexes"])
    cloned_r280_old_idx["gemm"]["historical_file_sha256"][extra_p2_rel[len("reports/") :]] = (
        hashlib.sha256(extra_p2_raw).hexdigest()
    )
    cloned_r280 = {
        **base_loaded,
        "plan": cloned_r280_plan,
        "old_indexes": cloned_r280_old_idx,
        "contents": {
            **base_loaded["contents"],  # type: ignore[arg-type]
            extra_p2_rel: extra_p2_raw,
        },
    }
    with pytest.raises(entry.CheckError, match=r"k05\.uuid: expected 54 Phase 2 reports, got 55"):
        entry.reconstruct_reference_from_verified_inputs(ge_r280, cloned_r280)

    # R282: family row count mismatch
    with monkeypatch.context() as mp:
        mp.setattr(entry, "FAMILY_ROW_COUNTS", {"gemm": 1, "attention": 1128})
        with pytest.raises(entry.CheckError, match=r"reconstructed row counts"):
            entry.reconstruct_reference_from_verified_inputs(base_git_ev, base_loaded)

    # N3 checks: R01 per-source row count, R04 historical_file_sha256, R07 v02-attention-holdout rtx4070 refs, K14 config subset
    # N3 R04: historical_file_sha256 mismatch for a loaded report
    cloned_n3_r04 = {
        **base_loaded,
        "old_indexes": {
            "gemm": {
                **base_loaded["old_indexes"]["gemm"],  # type: ignore[index]
                "historical_file_sha256": {
                    **base_loaded["old_indexes"]["gemm"]["historical_file_sha256"],  # type: ignore[index]
                    m2_w1[len("reports/") :]: "0" * 64,
                },
            },
            "attention": base_loaded["old_indexes"]["attention"],  # type: ignore[index]
        },
    }
    with pytest.raises(entry.CheckError, match=r"r04\.gemm\.historical_file_sha256: SHA mismatch"):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_n3_r04)

    # N3 R07: v02-attention-holdout rtx4070 manifest/seal ref mismatch
    ge_n3_r07 = copy.deepcopy(base_git_ev)
    ge_n3_r07["plans"]["v02-attention-holdout"]["devices"]["rtx4070"]["seal_sha256"] = "0" * 64  # type: ignore[index]
    with pytest.raises(entry.CheckError, match=r"r07\.v02_attn_manifest"):
        entry.reconstruct_reference_from_verified_inputs(ge_n3_r07, base_loaded)

    # N3 K14: GEMM IR config not in v02-gemm-holdout manifest
    ge_n3_k14_g = copy.deepcopy(base_git_ev)
    ge_n3_k14_g["plans"]["v02-gemm-holdout"]["configs"] = [  # type: ignore[index]
        c
        for c in ge_n3_k14_g["plans"]["v02-gemm-holdout"]["configs"]  # type: ignore[index]
        if c["config_id"] != rg_cfg0
    ]
    with pytest.raises(entry.CheckError, match=r"config not in v02-gemm-holdout manifest"):
        entry.reconstruct_reference_from_verified_inputs(ge_n3_k14_g, base_loaded)

    # N3 K14: Attention IR config not in v02-attention-holdout manifest
    ge_n3_k14_a = copy.deepcopy(base_git_ev)
    ge_n3_k14_a["plans"]["v02-attention-holdout"]["configs"] = [  # type: ignore[index]
        c
        for c in ge_n3_k14_a["plans"]["v02-attention-holdout"]["configs"]  # type: ignore[index]
        if c["config_id"] != ra_ok_cfg
    ]
    with pytest.raises(entry.CheckError, match=r"config not in v02-attention-holdout manifest"):
        entry.reconstruct_reference_from_verified_inputs(ge_n3_k14_a, base_loaded)

    # N3 R01/R02: per-source row count & M2 warm/cold 255/255 check
    def _drop_one_m2_cfg(o: dict[str, object]) -> None:
        k0 = sorted(o["configs"].keys())[0]  # type: ignore[union-attr]
        del o["configs"][k0]  # type: ignore[index]
        o["samples"] = [s for s in o["samples"] if s["config_id"] != k0]  # type: ignore[index]

    with pytest.raises(
        entry.CheckError, match=r"r01\.rtx4070-m2-development: reconstructed 509 rows"
    ):
        _run_with_all_3_mut("rtx4070-m2-development", _drop_one_m2_cfg, regime="warm")


def test_p2_c1_c4_and_decisions36a_legacy_format_and_closed_stdio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """C1-C4 (Review 14 recheck), legacy writer alignment, bypass-param removal, and DECISIONS-36A §1."""
    import inspect

    # 1. Bypass-parameter removal checks
    sig_hist = inspect.signature(entry.verify_historical_manifest_and_files)
    assert list(sig_hist.parameters.keys()) == ["hist_root", "expected_report_paths"]
    sig_ir = inspect.signature(entry.verify_ir_index_and_files)
    assert list(sig_ir.parameters.keys()) == ["ir_root", "tsv_bytes"]

    # 2. _check_cache_control_probe rejects extra keys (v02_score.py:265 exact {"warm", "cold"})
    with pytest.raises(entry.CheckError, match="missing or invalid cache_control_ns"):
        entry._check_cache_control_probe(
            {"warm": [10.0], "cold": [20.0], "extra": [30.0]}, label="probe_extra"
        )

    # 3. Build valid synthetic 9-source environment (already uses real legacy keys:
    #    thermal_warmup_seconds, cuda_graph_single_launch, cohort, software, 6-elem attention shape)
    env = _build_synthetic_9source_env(tmp_path / "c1c4_env", monkeypatch)
    base_git_ev = env["git_ev"]
    base_loaded = env["loaded_hist"]
    base_plan = base_loaded["plan"]  # type: ignore[index]

    # Baseline with real legacy field names passes cleanly
    ref_ok = entry.reconstruct_reference_from_verified_inputs(base_git_ev, base_loaded)
    assert len(ref_ok["families"]["gemm"]) == 3612
    assert len(ref_ok["families"]["attention"]) == 1128

    def _slot(src: str, reg: str, idx: int) -> str:
        cid = sorted(base_plan["source_cases"][src].keys())[0]
        return base_plan["report_slots"][(src, cid, reg)][idx]

    def _run_with_rep_mut(rel: str, mut_fn: object) -> None:
        obj = json.loads(base_loaded["contents"][rel].decode("utf-8"))  # type: ignore[index]
        mut_fn(obj)  # type: ignore[operator]
        raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
        cloned = {
            **base_loaded,
            "contents": {**base_loaded["contents"], rel: raw},  # type: ignore[dict-item]
            "old_indexes": copy.deepcopy(base_loaded["old_indexes"]),
        }
        idx_key = rel[len("reports/") :]
        rsha = hashlib.sha256(raw).hexdigest()
        for fam_k in ("gemm", "attention"):
            if idx_key in cloned["old_indexes"][fam_k]["historical_file_sha256"]:
                cloned["old_indexes"][fam_k]["historical_file_sha256"][idx_key] = rsha
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned)

    p2_pri = _slot("gb10-phase2-primary", "warm", 0)
    p2_sec = _slot("gb10-phase2-secondary", "warm", 0)
    ad_s1 = _slot("rtx4070-attention-development", "warm", 0)
    ad_s2 = _slot("rtx4070-attention-development", "warm", 1)
    gg_s1 = _slot("gb10-v02-gemm", "warm", 0)
    ga_s1 = _slot("gb10-v02-attention", "warm", 0)
    m2_w2 = _slot("rtx4070-m2-development", "warm", 1)
    m2_w3 = _slot("rtx4070-m2-development", "warm", 2)

    # C1: thermal_warmup_seconds (not warmup_s) and missing-key rejection
    def _set_low_thermal_with_legacy_warmup_s(
        o: dict[str, object], low: float, fake_w: float
    ) -> None:
        o["protocol"]["thermal_warmup_seconds"] = low  # type: ignore[index]
        o["protocol"]["warmup_s"] = fake_w  # type: ignore[index]

    def _drop_thermal(o: dict[str, object]) -> None:
        o["protocol"].pop("thermal_warmup_seconds", None)  # type: ignore[union-attr]

    with pytest.raises(entry.CheckError, match=r"k07\..*protocol check failed"):
        _run_with_rep_mut(p2_pri, lambda o: _set_low_thermal_with_legacy_warmup_s(o, 0.0, 60.0))
    with pytest.raises(entry.CheckError, match=r"k07\..*protocol check failed"):
        _run_with_rep_mut(p2_pri, _drop_thermal)
    with pytest.raises(entry.CheckError, match=r"k08\.ad\..*seed/blocks/warmup"):
        _run_with_rep_mut(ad_s1, lambda o: _set_low_thermal_with_legacy_warmup_s(o, 0.0, 2.0))
    with pytest.raises(entry.CheckError, match=r"k08\.ad\..*seed/blocks/warmup"):
        _run_with_rep_mut(ad_s1, _drop_thermal)
    with pytest.raises(entry.CheckError, match=r"k14\..*protocol policy failed"):
        _run_with_rep_mut(ga_s1, lambda o: _set_low_thermal_with_legacy_warmup_s(o, 0.0, 60.0))
    with pytest.raises(entry.CheckError, match=r"k14\..*protocol policy failed"):
        _run_with_rep_mut(gg_s1, _drop_thermal)

    # C2: timer must be exact "cuda_graph_single_launch" for Phase 2 and v0.2 IR cohorts;
    # AD does not gate on protocol.timer per r7 line 165 & producer v03_fit_historical.py:549-557 (A5).
    with pytest.raises(entry.CheckError, match=r"k07\..*protocol check failed"):
        _run_with_rep_mut(p2_pri, lambda o: o["protocol"].__setitem__("timer", "cuda_graph"))
    _run_with_rep_mut(ad_s1, lambda o: o["protocol"].__setitem__("timer", "cuda_graph"))
    with pytest.raises(entry.CheckError, match=r"k14\..*protocol policy failed"):
        _run_with_rep_mut(gg_s1, lambda o: o["protocol"].__setitem__("timer", "cuda_graph"))

    # C3: Phase 2 cohort check ("primary" vs "secondary")
    with pytest.raises(entry.CheckError, match=r"k05\..*cohort mismatch"):
        _run_with_rep_mut(p2_pri, lambda o: o.__setitem__("cohort", "secondary"))
    with pytest.raises(entry.CheckError, match=r"k05\..*cohort mismatch"):
        _run_with_rep_mut(p2_pri, lambda o: o.pop("cohort", None))
    with pytest.raises(entry.CheckError, match=r"k05\..*cohort mismatch"):
        _run_with_rep_mut(p2_sec, lambda o: o.__setitem__("cohort", "primary"))

    # C4: 4 mutation survivors from Review 14 recheck (R054, R055, R056, R061)
    m2_cfg0 = sorted(
        json.loads(base_loaded["contents"][m2_w2].decode("utf-8"))["configs"].keys()  # type: ignore[index]
    )[0]
    ad_cfg0 = next(
        k
        for k, v in json.loads(base_loaded["contents"][ad_s2].decode("utf-8"))["configs"].items()  # type: ignore[index]
        if v.get("status") == "ok"
    )
    # R054: non-IR GEMM per-session mma_shapes != ["16x8x16"]
    with pytest.raises(entry.CheckError, match=r"r04\..*mma_shapes must be"):
        _run_with_rep_mut(
            m2_w2, lambda o: o["configs"][m2_cfg0].__setitem__("mma_shapes", ["16x8x8"])
        )
    # R055: non-IR GEMM per-session non-int resources
    with pytest.raises(entry.CheckError, match=r"r04\..*missing integer resources"):
        _run_with_rep_mut(
            m2_w2, lambda o: o["configs"][m2_cfg0].__setitem__("registers_per_thread", "64")
        )
    # R056: non-IR GEMM 3-session resource consistency
    with pytest.raises(entry.CheckError, match=r"r04\..*inconsistent resources across sessions"):
        _run_with_rep_mut(
            m2_w3, lambda o: o["configs"][m2_cfg0].__setitem__("registers_per_thread", 96)
        )
    # R061: AD per-session non-int resources
    with pytest.raises(entry.CheckError, match=r"r04\..*missing integer resources"):
        _run_with_rep_mut(
            ad_s2, lambda o: o["configs"][ad_cfg0].__setitem__("registers_per_thread", True)
        )

    # Legacy alignment: M2 cross-session software mismatch & attention 6-element shape mismatch
    with pytest.raises(
        entry.CheckError, match=r"k01\.m2\..*inconsistent GPU, software, or kernel_sha256"
    ):
        _run_with_rep_mut(m2_w2, lambda o: o["software"].__setitem__("triton", "3.9.999"))
    with pytest.raises(entry.CheckError, match=r"k08\.ad\..*shape mismatch"):
        _run_with_rep_mut(ad_s1, lambda o: o.__setitem__("shape", [1, 1, 1, 1, 1, True]))
    with pytest.raises(entry.CheckError, match=r"k11\..*shape mismatch"):
        _run_with_rep_mut(ga_s1, lambda o: o.__setitem__("shape", [1, 1, 1, 1, 1, True]))

    # DECISIONS-36A §1: real -I -S -B launch with stdout closed (and separately stdin closed)
    # + invalid CLI option -> exit 2 and exact fixed public error line still appears on stderr.
    entry_script = str(REPO_ROOT / "validation" / "v03_check_fit.py")
    for close_fd in (1, 0):
        launcher = (
            "import os, sys; "
            f"os.close({close_fd}); "
            "os.execv(sys.executable, [sys.executable, '-I', '-S', '-B', "
            f"{entry_script!r}, '--no-such-option-36a'])"
        )
        proc = subprocess.run(
            ["/usr/bin/python3", "-I", "-S", "-B", "-c", launcher],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, (
            f"close_fd={close_fd}: rc={proc.returncode}, err={proc.stderr!r}"
        )
        assert proc.stderr == f"{entry.PUBLIC_ERR_INVALID_ARGS}\n", (
            f"close_fd={close_fd}: stderr={proc.stderr!r}"
        )
        assert proc.stdout == "", f"close_fd={close_fd}: stdout={proc.stdout!r}"


def test_p2_d1_d2_n2_n5_final_review_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """D1 (M2 session_id across warm+cold), D2 (R171/R284/R306), N2 (strict historical_file_sha256), N3 (AD/RA workload), N4 (CLOEXEC), N5 (no future annotations)."""
    # E2 (DECISIONS-41): from __future__ import annotations retained; only __future__/_signal/posix before SIGINT
    entry_src = (REPO_ROOT / "validation" / "v03_check_fit.py").read_text(encoding="utf-8")
    assert "from __future__ import annotations" in entry_src
    sig_pos = entry_src.index("_signal.signal(_signal.SIGINT, _early_sigint_handler)")
    preamble = entry_src[:sig_pos]
    for line in preamble.splitlines():
        s = line.strip()
        if s.startswith("import ") or s.startswith("from "):
            assert s in (
                "from __future__ import annotations",
                "import _signal",
                "import posix",
            ), f"unexpected pre-SIGINT import: {s!r}"

    # N4: saved stderr fd from _redirect_stdio_to_devnull() carries FD_CLOEXEC
    entry_script = str(REPO_ROOT / "validation" / "v03_check_fit.py")
    cloexec_probe = (
        "import fcntl, sys; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "import validation.v03_check_fit as m; "
        "saved, redirected = m._redirect_stdio_to_devnull(); "
        "flags = fcntl.fcntl(saved, fcntl.F_GETFD); "
        "assert redirected and saved >= 3 and (flags & fcntl.FD_CLOEXEC), "
        "f'bad fd={saved} redirected={redirected} flags={flags}'; "
    )
    proc_clo = subprocess.run(
        ["/usr/bin/python3", "-I", "-S", "-B", "-c", cloexec_probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_clo.returncode == 0, f"N4 CLOEXEC probe failed: {proc_clo.stderr!r}"
    assert entry_script.endswith("validation/v03_check_fit.py")

    env = _build_synthetic_9source_env(tmp_path / "d1d2_env", monkeypatch)
    base_git_ev = env["git_ev"]
    base_loaded = env["loaded_hist"]
    base_plan = base_loaded["plan"]  # type: ignore[index]

    def _slot(src: str, reg: str, idx: int) -> str:
        cid = sorted(base_plan["source_cases"][src].keys())[0]
        return base_plan["report_slots"][(src, cid, reg)][idx]

    def _run_with_rep_mut(rel: str, mut_fn: object) -> None:
        obj = json.loads(base_loaded["contents"][rel].decode("utf-8"))  # type: ignore[index]
        mut_fn(obj)  # type: ignore[operator]
        raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
        cloned = {
            **base_loaded,
            "contents": {**base_loaded["contents"], rel: raw},  # type: ignore[dict-item]
            "old_indexes": copy.deepcopy(base_loaded["old_indexes"]),
        }
        # Keep historical_file_sha256 consistent for the mutated file when testing downstream checks
        idx_key = rel[len("reports/") :]
        rsha = hashlib.sha256(raw).hexdigest()
        for fam_k in ("gemm", "attention"):
            if idx_key in cloned["old_indexes"][fam_k]["historical_file_sha256"]:
                cloned["old_indexes"][fam_k]["historical_file_sha256"][idx_key] = rsha
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned)

    # D1: M2 session_id duplicate across warm and cold sets (same case)
    m2_w1 = _slot("rtx4070-m2-development", "warm", 0)
    m2_c1 = _slot("rtx4070-m2-development", "cold", 0)
    m2_w1_sid = json.loads(base_loaded["contents"][m2_w1].decode("utf-8"))["session_id"]  # type: ignore[index]
    with pytest.raises(entry.CheckError, match=r"k01\.m2\..*missing or duplicate session_id"):
        _run_with_rep_mut(m2_c1, lambda o: o.__setitem__("session_id", m2_w1_sid))

    # D2 R171: freeze amendment cohort profile_sha256 must be valid sha256 hex
    bad_freeze = copy.deepcopy(base_git_ev["freeze"])
    bad_freeze["cohort_inputs"]["rtx4070-gemm"]["profile_sha256"] = "not-a-sha"  # type: ignore[index]
    with pytest.raises(
        entry.CheckError, match=r"k15\.freeze\.rtx4070-gemm: invalid profile_sha256"
    ):
        entry._verify_k09_k10_v02_seals_and_retry(
            base_git_ev["seals"],  # type: ignore[arg-type]
            base_git_ev["seal_shas"],  # type: ignore[arg-type]
            base_git_ev["retry"],  # type: ignore[arg-type]
            "0" * 64,
            bad_freeze,  # type: ignore[arg-type]
            base_git_ev["plan_shas"],  # type: ignore[arg-type]
        )

    # D2 R284: attention IR excluded config must also be in v02-attention-holdout manifest configs
    ga_s1 = _slot("gb10-v02-attention", "warm", 0)
    ga_excl_cfg = next(
        k
        for k, v in json.loads(base_loaded["contents"][ga_s1].decode("utf-8"))["configs"].items()  # type: ignore[index]
        if v.get("status") == "launch_failed"
    )
    ge_r284 = copy.deepcopy(base_git_ev)
    ge_r284["plans"]["v02-attention-holdout"]["configs"] = [  # type: ignore[index]
        c
        for c in ge_r284["plans"]["v02-attention-holdout"]["configs"]  # type: ignore[index]
        if c["config_id"] != ga_excl_cfg
    ]
    with pytest.raises(entry.CheckError, match=r"excluded config not in attention manifest"):
        entry.reconstruct_reference_from_verified_inputs(ge_r284, base_loaded)

    # D2 R306: M2 total still 510 (254 warm + 256 cold) passes r01 and triggers r02.m2
    m2_cid0 = sorted(base_plan["source_cases"]["rtx4070-m2-development"].keys())[0]
    m2_warm_slots = base_plan["report_slots"][("rtx4070-m2-development", m2_cid0, "warm")]
    m2_cold_slots = base_plan["report_slots"][("rtx4070-m2-development", m2_cid0, "cold")]
    warm0_obj = json.loads(base_loaded["contents"][m2_warm_slots[0]].decode("utf-8"))  # type: ignore[index]
    dropped_cfg = sorted(warm0_obj["configs"].keys())[-1]
    gemm_pool = [c["config_id"] for c in base_git_ev["plans"]["v02-gemm-holdout"]["configs"]]  # type: ignore[index]
    added_cfg = next(c for c in gemm_pool if c not in warm0_obj["configs"])

    cloned_r306 = {
        **base_loaded,
        "contents": dict(base_loaded["contents"]),  # type: ignore[arg-type]
        "old_indexes": copy.deepcopy(base_loaded["old_indexes"]),
    }
    # Drop 1 config from all 3 warm sessions of case 0
    for rel in m2_warm_slots:
        obj = json.loads(cloned_r306["contents"][rel].decode("utf-8"))
        del obj["configs"][dropped_cfg]
        obj["samples"] = [s for s in obj["samples"] if s["config_id"] != dropped_cfg]
        raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
        cloned_r306["contents"][rel] = raw
        cloned_r306["old_indexes"]["gemm"]["historical_file_sha256"][rel[len("reports/") :]] = (
            hashlib.sha256(raw).hexdigest()
        )
    # Add 1 config to all 3 cold sessions of case 0
    h_add = sum(ord(ch) for ch in added_cfg)
    add_regs = 64 if h_add % 2 == 0 else 48
    add_smem = 4096 if h_add % 3 == 0 else 8192
    add_tdims, add_nw, add_ns, add_gm = entry._decode_gemm_cfg_id(added_cfg)
    for rel in m2_cold_slots:
        obj = json.loads(cloned_r306["contents"][rel].decode("utf-8"))
        sample_cfg = copy.deepcopy(next(iter(obj["configs"].values())))
        sample_cfg["registers_per_thread"] = add_regs
        sample_cfg["shared_bytes"] = add_smem
        sample_cfg["tile"] = add_tdims
        sample_cfg["num_warps"] = add_nw
        sample_cfg["num_stages"] = add_ns
        sample_cfg["group_m"] = add_gm
        obj["configs"][added_cfg] = sample_cfg
        for blk in range(10):
            obj["samples"].append(
                {"config_id": added_cfg, "cache": "cold", "block": blk, "latency_ns": 150.0}
            )
        raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
        cloned_r306["contents"][rel] = raw
        cloned_r306["old_indexes"]["gemm"]["historical_file_sha256"][rel[len("reports/") :]] = (
            hashlib.sha256(raw).hexdigest()
        )
    # Update old GEMM index rows to match 254 warm + 256 cold (so r04 passes and r02.m2 triggers)
    old_g_rows = [
        r
        for r in cloned_r306["old_indexes"]["gemm"]["rows"]
        if not (
            r["source"] == "rtx4070-m2-development"
            and r["case_id"] == m2_cid0
            and r["config_id"] == dropped_cfg
            and r["cache"] == "warm"
        )
    ]
    tdims, nw, ns, gm = entry._decode_gemm_cfg_id(added_cfg)
    added_tile = checker.gemm_tile_features(
        base_plan["source_cases"]["rtx4070-m2-development"][m2_cid0],
        {
            "tile": tdims,
            "num_warps": nw,
            "num_stages": ns,
            "group_m": gm,
            "registers_per_thread": add_regs,
            "shared_bytes": add_smem,
            "mma_shapes": ["16x8x16"],
        },
        base_git_ev["old_profiles"]["rtx4070"],
        "cold",
    )
    old_g_rows.append(
        {
            "source": "rtx4070-m2-development",
            "device": "rtx4070",
            "original_split": "development",
            "case_id": m2_cid0,
            "config_id": added_cfg,
            "cache": "cold",
            "split": "development",
            "sample_count": 30,
            "measured_ns": 150.0,
            "tile": added_tile,
        }
    )
    cloned_r306["old_indexes"]["gemm"]["rows"] = old_g_rows
    with pytest.raises(entry.CheckError, match=r"r02\.m2: expected 255 warm and 255 cold rows"):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_r306)

    # E1 (DECISIONS-41): historical_file_sha256 rules:
    #   1) Missing one required old-source report key -> rejected
    m2_w1_key = m2_w1[len("reports/") :]
    cloned_e1_missing = {
        **base_loaded,
        "old_indexes": copy.deepcopy(base_loaded["old_indexes"]),
    }
    del cloned_e1_missing["old_indexes"]["gemm"]["historical_file_sha256"][m2_w1_key]
    with pytest.raises(
        entry.CheckError, match=r"r04\.gemm\.historical_file_sha256: missing required report key"
    ):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_e1_missing)

    #   2) Required report key placed in the wrong (other) family -> rejected
    ad_s1_key = _slot("rtx4070-attention-development", "warm", 0)[len("reports/") :]
    cloned_e1_cross = {
        **base_loaded,
        "old_indexes": copy.deepcopy(base_loaded["old_indexes"]),
    }
    cloned_e1_cross["old_indexes"]["gemm"]["historical_file_sha256"][ad_s1_key] = base_loaded[
        "old_indexes"
    ]["attention"]["historical_file_sha256"][ad_s1_key]  # type: ignore[index]
    with pytest.raises(
        entry.CheckError, match=r"r04\.gemm\.historical_file_sha256: cross-family report key"
    ):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_e1_cross)

    #   3) Extra non-report key (e.g. manifest / AOT IR / capture) with valid relative path + 64-hex SHA -> accepted
    cloned_e1_nonrep = {
        **base_loaded,
        "old_indexes": copy.deepcopy(base_loaded["old_indexes"]),
    }
    cloned_e1_nonrep["old_indexes"]["gemm"]["historical_file_sha256"][
        "manifests/v02-gemm-plan.json"
    ] = "a" * 64
    cloned_e1_nonrep["old_indexes"]["attention"]["historical_file_sha256"][
        "aot/attention-ir.json"
    ] = "b" * 64
    ref_e1_ok = entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_e1_nonrep)
    assert len(ref_e1_ok["families"]["gemm"]) == 3612
    assert len(ref_e1_ok["families"]["attention"]) == 1128

    #   4) Empty historical_file_sha256 still rejected
    cloned_n2_empty = {
        **base_loaded,
        "old_indexes": copy.deepcopy(base_loaded["old_indexes"]),
    }
    cloned_n2_empty["old_indexes"]["attention"]["historical_file_sha256"] = {}
    with pytest.raises(entry.CheckError, match=r"r04\.attention\.historical_file_sha256: empty"):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_n2_empty)

    #   5) F1 (DECISIONS-41 §2): absolute path and '..' keys rejected in both parse_old_training_index
    #      and reconstruct_reference_from_verified_inputs with exact fixed error text
    base_gemm_idx_obj = json.loads(
        base_loaded["contents"]["index/gemm-training-inputs.json"].decode("utf-8")  # type: ignore[index]
    )
    for bad_key, parse_pat, recon_pat in (
        (
            "/abs/path.json",
            r"^old_index\.gemm\.historical_file_sha256: relative path must not start or end with '/'$",
            r"^r04\.gemm\.historical_file_sha256: relative path must not start or end with '/'$",
        ),
        (
            "../escape.json",
            r"^old_index\.gemm\.historical_file_sha256: invalid path component$",
            r"^r04\.gemm\.historical_file_sha256: invalid path component$",
        ),
    ):
        bad_idx_obj = copy.deepcopy(base_gemm_idx_obj)
        bad_idx_obj["historical_file_sha256"][bad_key] = "a" * 64
        bad_idx_raw = (
            json.dumps(bad_idx_obj, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        with pytest.raises(entry.CheckError, match=parse_pat):
            entry.parse_old_training_index(bad_idx_raw, family="gemm")

        cloned_f1 = {
            **base_loaded,
            "old_indexes": copy.deepcopy(base_loaded["old_indexes"]),
        }
        cloned_f1["old_indexes"]["gemm"]["historical_file_sha256"][bad_key] = "a" * 64
        with pytest.raises(entry.CheckError, match=recon_pat):
            entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_f1)

    # N3: AD and RA workload field checked per K08
    ad_s1 = _slot("rtx4070-attention-development", "warm", 0)
    ra_s1 = _slot("rtx4070-attention-holdout", "warm", 0)
    with pytest.raises(entry.CheckError, match=r"k08\.ad\..*workload mismatch"):
        _run_with_rep_mut(ad_s1, lambda o: o["workload"].__setitem__("seq_len", 1))
    with pytest.raises(entry.CheckError, match=r"k08\.ad\..*workload mismatch"):
        _run_with_rep_mut(ad_s1, lambda o: o.pop("workload", None))
    with pytest.raises(
        entry.CheckError, match=r"k11\.rtx4070-attention-holdout\..*workload mismatch"
    ):
        _run_with_rep_mut(ra_s1, lambda o: o["workload"].__setitem__("causal", "wrong"))
    # A3 (r7 line 225-226): RA workload is optional when absent, rejected when explicit None
    _run_with_rep_mut(ra_s1, lambda o: o.pop("workload", None))
    with pytest.raises(
        entry.CheckError, match=r"k11\.rtx4070-attention-holdout\..*workload mismatch"
    ):
        _run_with_rep_mut(ra_s1, lambda o: o.__setitem__("workload", None))


def test_decisions34_libraries_declaration_rules():
    base_env = {
        "python": {"implementation": "cpython", "version": "3.12.3", "executable_sha256": "1" * 64},
        "git": {"executable": "/usr/bin/git", "sha256": "2" * 64},
        "numpy": {"version": "2.5.5", "wheel_sha256": "3" * 64},
        "dependency_wheels": [],
        "libraries": {
            **_spec_env_libraries(libm_sha="4" * 64),
            "numpy_lapack_lite": {
                "distribution": "numpy",
                "member": "numpy/linalg/lapack_lite.so",
                "sha256": "5" * 64,
            },
            "numpy_nested_val": {
                "distribution": "numpy",
                "member": "numpy/validation/helper.so",
                "sha256": "6" * 64,
            },
        },
        "openblas_version": "0.3.34.237.2",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
    }
    assert (
        entry.validate_fit_environment_expectation(base_env)["openblas_version"] == "0.3.34.237.2"
    )

    # Invalid role names (must match ^[a-z][a-z0-9_]*$)
    for bad_role in ("", "OpenBLAS", "1role", "_role", "bad-role", "bad role", "bad.role"):
        env = copy.deepcopy(base_env)
        env["libraries"][bad_role] = {
            "distribution": "numpy",
            "member": "numpy/extra.so",
            "sha256": "7" * 64,
        }
        with pytest.raises(entry.CheckError, match="invalid role key"):
            entry.validate_fit_environment_expectation(env)

    # Non-libm distribution must be exact "numpy" (no case folding, no other dist)
    for bad_dist in ("other", "NumPy", "NUMPY", "scipy", "", None, 123):
        env = copy.deepcopy(base_env)
        env["libraries"]["openblas"]["distribution"] = bad_dist
        with pytest.raises(entry.CheckError, match="must be exact 'numpy'"):
            entry.validate_fit_environment_expectation(env)

    # Top-level validation module or package rejected
    for bad_val_member in (
        "validation/openblas.so",
        "validation.openblas.so",
        "validation.py",
        "validation/__init__.py",
    ):
        env = copy.deepcopy(base_env)
        env["libraries"]["openblas"]["member"] = bad_val_member
        with pytest.raises(entry.CheckError, match="top-level validation"):
            entry.validate_fit_environment_expectation(env)

    # Startup or relocation files rejected (DECISIONS-34 & DECISIONS-38 §2)
    for bad_startup in (
        "hook.pth",
        "numpy/hook.pth",
        "sitecustomize.py",
        "sitecustomize/mod.so",
        "usercustomize.py",
        "usercustomize/mod.so",
        "numpy-2.5.5.data/purelib/openblas.so",
        "numpy/other.data/openblas.so",
        "numpy/__editable__hook.so",
        "numpy/__pycache__/openblas.so",
        "numpy/openblas.pyc",
        "numpy/module.pyc",
        "numpy/module.pth",
        "numpy/module.egg-link",
        "numpy/direct_url.json",
        "pkg.egg-link",
    ):
        env = copy.deepcopy(base_env)
        env["libraries"]["openblas"]["member"] = bad_startup
        with pytest.raises(entry.CheckError, match="startup or relocation"):
            entry.validate_fit_environment_expectation(env)

    # DECISIONS-38 §2: PurePosixPath.suffix semantics (literal dotfiles have empty suffix) and no .pyo rule
    for ok_edge in (
        "numpy/.pth",
        "numpy/.egg-link",
        "numpy/.pyc",
        "numpy/openblas.pyo",
        "numpy/.pyo",
        "numpy/sitecustomize.so",
    ):
        env = copy.deepcopy(base_env)
        env["libraries"]["openblas"]["member"] = ok_edge
        assert (
            entry.validate_fit_environment_expectation(env)["libraries"]["openblas"]["member"]
            == ok_edge
        )


def test_pinned_historical_git_and_profile_constants_match_registered_literals():
    """Protect all 8 pinned Git/profile/registration constants even in depth-1 shallow CI checkouts."""
    assert entry.K15_V02_TAG_OBJECT == SPEC_K15_V02_TAG_OBJECT
    assert entry.K15_V02_TAG_COMMIT == SPEC_K15_V02_TAG_COMMIT
    assert entry.SCOPE_REGISTRATION_COMMIT == SPEC_SCOPE_REGISTRATION_COMMIT
    assert entry.EXECUTION_REGISTRATION_COMMIT == SPEC_EXECUTION_REGISTRATION_COMMIT
    assert entry.EXECUTION_REGISTRATION_SHA256 == SPEC_EXECUTION_REGISTRATION_SHA256
    assert entry.K15_FREEZE_AMENDMENT_BLOB == SPEC_K15_FREEZE_AMENDMENT_BLOB
    assert entry.K15_FREEZE_AMENDMENT_INTRO == SPEC_K15_FREEZE_AMENDMENT_INTRO
    assert (
        entry.HISTORICAL_OLD_PROFILE_SHAS["profiles/gb10.json"]
        == SPEC_HISTORICAL_OLD_GB10_PROFILE_SHA256
    )
    # U1: validate_identity rejects mismatched execution registration SHA-256 even with valid commit & 64-hex digest
    bad_exec_sha_ident = _sample_identity()
    bad_exec_sha_ident["registrations"]["execution"]["sha256"] = "0" * 64
    with pytest.raises(entry.CheckError, match=r"does not match approved execution registration"):
        entry.validate_identity(bad_exec_sha_ident)


def test_pinned_historical_constants_match_full_repo_history():
    """When running in a non-shallow repository, verify all 8 pinned constants against real Git history."""
    is_shallow = _git(REPO_ROOT, "rev-parse", "--is-shallow-repository")
    if is_shallow == "true":
        pytest.skip("shallow repository checkout does not contain full v0.2-final history")

    assert (
        _git(REPO_ROOT, "rev-parse", "--verify", SPEC_K15_V02_TAG_REF) == entry.K15_V02_TAG_OBJECT
    )
    assert (
        _git(REPO_ROOT, "rev-parse", "--verify", f"{SPEC_K15_V02_TAG_REF}^{{commit}}")
        == entry.K15_V02_TAG_COMMIT
    )
    assert (
        _git(
            REPO_ROOT,
            "log",
            "--first-parent",
            "--diff-filter=A",
            "--format=%H",
            "--",
            SPEC_SCOPE_REGISTRATION_PATH,
        )
        == entry.SCOPE_REGISTRATION_COMMIT
    )
    assert (
        _git(
            REPO_ROOT,
            "log",
            "--first-parent",
            "--diff-filter=A",
            "--format=%H",
            "--",
            SPEC_EXECUTION_REGISTRATION_PATH,
        )
        == entry.EXECUTION_REGISTRATION_COMMIT
    )
    assert (
        hashlib.sha256((REPO_ROOT / SPEC_EXECUTION_REGISTRATION_PATH).read_bytes()).hexdigest()
        == entry.EXECUTION_REGISTRATION_SHA256
    )
    assert (
        _git(REPO_ROOT, "rev-parse", f"HEAD:{entry.K15_FREEZE_AMENDMENT_PATH}")
        == entry.K15_FREEZE_AMENDMENT_BLOB
    )
    assert (
        _git(
            REPO_ROOT,
            "log",
            "--first-parent",
            "--diff-filter=A",
            "--format=%H",
            "--",
            entry.K15_FREEZE_AMENDMENT_PATH,
        )
        == entry.K15_FREEZE_AMENDMENT_INTRO
    )
    old_gb10_proc = subprocess.run(
        [REAL_GIT, "-C", str(REPO_ROOT), "show", f"{entry.K15_V02_TAG_COMMIT}:profiles/gb10.json"],
        check=True,
        capture_output=True,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
        timeout=10.0,
    )
    assert (
        hashlib.sha256(old_gb10_proc.stdout).hexdigest()
        == entry.HISTORICAL_OLD_PROFILE_SHAS["profiles/gb10.json"]
    )


def test_decisions42_builder_parity_medians_and_unknown_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """DECISIONS-42: raw-value median + single binary64 conversion, exact old measured_ns, and unknown cache rejection."""
    # 1a. _extract_session_samples preserves raw int values without early float conversion
    n1 = 9007199254740993  # 2**53 + 1 (not representable as binary64; float(n1) == 2**53)
    n2 = 9007199254740994  # 2**53 + 2
    rep_int = {
        "samples": [
            {"config_id": "c0", "cache": "warm", "block": b, "latency_ns": n1 if b < 5 else n2}
            for b in range(10)
        ]
    }
    ext = entry._extract_session_samples(
        rep_int, eligible_configs={"c0"}, regimes=("warm",), label="d42_raw"
    )
    assert ext[("c0", "warm")][0] == n1 and type(ext[("c0", "warm")][0]) is int

    # 1b. P1: _check_cache_control_probe compares raw medians without float()
    entry._check_cache_control_probe(
        {"warm": [9007199254740992, 9007199254740992], "cold": [n1, n2]},
        label="d42_probe",
    )
    entry._check_cache_control_probe(
        {"warm": [9007199254740992], "cold": [9007199254740993]},
        label="d42_probe_p1_int",
    )

    # 1c & 2. Full 9-source reconstruction tests
    env = _build_synthetic_9source_env(tmp_path / "d42_env", monkeypatch)
    base_git_ev = env["git_ev"]
    base_loaded = env["loaded_hist"]
    base_plan = base_loaded["plan"]  # type: ignore[index]

    def _clone_loaded() -> dict[str, object]:
        return {
            **base_loaded,
            "contents": dict(base_loaded["contents"]),  # type: ignore[arg-type]
            "old_indexes": copy.deepcopy(base_loaded["old_indexes"]),
        }

    def _sync_report(cloned: dict[str, object], rel: str, obj: dict[str, object]) -> None:
        raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
        cloned["contents"][rel] = raw  # type: ignore[index]
        idx_key = rel[len("reports/") :]
        rsha = hashlib.sha256(raw).hexdigest()
        for fam_k in ("gemm", "attention"):
            if idx_key in cloned["old_indexes"][fam_k]["historical_file_sha256"]:  # type: ignore[index]
                cloned["old_indexes"][fam_k]["historical_file_sha256"][idx_key] = rsha  # type: ignore[index]

    # Item 1 counterexample (DECISIONS-42 §1): 15 x 9007199254740993 + 15 x 9007199254740994
    # Raw median is (n1 + n2) / 2 == 9007199254740994.0 (early float would give 9007199254740992.0)
    rg_cid = sorted(base_plan["source_cases"]["rtx4070-v02-gemm"].keys())[0]
    rg_slots = base_plan["report_slots"][("rtx4070-v02-gemm", rg_cid, "warm")]
    rg_cfg0 = sorted(
        json.loads(base_loaded["contents"][rg_slots[0]].decode("utf-8"))["configs"].keys()  # type: ignore[index]
    )[0]
    cloned_med_ir = _clone_loaded()
    for s_idx, rel in enumerate(rg_slots):
        obj = json.loads(cloned_med_ir["contents"][rel].decode("utf-8"))  # type: ignore[index]
        for smp in obj["samples"]:
            if smp["config_id"] == rg_cfg0 and smp["cache"] == "warm":
                # 10 + 5 = 15 of n1, 5 + 10 = 15 of n2
                if s_idx == 0 or (s_idx == 1 and smp["block"] < 5):
                    smp["latency_ns"] = n1
                else:
                    smp["latency_ns"] = n2
        _sync_report(cloned_med_ir, rel, obj)
    ref_ir = entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_med_ir)
    rg_row = next(
        r
        for r in ref_ir["families"]["gemm"]
        if r["source"] == "rtx4070-v02-gemm"
        and r["case_id"] == rg_cid
        and r["config_id"] == rg_cfg0
        and r["cache"] == "warm"
    )
    assert rg_row["measured_ns"] == 9007199254740994.0

    # Old index measured_ns exactness (no early float) on M2 warm
    m2_cid = sorted(base_plan["source_cases"]["rtx4070-m2-development"].keys())[0]
    m2_w_slots = base_plan["report_slots"][("rtx4070-m2-development", m2_cid, "warm")]
    m2_c_slots = base_plan["report_slots"][("rtx4070-m2-development", m2_cid, "cold")]
    m2_cfg0 = sorted(
        json.loads(base_loaded["contents"][m2_w_slots[0]].decode("utf-8"))["configs"].keys()  # type: ignore[index]
    )[0]
    cloned_med_old = _clone_loaded()
    for s_idx, rel in enumerate(m2_w_slots):
        obj = json.loads(cloned_med_old["contents"][rel].decode("utf-8"))  # type: ignore[index]
        for smp in obj["samples"]:
            if smp["config_id"] == m2_cfg0 and smp["cache"] == "warm":
                smp["latency_ns"] = n1 if (s_idx == 0 or (s_idx == 1 and smp["block"] < 5)) else n2
        _sync_report(cloned_med_old, rel, obj)

    def _set_m2_old_measured(cloned: dict[str, object], val: object) -> None:
        for row in cloned["old_indexes"]["gemm"]["rows"]:  # type: ignore[index]
            if (
                row["source"] == "rtx4070-m2-development"
                and row["case_id"] == m2_cid
                and row["config_id"] == m2_cfg0
                and row["cache"] == "warm"
            ):
                row["measured_ns"] = val
                return
        raise AssertionError("m2 row not found")

    # Exact binary64 result 9007199254740994.0 accepted
    _set_m2_old_measured(cloned_med_old, 9007199254740994.0)
    ref_old = entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_med_old)
    assert len(ref_old["families"]["gemm"]) == 3612

    # Wrong early-float median 9007199254740992.0 and exact int 9007199254740993 rejected
    for wrong_med in (9007199254740992.0, n1):
        cloned_bad_med = copy.deepcopy(cloned_med_old)
        _set_m2_old_measured(cloned_bad_med, wrong_med)
        with pytest.raises(entry.CheckError, match=r"measured_ns disagrees with old index"):
            entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_bad_med)

    # Item 2 counterexample (DECISIONS-42 §2): complete v0.2 warm/cold grid + cache="extra" rejected
    cloned_extra_v02 = _clone_loaded()
    obj_rg = json.loads(cloned_extra_v02["contents"][rg_slots[0]].decode("utf-8"))  # type: ignore[index]
    obj_rg["samples"].append(
        {"config_id": rg_cfg0, "cache": "extra", "block": 0, "latency_ns": 100.0}
    )
    _sync_report(cloned_extra_v02, rg_slots[0], obj_rg)
    with pytest.raises(entry.CheckError, match=r"unexpected cache regime 'extra'"):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_extra_v02)

    # Item 2 positive: M2 original warm report MAY skip explicitly excluded cache="cold" samples
    cloned_m2_skip_cold = _clone_loaded()
    obj_m2w = json.loads(cloned_m2_skip_cold["contents"][m2_w_slots[0]].decode("utf-8"))  # type: ignore[index]
    obj_m2w["samples"].append(
        {"config_id": m2_cfg0, "cache": "cold", "block": 0, "latency_ns": 150.0}
    )
    _sync_report(cloned_m2_skip_cold, m2_w_slots[0], obj_m2w)
    ref_m2_skip = entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_m2_skip_cold)
    assert len(ref_m2_skip["families"]["gemm"]) == 3612

    # Item 2 negative: M2 warm report rejects cache="extra", and M2 cold report rejects cache="warm"
    cloned_m2w_extra = _clone_loaded()
    obj_m2w2 = json.loads(cloned_m2w_extra["contents"][m2_w_slots[0]].decode("utf-8"))  # type: ignore[index]
    obj_m2w2["samples"].append(
        {"config_id": m2_cfg0, "cache": "extra", "block": 0, "latency_ns": 100.0}
    )
    _sync_report(cloned_m2w_extra, m2_w_slots[0], obj_m2w2)
    with pytest.raises(entry.CheckError, match=r"unexpected cache regime 'extra'"):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_m2w_extra)

    cloned_m2c_warm = _clone_loaded()
    obj_m2c = json.loads(cloned_m2c_warm["contents"][m2_c_slots[0]].decode("utf-8"))  # type: ignore[index]
    obj_m2c["samples"].append(
        {"config_id": m2_cfg0, "cache": "warm", "block": 0, "latency_ns": 120.0}
    )
    _sync_report(cloned_m2c_warm, m2_c_slots[0], obj_m2c)
    with pytest.raises(entry.CheckError, match=r"unexpected cache regime 'warm'"):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_m2c_warm)

    # Item 5 (DECISIONS-42 §5): Phase 4 development attention per-case config census from attention-suite.json
    # Counterexample: suite declares {ok..., failed-key}, all 3 reports supply {ok..., extra-key: launch_failed}
    # (40 excluded / 376 retained counts unchanged, yet MUST be rejected)
    ad_cid = sorted(base_plan["source_cases"]["rtx4070-attention-development"].keys())[0]
    ad_slots = base_plan["report_slots"][("rtx4070-attention-development", ad_cid, "warm")]
    ad_rep0 = json.loads(base_loaded["contents"][ad_slots[0]].decode("utf-8"))  # type: ignore[index]
    failed_key = next(
        k for k, v in ad_rep0["configs"].items() if v.get("status") == "launch_failed"
    )

    cloned_ad_sub = _clone_loaded()
    for rel in ad_slots:
        obj = json.loads(cloned_ad_sub["contents"][rel].decode("utf-8"))  # type: ignore[index]
        del obj["configs"][failed_key]
        obj["configs"]["extra-undeclared-cfg"] = {"status": "launch_failed"}
        _sync_report(cloned_ad_sub, rel, obj)
    with pytest.raises(
        entry.CheckError,
        match=r"k08\.ad\..*report configs keys disagree with attention-suite config_ids",
    ):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_ad_sub)

    # Also reject adding an extra undeclared launch_failed key alongside all declared keys
    cloned_ad_extra = _clone_loaded()
    obj_ad1 = json.loads(cloned_ad_extra["contents"][ad_slots[0]].decode("utf-8"))  # type: ignore[index]
    obj_ad1["configs"]["extra-undeclared-cfg"] = {"status": "launch_failed"}
    _sync_report(cloned_ad_extra, ad_slots[0], obj_ad1)
    with pytest.raises(
        entry.CheckError,
        match=r"k08\.ad\..*report configs keys disagree with attention-suite config_ids",
    ):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_ad_extra)

    # Also reject suite declaring an unknown config_id not in attention-suite.json["configs"]
    ge_bad_suite_cfg = copy.deepcopy(base_git_ev)
    for cobj in ge_bad_suite_cfg["plans"]["attention-suite"]["cases"]:  # type: ignore[index]
        if cobj["case_id"] == ad_cid:
            cobj["config_ids"] = [*cobj["config_ids"], "not-in-suite-configs"]
            break
    with pytest.raises(
        entry.CheckError, match=r"k08\.ad\..*invalid declared config_ids in attention-suite"
    ):
        entry.reconstruct_reference_from_verified_inputs(ge_bad_suite_cfg, base_loaded)

    # T2: extra undeclared key ONLY in session 2, and separately ONLY in session 3 -> both rejected
    for sess_idx, sess_tag in ((1, "s2"), (2, "s3")):
        cloned_ad_sx = _clone_loaded()
        obj_sx = json.loads(cloned_ad_sx["contents"][ad_slots[sess_idx]].decode("utf-8"))  # type: ignore[index]
        obj_sx["configs"]["extra-undeclared-cfg"] = {"status": "launch_failed"}
        _sync_report(cloned_ad_sx, ad_slots[sess_idx], obj_sx)
        with pytest.raises(
            entry.CheckError,
            match=rf"k08\.ad\..*\.{sess_tag}: report configs keys disagree with attention-suite config_ids",
        ):
            entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_ad_sx)

    # T1: 15 x 9007199254740995 + 15 x 9007199254740997 -> median 9007199254740996.0;
    # old index integer 9007199254740995 (whose float() == 9007199254740996.0) MUST be rejected
    # for BOTH GEMM (M2) and attention (AD).
    t1_lo = 9007199254740995
    t1_hi = 9007199254740997
    t1_med = 9007199254740996.0

    # T1 GEMM (M2)
    cloned_t1_g = _clone_loaded()
    for s_idx, rel in enumerate(m2_w_slots):
        obj = json.loads(cloned_t1_g["contents"][rel].decode("utf-8"))  # type: ignore[index]
        for smp in obj["samples"]:
            if smp["config_id"] == m2_cfg0 and smp["cache"] == "warm":
                smp["latency_ns"] = (
                    t1_lo if (s_idx == 0 or (s_idx == 1 and smp["block"] < 5)) else t1_hi
                )
        _sync_report(cloned_t1_g, rel, obj)
    _set_m2_old_measured(cloned_t1_g, t1_med)
    assert (
        len(
            entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_t1_g)["families"][
                "gemm"
            ]
        )
        == 3612
    )
    cloned_t1_g_bad = copy.deepcopy(cloned_t1_g)
    _set_m2_old_measured(cloned_t1_g_bad, t1_lo)
    with pytest.raises(entry.CheckError, match=r"measured_ns disagrees with old index"):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_t1_g_bad)

    # T1 Attention (AD)
    ad_ok_cfg = next(k for k, v in ad_rep0["configs"].items() if v.get("status") == "ok")
    cloned_t1_a = _clone_loaded()
    for s_idx, rel in enumerate(ad_slots):
        obj = json.loads(cloned_t1_a["contents"][rel].decode("utf-8"))  # type: ignore[index]
        for smp in obj["samples"]:
            if smp["config_id"] == ad_ok_cfg and smp["cache"] == "warm":
                smp["latency_ns"] = (
                    t1_lo if (s_idx == 0 or (s_idx == 1 and smp["block"] < 5)) else t1_hi
                )
        _sync_report(cloned_t1_a, rel, obj)

    def _set_ad_old_measured(cloned: dict[str, object], val: object) -> None:
        for row in cloned["old_indexes"]["attention"]["rows"]:  # type: ignore[index]
            if (
                row["source"] == "rtx4070-attention-development"
                and row["case_id"] == ad_cid
                and row["config_id"] == ad_ok_cfg
                and row["cache"] == "warm"
            ):
                row["measured_ns"] = val
                return
        raise AssertionError("ad row not found")

    _set_ad_old_measured(cloned_t1_a, t1_med)
    assert (
        len(
            entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_t1_a)["families"][
                "attention"
            ]
        )
        == 1128
    )
    cloned_t1_a_bad = copy.deepcopy(cloned_t1_a)
    _set_ad_old_measured(cloned_t1_a_bad, t1_lo)
    with pytest.raises(entry.CheckError, match=r"measured_ns disagrees with old index"):
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_t1_a_bad)

    # Non-finite median guard (30 finite samples of 1e308 overflow (1e308 + 1e308) / 2 to inf)
    for fam_slots, fam_cfg, exp_pat in (
        (rg_slots, rg_cfg0, r"r04\.rtx4070-v02-gemm\..*non-finite median"),
        (ad_slots, ad_ok_cfg, r"r04\.rtx4070-attention-development\..*non-finite median"),
    ):
        cloned_inf = _clone_loaded()
        for rel in fam_slots:
            obj = json.loads(cloned_inf["contents"][rel].decode("utf-8"))  # type: ignore[index]
            for smp in obj["samples"]:
                if smp["config_id"] == fam_cfg and smp["cache"] == "warm":
                    smp["latency_ns"] = 1e308
            _sync_report(cloned_inf, rel, obj)
        with pytest.raises(entry.CheckError, match=exp_pat):
            entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned_inf)


def test_r7_parity_cache_probe_overflow_and_sha_before_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """R7 parity: cache probe finiteness/overflow guard + SHA-before-parse for attention-suite and v02-frozen-fit."""
    # 1. Cache probe: 10**400 JSON integer overflows math.isfinite -> rejected with fixed message;
    #    2**53 exact integer comparison remains intact.
    with pytest.raises(
        entry.CheckError, match="non-positive or non-finite cache_control_ns sample"
    ):
        entry._check_cache_control_probe({"warm": [1], "cold": [10**400]}, label="r7_overflow")
    with pytest.raises(
        entry.CheckError, match="non-positive or non-finite cache_control_ns sample"
    ):
        entry._check_cache_control_probe(
            {"warm": [10**400], "cold": [10**401]}, label="r7_overflow2"
        )
    entry._check_cache_control_probe(
        {"warm": [9007199254740992], "cold": [9007199254740993]}, label="r7_2pow53_ok"
    )

    # 2. Bound SHA-256 must be compared BEFORE strict JSON parsing for attention-suite.json and v02-frozen-fit.json
    e2e = _build_end_to_end_temp_repo(tmp_path / "r7_sha_order", raw_entry=True)
    repo: Path = e2e["repo"]  # type: ignore[assignment]
    tag_commit: str = e2e["tag_commit"]  # type: ignore[assignment]
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    real_read_blob = entry.StrictOfflineGitReader.read_blob_at_commit
    real_parse_blob = entry._parse_json_blob

    # 2a. Malformed attention-suite.json (b"{") must fail on SHA mismatch BEFORE _parse_json_blob is entered
    parsed_roles_suite: list[str] = []

    def _sub_malformed_suite(self, commit_oid: str, rel_path: str):
        if rel_path == "validation/attention-suite.json":
            raw = b"{"
            return raw, hashlib.sha256(raw).hexdigest()
        return real_read_blob(self, commit_oid, rel_path)

    def _spy_parse_suite(raw: bytes, *, role: str):
        parsed_roles_suite.append(role)
        return real_parse_blob(raw, role=role)

    with monkeypatch.context() as mp:
        mp.setattr(entry.StrictOfflineGitReader, "read_blob_at_commit", _sub_malformed_suite)
        mp.setattr(entry, "_parse_json_blob", _spy_parse_suite)
        with pytest.raises(
            entry.CheckError,
            match=r"k09\.rtx4070-attention: manifest_sha256 disagrees with tagged plan/suite",
        ):
            entry.load_historical_git_evidence(str(repo), git_pin=git_pin, tag_commit=tag_commit)
    assert "plan.attention-suite" not in parsed_roles_suite

    # 2b. Substituted v02-frozen-fit.json (valid JSON b"{}" with wrong SHA) must fail BEFORE _parse_json_blob is entered
    parsed_roles_fit: list[str] = []

    def _sub_wrong_frozen_fit(self, commit_oid: str, rel_path: str):
        if rel_path == "validation/v02-frozen-fit.json":
            raw = b"{}"
            return raw, hashlib.sha256(raw).hexdigest()
        return real_read_blob(self, commit_oid, rel_path)

    def _spy_parse_fit(raw: bytes, *, role: str):
        parsed_roles_fit.append(role)
        return real_parse_blob(raw, role=role)

    with monkeypatch.context() as mp:
        mp.setattr(entry.StrictOfflineGitReader, "read_blob_at_commit", _sub_wrong_frozen_fit)
        mp.setattr(entry, "_parse_json_blob", _spy_parse_fit)
        with pytest.raises(
            entry.CheckError,
            match=r"k15\.v02_frozen_fit: SHA-256 disagrees with freeze amendment",
        ):
            entry.load_historical_git_evidence(str(repo), git_pin=git_pin, tag_commit=tag_commit)
    assert "k15.v02_frozen_fit" not in parsed_roles_fit


def test_checker_schema_plan_b_parity_and_real_public_ir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Plan B (A1, A2-A5, B1-B6): real public IR samples + full synthetic 9-source regression tests."""
    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    real_gemm_path = fixtures_dir / "real_v02_rtx4070_gemm_ir.json"
    real_attn_path = fixtures_dir / "real_v02_rtx4070_attention_ir.json"
    real_gemm_bytes = real_gemm_path.read_bytes()
    real_attn_bytes = real_attn_path.read_bytes()
    assert (
        hashlib.sha256(real_gemm_bytes).hexdigest()
        == "d559f66f626470034c4fb4610f8d69df8ede52b909a7e1394b784203bd5e484a"
    )
    assert (
        hashlib.sha256(real_attn_bytes).hexdigest()
        == "195b5fce217a5db6f480fc324aa8df57f88d2069c4691168c322a9a6cc0a9675"
    )
    real_gemm_ir = json.loads(real_gemm_bytes)
    real_attn_ir = json.loads(real_attn_bytes)

    def _jit_for_real_ir(ir_obj: dict[str, object]) -> dict[str, object]:
        tc = ir_obj["metadata"]["toolchain"]
        return {
            "status": "ok",
            "artifact_hash_version": tc["artifact_hash_version"],
            "ptx_sha256": tc["ptx_sha256"],
            "ttgir_sha256": tc["ttgir_sha256"],
            "grid": list(ir_obj["launch"]["grid"]),
            "registers_per_thread": ir_obj["resources"]["registers_per_thread"],
            "shared_bytes": ir_obj["resources"]["static_smem_bytes"]
            + ir_obj["launch"]["dynamic_smem_bytes"],
            "compiler": tc["compiler"],
            "compiler_version": tc["compiler_version"],
            "assembler": tc["assembler"],
            "assembler_version": tc["assembler_version"],
            "target_sm_compiled": tc["target_sm_compiled"],
            "enable_fp_fusion": True,
            "ptx_options": None,
            "disable_ptxas_opt": False,
            "mma_shapes": ["16x8x16"],
        }

    # Real public GEMM IR + A1 ('kind' == 'mma')
    real_gemm_jit = _jit_for_real_ir(real_gemm_ir)
    assert entry.check_r05_artifact_match(real_gemm_jit, real_gemm_ir) == (["16x8x16"], 80, 16384)

    # A1 negative: legacy 'op': 'mma' without 'kind': 'mma' must fail
    bad_op_ir = copy.deepcopy(real_gemm_ir)
    for op in bad_op_ir["body"]["pipeline_loop"]["ops"]:
        if op.get("kind") == "mma":
            op["op"] = op.pop("kind")
    with pytest.raises(entry.CheckError, match="empty IR MMA shape list"):
        entry.check_r05_artifact_match(real_gemm_jit, bad_op_ir)

    # A2: value-equal fields match score.check_artifact (no extra type() gate), value mismatch still rejected
    float_regs_jit = dict(real_gemm_jit, registers_per_thread=80.0)
    assert entry.check_r05_artifact_match(float_regs_jit, real_gemm_ir) == (["16x8x16"], 80, 16384)
    with pytest.raises(entry.CheckError, match="mismatch for registers_per_thread"):
        entry.check_r05_artifact_match(dict(real_gemm_jit, registers_per_thread=81), real_gemm_ir)
    # U1 (r7 line 222 exact expected-key presence): missing expected key rejected
    missing_key_jit = {k: v for k, v in real_gemm_jit.items() if k != "disable_ptxas_opt"}
    with pytest.raises(entry.CheckError, match="mismatch for disable_ptxas_opt"):
        entry.check_r05_artifact_match(missing_key_jit, real_gemm_ir)

    # Real public Attention IR + B1/B2/B3 direct check
    real_attn_jit = _jit_for_real_ir(real_attn_ir)
    assert entry.check_r05_artifact_match(real_attn_jit, real_attn_ir) == (["16x8x16"], 140, 24576)
    real_attn_wl = {
        "batch": 1,
        "query_heads": 12,
        "kv_heads": 12,
        "seq_len": 641,
        "head_dim": 64,
        "causal": False,
    }
    real_attn_cfg = {"block_m": 128, "block_n": 32, "num_warps": 8, "num_stages": 2}
    entry.check_r05_attention_ir_metadata(
        real_attn_ir,
        expected_target_arch="sm_89",
        expected_workload=real_attn_wl,
        expected_cfg=real_attn_cfg,
        label="real.attn",
    )

    # Full 9-source synthetic environment for end-to-end A3-A5 & B1-B6 verification
    env = _build_synthetic_9source_env(tmp_path / "plan_b_env", monkeypatch)
    base_git_ev = env["git_ev"]
    base_loaded = env["loaded_hist"]
    plan = base_loaded["plan"]

    def _slot(src: str, reg: str, idx: int) -> str:
        cid = sorted(plan["source_cases"][src].keys())[0]
        return plan["report_slots"][(src, cid, reg)][idx]

    def _run_with_rep_mut(rel: str, mut_fn: object) -> None:
        rep = json.loads(base_loaded["contents"][rel].decode("utf-8"))
        mut_fn(rep)  # type: ignore[operator]
        raw = json.dumps(rep, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
        rsha = hashlib.sha256(raw).hexdigest()
        cloned = {
            **base_loaded,
            "contents": {**base_loaded["contents"], rel: raw},
            "old_indexes": copy.deepcopy(base_loaded["old_indexes"]),
        }
        idx_key = rel[len("reports/") :]
        for fam_k in ("gemm", "attention"):
            if idx_key in cloned["old_indexes"][fam_k]["historical_file_sha256"]:
                cloned["old_indexes"][fam_k]["historical_file_sha256"][idx_key] = rsha
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned)

    def _run_with_ir_mut(src: str, cohort: str, mut_fn: object) -> None:
        cid = sorted(plan["source_cases"][src].keys())[0]
        rep0 = json.loads(
            base_loaded["contents"][plan["report_slots"][(src, cid, "warm")][0]].decode("utf-8")
        )
        ok_cfg = next(k for k, v in sorted(rep0["configs"].items()) if v.get("status") == "ok")
        target_key = (cohort, cid, ok_cfg)
        orig_ir, orig_sha = base_loaded["ir_entries"][target_key]
        mut_ir = copy.deepcopy(orig_ir)
        mut_fn(mut_ir)  # type: ignore[operator]
        cloned = {
            **base_loaded,
            "ir_entries": {**base_loaded["ir_entries"], target_key: (mut_ir, orig_sha)},
        }
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned)

    ad_s1 = _slot("rtx4070-attention-development", "warm", 0)
    ad_s2 = _slot("rtx4070-attention-development", "warm", 1)
    ad_s3 = _slot("rtx4070-attention-development", "warm", 2)
    ra_s1 = _slot("rtx4070-attention-holdout", "warm", 0)
    ga_s1 = _slot("gb10-v02-attention", "warm", 0)
    m2_s2 = _slot("rtx4070-m2-development", "warm", 1)
    m2_s3 = _slot("rtx4070-m2-development", "warm", 2)

    # A3: RA workload optional (absent ok, extra key ok, explicit null rejected, typed mismatch rejected)
    _run_with_rep_mut(ra_s1, lambda o: o.pop("workload", None))
    _run_with_rep_mut(ra_s1, lambda o: o["workload"].__setitem__("extra_note", "ignored"))
    with pytest.raises(
        entry.CheckError, match=r"k11\.rtx4070-attention-holdout\..*workload mismatch"
    ):
        _run_with_rep_mut(ra_s1, lambda o: o.__setitem__("workload", None))
    with pytest.raises(
        entry.CheckError, match=r"k11\.rtx4070-attention-holdout\..*workload mismatch"
    ):
        _run_with_rep_mut(
            ra_s1, lambda o: o["workload"].__setitem__("causal", int(o["workload"]["causal"]))
        )
    with pytest.raises(entry.CheckError, match=r"k11\.rtx4070-attention-holdout\..*shape mismatch"):
        _run_with_rep_mut(ra_s1, lambda o: o["shape"].__setitem__(5, int(o["shape"][5])))
    # U5: typed list comparison rejects extra trailing element on shape
    with pytest.raises(entry.CheckError, match=r"k11\.rtx4070-attention-holdout\..*shape mismatch"):
        _run_with_rep_mut(ra_s1, lambda o: o["shape"].append(0))

    # A4 & B6(AD workload): AD workload accepts extra keys, rejects missing/null/type-confused fields
    # P1: AD report shape uses untyped equality (matching producer _identity_and_protocol)
    _run_with_rep_mut(ad_s1, lambda o: o["workload"].__setitem__("extra_note", "ignored"))
    _run_with_rep_mut(ad_s1, lambda o: o["shape"].__setitem__(5, int(o["shape"][5])))
    _run_with_rep_mut(ad_s1, lambda o: o["shape"].__setitem__(3, float(o["shape"][3])))
    with pytest.raises(entry.CheckError, match=r"k08\.ad\..*workload mismatch"):
        _run_with_rep_mut(ad_s1, lambda o: o.pop("workload", None))
    with pytest.raises(entry.CheckError, match=r"k08\.ad\..*workload mismatch"):
        _run_with_rep_mut(
            ad_s1, lambda o: o["workload"].__setitem__("causal", int(o["workload"]["causal"]))
        )

    # A5: AD protocol.timer not gated (absent accepted)
    _run_with_rep_mut(ad_s1, lambda o: o["protocol"].pop("timer", None))

    # B6(AD warmup == 2): 60, 2.5, True rejected; 2 accepted (baseline)
    for bad_tw in (60, 2.5, True):
        with pytest.raises(entry.CheckError, match=r"k08\.ad\..*seed/blocks/warmup"):
            _run_with_rep_mut(
                ad_s1, lambda o, v=bad_tw: o["protocol"].__setitem__("thermal_warmup_seconds", v)
            )

    # B6(GA optional workload): absent ok, valid+extra ok, explicit null or bad value/type rejected
    ga_cid = sorted(plan["source_cases"]["gb10-v02-attention"].keys())[0]
    ga_cobj = {
        c["case_id"]: c
        for c in base_git_ev["plans"]["v02-attention-holdout"]["devices"]["gb10"]["cases"]
    }[ga_cid]
    ga_valid_wl = {
        k: ga_cobj[k] for k in ("batch", "query_heads", "kv_heads", "seq_len", "head_dim", "causal")
    }
    _run_with_rep_mut(ga_s1, lambda o: o.__setitem__("workload", {**ga_valid_wl, "extra": 1}))
    with pytest.raises(entry.CheckError, match=r"k11\.gb10-v02-attention\..*workload mismatch"):
        _run_with_rep_mut(ga_s1, lambda o: o.__setitem__("workload", None))
    with pytest.raises(entry.CheckError, match=r"k11\.gb10-v02-attention\..*workload mismatch"):
        _run_with_rep_mut(
            ga_s1,
            lambda o: o.__setitem__(
                "workload", {**ga_valid_wl, "causal": int(ga_valid_wl["causal"])}
            ),
        )

    # B1 & U4: Attention IR metadata.config workload: all 6 fields individually (value & exact type)
    for ir_wl_field in ("Z", "H", "H_kv", "N_CTX", "HEAD_DIM"):
        with pytest.raises(
            entry.CheckError,
            match=r"r05\.rtx4070-attention-holdout\..*IR metadata\.config workload",
        ):
            _run_with_ir_mut(
                "rtx4070-attention-holdout",
                "rtx4070-attention",
                lambda ir, f=ir_wl_field: ir["metadata"]["config"].__setitem__(
                    f, ir["metadata"]["config"][f] + 1
                ),
            )
    with pytest.raises(
        entry.CheckError, match=r"r05\.gb10-v02-attention\..*IR metadata\.config workload"
    ):
        _run_with_ir_mut(
            "gb10-v02-attention",
            "gb10-attention",
            lambda ir: ir["metadata"]["config"].__setitem__(
                "causal", int(ir["metadata"]["config"]["causal"])
            ),
        )

    # B2: Attention IR metadata.config block geometry & warps/stages
    for ir_field in ("BM", "BN", "num_warps", "num_stages"):
        with pytest.raises(
            entry.CheckError,
            match=rf"r05\.rtx4070-attention-holdout\..*IR metadata\.config\.{ir_field}",
        ):
            _run_with_ir_mut(
                "rtx4070-attention-holdout",
                "rtx4070-attention",
                lambda ir, f=ir_field: ir["metadata"]["config"].__setitem__(
                    f, ir["metadata"]["config"][f] + 1
                ),
            )

    # B3: Attention IR metadata.target_arch
    with pytest.raises(entry.CheckError, match=r"r05\.rtx4070-attention-holdout\..*target_arch"):
        _run_with_ir_mut(
            "rtx4070-attention-holdout",
            "rtx4070-attention",
            lambda ir: ir["metadata"].__setitem__("target_arch", "sm_121"),
        )
    with pytest.raises(entry.CheckError, match=r"r05\.gb10-v02-attention\..*target_arch"):
        _run_with_ir_mut(
            "gb10-v02-attention",
            "gb10-attention",
            lambda ir: ir["metadata"].__setitem__("target_arch", "sm_89"),
        )

    # B4: Report JIT geometry vs config key (mutate all 3 sessions so B5 cross-session check passes)
    def _first_ok_cfg(rep: dict[str, object]) -> str:
        return next(
            k
            for k, v in sorted(rep["configs"].items())
            if v.get("status") == "ok"  # type: ignore[union-attr]
        )

    def _run_with_all_3_mut(src: str, mut_fn: object, *, reg: str = "warm") -> None:
        cid = sorted(plan["source_cases"][src].keys())[0]
        slots = plan["report_slots"][(src, cid, reg)]
        new_contents = dict(base_loaded["contents"])
        new_old_idx = copy.deepcopy(base_loaded["old_indexes"])
        for rel in slots:
            rep = json.loads(new_contents[rel].decode("utf-8"))
            mut_fn(rep)  # type: ignore[operator]
            raw = json.dumps(rep, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
            rsha = hashlib.sha256(raw).hexdigest()
            new_contents[rel] = raw
            idx_key = rel[len("reports/") :]
            for fam_k in ("gemm", "attention"):
                if idx_key in new_old_idx[fam_k]["historical_file_sha256"]:
                    new_old_idx[fam_k]["historical_file_sha256"][idx_key] = rsha
        cloned = {**base_loaded, "contents": new_contents, "old_indexes": new_old_idx}
        entry.reconstruct_reference_from_verified_inputs(base_git_ev, cloned)

    with pytest.raises(entry.CheckError, match=r"report JIT geometry disagrees with key"):
        _run_with_all_3_mut(
            "rtx4070-m2-development",
            lambda o: o["configs"][_first_ok_cfg(o)].__setitem__("tile", [1, 1, 1]),
        )
    with pytest.raises(entry.CheckError, match=r"report JIT geometry disagrees with key"):
        _run_with_all_3_mut(
            "rtx4070-v02-gemm",
            lambda o: o["configs"][_first_ok_cfg(o)].__setitem__("num_warps", 99),
        )
    with pytest.raises(entry.CheckError, match=r"report JIT geometry disagrees with manifest"):
        _run_with_all_3_mut(
            "rtx4070-attention-development",
            lambda o: o["configs"][_first_ok_cfg(o)].__setitem__("num_warps", 99),
        )
    with pytest.raises(entry.CheckError, match=r"report JIT geometry disagrees with manifest"):
        _run_with_all_3_mut(
            "gb10-v02-attention",
            lambda o: o["configs"][_first_ok_cfg(o)].__setitem__("num_stages", 99),
        )

    # U2: Attention manifest row vs config_id key (block_m, block_n, num_warps, num_stages individually)
    ad_rep0 = json.loads(base_loaded["contents"][ad_s1].decode("utf-8"))
    ad_ok_cfg = _first_ok_cfg(ad_rep0)
    for m_field in ("block_m", "block_n", "num_warps", "num_stages"):
        bad_git_ev = copy.deepcopy(base_git_ev)
        for row in bad_git_ev["plans"]["attention-suite"]["configs"]:
            if row["config_id"] == ad_ok_cfg:
                row[m_field] = row[m_field] + 1
        with pytest.raises(entry.CheckError, match=r"attention manifest config disagrees with key"):
            entry.reconstruct_reference_from_verified_inputs(bad_git_ev, base_loaded)

    # B5 & U3: Cross-session 19-field JIT projection consistency (GEMM + attention, sessions 2 & 3,
    #          all 19 projection fields, and top-level precedence over toolchain)
    base_proj_jit: dict[str, object] = {
        "tile": [128, 128, 64],
        "num_warps": 4,
        "num_stages": 2,
        "group_m": 1,
        "registers_per_thread": 64,
        "shared_bytes": 4096,
        "mma_shapes": ["16x8x16"],
        "artifact_hash_version": "2",
        "ptx_sha256": "a" * 64,
        "ttgir_sha256": "b" * 64,
        "grid": [16],
        "compiler": "triton",
        "compiler_version": "3.9.0",
        "assembler": "ptxas",
        "assembler_version": "12.8",
        "target_sm_compiled": "sm_89",
        "enable_fp_fusion": True,
        "ptx_options": None,
        "disable_ptxas_opt": False,
    }
    p0 = entry._jit_projection(base_proj_jit, label="u3.base")
    assert set(p0.keys()) == set(entry._JIT_PROJECTION_FIELDS)
    assert len(p0) == 19
    alt_vals: dict[str, object] = {
        "tile": [64, 64, 32],
        "num_warps": 8,
        "num_stages": 3,
        "group_m": 4,
        "registers_per_thread": 96,
        "shared_bytes": 8192,
        "mma_shapes": ["16x8x8"],
        "artifact_hash_version": "3",
        "ptx_sha256": "c" * 64,
        "ttgir_sha256": "d" * 64,
        "grid": [32, 1, 1],
        "compiler": "other",
        "compiler_version": "9.9.9",
        "assembler": "other_as",
        "assembler_version": "99.0",
        "target_sm_compiled": "sm_121",
        "enable_fp_fusion": False,
        "ptx_options": "-O1",
        "disable_ptxas_opt": True,
    }
    for pf, alt_v in alt_vals.items():
        mut_jit = {**base_proj_jit, pf: alt_v}
        assert entry._jit_projection(mut_jit, label=f"u3.{pf}") != p0
    # Top-level precedence over toolchain (direct + end-to-end)
    top_over_tc = {**base_proj_jit, "toolchain": {"compiler_version": "0.0.0"}}
    assert entry._jit_projection(top_over_tc, label="u3.precedence") == p0

    # End-to-end GEMM sessions 2 & 3 and attention sessions 2 & 3
    for sess_path, field_name, bad_val in (
        (m2_s2, "compiler_version", "9.9.9"),
        (m2_s2, "grid", [32, 1, 1]),
        (m2_s2, "ptx_sha256", "f" * 64),
        (m2_s2, "num_stages", 99),
        (m2_s2, "disable_ptxas_opt", True),
        (m2_s3, "compiler_version", "9.9.9"),
        (ad_s2, "compiler_version", "9.9.9"),
        (ad_s3, "ptx_sha256", "f" * 64),
    ):
        with pytest.raises(entry.CheckError, match=r"JIT projection differs across sessions"):
            _run_with_rep_mut(
                sess_path,
                lambda o, f=field_name, v=bad_val: o["configs"][_first_ok_cfg(o)].__setitem__(f, v),
            )
    # Normalized 1D vs 3D grid ([16] == [16, 1, 1]), toolchain fallback, and top-level over toolchain accepted
    _run_with_rep_mut(
        m2_s2,
        lambda o: (
            o["configs"][_first_ok_cfg(o)].__setitem__("grid", [16, 1, 1]),
            o["configs"][_first_ok_cfg(o)].__setitem__(
                "toolchain",
                {
                    "compiler_version": o["configs"][_first_ok_cfg(o)].pop("compiler_version"),
                    "assembler_version": "0.0.0-shadowed-by-top-level",
                },
            ),
        ),
    )


def test_plan_b_attempt2_paths_and_v03_final_2_tag(tmp_path: Path) -> None:
    """Plan B attempt-2 paths and v0.3-final-2 tag isolation: reject old/mixed paths and legacy tag."""
    assert entry.V03_TAG_REF == "refs/tags/v0.3-final-2"
    assert entry.K15_V02_TAG_REF == "refs/tags/v0.2-final"
    assert entry.AUTH_PATHS == {
        "matrix": "validation/v03-approvals/attempt-2/matrix.json",
        "fit": "validation/v03-approvals/attempt-2/fit.json",
        "prediction": "validation/v03-approvals/attempt-2/prediction.json",
    }

    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    # 1. Baseline synthetic checkout: old validation/v03-approvals/matrix.json in tag tree is harmless,
    #    and adding an old v0.3-final tag alongside v0.3-final-2 does not interfere.
    ctx = _build_end_to_end_temp_repo(tmp_path / "base_ok")
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    tag_commit: str = ctx["tag_commit"]  # type: ignore[assignment]
    scope_commit: str = ctx["scope_commit"]  # type: ignore[assignment]
    common_ident: dict[str, object] = ctx["common_ident"]  # type: ignore[assignment]
    matrix_auth: dict[str, object] = ctx["matrix_auth"]  # type: ignore[assignment]
    mat_dep_sha: str = ctx["mat_dep_sha"]  # type: ignore[assignment]
    tag_obj = _git(repo, "rev-parse", "--verify", "refs/tags/v0.3-final-2")
    # Confirm old validation/v03-approvals/matrix.json is retained in the tagged tree and does not fail absence check
    assert (repo / "validation" / "v03-approvals" / "matrix.json").exists()
    # Add old v0.3-final tag pointing to an earlier commit; checker must ignore it and resolve v0.3-final-2
    _git(repo, "tag", "-a", "v0.3-final", "-m", "legacy attempt-1 tag", scope_commit)
    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as gr:
        tag_oid, commit_oid = gr.resolve_v03_tag()
        assert tag_oid == tag_obj
        assert commit_oid == tag_commit
        auths = entry.load_verified_authorizations(gr, up_to_stage="fit")
        assert auths["matrix"][1]["path"] == "validation/v03-approvals/attempt-2/matrix.json"
        assert auths["fit"][1]["path"] == "validation/v03-approvals/attempt-2/fit.json"
    matrix_ref = auths["matrix"][1]
    fit_ref = auths["fit"][1]

    # 2. Only old v0.3-final tag exists (no v0.3-final-2): must be rejected
    repo_old_tag = tmp_path / "only_old_tag"
    shutil.copytree(repo, repo_old_tag, symlinks=True)
    _git(repo_old_tag, "tag", "-d", "v0.3-final-2")
    _git(repo_old_tag, "tag", "-f", "-a", "v0.3-final", "-m", "legacy tag on HEAD", tag_commit)
    with pytest.raises(entry.CheckError, match=r"Git command failed with exit status 128"):
        with entry.StrictOfflineGitReader(str(repo_old_tag), git_pin=git_pin) as gr:
            gr.resolve_v03_tag()

    # 3. refs/tags/v0.3-final-2 pointing to an annotated tag object whose header says 'tag v0.3-final': rejected
    repo_bad_hdr = tmp_path / "bad_tag_header"
    shutil.copytree(repo, repo_bad_hdr, symlinks=True)
    legacy_tag_oid = _git(repo_bad_hdr, "rev-parse", "--verify", "refs/tags/v0.3-final")
    _git(repo_bad_hdr, "update-ref", "refs/tags/v0.3-final-2", legacy_tag_oid)
    with pytest.raises(entry.CheckError, match=r"does not point to v0\.3-final-2 commit"):
        with entry.StrictOfflineGitReader(str(repo_bad_hdr), git_pin=git_pin) as gr:
            gr.resolve_v03_tag()

    # 3b. Lightweight ref (refs/tags/v0.3-final-2 pointing directly to commit): rejected
    repo_lightweight = tmp_path / "lightweight_tag"
    shutil.copytree(repo, repo_lightweight, symlinks=True)
    _git(repo_lightweight, "tag", "-f", "v0.3-final-2", tag_commit)
    with pytest.raises(entry.CheckError, match=r"must resolve to an annotated tag object"):
        with entry.StrictOfflineGitReader(str(repo_lightweight), git_pin=git_pin) as gr:
            gr.resolve_v03_tag()

    # 4. Only old validation/v03-approvals/matrix.json (no attempt-2/matrix.json): rejected
    repo_old_only = tmp_path / "old_path_only"
    shutil.copytree(repo, repo_old_only, symlinks=True)
    _git(repo_old_only, "update-ref", "refs/remotes/origin/main", tag_commit)
    with entry.StrictOfflineGitReader(str(repo_old_only), git_pin=git_pin) as gr:
        with pytest.raises(entry.CheckError, match=r"attempt-2/matrix\.json: never introduced"):
            entry.load_verified_authorizations(gr, up_to_stage="matrix")

    # 5. Mixed paths: attempt-2/matrix.json + legacy validation/v03-approvals/fit.json (no attempt-2/fit.json): rejected
    repo_mix = tmp_path / "mixed_paths"
    shutil.copytree(repo, repo_mix, symlinks=True)
    _git(repo_mix, "checkout", "-b", "mix-main", matrix_ref["commit"])
    _commit_file(
        repo_mix,
        "validation/v03-approvals/fit.json",
        _canon_json({"legacy": True}),
        "add legacy fit approval path",
    )
    mix_main = _git(repo_mix, "rev-parse", "HEAD")
    _git(repo_mix, "update-ref", "refs/remotes/origin/main", mix_main)
    _git(repo_mix, "checkout", "--detach", tag_commit)
    with entry.StrictOfflineGitReader(str(repo_mix), git_pin=git_pin) as gr:
        m_only = entry.load_verified_authorizations(gr, up_to_stage="matrix")
        assert m_only["matrix"][1]["path"] == "validation/v03-approvals/attempt-2/matrix.json"
        with pytest.raises(entry.CheckError, match=r"attempt-2/fit\.json: never introduced"):
            entry.load_verified_authorizations(gr, up_to_stage="fit")

    # 6. Active attempt-2 path present in v0.3-final-2 tag tree: rejected by DECISIONS-16 A1 absence gate
    repo_in_tag = tmp_path / "active_in_tag"
    shutil.copytree(repo, repo_in_tag, symlinks=True)
    _git(repo_in_tag, "checkout", "-b", "bad-tag-branch", tag_commit)
    _commit_file(
        repo_in_tag,
        "validation/v03-approvals/attempt-2/prediction.json",
        _canon_json({"premature": True}),
        "premature active prediction auth in tag",
    )
    bad_tag_c = _git(repo_in_tag, "rev-parse", "HEAD")
    _git(repo_in_tag, "update-ref", "refs/remotes/origin/main", bad_tag_c)
    _git(repo_in_tag, "tag", "-f", "-a", "v0.3-final-2", "-m", "bad tag", bad_tag_c)
    _git(repo_in_tag, "checkout", "--detach", bad_tag_c)
    with entry.StrictOfflineGitReader(str(repo_in_tag), git_pin=git_pin) as gr:
        with pytest.raises(
            entry.CheckError,
            match=r"auth\.prediction: authorization path must not exist in v0\.3 tag tree",
        ):
            entry.load_verified_authorizations(gr, up_to_stage="matrix")

    # 7. Stage1/Stage2 receipts & producer run index/marker reject old authorization paths
    cmp_map = matrix_auth["comparison_code_sha256"]
    s1_rec = {
        "identity": common_ident,
        "timestamp_utc": "2026-11-30T11:00:00.000000+00:00",
        "status": "PASS",
        "authorization": {
            "path": "validation/v03-approvals/matrix.json",
            "commit": matrix_ref["commit"],
            "sha256": matrix_ref["sha256"],
        },
        "deployment_sha256": mat_dep_sha,
        "comparison_code_sha256": cmp_map,
        "private_environment_sha256": "1" * 64,
        "stage": 1,
        "matrix_run": {"path": "v03-matrix-run.json", "sha256": "2" * 64},
        "matrix": {"path": "v03-fit-matrix.json", "sha256": "3" * 64},
        "row_inventory": {"path": "v03-fit-row-inventory.json", "sha256": "4" * 64},
        "environment_receipt": {"path": "v03-matrix-environment-receipt.json", "sha256": "5" * 64},
        "families": {
            "gemm": {"pass": True, "row_count": 1, "max_abs_diff": 0.0, "max_rel_diff": 0.0},
            "attention": {"pass": True, "row_count": 1, "max_abs_diff": 0.0, "max_rel_diff": 0.0},
        },
    }
    with pytest.raises(entry.CheckError, match=r"stage1_receipt\.authorization\.path"):
        entry.validate_stage1_receipt(s1_rec)

    s2_rec = {
        **s1_rec,
        "authorization": {
            "path": "validation/v03-approvals/fit.json",
            "commit": fit_ref["commit"],
            "sha256": fit_ref["sha256"],
        },
        "stage": 2,
        "fit_run": {"path": "v03-fit-run.json", "sha256": "6" * 64},
        "fits": {"path": "v03-fits.json", "sha256": "7" * 64},
        "stage1_receipt": {"path": "v03-fit-stage1-receipt.json", "sha256": "8" * 64},
        "epsilon": 1e-6,
        "penalty": 1e-4,
    }
    with pytest.raises(entry.CheckError, match=r"stage2_receipt\.authorization\.path"):
        entry.validate_stage2_receipt(s2_rec)

    pub_dir = tmp_path / "pub_old_auth"
    pub_dir.mkdir()
    old_auth_ref = {
        "path": "validation/v03-approvals/matrix.json",
        "commit": matrix_ref["commit"],
        "sha256": matrix_ref["sha256"],
    }
    new_auth_ref = {
        "path": "validation/v03-approvals/attempt-2/matrix.json",
        "commit": matrix_ref["commit"],
        "sha256": matrix_ref["sha256"],
    }
    marker_name = f".v03-matrix-{matrix_ref['sha256']}.started.json"
    marker_old_raw = _canon_json(
        {
            "status": "started",
            "stage": "matrix",
            "timestamp_utc": "2026-11-30T11:00:00.000000+00:00",
            "identity": common_ident,
            "authorization": old_auth_ref,
            "deployment_sha256": mat_dep_sha,
        }
    )
    (pub_dir / marker_name).write_bytes(marker_old_raw)
    marker_old_sha = hashlib.sha256(marker_old_raw).hexdigest()
    artifacts = sorted(
        [
            {"path": marker_name, "sha256": marker_old_sha},
            {"path": "v03-fit-matrix.json", "sha256": "a" * 64},
            {"path": "v03-fit-row-inventory.json", "sha256": "b" * 64},
            {"path": "v03-matrix-environment-receipt.json", "sha256": "c" * 64},
        ],
        key=lambda x: x["path"],
    )
    # 7a. Run index carries old authorization path -> rejected
    run_old_raw = _canon_json(
        {
            "status": "complete",
            "stage": "matrix",
            "timestamp_utc": "2026-11-30T11:00:00.000000+00:00",
            "identity": common_ident,
            "authorization": old_auth_ref,
            "deployment_sha256": mat_dep_sha,
            "artifacts": artifacts,
        }
    )
    (pub_dir / "v03-matrix-run.json").write_bytes(run_old_raw)
    with entry.VerifiedDirectory(str(pub_dir), label="pub_old_auth") as vpub:
        with pytest.raises(entry.CheckError, match=r"matrix_run\.authorization\.path"):
            entry.load_and_verify_producer_run(
                vpub,
                expected_stage="matrix",
                expected_auth=matrix_auth,
                expected_auth_ref=new_auth_ref,
                expected_deployment_sha256=mat_dep_sha,
            )
    # 7b. Run index carries new path, started marker carries old path (mixed) -> rejected
    run_mix_raw = _canon_json(
        {
            "status": "complete",
            "stage": "matrix",
            "timestamp_utc": "2026-11-30T11:00:00.000000+00:00",
            "identity": common_ident,
            "authorization": new_auth_ref,
            "deployment_sha256": mat_dep_sha,
            "artifacts": artifacts,
        }
    )
    (pub_dir / "v03-matrix-run.json").write_bytes(run_mix_raw)
    with entry.VerifiedDirectory(str(pub_dir), label="pub_old_auth") as vpub:
        with pytest.raises(entry.CheckError, match=r"matrix_run\.marker\.authorization\.path"):
            entry.load_and_verify_producer_run(
                vpub,
                expected_stage="matrix",
                expected_auth=matrix_auth,
                expected_auth_ref=new_auth_ref,
                expected_deployment_sha256=mat_dep_sha,
            )
