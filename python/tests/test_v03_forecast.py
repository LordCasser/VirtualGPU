"""Exercise the formal forecast entry with synthetic inputs only."""

import os
from functools import partial

import pytest

from validation.holdout import sha256
from validation.v03_forecast import _publish_ir_store_exclusive, verify_ir_store

FIRST = b'{"body":1}'
SECOND = b'{"body":2}'


def _publish_ir_dir(root, bodies, official_ir):
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        _publish_ir_store_exclusive(root_fd, bodies, official_ir)
    finally:
        os.close(root_fd)


def test_ir_store_writes_exact_bytes_under_their_digest(tmp_path):
    bodies = {sha256(FIRST): FIRST, sha256(SECOND): SECOND}
    _publish_ir_dir(tmp_path, bodies, _index(FIRST, SECOND))
    assert {path.name: path.read_bytes() for path in (tmp_path / "ir").iterdir()} == {
        f"{digest}.json": raw for digest, raw in bodies.items()
    }
    # Never reuses an existing ir/ directory.
    with pytest.raises(FileExistsError):
        _publish_ir_dir(tmp_path, {sha256(FIRST): FIRST}, _index(FIRST))


@pytest.mark.parametrize(
    "raw",
    (b'{"body": 1}', b'{"b":1,"a":2}', b'{"body":1}\n', b"null", b"[1]", b'{"body":1e999}', b"{"),
)
def test_ir_store_writes_nothing_for_bytes_that_are_not_a_canonical_object(tmp_path, raw):
    with pytest.raises(ValueError):
        _publish_ir_dir(tmp_path, {sha256(FIRST): FIRST, sha256(raw): raw}, _index(FIRST, raw))
    assert not (tmp_path / "ir").exists()
    _publish_ir_dir(tmp_path, {sha256(FIRST): FIRST}, _index(FIRST))
    (tmp_path / "ir" / f"{sha256(raw)}.json").write_bytes(raw)
    with pytest.raises(ValueError):
        verify_ir_store(tmp_path, {"c": {"k": {"x": {"status": "ok", "sha256": sha256(raw)}}}})


@pytest.mark.parametrize("change", ("digest", "name", "existing", "symlink-root"))
def test_ir_store_rejects_substitution(tmp_path, change):
    digest = sha256(FIRST)
    directory = tmp_path / "ir"
    if change == "digest":
        bodies = {digest: SECOND}
    elif change == "name":
        bodies = {"../" + digest[3:]: FIRST}
    else:
        bodies = {digest: FIRST}
    if change == "existing":
        directory.mkdir()
        (directory / f"{digest}.json").write_bytes(SECOND)
    if change == "symlink-root":
        (tmp_path / "elsewhere").mkdir()
        os.symlink(tmp_path / "elsewhere", directory)
    with pytest.raises((ValueError, OSError)):
        _publish_ir_dir(tmp_path, bodies, _index(FIRST))
    if change == "symlink-root":
        assert not list((tmp_path / "elsewhere").iterdir())
    if change == "existing":
        assert (directory / f"{digest}.json").read_bytes() == SECOND


def _index(*bodies):
    rows = {f"config-{n}": {"status": "ok", "sha256": sha256(raw)} for n, raw in enumerate(bodies)}
    rows["failed"] = {"status": "failed", "stage": "capture_aot", "reason": "fixture"}
    return {"gb10-gemm": {"case": rows}}


def test_stored_ir_matches_the_official_index(tmp_path):
    _publish_ir_dir(tmp_path, {sha256(FIRST): FIRST, sha256(SECOND): SECOND}, _index(FIRST, SECOND))
    verify_ir_store(tmp_path, _index(FIRST, SECOND, FIRST))


@pytest.mark.parametrize(
    "change",
    ("unreferenced", "missing", "changed", "noncanonical", "overflow", "symlink", "directory"),
)
def test_ir_store_that_differs_from_the_index_is_rejected(tmp_path, change):
    spaced = b'{"body": 1}'
    second = {"noncanonical": spaced, "overflow": b'{"body":1e999}'}.get(change, SECOND)
    bodies = [FIRST, second]
    _publish_ir_dir(tmp_path, {sha256(FIRST): FIRST}, _index(FIRST))
    (tmp_path / "ir" / f"{sha256(second)}.json").write_bytes(second)
    target = tmp_path / "ir" / f"{sha256(SECOND)}.json"
    if change == "unreferenced":
        (tmp_path / "ir" / "extra.json").write_bytes(FIRST)
    if change == "missing":
        target.unlink()
    if change == "changed":
        target.chmod(0o600)
        target.write_bytes(FIRST)
    if change == "symlink":
        target.unlink()
        (tmp_path / "copy.json").write_bytes(SECOND)
        os.symlink(tmp_path / "copy.json", target)
    if change == "directory":
        target.unlink()
        target.mkdir()
    with pytest.raises((ValueError, OSError)):
        verify_ir_store(tmp_path, _index(*bodies))


@pytest.mark.parametrize(
    "raw",
    (
        b"\xef\xbb\xbf" + FIRST,
        FIRST.decode().encode("utf-16"),
        FIRST.decode().encode("utf-16-le"),
        FIRST.decode().encode("utf-32-le"),
        b'{"body":"\xed\xa0\x80"}',
        b'{"body":"\xc0\xaf"}',
        b'{"body":"\xe2\x82"}',
    ),
)
def test_stored_ir_must_be_strict_utf8_even_with_a_matching_digest(tmp_path, raw):
    with pytest.raises(ValueError):
        _publish_ir_dir(tmp_path, {sha256(raw): raw}, _index(raw))
    assert not (tmp_path / "ir").exists()
    (tmp_path / "ir").mkdir()
    (tmp_path / "ir" / f"{sha256(raw)}.json").write_bytes(raw)
    with pytest.raises(ValueError):
        verify_ir_store(tmp_path, _index(raw))


def test_decisions_37_ir_descriptors_release_and_keep_first_error(tmp_path, monkeypatch):
    """DECISIONS-37 item 2: IR reads use read_regular; IR writes use Releases + os.write loop + fsync, keeping first error and releasing fds."""
    import errno

    from validation import v03_artifacts, v03_forecast

    # 1. Partial os.write loop + fsync produces exact bytes with zero leaked fds.
    real_write = os.write
    real_fsync = os.fsync
    write_calls = []
    fsync_calls = []

    def short_write(fd, data):
        write_calls.append(len(data))
        return real_write(fd, bytes(data)[:3])

    def track_fsync(fd):
        fsync_calls.append(fd)
        return real_fsync(fd)

    monkeypatch.setattr(os, "write", short_write)
    monkeypatch.setattr(os, "fsync", track_fsync)
    root_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        v03_forecast._publish_ir_store_exclusive(root_fd, {sha256(FIRST): FIRST}, _index(FIRST))
    finally:
        os.close(root_fd)
    assert len(write_calls) > 1
    assert fsync_calls
    assert (tmp_path / "ir" / f"{sha256(FIRST)}.json").read_bytes() == FIRST
    monkeypatch.undo()

    # 2. Write failure + secondary close failure: primary write error is KEPT, never masked by close!
    opened_fds = []
    real_open = os.open
    real_close = os.close

    def track_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        if args and str(args[0]).endswith(".json"):
            opened_fds.append(fd)
        return fd

    def fail_write(fd, data):
        raise OSError(errno.ENOSPC, "primary disk full")

    def fail_close_ir(fd):
        if fd in opened_fds:
            real_close(fd)
            raise OSError(errno.EIO, "secondary close failure")
        return real_close(fd)

    monkeypatch.setattr(os, "open", track_open)
    monkeypatch.setattr(os, "write", fail_write)
    monkeypatch.setattr(os, "close", fail_close_ir)
    ir_dir_fd = real_open(tmp_path / "ir", os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(OSError, match="primary disk full"):
            v03_forecast._write_ir_exclusive(ir_dir_fd, f"{sha256(SECOND)}.json", SECOND)
    finally:
        real_close(ir_dir_fd)
    assert len(opened_fds) == 1
    with pytest.raises(OSError) as badf:
        os.fstat(opened_fds[0])
    assert badf.value.errno == errno.EBADF
    monkeypatch.undo()

    # 3. fsync failure releases fd and keeps primary fsync error (even when close also fails).
    opened_fds.clear()
    (tmp_path / "ir" / f"{sha256(SECOND)}.json").unlink()
    monkeypatch.setattr(os, "open", track_open)
    monkeypatch.setattr(os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("primary fsync err")))
    monkeypatch.setattr(os, "close", fail_close_ir)
    ir_dir_fd = real_open(tmp_path / "ir", os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(OSError, match="primary fsync err"):
            v03_forecast._write_ir_exclusive(ir_dir_fd, f"{sha256(SECOND)}.json", SECOND)
    finally:
        real_close(ir_dir_fd)
    assert len(opened_fds) == 1
    with pytest.raises(OSError) as badf2:
        os.fstat(opened_fds[0])
    assert badf2.value.errno == errno.EBADF
    monkeypatch.undo()

    # 4. Only close fails after write + fsync succeed -> PublicationInterrupted.
    opened_fds.clear()
    (tmp_path / "ir" / f"{sha256(SECOND)}.json").unlink()
    monkeypatch.setattr(os, "open", track_open)
    monkeypatch.setattr(os, "close", fail_close_ir)
    ir_dir_fd = real_open(tmp_path / "ir", os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(v03_artifacts.PublicationInterrupted):
            v03_forecast._write_ir_exclusive(ir_dir_fd, f"{sha256(SECOND)}.json", SECOND)
    finally:
        real_close(ir_dir_fd)
    monkeypatch.undo()

    # 5. IR read path uses read_regular (no os.fdopen) and releases fd on read error.
    opened_fds.clear()
    monkeypatch.setattr(os, "open", track_open)
    monkeypatch.setattr(
        os, "fdopen", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("os.fdopen forbidden"))
    )
    monkeypatch.setattr(
        os, "read", lambda fd, n: (_ for _ in ()).throw(OSError(errno.EIO, "read error"))
    )
    root_fd = real_open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(ValueError, match="could not be read"):
            v03_forecast._verify_ir_store_fd(root_fd, _index(FIRST, SECOND))
    finally:
        real_close(root_fd)
    assert len(opened_fds) == 1
    with pytest.raises(OSError) as badf3:
        os.fstat(opened_fds[0])
    assert badf3.value.errno == errno.EBADF


# --- Stage 2 / Part 1: formal forecast entry, DECISIONS-33, authority, deployment, cross-bindings ---


def test_forecast_cli_usage_system_exit_and_interrupt_codes():
    """CLI rejects unknown/missing args with exit 2; SystemExit -> exit 1; KeyboardInterrupt -> 130."""
    import subprocess
    import sys

    from validation import v03_forecast as entry
    from validation import v03_plan

    repo_root = str(v03_plan.REPO_ROOT)

    # Usage errors -> exit 2, fixed message, empty stdout.
    for argv in ([], ["--help"], ["--deployment", "/tmp/a", "--extra", "1"]):
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; from validation import v03_forecast as e; raise SystemExit(e.main(sys.argv[1:]))",
                *argv,
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": repo_root},
            check=False,
        )
        assert proc.returncode == 2, (argv, proc.returncode, proc.stderr)
        assert proc.stdout == ""
        assert proc.stderr == "Formal forecast failed: usage\n"

    # DECISIONS-33 item 3: SystemExit -> exit 1 + fixed error; KeyboardInterrupt -> exit 130.
    for exc_name, exc_arg, expected_code, expected_stderr, secret in (
        (
            "KeyboardInterrupt",
            "'secret-interrupt-payload'",
            130,
            "Formal forecast failed: interrupted\n",
            "secret-interrupt-payload",
        ),
        (
            "SystemExit",
            "'secret-exit-payload'",
            1,
            "Formal forecast failed: unexpected\n",
            "secret-exit-payload",
        ),
        ("SystemExit", "0", 1, "Formal forecast failed: unexpected\n", None),
        ("SystemExit", "23", 1, "Formal forecast failed: unexpected\n", None),
        ("SystemExit", "255", 1, "Formal forecast failed: unexpected\n", None),
        ("SystemExit", "-1", 1, "Formal forecast failed: unexpected\n", None),
        ("SystemExit", "256", 1, "Formal forecast failed: unexpected\n", None),
    ):
        program = (
            "from validation import v03_forecast as entry\n"
            f"def failing(*a, **k): raise {exc_name}({exc_arg})\n"
            "entry.run_formal_forecast = failing\n"
            "raise SystemExit(entry.main(['--deployment', 'fixture']))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", program],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": repo_root},
            check=False,
        )
        assert proc.returncode == expected_code, (exc_name, exc_arg, proc.returncode)
        assert proc.stdout == ""
        assert proc.stderr == expected_stderr
        if secret is not None:
            assert secret not in proc.stderr
        assert "Traceback" not in proc.stderr

    # _step converts SystemExit to fixed ForecastRuleError while propagating KeyboardInterrupt.
    cause = ValueError("internal cause")
    with pytest.raises(KeyboardInterrupt) as ki_info:

        def _raise_ki():
            raise KeyboardInterrupt("inner") from cause

        entry._step("authority", _raise_ki)
    assert ki_info.value.__cause__ is cause

    with pytest.raises(entry.ForecastRuleError, match="Formal forecast failed: authority"):
        entry._step("authority", lambda: (_ for _ in ()).throw(SystemExit(0)))


def test_forecast_fit_cross_bindings_unit():
    """SCHEMAS-v10 §9 (1541-1544) & §10 (2200-2201) three cross-bindings."""
    import copy

    from validation.v03_artifacts import canonical_json
    from validation.v03_forecast import verify_forecast_fit_cross_bindings
    from validation.v03_toolchain import PUBLIC_ENVIRONMENT

    interp_sha = "1" * 64
    numpy_sha = "2" * 64
    git_sha = "3" * 64

    pred_exp = {
        "status": "prediction_toolchain_expected",
        "core": {"dirty": False, "result_class": "formal"},
        "git": {"executable": "/usr/bin/git", "sha256": git_sha},
        "python": {"implementation": "cpython", "version": "3.12.3"},
        "startup_flags": {"isolated": True, "no_site": True, "dont_write_bytecode": True},
        "wheels": [
            {"distribution": "numpy", "version": "2.5.5", "sha256": numpy_sha},
            {"distribution": "triton", "version": "3.9.0", "sha256": "4" * 64},
        ],
        "assemblers": [],
        "native_files": [{"role": "interpreter", "sha256": interp_sha}],
        "environment": dict(PUBLIC_ENVIRONMENT),
    }
    fit_doc = {
        "python": {
            "implementation": "cpython",
            "version": "3.12.3",
            "executable_sha256": interp_sha,
        },
        "git": {"executable": "/usr/bin/git", "sha256": git_sha},
        "numpy": {"version": "2.5.5", "wheel_sha256": numpy_sha},
        "libraries": {"libm": "5" * 64},
        "openblas_version": "0.3.29",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
        "dependency_wheels": [],
    }
    fit_raw = canonical_json(fit_doc)
    fit_sha = sha256(fit_raw)

    # Positive: all three cross-bindings match.
    assert verify_forecast_fit_cross_bindings(pred_exp, fit_raw, fit_sha) == fit_doc

    # Negative: wrong expected fit expectation digest.
    with pytest.raises(ValueError, match="differs from matrix authority"):
        verify_forecast_fit_cross_bindings(pred_exp, fit_raw, "f" * 64)

    # Negative 1 (§9): interpreter SHA mismatch.
    bad_interp = copy.deepcopy(fit_doc)
    bad_interp["python"]["executable_sha256"] = "a" * 64
    raw = canonical_json(bad_interp)
    with pytest.raises(ValueError, match="interpreter SHA differs"):
        verify_forecast_fit_cross_bindings(pred_exp, raw, sha256(raw))

    # Negative 2 (§9): NumPy archive SHA mismatch, and missing numpy wheel in prediction expectation.
    bad_numpy = copy.deepcopy(fit_doc)
    bad_numpy["numpy"]["wheel_sha256"] = "b" * 64
    raw = canonical_json(bad_numpy)
    with pytest.raises(ValueError, match="NumPy archive SHA differs"):
        verify_forecast_fit_cross_bindings(pred_exp, raw, sha256(raw))

    no_numpy_pred = copy.deepcopy(pred_exp)
    no_numpy_pred["wheels"] = [
        row for row in no_numpy_pred["wheels"] if row["distribution"] != "numpy"
    ]
    with pytest.raises(ValueError, match="NumPy archive SHA differs"):
        verify_forecast_fit_cross_bindings(no_numpy_pred, fit_raw, fit_sha)

    # Negative 3 (§10): Git SHA mismatch.
    bad_git = copy.deepcopy(fit_doc)
    bad_git["git"]["sha256"] = "c" * 64
    raw = canonical_json(bad_git)
    with pytest.raises(ValueError, match="Git pin differs"):
        verify_forecast_fit_cross_bindings(pred_exp, raw, sha256(raw))


_SYNTHETIC_FORECAST_CORE_PY = """\
import json
from pathlib import Path


def build_info():
    return json.loads(Path(__file__).with_name("_core_build.json").read_text(encoding="utf-8"))


def predict(ir_text, profile_text, *, l2_state="warm", draws=200, seed=0):
    ir = json.loads(ir_text)
    profile = json.loads(profile_text)
    launch = float(profile["measured"]["overhead"]["launch_overhead_us"]["value"])
    ops = ir["body"]["pipeline_loop"]["ops"]
    operand_bytes = float(ops[0]["bytes_per_cta"])
    cache_add = 0.0 if l2_state == "warm" else 5.0
    nominal = 10.0 + launch + operand_bytes + cache_add
    draw_map = {str(i): nominal + 0.01 * i for i in range(draws + 1)}
    return {"status": "ok", "time_ns": nominal, "draws": draw_map, "build": build_info()}
"""

_SYNTHETIC_NUMPY_PY = """\
__version__ = "2.5.5"
float64 = float


class ndarray:
    def __init__(self, values):
        self._values = [float(v) for v in values]

    def __sub__(self, other):
        rhs = other._values if isinstance(other, ndarray) else [float(v) for v in other]
        return ndarray([a - b for a, b in zip(self._values, rhs, strict=True)])

    def __rsub__(self, other):
        lhs = other._values if isinstance(other, ndarray) else [float(v) for v in other]
        return ndarray([a - b for a, b in zip(lhs, self._values, strict=True)])

    def __truediv__(self, other):
        rhs = other._values if isinstance(other, ndarray) else [float(v) for v in other]
        return ndarray([a / b for a, b in zip(self._values, rhs, strict=True)])

    def __matmul__(self, other):
        rhs = other._values if isinstance(other, ndarray) else [float(v) for v in other]
        return sum(a * b for a, b in zip(self._values, rhs, strict=True))

    def tolist(self):
        return list(self._values)


def asarray(values, dtype=float):
    return ndarray([dtype(v) for v in values])


def array(values, dtype=float):
    return asarray(values, dtype=dtype)
"""

_SYNTHETIC_TRITON_GEMM_PY = """\
import json
from pathlib import Path


def _synthetic_ir(target_arch, frontend, operand_kind, *, num_warps, num_stages):
    return {
        "metadata": {
            "config": {"num_warps": num_warps, "num_stages": num_stages},
            "frontend": frontend,
            "target_vendor": "nvidia",
            "target_arch": target_arch,
            "toolchain": {
                "artifact_hash_version": "2",
                "ptx_sha256": "a" * 64,
                "ttgir_sha256": "b" * 64,
                "compiler": "triton",
                "compiler_version": "3.9.0",
                "assembler": "ptxas",
                "assembler_version": "13.0",
                "target_sm_compiled": target_arch,
                "enable_fp_fusion": True,
            },
        },
        "launch": {
            "grid": [1, 1, 1],
            "dynamic_smem_bytes": 0,
            "num_warps": num_warps,
            "num_stages": num_stages,
        },
        "resources": {"registers_per_thread": 32, "static_smem_bytes": 64},
        "body": {
            "prologue": {"ops": []},
            "epilogue": {"ops": []},
            "pipeline_loop": {
                "ops": [
                    {
                        "kind": "smem_load",
                        "op_id": operand_kind,
                        "bytes_per_cta": 96,
                        "ptx_ldmatrix_bytes_per_cta": 64,
                        "ttgir_tile_bytes_per_cta": 16,
                    },
                    {"kind": "mma", "inst_mnk": [16, 8, 16], "count": 4},
                ]
            },
        },
    }


_HOOK_TRIGGERED = set()


def _maybe_trigger_hook(config):
    hook_file = Path(__file__).parent.parent / "_synth_hook.json"
    if not hook_file.is_file():
        return
    hook = json.loads(hook_file.read_text(encoding="utf-8"))
    if hook.get("mutate_file") and "mutate_file" not in _HOOK_TRIGGERED:
        _HOOK_TRIGGERED.add("mutate_file")
        target = Path(hook["mutate_file"])
        target.write_bytes(target.read_bytes() + b"\\n# mutated-mid-run\\n")
    if hook.get("mkdir_path") and "mkdir_path" not in _HOOK_TRIGGERED:
        _HOOK_TRIGGERED.add("mkdir_path")
        Path(hook["mkdir_path"]).mkdir(exist_ok=True)
    errors = hook.get("errors_by_bm", {})
    key = str(config.get("BM"))
    if key in errors:
        kind, message = errors[key]
        import triton
        from triton.runtime.errors import OutOfResources, PTXASError

        mapping = {
            "CompilationError": triton.CompilationError,
            "PTXASError": PTXASError,
            "ValueError": ValueError,
            "RuntimeError": RuntimeError,
            "FileNotFoundError": FileNotFoundError,
            "OSError": OSError,
            "OutOfResources": OutOfResources,
        }
        raise mapping[kind](message)


def extract_gemm_kernel_ir(
    _kernel, *, M, N, K, config, target_arch, call_args=None, use_cache=False
):
    _maybe_trigger_hook(config)
    return _synthetic_ir(
        target_arch,
        "triton",
        "smem_load_AB",
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
    )


def extract_gemm_kernel_ir_batch(*args, **kwargs):
    raise NotImplementedError
"""

_SYNTHETIC_TRITON_ATTN_PY = """\
from virtualgpu.frontend.triton_gemm import _synthetic_ir


def extract_attention_kernel_ir(
    _kernel,
    batch,
    hq,
    seq,
    dim,
    config,
    target_arch,
    *,
    H_kv=None,
    causal=False,
    call_args=None,
    use_cache=False,
):
    return _synthetic_ir(
        target_arch,
        "triton-aot",
        "smem_load_QKV",
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
    )
"""


def _synthetic_profile(name, arch):
    return {
        "identity": {"name": name, "arch": arch},
        "provenance": {"profile_revision": "synthetic-rev"},
        "specs": {
            "sm_count": 48,
            "warp_size": 32,
            "max_blocks_per_sm": 16,
            "max_threads_per_sm": 1536,
            "max_warps_per_sm": 48,
            "register_alloc_granularity": "warp",
            "register_alloc_unit_regs": 256,
            "registers_per_sm": 65536,
            "reserved_shared_mem_per_cta_bytes": 1024,
            "shared_mem_alloc_granularity_bytes": 128,
            "shared_mem_per_sm_bytes": 102400,
            "l2_size_bytes": 33554432,
        },
        "measured": {
            "compute": {
                "mma_tflops_per_sm_by_warps": {
                    "mma.sync:f16:f16:f32:16x8x16": [{"warps": 4, "tflops_per_sm": {"value": 2.0}}]
                }
            },
            "memory": {
                "dram_bw_read_gbps": {"value": 500.0},
                "l2_bw_read_gbps": {"value": 2000.0},
            },
            "overhead": {
                "launch_overhead_us": {"value": 4.0},
                "host_launch_overhead_us": {"value": 3.0},
                "per_cta_launch_latency_ns": {"value": 2.0},
            },
        },
    }


def _synthetic_captured_ir(target_arch, family):
    frontend = "triton" if family == "gemm" else "triton-aot"
    operand_kind = "smem_load_AB" if family == "gemm" else "smem_load_QKV"
    return {
        "status": "fits_profile",
        "metadata": {
            "config": {"num_warps": 4, "num_stages": 2},
            "frontend": frontend,
            "target_vendor": "nvidia",
            "target_arch": target_arch,
            "toolchain": {
                "artifact_hash_version": "2",
                "ptx_sha256": "a" * 64,
                "ttgir_sha256": "b" * 64,
                "compiler": "triton",
                "compiler_version": "3.9.0",
                "assembler": "ptxas",
                "assembler_version": "13.0",
                "target_sm_compiled": target_arch,
                "enable_fp_fusion": True,
            },
        },
        "launch": {
            "grid": [1, 1, 1],
            "dynamic_smem_bytes": 0,
            "num_warps": 4,
            "num_stages": 2,
        },
        "resources": {"registers_per_thread": 32, "static_smem_bytes": 64},
        "body": {
            "prologue": {"ops": []},
            "epilogue": {"ops": []},
            "pipeline_loop": {
                "ops": [
                    {
                        "kind": "smem_load",
                        "op_id": operand_kind,
                        "bytes_per_cta": 96,
                        "ptx_ldmatrix_bytes_per_cta": 64,
                        "ttgir_tile_bytes_per_cta": 16,
                    },
                    {"kind": "mma", "inst_mnk": [16, 8, 16], "count": 4},
                ]
            },
        },
    }


def _git_cmd(cwd, *args):
    import subprocess

    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(cwd),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "Synthetic",
        "GIT_AUTHOR_EMAIL": "synthetic@example.invalid",
        "GIT_COMMITTER_NAME": "Synthetic",
        "GIT_COMMITTER_EMAIL": "synthetic@example.invalid",
        "GIT_AUTHOR_DATE": "2026-12-04T10:00:00+00:00",
        "GIT_COMMITTER_DATE": "2026-12-04T10:00:00+00:00",
    }
    return subprocess.check_output(["/usr/bin/git", *args], cwd=cwd, env=env)


def _make_wheel(archive_path, root_dir, distribution, version, files, *, wheel_tag="py3-none-any"):
    import base64
    import csv
    import hashlib
    import io
    import stat
    from zipfile import ZipFile, ZipInfo

    all_files = dict(files)
    all_files[f"{distribution}-{version}.dist-info/METADATA"] = (
        f"Name: {distribution}\nVersion: {version}\n".encode(),
        False,
    )
    all_files[f"{distribution}-{version}.dist-info/WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: synth\nRoot-Is-Purelib: true\nTag: {wheel_tag}\n".encode(),
        False,
    )
    record_name = f"{distribution}-{version}.dist-info/RECORD"
    rows = io.StringIO()
    writer = csv.writer(rows)
    for name, (raw, _exec_bit) in sorted(all_files.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
        writer.writerow((name, f"sha256={digest}", len(raw)))
    writer.writerow((record_name, "", ""))
    all_files[record_name] = (rows.getvalue().encode(), False)

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path, "w") as handle:
        for name, (raw, exec_bit) in sorted(all_files.items()):
            dest = root_dir / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            mode = 0o755 if exec_bit else 0o644
            dest.chmod(mode)
            info = ZipInfo(name)
            info.external_attr = (stat.S_IFREG | mode) << 16
            handle.writestr(info, raw)
    return sha256(archive_path.read_bytes())


def _probe_python_runtime(interpreter):
    import json
    import subprocess

    code = (
        "import json, platform, sys, sysconfig; "
        "s=sysconfig.get_path('stdlib'); p=sysconfig.get_path('platstdlib'); "
        "r=[]; [r.append(x) for x in (s, p, p + '/lib-dynload') if x not in r]; "
        "print(json.dumps({"
        "'implementation': platform.python_implementation().lower(), "
        "'version': platform.python_version(), "
        "'default_sys_path': list(sys.path), "
        "'stdlib': r}))"
    )
    return json.loads(
        subprocess.check_output(
            [interpreter, "-I", "-S", "-B", "-c", code],
            env={"PATH": "/usr/bin:/bin"},
        )
    )


def _synthetic_stage2_families(passed=True):
    from validation.v03_fits import STAGE2_FAMILY_ROWS, STAGE2_FEATURE_WIDTH

    diff = {
        "official": "1.0",
        "reference": "1.0",
        "absolute": "0",
        "relative": "0",
        "normalized": "0",
    }
    out = {}
    for family in ("gemm", "attention"):
        n_rows = STAGE2_FAMILY_ROWS[family]
        width = STAGE2_FEATURE_WIDTH[family]
        out[family] = {
            "class_a": {"pass": passed, "checked_rows": n_rows, "failures": []},
            "class_b": {
                "pass": passed,
                "checked_rows": n_rows,
                "failures": [],
                "maxima": {
                    "a": "0.0000001",
                    "b": "0.0000001",
                    "c": "0.0000001",
                    "d": "0.0000001",
                    "e": "0.0000001",
                },
                "e_worst_row": {
                    "source": "gb10-v02",
                    "case_id": "case-0",
                    "config_id": "cfg-0",
                    "cache": "warm",
                },
                "diagnostics": {
                    "center": [dict(diff) for _ in range(width)],
                    "scale": [dict(diff) for _ in range(width)],
                    "intercept": dict(diff),
                    "weights": [dict(diff) for _ in range(width)],
                    "kappa_inf": "12.5",
                    "residual_l2_approx": "0.00000001",
                },
            },
        }
    return out


@pytest.fixture(name="_build_formal_forecast_env")
def formal_forecast_env(v03_final_checkout):
    return partial(_prepare_formal_forecast_env, source_root=v03_final_checkout)


def _prepare_formal_forecast_env(
    base,
    *,
    source_root,
    expectation_mutator=None,
    fit_expectation_mutator=None,
    toolchain_mutator=None,
    aot_audit_mutator=None,
    stage2_status="PASS",
    core_wheel_extra_py=None,
    extra_gemm_configs=None,
    synth_hook=None,
    triton_import_extra_code="",
    triton_compiler_override=None,
    numpy_root_rel="wheels/numpy-root",
    triton_root_rel="wheels/triton-root",
    core_root_rel="wheels/core-root",
):
    """Create a complete synthetic ordinary Git clone, approvals, wheels, and forecast deployment."""
    import base64
    import json
    from pathlib import Path

    from validation import v03_approvals, v03_fits
    from validation.v03_artifacts import canonical_json
    from validation.v03_ldmatrix import canonical_ir
    from validation.v03_toolchain import PUBLIC_ENVIRONMENT

    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    interpreter = "/usr/bin/python3.12"
    if not Path(interpreter).is_file() or Path(interpreter).is_symlink():
        interpreter = os.path.realpath(os.sys.executable)
    rt = _probe_python_runtime(interpreter)
    interp_sha = sha256(Path(interpreter).read_bytes())
    git_sha = sha256(Path("/usr/bin/git").read_bytes())

    origin = base / "origin.git"
    work = base / "work"
    origin.mkdir()
    work.mkdir()
    _git_cmd(origin, "init", "--bare", "--initial-branch=main")
    _git_cmd(work, "init", "--initial-branch=main")
    origin_url = f"file://{origin}"
    _git_cmd(work, "remote", "add", "origin", origin_url)

    def write_rel(rel, raw):
        dest = work / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)

    # 1. Registrations + synthetic v0.2 tag.
    scope_bytes = b"# synthetic scope amendment\n"
    exec_bytes = b"# synthetic execution amendment\n"
    write_rel("validation/v03-training-profile-amendment.md", scope_bytes)
    write_rel("validation/v03-training-execution-amendment.md", exec_bytes)
    _git_cmd(work, "add", ".")
    _git_cmd(work, "commit", "-m", "Add synthetic registrations")
    reg_commit = _git_cmd(work, "rev-parse", "HEAD").decode().strip()

    # 2. Manifest release + inputs + profiles + synthetic AOT case files.
    gb10_profile_raw = canonical_ir(_synthetic_profile("gb10-synth", "sm_121"))
    rtx_profile_raw = canonical_ir(_synthetic_profile("rtx4070-synth", "sm_89"))
    gb10_profile_sha = sha256(gb10_profile_raw)
    rtx_profile_sha = sha256(rtx_profile_raw)
    history_raw = canonical_ir({"records": []})
    aot_dir = base / "aot_in"
    aot_dir.mkdir(parents=True, exist_ok=True)
    aot_case_files = {}
    aot_cohorts = {}
    gemm_devices = {}
    attn_devices = {}
    gemm_configs = [
        {
            "config_id": "cfg_ok",
            "tile": [64, 64, 32],
            "group_m": 1,
            "num_warps": 4,
            "num_stages": 2,
        },
        {
            "config_id": "cfg_compile_fail",
            "tile": [64, 64, 32],
            "group_m": 1,
            "num_warps": 4,
            "num_stages": 2,
        },
        {
            "config_id": "cfg_over_limit",
            "tile": [64, 64, 32],
            "group_m": 1,
            "num_warps": 4,
            "num_stages": 2,
        },
    ]
    if extra_gemm_configs:
        gemm_configs.extend(extra_gemm_configs)
    attn_configs = [
        {
            "config_id": "cfg_ok",
            "block_m": 64,
            "block_n": 64,
            "num_warps": 4,
            "num_stages": 2,
        },
        {
            "config_id": "cfg_compile_fail",
            "block_m": 64,
            "block_n": 64,
            "num_warps": 4,
            "num_stages": 2,
        },
        {
            "config_id": "cfg_over_limit",
            "block_m": 64,
            "block_n": 64,
            "num_warps": 4,
            "num_stages": 2,
        },
    ]
    targets = {"gb10": "sm_121", "rtx4070": "sm_89"}
    for device, arch in targets.items():
        for family in ("gemm", "attention"):
            cohort = f"{device}-{family}"
            case_id = f"{cohort}-case0"
            aot_name = f"{case_id}.json"
            cfgs = gemm_configs if family == "gemm" else attn_configs
            aot_records = {
                "cfg_ok": _synthetic_captured_ir(arch, family),
                "cfg_compile_fail": {"status": "compile_failed", "reason": "capture-compile-err"},
                "cfg_over_limit": {
                    "status": "resource_exceeded",
                    "exceeded": ["registers_per_thread"],
                },
            }
            for extra_cfg in cfgs:
                if extra_cfg["config_id"] not in aot_records:
                    aot_records[extra_cfg["config_id"]] = _synthetic_captured_ir(arch, family)
            aot_payload = canonical_ir(aot_records)
            aot_path = aot_dir / aot_name
            aot_path.write_bytes(aot_payload)
            aot_case_files[cohort] = aot_path
            aot_cohorts[cohort] = {
                "cases": {
                    case_id: {
                        "aot_file": aot_name,
                        "aot_sha256": sha256(aot_payload),
                    }
                }
            }
            if family == "gemm":
                gemm_devices[device] = {
                    "cases": [
                        {
                            "case_id": case_id,
                            "shape": [128, 128, 64],
                            "config_ids": [c["config_id"] for c in cfgs],
                        }
                    ]
                }
            else:
                attn_devices[device] = {
                    "cases": [
                        {
                            "case_id": case_id,
                            "batch": 1,
                            "query_heads": 2,
                            "kv_heads": 2,
                            "seq_len": 128,
                            "head_dim": 64,
                            "causal": False,
                            "config_ids": [c["config_id"] for c in cfgs],
                        }
                    ]
                }
    gemm_raw = canonical_ir({"devices": gemm_devices, "configs": gemm_configs})
    attn_raw = canonical_ir({"devices": attn_devices, "configs": attn_configs})
    aot_doc = {
        "history_sha256": sha256(history_raw),
        "manifests": {"gemm": sha256(gemm_raw), "attention": sha256(attn_raw)},
        "cohorts": aot_cohorts,
    }
    if aot_audit_mutator is not None:
        aot_audit_mutator(aot_doc)
    aot_raw = canonical_ir(aot_doc)
    release_doc = {
        "status": "released",
        "timestamp_utc": "2026-12-01T10:00:00+00:00",
        "code_commit": reg_commit,
        "inputs": {
            "history": sha256(history_raw),
            "aot": sha256(aot_raw),
            "gemm": sha256(gemm_raw),
            "attention": sha256(attn_raw),
        },
        "capture_profiles": {"gb10": {}, "rtx4070": {}},
    }
    release_raw = canonical_ir(release_doc)
    write_rel("profiles/gb10-0.23.0.json", gb10_profile_raw)
    write_rel("validation/v03-prediction-profiles/rtx4070-carry-over.json", rtx_profile_raw)
    write_rel("validation/v03-holdout-history.json", history_raw)
    write_rel("validation/v03-gemm-holdout.json", gemm_raw)
    write_rel("validation/v03-attention-holdout.json", attn_raw)
    write_rel("validation/v03-holdout-aot-audit.json", aot_raw)
    write_rel("validation/v03-manifest-release.json", release_raw)
    _git_cmd(work, "add", ".")
    _git_cmd(work, "commit", "-m", "Add manifest release and inputs")

    # 3. Reviewed code commit (using archived sources and synthetic authority pins).
    from validation.v03_score_code import SCORE_CODE

    for rel in sorted(set(SCORE_CODE)):
        src_path = source_root / rel
        if not src_path.is_file():
            continue
        raw = src_path.read_bytes()
        if rel == "validation/v03_approvals.py":
            text = raw.decode("utf-8")
            text = text.replace(
                'ORIGIN_URL = "https://github.com/VirtualGPU/VirtualGPU.git"',
                f'ORIGIN_URL = "{origin_url}"',
            )
            old_reg_block = text[text.index("REGISTRATIONS = {") : text.index("PROFILES = {")]
            new_reg_block = (
                "REGISTRATIONS = {\n"
                '    "scope": {\n'
                f'        "commit": "{reg_commit}",\n'
                '        "path": "validation/v03-training-profile-amendment.md",\n'
                f'        "sha256": "{sha256(scope_bytes)}",\n'
                "    },\n"
                '    "execution": {\n'
                f'        "commit": "{reg_commit}",\n'
                '        "path": "validation/v03-training-execution-amendment.md",\n'
                f'        "sha256": "{sha256(exec_bytes)}",\n'
                "    },\n"
                "}\n"
            )
            text = text.replace(old_reg_block, new_reg_block, 1)
            old_prof_block = text[text.index("PROFILES = {") : text.index("_INTERNAL = object()")]
            new_prof_block = (
                "PROFILES = {\n"
                '    "gb10": {\n'
                '        "path": "profiles/gb10-0.23.0.json",\n'
                f'        "sha256": "{gb10_profile_sha}",\n'
                "    },\n"
                '    "rtx4070": {\n'
                '        "path": "validation/v03-prediction-profiles/rtx4070-carry-over.json",\n'
                f'        "sha256": "{rtx_profile_sha}",\n'
                "    },\n"
                "}\n"
            )
            text = text.replace(old_prof_block, new_prof_block, 1)
            raw = text.encode("utf-8")
        write_rel(rel, raw)
    write_rel("python/virtualgpu/_core.py", _SYNTHETIC_FORECAST_CORE_PY.encode("utf-8"))
    write_rel(
        "python/virtualgpu/frontend/triton_gemm.py", _SYNTHETIC_TRITON_GEMM_PY.encode("utf-8")
    )
    write_rel(
        "python/virtualgpu/frontend/triton_attention.py", _SYNTHETIC_TRITON_ATTN_PY.encode("utf-8")
    )
    _git_cmd(work, "add", ".")
    _git_cmd(work, "commit", "-m", "Freeze reviewed forecast code")
    score_code_commit = _git_cmd(work, "rev-parse", "HEAD").decode().strip()

    # 4. Score approval commit.
    score_approval_doc = {
        "status": "score_approved",
        "timestamp_utc": "2026-12-01T10:05:00+00:00",
        "release_sha256": sha256(release_raw),
        "score_code_commit": score_code_commit,
        "control_ids": ["ldmatrix"],
        "profiles": {
            "gb10": {"path": "profiles/gb10-0.23.0.json", "sha256": gb10_profile_sha},
            "rtx4070": {
                "path": "validation/v03-prediction-profiles/rtx4070-carry-over.json",
                "sha256": rtx_profile_sha,
            },
        },
    }
    score_approval_raw = canonical_ir(score_approval_doc)
    write_rel("validation/v03-score-approval-attempt-2.json", score_approval_raw)
    _git_cmd(work, "add", "validation/v03-score-approval-attempt-2.json")
    _git_cmd(work, "commit", "-m", "Add score approval")

    # 5. Build synthetic third-party wheels (cuda-bindings, jsonschema, numpy, pynvml, torch, triton).
    wheels_dir = base / "wheels"
    cuda_archive = wheels_dir / "cuda_bindings-12.8.0.whl"
    cuda_root = base / "wheels/cuda-root"
    cuda_sha = _make_wheel(
        cuda_archive,
        cuda_root,
        "cuda-bindings",
        "12.8.0",
        {
            "cuda/__init__.py": (b"", False),
            "cuda/bindings/__init__.py": (b"", False),
            "cuda/bindings/driver.py": (b"pass\n", False),
        },
    )

    js_archive = wheels_dir / "jsonschema-4.26.0.whl"
    js_root = base / "wheels/jsonschema-root"
    js_sha = _make_wheel(
        js_archive,
        js_root,
        "jsonschema",
        "4.26.0",
        {"jsonschema/__init__.py": (b"class Draft202012Validator:\n    pass\n", False)},
    )

    numpy_archive = wheels_dir / "numpy-2.5.5.whl"
    numpy_root = base / numpy_root_rel
    numpy_sha = _make_wheel(
        numpy_archive,
        numpy_root,
        "numpy",
        "2.5.5",
        {"numpy/__init__.py": (_SYNTHETIC_NUMPY_PY.encode("utf-8"), False)},
    )

    pynvml_archive = wheels_dir / "pynvml-12.0.0.whl"
    pynvml_root = base / "wheels/pynvml-root"
    pynvml_sha = _make_wheel(
        pynvml_archive,
        pynvml_root,
        "pynvml",
        "12.0.0",
        {"pynvml/__init__.py": (b"pass\n", False)},
    )

    torch_archive = wheels_dir / "torch-2.6.0.whl"
    torch_root = base / "wheels/torch-root"
    torch_sha = _make_wheel(
        torch_archive,
        torch_root,
        "torch",
        "2.6.0",
        {"torch/__init__.py": (b"__version__ = '2.6.0'\n", False)},
    )

    ptxas_sm89_raw = b"#!/bin/sh\nprintf 'E' >&2\nprintf 'O'\nprintf 'F' >&2\n"
    ptxas_sm121_raw = b"#!/bin/sh\nprintf 'B' >&2\nprintf 'L'\nprintf 'K' >&2\n"
    triton_archive = wheels_dir / "triton-3.9.0.whl"
    triton_root = base / triton_root_rel
    triton_knobs_py = (
        b"import os\n"
        b"import subprocess\n"
        b"from pathlib import Path\n\n"
        b"class NvidiaTool:\n"
        b"    def __init__(self, path, version):\n"
        b"        self.path = path\n"
        b"        self.version = version\n\n"
        b"class env_nvidia_tool:\n"
        b"    def __init__(self, basename, env_key):\n"
        b"        self._basename = basename\n"
        b"        self._env_key = env_key\n"
        b"        self._cached = None\n"
        b"    def __get__(self, obj, objclass=None):\n"
        b"        if obj is None:\n"
        b"            return self\n"
        b"        override = getattr(obj, '_override_' + self._env_key, None) or os.environ.get(self._env_key)\n"
        b"        if override:\n"
        b"            out = subprocess.check_output([override, '--version'], stderr=subprocess.STDOUT)\n"
        b"            return NvidiaTool(override, out.decode('utf-8', errors='replace'))\n"
        b"        if self._cached is None:\n"
        b"            bin_dir = Path(__file__).parent / 'backends' / 'nvidia' / 'bin'\n"
        b"            path = str(bin_dir / self._basename)\n"
        b"            out = subprocess.check_output([path, '--version'], stderr=subprocess.STDOUT)\n"
        b"            self._cached = NvidiaTool(path, out.decode('utf-8', errors='replace'))\n"
        b"        return self._cached\n\n"
        b"class _NvidiaKnobs:\n"
        b"    ptxas = env_nvidia_tool('ptxas', 'TRITON_PTXAS_PATH')\n"
        b"    ptxas_blackwell = env_nvidia_tool('ptxas-blackwell', 'TRITON_PTXAS_BLACKWELL_PATH')\n\n"
        b"nvidia = _NvidiaKnobs()\n"
    )
    triton_compiler_py = (
        triton_compiler_override
        if triton_compiler_override is not None
        else (
            "from triton import knobs\n\n"
            "def get_ptxas(arch: int = 89):\n"
            "    if arch < 90:\n"
            "        return knobs.nvidia.ptxas\n"
            "    return knobs.nvidia.ptxas_blackwell\n"
        )
    ).encode("utf-8")
    triton_init_py = (
        "__version__ = '3.9.0'\n"
        "from . import knobs\n"
        "class CompilationError(Exception):\n    pass\n"
        "def jit(fn=None, **kw):\n    return fn if fn is not None else (lambda f: f)\n"
        "def cdiv(x, y):\n    return (x + y - 1) // y\n" + triton_import_extra_code
    ).encode("utf-8")
    triton_sha = _make_wheel(
        triton_archive,
        triton_root,
        "triton",
        "3.9.0",
        {
            "triton/__init__.py": (triton_init_py, False),
            "triton/knobs.py": (triton_knobs_py, False),
            "triton/language/__init__.py": (b"constexpr = object\n", False),
            "triton/runtime/__init__.py": (b"", False),
            "triton/runtime/errors.py": (
                b"class PTXASError(Exception):\n    pass\n"
                b"class OutOfResources(Exception):\n    pass\n",
                False,
            ),
            "triton/backends/__init__.py": (b"", False),
            "triton/backends/nvidia/__init__.py": (b"", False),
            "triton/backends/nvidia/compiler.py": (triton_compiler_py, False),
            "triton/backends/nvidia/bin/ptxas": (ptxas_sm89_raw, True),
            "triton/backends/nvidia/bin/ptxas-blackwell": (ptxas_sm121_raw, True),
        },
    )
    ptxas_sm89_path = triton_root / "triton/backends/nvidia/bin/ptxas"
    ptxas_sm121_path = triton_root / "triton/backends/nvidia/bin/ptxas-blackwell"

    # 6. Tagged prediction toolchain expectation + fit environment expectation (with 3 cross-bindings).
    expectation_doc = {
        "status": "prediction_toolchain_expected",
        "core": {"dirty": False, "result_class": "formal"},
        "git": {"executable": "/usr/bin/git", "sha256": git_sha},
        "python": {"implementation": rt["implementation"], "version": rt["version"]},
        "startup_flags": {"isolated": True, "no_site": True, "dont_write_bytecode": True},
        "wheels": [
            {"distribution": "cuda-bindings", "version": "12.8.0", "sha256": cuda_sha},
            {"distribution": "jsonschema", "version": "4.26.0", "sha256": js_sha},
            {"distribution": "numpy", "version": "2.5.5", "sha256": numpy_sha},
            {"distribution": "pynvml", "version": "12.0.0", "sha256": pynvml_sha},
            {"distribution": "torch", "version": "2.6.0", "sha256": torch_sha},
            {"distribution": "triton", "version": "3.9.0", "sha256": triton_sha},
        ],
        "assemblers": [
            {
                "target": "sm_121",
                "basename": "ptxas-blackwell",
                "sha256": sha256(ptxas_sm121_raw),
                "version_output_sha256": sha256(b"BLK"),
            },
            {
                "target": "sm_89",
                "basename": "ptxas",
                "sha256": sha256(ptxas_sm89_raw),
                "version_output_sha256": sha256(b"EOF"),
            },
        ],
        "native_files": [{"role": "interpreter", "sha256": interp_sha}],
        "environment": dict(PUBLIC_ENVIRONMENT),
    }
    if expectation_mutator is not None:
        expectation_mutator(expectation_doc)
    expectation_raw = canonical_json(expectation_doc)

    fit_env_doc = {
        "python": {
            "implementation": rt["implementation"],
            "version": rt["version"],
            "executable_sha256": interp_sha,
        },
        "git": {"executable": "/usr/bin/git", "sha256": git_sha},
        "numpy": {"version": "2.5.5", "wheel_sha256": numpy_sha},
        "libraries": {
            "libm": "2" * 64,
            "numpy_core": {
                "distribution": "numpy",
                "member": "numpy/_core/_multiarray_umath.so",
                "sha256": "3" * 64,
            },
            "numpy_linalg": {
                "distribution": "numpy",
                "member": "numpy/linalg/_umath_linalg.so",
                "sha256": "4" * 64,
            },
            "openblas": {
                "distribution": "numpy",
                "member": "numpy.libs/libscipy_openblas64_-synth.so",
                "sha256": "5" * 64,
            },
        },
        "openblas_version": "0.3.29",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
        "dependency_wheels": [],
    }
    if fit_expectation_mutator is not None:
        fit_expectation_mutator(fit_env_doc)
    fit_env_raw = canonical_json(fit_env_doc)

    write_rel("validation/v03-prediction-toolchain.json", expectation_raw)
    write_rel("validation/v03-fit-environment.json", fit_env_raw)
    _git_cmd(
        work,
        "add",
        "validation/v03-prediction-toolchain.json",
        "validation/v03-fit-environment.json",
    )
    _git_cmd(work, "commit", "-m", "Add tagged expectations")
    tag_revision = _git_cmd(work, "rev-parse", "HEAD").decode().strip()
    _git_cmd(work, "tag", "-a", "v0.3-final-2", "-m", "Synthetic v0.3-final-2 tag")
    tag_object = _git_cmd(work, "rev-parse", "refs/tags/v0.3-final-2").decode().strip()

    # 7. Build synthetic core wheel with python/virtualgpu/*.py matching the tag + synthetic _core.py.
    core_files = {}
    for rel in sorted(SCORE_CODE):
        if rel.startswith("python/virtualgpu/") and rel.endswith(".py"):
            member = rel.removeprefix("python/")
            core_files[member] = ((work / rel).read_bytes(), False)
    core_files["virtualgpu/_core.py"] = (_SYNTHETIC_FORECAST_CORE_PY.encode("utf-8"), False)
    core_files["virtualgpu/_core_build.json"] = (
        canonical_json({"commit": tag_revision, "dirty": False, "result_class": "formal"}),
        False,
    )
    if synth_hook is not None:
        core_files["virtualgpu/_synth_hook.json"] = (canonical_json(synth_hook), False)
    if core_wheel_extra_py is not None:
        for member, raw in core_wheel_extra_py.items():
            core_files[member] = (raw, False)
    core_archive = wheels_dir / "virtualgpu-0.3.0.whl"
    core_root = base / core_root_rel
    core_wheel_sha = _make_wheel(core_archive, core_root, "virtualgpu", "0.3.0", core_files)

    # 8. Provision public output root, private evidence root, and private temp dirs.
    out_dir = base / "public_out"
    ev_dir = base / "private_ev"
    out_dir.mkdir()
    ev_dir.mkdir()
    out_root_id = v03_approvals.provision_root(str(out_dir), "public_output")
    ev_root_id = v03_approvals.provision_root(str(ev_dir), "private_evidence")

    private_env = {"PATH": "/usr/bin:/bin"}
    for key in ("HOME", "TMPDIR", "TRITON_CACHE_DIR"):
        d = base / f"env_{key.lower()}"
        d.mkdir(mode=0o700)
        private_env[key] = str(d)

    # 9. Assemble forecast deployment (checkout will be at base / "checkout").
    checkout_dir = base / "checkout"
    reviewed_sources = sorted(
        (
            {
                "module": rel.removesuffix(".py").replace("/", "."),
                "path": rel,
                "sha256": sha256((work / rel).read_bytes()),
            }
            for rel in SCORE_CODE
            if rel.startswith("validation/") and rel.endswith(".py") and (work / rel).is_file()
        ),
        key=lambda r: r["module"],
    )
    import_paths = [
        *rt["default_sys_path"],
        str(core_root),
        str(cuda_root),
        str(js_root),
        str(numpy_root),
        str(pynvml_root),
        str(torch_root),
        str(triton_root),
        str(checkout_dir),
    ]
    toolchain_doc = {
        "wheels": [
            {
                "distribution": "cuda-bindings",
                "archive": str(cuda_archive),
                "root": str(cuda_root),
                "modules": [["cuda", "cuda/__init__.py"]],
            },
            {
                "distribution": "jsonschema",
                "archive": str(js_archive),
                "root": str(js_root),
                "modules": [["jsonschema", "jsonschema/__init__.py"]],
            },
            {
                "distribution": "numpy",
                "archive": str(numpy_archive),
                "root": str(numpy_root),
                "modules": [["numpy", "numpy/__init__.py"]],
            },
            {
                "distribution": "pynvml",
                "archive": str(pynvml_archive),
                "root": str(pynvml_root),
                "modules": [["pynvml", "pynvml/__init__.py"]],
            },
            {
                "distribution": "torch",
                "archive": str(torch_archive),
                "root": str(torch_root),
                "modules": [["torch", "torch/__init__.py"]],
            },
            {
                "distribution": "triton",
                "archive": str(triton_archive),
                "root": str(triton_root),
                "modules": [["triton", "triton/__init__.py"]],
            },
        ],
        "core": {
            "distribution": "virtualgpu",
            "version": "0.3.0",
            "archive": str(core_archive),
            "root": str(core_root),
            "modules": [
                ["virtualgpu", "virtualgpu/__init__.py"],
                ["virtualgpu._core", "virtualgpu/_core.py"],
            ],
        },
        "import_paths": import_paths,
        "repository": {"root": str(checkout_dir), "revision": tag_revision},
        "standard_library": {"roots": list(rt["stdlib"])},
        "reviewed_sources": reviewed_sources,
        "assemblers": [
            {
                "target": "sm_121",
                "path": str(ptxas_sm121_path),
                "version_output": base64.b64encode(b"BLK").decode("ascii"),
            },
            {
                "target": "sm_89",
                "path": str(ptxas_sm89_path),
                "version_output": base64.b64encode(b"EOF").decode("ascii"),
            },
        ],
        "native_files": [{"role": "interpreter", "path": interpreter}],
        "environment": dict(private_env),
    }
    if toolchain_mutator is not None:
        toolchain_mutator(toolchain_doc, base)

    deployment_doc = {
        "stage": "forecast",
        "nonce": "ab" * 16,
        "output_root": {"path": str(out_dir), "root_id_sha256": out_root_id},
        "private_evidence_root": {"path": str(ev_dir), "root_id_sha256": ev_root_id},
        "checkout": str(checkout_dir),
        "input_roots": {"aot": {"path": str(aot_dir)}},
        "toolchain": toolchain_doc,
    }
    deployment_raw = canonical_json(deployment_doc)
    deployment_path = base / "deploy" / "v03-forecast-deployment.json"
    deployment_path.parent.mkdir(parents=True, exist_ok=True)
    deployment_path.write_bytes(deployment_raw)
    deployment_sha = sha256(deployment_raw)

    # 10. Commit 3-stage public authorizations on main AFTER the tag.
    identity = {
        "revision": tag_revision,
        "tag_object": tag_object,
        "build": {
            "commit": tag_revision,
            "dirty": False,
            "result_class": "formal",
            "wheel_sha256": core_wheel_sha,
        },
        "profiles": {
            "gb10": {"path": "profiles/gb10-0.23.0.json", "sha256": gb10_profile_sha},
            "rtx4070": {
                "path": "validation/v03-prediction-profiles/rtx4070-carry-over.json",
                "sha256": rtx_profile_sha,
            },
        },
        "registrations": {
            "scope": {
                "commit": reg_commit,
                "path": "validation/v03-training-profile-amendment.md",
                "sha256": sha256(scope_bytes),
            },
            "execution": {
                "commit": reg_commit,
                "path": "validation/v03-training-execution-amendment.md",
                "sha256": sha256(exec_bytes),
            },
        },
    }
    matrix_auth = {
        "status": "matrix_approved",
        "timestamp_utc": "2026-12-02T10:00:00.000000+00:00",
        **identity,
        "deployment_sha256": "6" * 64,
        "historical_inputs_sha256": "6" * 64,
        "environment_expectation": {
            "path": "validation/v03-fit-environment.json",
            "sha256": sha256(fit_env_raw),
        },
        "build_receipt": {"path": "v03-fit-build-receipt.json", "sha256": "7" * 64},
        "fit_code_sha256": {
            "validation/v03_historical_fit.py": "1" * 64,
            "validation/v03_fit_historical.py": "2" * 64,
            "validation/v03_fit_environment.py": "3" * 64,
        },
        "comparison_code_sha256": {
            "validation/v03_fit_checker.py": "4" * 64,
            "validation/v03_check_fit.py": "5" * 64,
        },
        "output_names": v03_approvals.output_names("matrix"),
    }
    matrix_raw = canonical_json(matrix_auth)
    write_rel("validation/v03-approvals/attempt-2/matrix.json", matrix_raw)
    _git_cmd(work, "add", "validation/v03-approvals/attempt-2/matrix.json")
    _git_cmd(work, "commit", "-m", "Approve matrix")

    fit_auth = {
        "status": "fit_approved",
        "timestamp_utc": "2026-12-02T10:01:00.000000+00:00",
        **identity,
        "deployment_sha256": "a" * 64,
        "matrix_run": {"path": "v03-matrix-run.json", "sha256": "b" * 64},
        "matrix": {"path": "v03-fit-matrix.json", "sha256": "c" * 64},
        "row_inventory": {"path": "v03-fit-row-inventory.json", "sha256": "d" * 64},
        "stage1_receipt": {"path": "v03-fit-stage1-receipt.json", "sha256": "e" * 64},
        "output_names": sorted(
            [
                "v03-fit-bundle.json",
                "v03-fit-environment-receipt.json",
                "v03-fit-run.json",
            ]
        ),
    }
    fit_raw = canonical_json(fit_auth)
    write_rel("validation/v03-approvals/attempt-2/fit.json", fit_raw)
    _git_cmd(work, "add", "validation/v03-approvals/attempt-2/fit.json")
    _git_cmd(work, "commit", "-m", "Approve fit")
    fit_auth_commit = _git_cmd(work, "rev-parse", "HEAD").decode().strip()
    fit_auth_ref = {
        "path": "validation/v03-approvals/attempt-2/fit.json",
        "commit": fit_auth_commit,
        "sha256": sha256(fit_raw),
    }

    # 10b. Populate synthetic upstream fit completion index, marker, real schema-valid bundle, env receipt, Stage 2 receipt.
    fit_marker_name = v03_approvals.marker_name("fit", fit_auth_ref["sha256"])
    fit_marker_doc = {
        "status": "started",
        "stage": "fit",
        "timestamp_utc": "2026-12-02T10:01:10.000000+00:00",
        "identity": identity,
        "deployment_sha256": fit_auth["deployment_sha256"],
        "authorization": fit_auth_ref,
    }
    fit_marker_raw = canonical_json(fit_marker_doc)
    (out_dir / fit_marker_name).write_bytes(fit_marker_raw)

    fit_env_receipt_raw = canonical_json({"synthetic_fit_env_receipt": True})
    (out_dir / "v03-fit-environment-receipt.json").write_bytes(fit_env_receipt_raw)
    fit_env_receipt_ref = {
        "path": "v03-fit-environment-receipt.json",
        "sha256": sha256(fit_env_receipt_raw),
    }
    fit_bundle_doc = {
        "identity": identity,
        "historical_inputs_sha256": matrix_auth["historical_inputs_sha256"],
        "fit_code_sha256": matrix_auth["fit_code_sha256"],
        "matrix": fit_auth["matrix"],
        "row_inventory": fit_auth["row_inventory"],
        "environment_receipt": fit_env_receipt_ref,
        "build_receipt": matrix_auth["build_receipt"],
        "sources": v03_fits.FIT_BUNDLE_SOURCES,
        "settings": v03_fits.FIT_BUNDLE_SETTINGS,
        "fits": {
            family: {
                "target": [0.1] * v03_fits.STAGE2_FAMILY_ROWS[family],
                "coefficients": {
                    "center": [0.0] * v03_fits.STAGE2_FEATURE_WIDTH[family],
                    "scale": [1.0] * v03_fits.STAGE2_FEATURE_WIDTH[family],
                    "weights": [0.0] * v03_fits.STAGE2_FEATURE_WIDTH[family],
                    "intercept": 0.1,
                },
            }
            for family in ("gemm", "attention")
        },
    }
    fit_bundle_raw = canonical_json(fit_bundle_doc)
    (out_dir / "v03-fit-bundle.json").write_bytes(fit_bundle_raw)

    fit_bundle_ref = {"path": "v03-fit-bundle.json", "sha256": sha256(fit_bundle_raw)}
    fit_artifacts = sorted(
        [
            {"path": fit_marker_name, "sha256": sha256(fit_marker_raw)},
            fit_bundle_ref,
            fit_env_receipt_ref,
        ],
        key=lambda ref: ref["path"],
    )
    fit_run_doc = {
        "status": "complete",
        "stage": "fit",
        "timestamp_utc": "2026-12-02T10:01:20.000000+00:00",
        "identity": identity,
        "authorization": fit_auth_ref,
        "deployment_sha256": fit_auth["deployment_sha256"],
        "artifacts": fit_artifacts,
    }
    fit_run_raw = canonical_json(fit_run_doc)
    (out_dir / "v03-fit-run.json").write_bytes(fit_run_raw)
    fit_run_ref = {"path": "v03-fit-run.json", "sha256": sha256(fit_run_raw)}

    stage2_doc = {
        "identity": identity,
        "timestamp_utc": "2026-12-02T10:01:30.000000+00:00",
        "status": stage2_status,
        "authorization": fit_auth_ref,
        "deployment_sha256": fit_auth["deployment_sha256"],
        "comparison_code_sha256": matrix_auth["comparison_code_sha256"],
        "private_environment_sha256": "9" * 64,
        "stage": 2,
        "matrix_run": fit_auth["matrix_run"],
        "fit_run": fit_run_ref,
        "matrix": fit_auth["matrix"],
        "row_inventory": fit_auth["row_inventory"],
        "fits": fit_bundle_ref,
        "stage1_receipt": fit_auth["stage1_receipt"],
        "environment_receipt": fit_env_receipt_ref,
        "epsilon": "0.000001",
        "penalty": "1.0",
        "families": _synthetic_stage2_families(passed=(stage2_status == "PASS")),
    }
    stage2_raw = canonical_json(stage2_doc)
    (out_dir / "v03-fit-stage2-receipt.json").write_bytes(stage2_raw)
    stage2_ref = {"path": "v03-fit-stage2-receipt.json", "sha256": sha256(stage2_raw)}

    pred_auth = {
        "status": "prediction_approved",
        "timestamp_utc": "2026-12-02T10:02:00.000000+00:00",
        **identity,
        "release_sha256": sha256(release_raw),
        "score_approval_sha256": sha256(score_approval_raw),
        "toolchain_expectation_sha256": sha256(expectation_raw),
        "fit_run": fit_run_ref,
        "fits": fit_bundle_ref,
        "stage2_receipt": stage2_ref,
        "deployments": {"forecast": deployment_sha, "geometry": "4" * 64},
        "outputs": {
            "forecast": sorted(
                [
                    "v03-forecast-run.json",
                    "v03-ldmatrix-control.json",
                    "v03-prediction-toolchain-receipt.json",
                    "v03-predictions.json",
                    "v03-sensitivity.json",
                ]
            ),
            "geometry": sorted(["v03-geometry-run.json", "v03-near-l2-geometry.json"]),
        },
    }
    pred_raw = canonical_json(pred_auth)
    pred_auth_sha = sha256(pred_raw)
    write_rel("validation/v03-approvals/attempt-2/prediction.json", pred_raw)
    _git_cmd(work, "add", "validation/v03-approvals/attempt-2/prediction.json")
    _git_cmd(work, "commit", "-m", "Approve prediction")

    _git_cmd(work, "push", "origin", "main:refs/heads/main")
    _git_cmd(work, "push", "origin", "refs/tags/v0.3-final-2")

    # 11. Create an ordinary clean clone at checkout_dir checked out at v0.3-final-2.
    _git_cmd(base, "clone", origin_url, str(checkout_dir))
    _git_cmd(checkout_dir, "checkout", "--detach", "refs/tags/v0.3-final-2")
    # Ensure exact GIT_CONFIG expected by v03_approvals.admit_repository.
    (checkout_dir / ".git" / "config").write_bytes(
        v03_approvals.GIT_CONFIG.replace(
            b"https://github.com/VirtualGPU/VirtualGPU.git", origin_url.encode("utf-8")
        )
    )

    return {
        "interpreter": interpreter,
        "checkout": checkout_dir,
        "entry": checkout_dir / "validation/v03_forecast.py",
        "deployment_path": deployment_path,
        "deployment_sha": deployment_sha,
        "pred_auth_sha": pred_auth_sha,
        "tag_revision": tag_revision,
        "tag_object": tag_object,
        "score_code_commit": score_code_commit,
        "expectation_raw": expectation_raw,
        "release_doc": release_doc,
        "inputs": {
            "gemm": json.loads(gemm_raw),
            "attention": json.loads(attn_raw),
            "aot": aot_doc,
            "history": json.loads(history_raw),
        },
        "out_dir": out_dir,
        "out_root_id": out_root_id,
        "ev_dir": ev_dir,
        "aot_dir": aot_dir,
        "aot_case_files": [str(p) for p in aot_case_files.values()],
        "fit_marker_name": fit_marker_name,
        "env": {**PUBLIC_ENVIRONMENT, **private_env},
        "core_wheel_sha": core_wheel_sha,
        "core_root": core_root,
        "numpy_root": numpy_root,
        "triton_root": triton_root,
        "watched_wheels": [
            str(core_archive),
            str(cuda_archive),
            str(js_archive),
            str(numpy_archive),
            str(pynvml_archive),
            str(torch_archive),
            str(triton_archive),
        ],
    }


def test_formal_forecast_part1_prepare_e2e_isolated_success(_build_formal_forecast_env):
    """Real -I -S -B forecast Part 1: zero pre-auth imports, verified wheels, merged ptxas tool_outputs."""
    import base64
    import json
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-fc-p1-ok-") as temp:
        fx = _build_formal_forecast_env(temp)
        # Direct CLI invocation runs Parts 1-3 end-to-end and publishes the complete forecast run.
        cli_proc = subprocess.run(
            [
                fx["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx["entry"]),
                "--deployment",
                str(fx["deployment_path"]),
            ],
            env=fx["env"],
            capture_output=True,
            text=True,
        )
        assert cli_proc.returncode == 0, cli_proc.stdout + cli_proc.stderr
        assert cli_proc.stdout == ""
        assert cli_proc.stderr == ""
        assert (fx["out_dir"] / f".v03-forecast-{fx['pred_auth_sha']}.started.json").is_file()
        assert (fx["out_dir"] / "v03-forecast-run.json").is_file()

        # Now run prepare_formal_forecast directly under -I -S -B (with __main__ == entry) to verify
        # every Part 1 invariant end-to-end.
        prep_driver = (
            "import json, sys\n"
            "entry, dep_path = sys.argv[1:3]\n"
            "code = open(entry, 'rb').read()\n"
            "ns = {'__name__': '__main__', '__file__': entry}\n"
            "# Execute module definitions without triggering if __name__ == '__main__' CLI.\n"
            "import types\n"
            "mod = types.ModuleType('__main__')\n"
            "mod.__file__ = entry\n"
            "sys.modules['__main__'] = mod\n"
            "src = code.decode('utf-8').rsplit('\\nif __name__ == \"__main__\":', 1)[0]\n"
            "exec(compile(src, entry, 'exec'), mod.__dict__)\n"
            "pre_third_party = [m for m in sys.modules if m.split('.')[0] in ('numpy', 'torch', 'triton', 'virtualgpu')]\n"
            "assert not pre_third_party, pre_third_party\n"
            "prepared = mod.prepare_formal_forecast(dep_path, entry_file=entry)\n"
            "after_stamps, after_core_sha = prepared.observe_boundary()\n"
            "assert after_stamps == prepared.before_stamps\n"
            "assert after_core_sha == prepared.core_sha256\n"
            "import numpy, triton\n"
            "print(json.dumps({\n"
            "    'core_sha256': prepared.core_sha256,\n"
            "    'core_file': prepared.loaded_core.__file__,\n"
            "    'numpy_file': numpy.__file__,\n"
            "    'triton_file': triton.__file__,\n"
            "    'tool_outputs': prepared.tool_outputs,\n"
            "}))\n"
        )
        proc = subprocess.run(
            [
                fx["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                prep_driver,
                str(fx["entry"]),
                str(fx["deployment_path"]),
            ],
            env=fx["env"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stderr == ""
        data = json.loads(proc.stdout)
        assert data["core_sha256"] == fx["core_wheel_sha"]
        assert data["core_file"] == str(fx["core_root"] / "virtualgpu/_core.py")
        assert data["numpy_file"] == str(fx["numpy_root"] / "numpy/__init__.py")
        assert data["triton_file"] == str(fx["triton_root"] / "triton/__init__.py")
        # Two boundary calls x two assemblers = 4 merged-stream entries in real interleaved order.
        assert len(data["tool_outputs"]) == 4
        assert data["tool_outputs"][:2] == [
            {
                "tool": "sm_121:ptxas-blackwell",
                "output_base64": base64.b64encode(b"BLK").decode("ascii"),
            },
            {"tool": "sm_89:ptxas", "output_base64": base64.b64encode(b"EOF").decode("ascii")},
        ]
        # DECISIONS-32 item 1 positive: approved wheel root containing site-packages is accepted.
        fx_sp = _build_formal_forecast_env(
            os.path.join(temp, "sp"),
            numpy_root_rel="venv/lib/python3.12/site-packages",
        )
        proc_sp = subprocess.run(
            [
                fx_sp["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                prep_driver,
                str(fx_sp["entry"]),
                str(fx_sp["deployment_path"]),
            ],
            env=fx_sp["env"],
            capture_output=True,
            text=True,
        )
        assert proc_sp.returncode == 0, proc_sp.stdout + proc_sp.stderr


def test_formal_forecast_decisions_33_validation_shadowing(_build_formal_forecast_env):
    """DECISIONS-33 & DECISIONS-33A: pre-auth module shadow checks (marker-file proofs per suffix family) and early SIGINT."""
    import ast
    import importlib.machinery
    import py_compile
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    from validation import v03_forecast as entry

    ext_suffix = importlib.machinery.EXTENSION_SUFFIXES[0]

    # --- DECISIONS-33A item 2: AST check that ONLY os and signal precede early SIGINT install ---
    entry_path = Path(entry.__file__)
    tree = ast.parse(entry_path.read_text(encoding="utf-8"))
    seen_imports = []
    found_early_sigint = False
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, ast.Import):
            seen_imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            seen_imports.append(node.module or "")
        elif isinstance(node, ast.FunctionDef) and node.name == "_early_sigint_handler":
            continue
        elif isinstance(node, ast.If):
            if (
                isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name)
                and node.test.left.id == "__name__"
            ):
                found_early_sigint = True
                break
    assert found_early_sigint, "Missing early if __name__ == '__main__' SIGINT handler install"
    assert seen_imports == ["_signal", "posix"], seen_imports
    assert all(name in sys.builtin_module_names for name in seen_imports), seen_imports

    with tempfile.TemporaryDirectory(prefix="v03-fc-d33-") as temp:
        base = Path(temp)
        # Unit check on validation/ and every pre-authorization repository module.
        unit_dir = base / "unit"
        (unit_dir / "validation").mkdir(parents=True)
        for mod_name in entry._PRE_AUTH_REPO_MODULE_NAMES:
            (unit_dir / "validation" / f"{mod_name}.py").write_bytes(b"# ok\n")
        entry.reject_validation_shadowing(str(unit_dir))
        for rel in (
            "validation.py",
            "validation/__init__.py",
            "validation/__init__.pyc",
            f"validation/__init__{ext_suffix}",
        ):
            p = unit_dir / rel
            p.write_bytes(b"")
            with pytest.raises(ValueError, match="validation package shadowing entry"):
                entry.reject_validation_shadowing(str(unit_dir))
            p.unlink()

        for mod_name in entry._PRE_AUTH_REPO_MODULE_NAMES:
            # Missing .py file -> refused
            py_file = unit_dir / "validation" / f"{mod_name}.py"
            saved = py_file.read_bytes()
            py_file.unlink()
            with pytest.raises(FileNotFoundError):
                entry.reject_validation_shadowing(str(unit_dir))
            # Symlinked .py file -> refused
            real_target = base / f"real_{mod_name}.py"
            real_target.write_bytes(saved)
            py_file.symlink_to(real_target)
            with pytest.raises(ValueError, match="not a regular file"):
                entry.reject_validation_shadowing(str(unit_dir))
            py_file.unlink()
            py_file.write_bytes(saved)
            # Same-name package directory -> refused
            pkg_dir = unit_dir / "validation" / mod_name
            pkg_dir.mkdir()
            with pytest.raises(ValueError, match="pre-authorization module shadowing entry"):
                entry.reject_validation_shadowing(str(unit_dir))
            pkg_dir.rmdir()
            # .pyc and extension suffix -> refused
            for suf in (".pyc", ext_suffix):
                extra = unit_dir / "validation" / f"{mod_name}{suf}"
                extra.write_bytes(b"")
                with pytest.raises(ValueError, match="pre-authorization module shadowing entry"):
                    entry.reject_validation_shadowing(str(unit_dir))
                extra.unlink()

        sym_dir = base / "sym"
        real_val = base / "real_val"
        sym_dir.mkdir()
        real_val.mkdir()
        (sym_dir / "validation").symlink_to(real_val)
        with pytest.raises(ValueError, match="validation directory must be a real directory"):
            entry.reject_validation_shadowing(str(sym_dir))

        def _compile_marker_pyc(marker_path: Path, dst_pyc: Path) -> None:
            src_file = base / f"_src_{dst_pyc.name}.py"
            src_file.write_text(
                f"from pathlib import Path\nPath({str(marker_path)!r}).write_text('RAN')\n",
                encoding="utf-8",
            )
            py_compile.compile(str(src_file), cfile=str(dst_pyc), doraise=True)

        # DECISIONS-33A item 3: real -I -S -B tests where planted files write a marker file
        # (NOT sys.exit(0)), covering every suffix family for validation and pre-auth repo modules.
        shadow_cases = (
            ("validation_py_marker", "validation.py", "py_marker"),
            ("validation_init_py_marker", "validation/__init__.py", "py_marker"),
            ("validation_pyc_marker", "validation.pyc", "pyc_marker"),
            ("validation_init_pyc_marker", "validation/__init__.pyc", "pyc_marker"),
            ("validation_ext_so", f"validation{ext_suffix}", "ext_so"),
            ("validation_init_ext_so", f"validation/__init__{ext_suffix}", "ext_so"),
            ("validation_py_symlink_marker", "validation.py", "symlink_marker"),
            ("validation_py_dangling_link", "validation.py", "dangling_link"),
            ("preauth_pkg_approvals", "validation/v03_approvals/__init__.py", "pkg_marker"),
            ("preauth_pkg_artifacts", "validation/v03_artifacts/__init__.py", "pkg_marker"),
            ("preauth_pkg_holdout", "validation/holdout/__init__.py", "pkg_marker"),
            ("preauth_pkg_score_code", "validation/v03_score_code/__init__.py", "pkg_marker"),
            ("preauth_pyc_approvals", "validation/v03_approvals.pyc", "pyc_marker"),
            ("preauth_ext_approvals", f"validation/v03_approvals{ext_suffix}", "ext_so"),
            ("preauth_symlink_approvals", "validation/v03_approvals.py", "replace_symlink_marker"),
            ("preauth_dangling_ext", f"validation/v03_artifacts{ext_suffix}", "dangling_link"),
        )
        for label, rel_path, kind in shadow_cases:
            fx = _build_formal_forecast_env(base / label)
            marker_file = base / f"marker-{label}.txt"
            marker_py = (
                f"from pathlib import Path\nPath({str(marker_file)!r}).write_text('SHADOW_RAN')\n"
            ).encode()
            target = fx["checkout"] / rel_path
            if kind == "py_marker":
                target.write_bytes(marker_py)
            elif kind == "pkg_marker":
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(marker_py)
            elif kind == "pyc_marker":
                _compile_marker_pyc(marker_file, target)
            elif kind == "ext_so":
                target.write_bytes(b"\x7fELF")
            elif kind == "symlink_marker":
                ext_target = base / f"ext-{label}.py"
                ext_target.write_bytes(marker_py)
                target.symlink_to(ext_target)
            elif kind == "replace_symlink_marker":
                ext_target = base / f"ext-{label}.py"
                ext_target.write_bytes(marker_py)
                target.unlink()
                target.symlink_to(ext_target)
            elif kind == "dangling_link":
                target.symlink_to(base / f"missing-{label}")

            proc = subprocess.run(
                [
                    fx["interpreter"],
                    "-I",
                    "-S",
                    "-B",
                    str(fx["entry"]),
                    "--deployment",
                    str(fx["deployment_path"]),
                ],
                env=fx["env"],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 1, (label, proc.returncode, proc.stdout, proc.stderr)
            assert proc.stdout == ""
            assert proc.stderr == "Formal forecast failed: bootstrap\n"
            assert not marker_file.exists(), f"{label}: planted file executed!"
            assert not list(fx["out_dir"].glob(".v03-forecast-*.started.json"))

            if label in (
                "validation_py_marker",
                "validation_init_py_marker",
                "preauth_pkg_approvals",
            ):
                driver = (
                    "import os, sys\n"
                    "entry, dep_path, forbidden = sys.argv[1:4]\n"
                    "opened = []\n"
                    "def hook(event, args):\n"
                    "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
                    "        if os.fsdecode(args[0]) == forbidden:\n"
                    "            opened.append(os.fsdecode(args[0]))\n"
                    "sys.addaudithook(hook)\n"
                    "sys.argv = [entry, '--deployment', dep_path]\n"
                    "__file__ = entry\n"
                    "rc = None\n"
                    "try:\n"
                    "    exec(compile(open(entry, 'rb').read(), entry, 'exec'))\n"
                    "except SystemExit as exc:\n"
                    "    rc = exc.code\n"
                    "assert rc == 1, f'expected rc=1, got {rc}'\n"
                    "assert not opened, f'shadowing file was opened: {opened}'\n"
                )
                hook_proc = subprocess.run(
                    [
                        fx["interpreter"],
                        "-I",
                        "-S",
                        "-B",
                        "-c",
                        driver,
                        str(fx["entry"]),
                        str(fx["deployment_path"]),
                        str(target),
                    ],
                    env=fx["env"],
                    capture_output=True,
                    text=True,
                )
                assert hook_proc.returncode == 0, hook_proc.stdout + hook_proc.stderr
                assert hook_proc.stdout == ""
                assert hook_proc.stderr == "Formal forecast failed: bootstrap\n"
                assert not marker_file.exists()

        # --- DECISIONS-33A item 2: real -I -S -B early SIGINT exits 130 with empty output,
        # and main() restores signal.default_int_handler at its start ---
        fx_sig = _build_formal_forecast_env(base / "early_sigint")
        early_sigint_driver = (
            "import _signal, posix, sys\n"
            "entry = sys.argv[1]\n"
            "src = open(entry, 'rb').read().decode('utf-8')\n"
            "prefix = src.split('import argparse')[0]\n"
            "before = set(sys.modules)\n"
            "ns = {'__name__': '__main__', '__file__': entry}\n"
            "exec(compile(prefix, entry, 'exec'), ns)\n"
            "loaded = set(sys.modules) - before\n"
            "assert not loaded, f'early SIGINT prefix imported extra modules: {sorted(loaded)}'\n"
            "for forbidden in ('signal', 'enum', 'functools', 'collections'):\n"
            "    assert forbidden not in sys.modules, forbidden\n"
            "assert _signal.getsignal(_signal.SIGINT) is ns['_early_sigint_handler']\n"
            "posix.kill(posix.getpid(), _signal.SIGINT)\n"
        )
        p_early = subprocess.run(
            [
                fx_sig["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                early_sigint_driver,
                str(fx_sig["entry"]),
            ],
            env=fx_sig["env"],
            capture_output=True,
            text=True,
        )
        assert p_early.returncode == 130, (p_early.returncode, p_early.stdout, p_early.stderr)
        assert p_early.stdout == ""
        assert p_early.stderr == ""

        restore_driver = (
            "import signal, sys, types\n"
            "entry, dep_path = sys.argv[1:3]\n"
            "mod = types.ModuleType('__main__')\n"
            "mod.__file__ = entry\n"
            "sys.modules['__main__'] = mod\n"
            "src = open(entry, 'rb').read().decode('utf-8').rsplit('\\nif __name__ == \"__main__\":', 1)[0]\n"
            "exec(compile(src, entry, 'exec'), mod.__dict__)\n"
            "assert signal.getsignal(signal.SIGINT) is mod._early_sigint_handler\n"
            "seen = []\n"
            "def fake_run(*a, **kw):\n"
            "    seen.append(signal.getsignal(signal.SIGINT) is signal.default_int_handler)\n"
            "mod.run_formal_forecast = fake_run\n"
            "rc = mod.main(['--deployment', dep_path])\n"
            "assert rc == 0 and seen == [True], (rc, seen)\n"
        )
        p_restore = subprocess.run(
            [
                fx_sig["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                restore_driver,
                str(fx_sig["entry"]),
                str(fx_sig["deployment_path"]),
            ],
            env=fx_sig["env"],
            capture_output=True,
            text=True,
        )
        assert p_restore.returncode == 0, p_restore.stdout + p_restore.stderr
        assert p_restore.stdout == ""
        assert p_restore.stderr == ""


def test_formal_forecast_part1_isolated_refusals_and_zero_wheel_opens(_build_formal_forecast_env):
    """Real -I -S -B refusals with audit hook proving ZERO wheel opens for pre-wheel gates."""
    import json
    import subprocess
    import tempfile
    from pathlib import Path

    def run_zero_wheel_open(fx, expected_rule, *, simulate_32bit=False, deployment_override=None):
        dep_arg = str(fx["deployment_path"] if deployment_override is None else deployment_override)
        driver = (
            "import json, os, platform, sys\n"
            "entry, dep_path, watched_json, sim32 = sys.argv[1:5]\n"
            "watched = set(json.loads(watched_json))\n"
            "if sim32 == '1':\n"
            "    platform.machine = lambda: 'x86_64'\n"
            "    sys.maxsize = (2**31) - 1\n"
            "opened = []\n"
            "def hook(event, args):\n"
            "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
            "        p = os.fsdecode(args[0])\n"
            "        if p in watched or p.endswith('.whl'):\n"
            "            opened.append(p)\n"
            "sys.addaudithook(hook)\n"
            "sys.argv = [entry, '--deployment', dep_path]\n"
            "__file__ = entry\n"
            "rc = None\n"
            "try:\n"
            "    exec(compile(open(entry, 'rb').read(), entry, 'exec'))\n"
            "except SystemExit as exc:\n"
            "    rc = exc.code\n"
            "assert rc == 1, f'expected rc=1, got {rc}'\n"
            "assert not opened, f'wheel opened before refusal: {opened}'\n"
        )
        proc = subprocess.run(
            [
                fx["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                driver,
                str(fx["entry"]),
                dep_arg,
                json.dumps(fx["watched_wheels"]),
                "1" if simulate_32bit else "0",
            ],
            env=fx["env"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stdout == ""
        assert proc.stderr == f"Formal forecast failed: {expected_rule}\n"
        assert not list(fx["out_dir"].glob(".v03-forecast-*.started.json"))

    with tempfile.TemporaryDirectory(prefix="v03-fc-p1-neg-") as temp:
        base = Path(temp)

        # 1. Dirty checkout -> authority refusal, zero wheel opens.
        fx_dirty = _build_formal_forecast_env(base / "dirty")
        (fx_dirty["checkout"] / "untracked.txt").write_text("dirty\n", encoding="utf-8")
        run_zero_wheel_open(fx_dirty, "authority")

        # 2. Wrong deployment filename -> deployment refusal, zero wheel opens.
        fx_dep = _build_formal_forecast_env(base / "bad_dep")
        bad_name = base / "bad_dep" / "deploy" / "wrong-name.json"
        bad_name.write_bytes(fx_dep["deployment_path"].read_bytes())
        run_zero_wheel_open(fx_dep, "deployment", deployment_override=bad_name)

        # 3. Three cross-binding refusals (§9 interpreter, §9 NumPy archive SHA, §10 Git) -> zero wheel opens.
        fx_cb_interp = _build_formal_forecast_env(
            base / "cb_interp",
            fit_expectation_mutator=lambda d: d["python"].update({"executable_sha256": "a" * 64}),
        )
        run_zero_wheel_open(fx_cb_interp, "environment_before")

        fx_cb_numpy = _build_formal_forecast_env(
            base / "cb_numpy",
            fit_expectation_mutator=lambda d: d["numpy"].update({"wheel_sha256": "b" * 64}),
        )
        run_zero_wheel_open(fx_cb_numpy, "environment_before")

        fx_cb_git = _build_formal_forecast_env(
            base / "cb_git",
            fit_expectation_mutator=lambda d: d["git"].update({"sha256": "c" * 64}),
        )
        run_zero_wheel_open(fx_cb_git, "environment_before")

        # 4. Full import_paths enforcement (DECISIONS-35 item 4): extra directory & wrong order -> zero wheel opens.
        def add_extra_import_path(tc, b):
            extra = b / "extra_dir"
            extra.mkdir()
            tc["import_paths"].insert(len(tc["import_paths"]) - 1, str(extra))

        fx_extra_ip = _build_formal_forecast_env(
            base / "extra_ip", toolchain_mutator=add_extra_import_path
        )
        run_zero_wheel_open(fx_extra_ip, "environment_before")

        def swap_checkout_first(tc, b):
            tc["import_paths"] = [tc["import_paths"][-1], *tc["import_paths"][:-1]]

        fx_order_ip = _build_formal_forecast_env(
            base / "order_ip", toolchain_mutator=swap_checkout_first
        )
        run_zero_wheel_open(fx_order_ip, "environment_before")

        # 5. 64-bit x86_64 gate (32-bit userspace on 64-bit x86_64 kernel) -> zero wheel opens.
        fx_32bit = _build_formal_forecast_env(base / "sim32")
        run_zero_wheel_open(fx_32bit, "environment_before", simulate_32bit=True)

        # 6. DECISIONS-29C wheel root containment -> zero wheel opens.
        def nest_wheel_root(tc, b):
            for row in tc["wheels"]:
                if row["distribution"] == "numpy":
                    row["root"] = tc["core"]["root"] + "/nested"
            tc["import_paths"] = [
                tc["core"]["root"] + "/nested" if p.endswith("numpy-root") else p
                for p in tc["import_paths"]
            ]

        fx_29c = _build_formal_forecast_env(base / "d29c", toolchain_mutator=nest_wheel_root)
        run_zero_wheel_open(fx_29c, "environment_before")

        # 7. DECISIONS-35 item 2 non-canonical base64 "YR==" -> zero wheel opens.
        fx_b64 = _build_formal_forecast_env(
            base / "bad_b64",
            expectation_mutator=lambda e: e["assemblers"][0].update(
                {"version_output_sha256": sha256(b"a")}
            ),
            toolchain_mutator=lambda tc, b: tc["assemblers"][0].update({"version_output": "YR=="}),
        )
        run_zero_wheel_open(fx_b64, "environment_before")

        # 8. Core wheel virtualgpu/*.py differs from tag blob -> refused before import (environment_before).
        fx_tamper_py = _build_formal_forecast_env(
            base / "tamper_py",
            core_wheel_extra_py={"virtualgpu/__init__.py": b"# tampered source not matching tag\n"},
        )
        proc_tamper = subprocess.run(
            [
                fx_tamper_py["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_tamper_py["entry"]),
                "--deployment",
                str(fx_tamper_py["deployment_path"]),
            ],
            env=fx_tamper_py["env"],
            capture_output=True,
            text=True,
        )
        assert proc_tamper.returncode == 1
        assert proc_tamper.stdout == ""
        assert proc_tamper.stderr == "Formal forecast failed: environment_before\n"


def test_formal_forecast_part2_pre_marker_zero_body_opens_and_marker_reservation(
    _build_formal_forecast_env,
):
    """Part 2: pre-marker checks read ONLY indexes/metadata (zero fit bundle & zero AOT opens), then reserve exclusive marker."""
    import json
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    from validation.v03_artifacts import canonical_json, read_canonical

    def run_with_body_audit(fx, expected_rule, *, expect_marker=False):
        forbidden_names = {
            "v03-fit-bundle.json",
            "v03-fit-environment-receipt.json",
            *(os.path.basename(p) for p in fx["aot_case_files"]),
        }
        forbidden_paths = {
            str(fx["out_dir"] / "v03-fit-bundle.json"),
            str(fx["out_dir"] / "v03-fit-environment-receipt.json"),
            *fx["aot_case_files"],
        }
        driver = (
            "import json, os, sys\n"
            "entry, dep_path, names_json, paths_json = sys.argv[1:5]\n"
            "bad_names = set(json.loads(names_json))\n"
            "bad_paths = set(json.loads(paths_json))\n"
            "opened = []\n"
            "def hook(event, args):\n"
            "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
            "        p = os.fsdecode(args[0])\n"
            "        if p in bad_paths or os.path.basename(p) in bad_names:\n"
            "            opened.append(p)\n"
            "sys.addaudithook(hook)\n"
            "sys.argv = [entry, '--deployment', dep_path]\n"
            "__file__ = entry\n"
            "rc = None\n"
            "try:\n"
            "    exec(compile(open(entry, 'rb').read(), entry, 'exec'))\n"
            "except SystemExit as exc:\n"
            "    rc = exc.code\n"
            "assert rc == 1, f'expected rc=1, got {rc}'\n"
            "assert not opened, f'pre-marker opened forbidden body files: {opened}'\n"
        )
        proc = subprocess.run(
            [
                fx["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                driver,
                str(fx["entry"]),
                str(fx["deployment_path"]),
                json.dumps(sorted(forbidden_names)),
                json.dumps(sorted(forbidden_paths)),
            ],
            env=fx["env"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stdout == ""
        assert proc.stderr == f"Formal forecast failed: {expected_rule}\n"
        marker_path = fx["out_dir"] / f".v03-forecast-{fx['pred_auth_sha']}.started.json"
        if expect_marker:
            assert marker_path.is_file()
            marker = read_canonical(marker_path.read_bytes())
            assert marker["status"] == "started"
            assert marker["stage"] == "forecast"
            assert marker["deployment_sha256"] == fx["deployment_sha"]
            assert marker["authorization"]["sha256"] == fx["pred_auth_sha"]
        else:
            assert not marker_path.exists()
        assert not (fx["out_dir"] / "v03-forecast-run.json").exists()

    with tempfile.TemporaryDirectory(prefix="v03-fc-p2-") as temp:
        base = Path(temp)

        # Positive: passes all pre-marker checks with ZERO opens of v03-fit-bundle.json,
        # v03-fit-environment-receipt.json, or any AOT case file BEFORE marker creation;
        # AFTER marker creation, v03-fit-bundle.json is opened EXACTLY ONCE (never reopened by path)
        # and AOT case files are opened only post-marker; full CLI completes exit 0.
        fx_ok = _build_formal_forecast_env(base / "ok")
        marker_name = f".v03-forecast-{fx_ok['pred_auth_sha']}.started.json"
        events_out = base / "ok_events.json"
        order_driver = (
            "import json, os, sys\n"
            "entry, dep_path, marker_name, aot_json, events_path = sys.argv[1:6]\n"
            "aot_names = set(json.loads(aot_json))\n"
            "events = []\n"
            "def hook(event, args):\n"
            "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
            "        bn = os.path.basename(os.fsdecode(args[0]))\n"
            "        if bn == marker_name:\n"
            "            events.append(('marker', bn))\n"
            "        elif bn in ('v03-fit-bundle.json', 'v03-fit-environment-receipt.json') or bn in aot_names:\n"
            "            events.append(('body', bn))\n"
            "sys.addaudithook(hook)\n"
            "sys.argv = [entry, '--deployment', dep_path]\n"
            "__file__ = entry\n"
            "rc = None\n"
            "try:\n"
            "    exec(compile(open(entry, 'rb').read(), entry, 'exec'))\n"
            "except SystemExit as exc:\n"
            "    rc = exc.code\n"
            "assert rc == 0, f'expected rc=0, got {rc}'\n"
            "open(events_path, 'w', encoding='utf-8').write(json.dumps(events))\n"
        )
        proc_ok = subprocess.run(
            [
                fx_ok["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                order_driver,
                str(fx_ok["entry"]),
                str(fx_ok["deployment_path"]),
                marker_name,
                json.dumps([os.path.basename(p) for p in fx_ok["aot_case_files"]]),
                str(events_out),
            ],
            env=fx_ok["env"],
            capture_output=True,
            text=True,
        )
        assert proc_ok.returncode == 0, proc_ok.stdout + proc_ok.stderr
        assert proc_ok.stdout == ""
        assert proc_ok.stderr == ""
        events = json.loads(events_out.read_text(encoding="utf-8"))
        marker_positions = [idx for idx, (kind, _) in enumerate(events) if kind == "marker"]
        assert marker_positions, events
        first_marker = marker_positions[0]
        pre_marker_bodies = [bn for kind, bn in events[:first_marker] if kind == "body"]
        assert not pre_marker_bodies, f"pre-marker opened body files: {pre_marker_bodies}"
        post_marker_bodies = [bn for kind, bn in events[first_marker + 1 :] if kind == "body"]
        # v03-fit-bundle.json MUST be opened exactly once (through fit_run.outputs, never reopened by path).
        assert post_marker_bodies.count("v03-fit-bundle.json") == 1, post_marker_bodies
        assert all(os.path.basename(p) in post_marker_bodies for p in fx_ok["aot_case_files"])
        marker_path = fx_ok["out_dir"] / marker_name
        assert marker_path.is_file()
        marker_doc = read_canonical(marker_path.read_bytes())
        assert marker_doc["status"] == "started"
        assert marker_doc["stage"] == "forecast"
        assert marker_doc["deployment_sha256"] == fx_ok["deployment_sha"]
        assert marker_doc["authorization"]["sha256"] == fx_ok["pred_auth_sha"]
        assert (fx_ok["out_dir"] / "v03-forecast-run.json").is_file()

        # Negative 1: missing v03-fit-run.json -> prerequisites, no marker, zero body opens.
        fx_no_fit_run = _build_formal_forecast_env(base / "no_fit_run")
        (fx_no_fit_run["out_dir"] / "v03-fit-run.json").unlink()
        run_with_body_audit(fx_no_fit_run, "prerequisites", expect_marker=False)

        # Negative 2: valid-schema v03-fit-run.json with 1-us timestamp drift (SHA mismatch only).
        fx_bad_fit_run = _build_formal_forecast_env(base / "bad_fit_run")
        fit_run_path = fx_bad_fit_run["out_dir"] / "v03-fit-run.json"
        drifted_fit_run = read_canonical(fit_run_path.read_bytes())
        drifted_fit_run["timestamp_utc"] = "2026-12-02T10:01:20.000001+00:00"
        fit_run_path.write_bytes(canonical_json(drifted_fit_run))
        run_with_body_audit(fx_bad_fit_run, "prerequisites", expect_marker=False)

        # Negative 3: missing fit attempt marker -> prerequisites, no marker, zero body opens.
        fx_no_fit_marker = _build_formal_forecast_env(base / "no_fit_marker")
        (fx_no_fit_marker["out_dir"] / fx_no_fit_marker["fit_marker_name"]).unlink()
        run_with_body_audit(fx_no_fit_marker, "prerequisites", expect_marker=False)

        # Negative 4: Stage 2 receipt status FAIL (even with matching authorized SHA) -> prerequisites.
        fx_s2_fail = _build_formal_forecast_env(base / "stage2_fail", stage2_status="FAIL")
        run_with_body_audit(fx_s2_fail, "prerequisites", expect_marker=False)

        # Negative 5: tampered Stage 2 receipt bytes -> prerequisites.
        fx_s2_tamper = _build_formal_forecast_env(base / "stage2_tamper")
        (fx_s2_tamper["out_dir"] / "v03-fit-stage2-receipt.json").write_bytes(b"{}\n")
        run_with_body_audit(fx_s2_tamper, "prerequisites", expect_marker=False)

        # Negative 6: wrong root-id purpose in private_evidence_root -> prerequisites.
        fx_bad_ev_root = _build_formal_forecast_env(base / "bad_ev_root")
        ev_id_path = fx_bad_ev_root["ev_dir"] / ".v03-root-id.json"
        ev_id_path.unlink()
        ev_id_path.write_bytes(
            canonical_json(
                {"schema": "v03-root-id-v1", "purpose": "public_output", "nonce": "0" * 32}
            )
        )
        run_with_body_audit(fx_bad_ev_root, "prerequisites", expect_marker=False)

        # Negative 7: AOT input root replaced by symlink -> prerequisites, no marker, zero body opens.
        fx_sym_aot = _build_formal_forecast_env(base / "sym_aot")
        real_aot = base / "sym_aot" / "aot_real_moved"
        shutil.move(str(fx_sym_aot["aot_dir"]), str(real_aot))
        fx_sym_aot["aot_dir"].symlink_to(real_aot)
        run_with_body_audit(fx_sym_aot, "prerequisites", expect_marker=False)

        # Negative 8: AOT audit missing cohort or containing an unregistered extra cohort -> prerequisites.
        fx_missing_cohort = _build_formal_forecast_env(
            base / "missing_cohort",
            aot_audit_mutator=lambda d: d["cohorts"].pop("gb10-attention"),
        )
        run_with_body_audit(fx_missing_cohort, "prerequisites", expect_marker=False)

        fx_extra_cohort = _build_formal_forecast_env(
            base / "extra_cohort",
            aot_audit_mutator=lambda d: d["cohorts"].update({"extra-cohort": {"cases": {}}}),
        )
        run_with_body_audit(fx_extra_cohort, "prerequisites", expect_marker=False)

        # Negative 9: AOT audit entry with traversal, embedded NUL (\u0000), or non-canonical characters -> prerequisites, no marker, zero body opens.
        for label, bad_aot_file in (
            ("bad_aot_traversal", "../escape.json"),
            ("bad_aot_nul", "impossible\x00name.json"),
            ("bad_aot_leading_dash", "-leading.json"),
            ("bad_aot_space", "bad name.json"),
        ):
            fx_bad_aot_name = _build_formal_forecast_env(
                base / label,
                aot_audit_mutator=lambda d, name=bad_aot_file: d["cohorts"]["gb10-gemm"]["cases"][
                    "gb10-gemm-case0"
                ].update({"aot_file": name}),
            )
            run_with_body_audit(fx_bad_aot_name, "prerequisites", expect_marker=False)

        # Negative 10 (marker): pre-existing forecast marker blocks reservation without overwrite.
        fx_prev_marker = _build_formal_forecast_env(base / "prev_marker")
        old_marker = fx_prev_marker["out_dir"] / f".v03-forecast-{'0' * 64}.started.json"
        old_marker.write_bytes(b"original-marker\n")
        run_with_body_audit(fx_prev_marker, "marker", expect_marker=False)
        assert old_marker.read_bytes() == b"original-marker\n"

        # Negative 11 (marker): pre-existing ir/ directory blocks forecast marker reservation.
        fx_prev_ir = _build_formal_forecast_env(base / "prev_ir")
        (fx_prev_ir["out_dir"] / "ir").mkdir()
        run_with_body_audit(fx_prev_ir, "marker", expect_marker=False)

        # Negative 12 (marker): pre-existing forecast output v03-predictions.json blocks reservation.
        fx_prev_out = _build_formal_forecast_env(base / "prev_out")
        (fx_prev_out["out_dir"] / "v03-predictions.json").write_bytes(b"existing\n")
        run_with_body_audit(fx_prev_out, "marker", expect_marker=False)
        assert (fx_prev_out["out_dir"] / "v03-predictions.json").read_bytes() == b"existing\n"


def test_formal_forecast_part3_e2e_publication_and_verification(
    _build_formal_forecast_env, v03_final_dependency_checks
):
    """Part 3 positive: full -I -S -B run publishes IR, 4 fixed outputs, and completion index last."""
    import json
    import subprocess
    import tempfile

    from validation import v03_approvals, v03_archives, v03_predict, v03_toolchain
    from validation.v03_artifacts import read_canonical

    v03_predict.verify_prediction_dependencies()

    with tempfile.TemporaryDirectory(prefix="v03-fc-p3-ok-") as temp:
        fx = _build_formal_forecast_env(temp)
        proc = subprocess.run(
            [
                fx["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx["entry"]),
                "--deployment",
                str(fx["deployment_path"]),
            ],
            env=fx["env"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stdout == ""
        assert proc.stderr == ""

        out_dir = fx["out_dir"]
        index_raw = (out_dir / "v03-forecast-run.json").read_bytes()
        index_sha = sha256(index_raw)
        # Validate published run through the checkout's own v03_approvals.read_run.
        read_run_driver = (
            "import json, sys\n"
            "checkout, out_dir, root_id, index_sha = sys.argv[1:5]\n"
            "sys.path.insert(0, checkout)\n"
            "from validation import v03_approvals\n"
            "root = v03_approvals.open_root({'path': out_dir, 'root_id_sha256': root_id}, 'public_output')\n"
            "try:\n"
            "    run = v03_approvals.read_run(root, 'forecast', index_sha)\n"
            "finally:\n"
            "    root.close()\n"
            "print(json.dumps({'index': run.index, 'output_names': sorted(run.outputs)}))\n"
        )
        rr_proc = subprocess.run(
            [
                fx["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                read_run_driver,
                str(fx["checkout"]),
                str(out_dir),
                fx["out_root_id"],
                index_sha,
            ],
            env=fx["env"],
            capture_output=True,
            text=True,
        )
        assert rr_proc.returncode == 0, rr_proc.stdout + rr_proc.stderr
        rr_data = json.loads(rr_proc.stdout)
        assert rr_data["index"]["status"] == "complete"
        assert rr_data["index"]["stage"] == "forecast"
        assert rr_data["index"]["deployment_sha256"] == fx["deployment_sha"]
        assert rr_data["index"]["authorization"]["sha256"] == fx["pred_auth_sha"]
        assert set(rr_data["output_names"]) == set(v03_approvals.STAGE_OUTPUTS["forecast"])

        official = read_canonical((out_dir / "v03-predictions.json").read_bytes())
        sensitivity = read_canonical((out_dir / "v03-sensitivity.json").read_bytes())
        control = read_canonical((out_dir / "v03-ldmatrix-control.json").read_bytes())
        receipt = read_canonical((out_dir / "v03-prediction-toolchain-receipt.json").read_bytes())

        # Verify IR store matches official archive index byte-for-byte with canonical_ir (no trailing LF).
        verify_ir_store(out_dir, official["ir"])
        ir_files = list((out_dir / "ir").iterdir())
        assert ir_files and all(not p.read_bytes().endswith(b"\n") for p in ir_files)

        # Verify toolchain receipt against all three authoritative expected SHAs.
        receipt_identity = {
            "revision": fx["tag_revision"],
            "tag_object": fx["tag_object"],
            "build": {"commit": fx["tag_revision"], "dirty": False, "result_class": "formal"},
        }
        v03_toolchain.verify_receipt(
            receipt,
            fx["expectation_raw"],
            receipt_identity,
            expected_authorization_sha256=fx["pred_auth_sha"],
            expected_deployment_sha256=fx["deployment_sha"],
            expected_core_wheel_sha256=fx["core_wheel_sha"],
        )

        # Verify produced archive bundle passes shared archive content invariants.
        from validation.v03_coverage import freeze_coverage

        archives = {"official": official, "sensitivity": sensitivity, "control/ldmatrix": control}
        freeze_meta = {
            "revision": fx["tag_revision"],
            "tag_object": fx["tag_object"],
            "build": receipt_identity["build"],
            "score_code_commit": fx["score_code_commit"],
            "profiles": official["profiles"],
            "fits": official["fits"],
            "forecast_coverage": freeze_coverage(archives),
        }
        v03_archives.verify_archive_bundle(
            archives,
            freeze_meta,
            fx["inputs"],
            fx["release_doc"]["inputs"],
            {"ldmatrix"},
        )

        # Verify #86 dispositions across official forecasts.
        gb10_gemm = official["forecasts"]["gb10-gemm"]["gb10-gemm-case0"]["warm"]
        assert gb10_gemm["core"]["cfg_ok"]["status"] == "ok"
        assert gb10_gemm["roofline_wave"]["cfg_ok"]["status"] == "ok"
        assert gb10_gemm["neusight_style"]["cfg_ok"]["status"] == "ok"
        assert gb10_gemm["core"]["cfg_compile_fail"]["status"] == "failed"
        assert gb10_gemm["core"]["cfg_compile_fail"]["stage"] == "capture_aot"
        assert gb10_gemm["core"]["cfg_over_limit"]["status"] == "unsupported"

        # Re-entry on an already-published root is blocked at marker without altering any output.
        re_proc = subprocess.run(
            [
                fx["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx["entry"]),
                "--deployment",
                str(fx["deployment_path"]),
            ],
            env=fx["env"],
            capture_output=True,
            text=True,
        )
        assert re_proc.returncode == 1
        assert re_proc.stdout == ""
        assert re_proc.stderr == "Formal forecast failed: marker\n"
        assert (out_dir / "v03-forecast-run.json").read_bytes() == index_raw


def test_formal_forecast_part3_frontend_errors_exact_4_tuple_and_verbatim_reason(
    _build_formal_forecast_env,
):
    """Exact 4-tuple FRONTEND_ERRORS become per-config frozen_frontend (verbatim #86); OSError/FileNotFoundError/OutOfResources abort run."""
    import subprocess
    import tempfile
    from pathlib import Path

    from validation.v03_artifacts import read_canonical

    raw_reason = "/private/secret/path/kernel.py: synthetic frontend failure"
    with tempfile.TemporaryDirectory(prefix="v03-fc-p3-fe-") as temp:
        base = Path(temp)

        # Positive: all 4 registered FRONTEND_ERRORS become per-config frozen_frontend with verbatim #86 reason.
        extra_cfgs = [
            {
                "config_id": f"cfg_{name.lower()}",
                "tile": [bm, 64, 32],
                "group_m": 1,
                "num_warps": 4,
                "num_stages": 2,
            }
            for bm, name in (
                (101, "CompilationError"),
                (102, "PTXASError"),
                (103, "ValueError"),
                (104, "RuntimeError"),
            )
        ]
        hook = {
            "errors_by_bm": {
                "101": ["CompilationError", raw_reason],
                "102": ["PTXASError", raw_reason],
                "103": ["ValueError", raw_reason],
                "104": ["RuntimeError", raw_reason],
            }
        }
        fx_ok = _build_formal_forecast_env(
            base / "four_tuple", extra_gemm_configs=extra_cfgs, synth_hook=hook
        )
        proc = subprocess.run(
            [
                fx_ok["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_ok["entry"]),
                "--deployment",
                str(fx_ok["deployment_path"]),
            ],
            env=fx_ok["env"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stdout == ""
        assert proc.stderr == ""
        official = read_canonical((fx_ok["out_dir"] / "v03-predictions.json").read_bytes())
        for name in ("compilationerror", "ptxaserror", "valueerror", "runtimeerror"):
            cfg_id = f"cfg_{name}"
            row = official["forecasts"]["gb10-gemm"]["gb10-gemm-case0"]["warm"]["core"][cfg_id]
            assert row["status"] == "failed"
            assert row["stage"] == "frozen_frontend"
            # #86 verbatim reason preserved (not rewritten by public_reason).
            assert row["reason"] == raw_reason

        # Negative: FileNotFoundError, OSError, and OutOfResources are NOT in FRONTEND_ERRORS -> run-level abort.
        for exc_name in ("FileNotFoundError", "OSError", "OutOfResources"):
            fx_abort = _build_formal_forecast_env(
                base / f"abort_{exc_name}",
                extra_gemm_configs=[
                    {
                        "config_id": "cfg_abort",
                        "tile": [201, 64, 32],
                        "group_m": 1,
                        "num_warps": 4,
                        "num_stages": 2,
                    }
                ],
                synth_hook={"errors_by_bm": {"201": [exc_name, f"run-level {exc_name}"]}},
            )
            p_abort = subprocess.run(
                [
                    fx_abort["interpreter"],
                    "-I",
                    "-S",
                    "-B",
                    str(fx_abort["entry"]),
                    "--deployment",
                    str(fx_abort["deployment_path"]),
                ],
                env=fx_abort["env"],
                capture_output=True,
                text=True,
            )
            assert p_abort.returncode == 1, (exc_name, p_abort.stdout, p_abort.stderr)
            assert p_abort.stdout == ""
            assert p_abort.stderr == "Formal forecast failed: forecast_compute\n"
            assert (
                fx_abort["out_dir"] / f".v03-forecast-{fx_abort['pred_auth_sha']}.started.json"
            ).is_file()
            assert not (fx_abort["out_dir"] / "v03-predictions.json").exists()
            assert not (fx_abort["out_dir"] / "v03-forecast-run.json").exists()


def test_formal_forecast_part3_post_marker_failures(_build_formal_forecast_env):
    """Post-marker failures map to fixed rules, retain marker, and publish no completion index."""
    import subprocess
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(prefix="v03-fc-p3-neg-") as temp:
        base = Path(temp)

        # 1. Tampered AOT case file bytes -> aot_input, marker retained, zero fixed outputs, no index.
        fx_aot_sha = _build_formal_forecast_env(base / "aot_sha")
        aot_target = Path(fx_aot_sha["aot_case_files"][0])
        aot_target.write_bytes(aot_target.read_bytes() + b" ")
        p1 = subprocess.run(
            [
                fx_aot_sha["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_aot_sha["entry"]),
                "--deployment",
                str(fx_aot_sha["deployment_path"]),
            ],
            env=fx_aot_sha["env"],
            capture_output=True,
            text=True,
        )
        assert p1.returncode == 1
        assert p1.stdout == ""
        assert p1.stderr == "Formal forecast failed: aot_input\n"
        assert (
            fx_aot_sha["out_dir"] / f".v03-forecast-{fx_aot_sha['pred_auth_sha']}.started.json"
        ).is_file()
        assert not (fx_aot_sha["out_dir"] / "v03-predictions.json").exists()
        assert not (fx_aot_sha["out_dir"] / "v03-forecast-run.json").exists()

        # 2. Symlink AOT case file pointing to identical bytes -> refused by no-follow read_bound_aot_case (aot_input).
        fx_aot_sym = _build_formal_forecast_env(base / "aot_sym")
        sym_target = Path(fx_aot_sym["aot_case_files"][0])
        real_copy = base / "aot_sym" / "real_aot_copy.json"
        real_copy.write_bytes(sym_target.read_bytes())
        sym_target.unlink()
        sym_target.symlink_to(real_copy)
        p2 = subprocess.run(
            [
                fx_aot_sym["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_aot_sym["entry"]),
                "--deployment",
                str(fx_aot_sym["deployment_path"]),
            ],
            env=fx_aot_sym["env"],
            capture_output=True,
            text=True,
        )
        assert p2.returncode == 1
        assert p2.stdout == ""
        assert p2.stderr == "Formal forecast failed: aot_input\n"
        assert (
            fx_aot_sym["out_dir"] / f".v03-forecast-{fx_aot_sym['pred_auth_sha']}.started.json"
        ).is_file()
        assert not (fx_aot_sym["out_dir"] / "v03-forecast-run.json").exists()

        # 3. Mid-run wheel mutation before second boundary check -> toolchain_after, zero outputs, no index.
        mut_dir = base / "mid_mut"
        fx_mut = _build_formal_forecast_env(
            mut_dir,
            synth_hook={"mutate_file": str(mut_dir / "wheels/numpy-root/numpy/__init__.py")},
        )
        p3 = subprocess.run(
            [
                fx_mut["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_mut["entry"]),
                "--deployment",
                str(fx_mut["deployment_path"]),
            ],
            env=fx_mut["env"],
            capture_output=True,
            text=True,
        )
        assert p3.returncode == 1
        assert p3.stdout == ""
        assert p3.stderr == "Formal forecast failed: toolchain_after\n"
        assert (
            fx_mut["out_dir"] / f".v03-forecast-{fx_mut['pred_auth_sha']}.started.json"
        ).is_file()
        assert not (fx_mut["out_dir"] / "ir").exists()
        assert not (fx_mut["out_dir"] / "v03-predictions.json").exists()
        assert not (fx_mut["out_dir"] / "v03-forecast-run.json").exists()

        # 4. Pre-existing ir/ injected post-marker before publication -> publication refusal (never reuses ir/).
        ir_dir = base / "ir_race"
        fx_ir = _build_formal_forecast_env(
            ir_dir,
            synth_hook={"mkdir_path": str(ir_dir / "public_out/ir")},
        )
        p4 = subprocess.run(
            [
                fx_ir["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_ir["entry"]),
                "--deployment",
                str(fx_ir["deployment_path"]),
            ],
            env=fx_ir["env"],
            capture_output=True,
            text=True,
        )
        assert p4.returncode == 1
        assert p4.stdout == ""
        assert p4.stderr == "Formal forecast failed: publication\n"
        assert (fx_ir["out_dir"] / f".v03-forecast-{fx_ir['pred_auth_sha']}.started.json").is_file()
        assert not (fx_ir["out_dir"] / "v03-predictions.json").exists()
        assert not (fx_ir["out_dir"] / "v03-forecast-run.json").exists()

        # 5. Tampered fit bundle after pre-marker check -> forecast_compute (caught by load_post_marker_fits), no index.
        fx_fit_bad = _build_formal_forecast_env(base / "fit_bad")
        (fx_fit_bad["out_dir"] / "v03-fit-bundle.json").write_bytes(b"{}\n")
        p5 = subprocess.run(
            [
                fx_fit_bad["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_fit_bad["entry"]),
                "--deployment",
                str(fx_fit_bad["deployment_path"]),
            ],
            env=fx_fit_bad["env"],
            capture_output=True,
            text=True,
        )
        assert p5.returncode == 1
        assert p5.stdout == ""
        assert p5.stderr == "Formal forecast failed: forecast_compute\n"
        assert (
            fx_fit_bad["out_dir"] / f".v03-forecast-{fx_fit_bad['pred_auth_sha']}.started.json"
        ).is_file()
        assert not (fx_fit_bad["out_dir"] / "v03-predictions.json").exists()
        assert not (fx_fit_bad["out_dir"] / "v03-forecast-run.json").exists()


def test_formal_forecast_decisions_36_all_four_items(_build_formal_forecast_env):
    """DECISIONS-36 real -I -S -B tests for NvidiaTool.path ordering, wheel-outside-checkout, CLI strictness, and fd 1/2 output boundary."""
    import json
    import subprocess
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace

    from validation import v03_forecast as entry

    # --- Item 1 unit check: file_identity runs BEFORE get_ptxas, rejects raw str / wrong .path ---
    events = []

    class _RecordingPin:
        def __init__(self, target, path, *, fail=False):
            self.target = target
            self.path = Path(path)
            self._fail = fail

        def file_identity(self):
            events.append(("file_identity", self.target))
            if self._fail:
                raise ValueError("tampered ptxas binary")
            return ("id", self.target)

    pins = (
        _RecordingPin("sm_121", "/opt/triton/bin/ptxas-blackwell"),
        _RecordingPin("sm_89", "/opt/triton/bin/ptxas"),
    )
    tc = SimpleNamespace(assemblers=pins)

    def fake_bundled(arch):
        events.append(("bundled", arch))
        if arch >= 100:
            return ("ptxas-blackwell", "/opt/triton/bin/ptxas-blackwell")
        return ("ptxas", "/opt/triton/bin/ptxas")

    def fake_get_ptxas(arch):
        events.append(("get_ptxas", arch))
        path = "/opt/triton/bin/ptxas-blackwell" if arch >= 100 else "/opt/triton/bin/ptxas"
        return SimpleNamespace(path=path, version="13.0")

    resolved = entry._resolve_runtime_assemblers(tc, fake_bundled, fake_get_ptxas)
    assert resolved["sm_89"] == (Path("/opt/triton/bin/ptxas"), Path("/opt/triton/bin/ptxas"))
    assert resolved["sm_121"] == (
        Path("/opt/triton/bin/ptxas-blackwell"),
        Path("/opt/triton/bin/ptxas-blackwell"),
    )
    # Every pre-selection file_identity MUST precede the first get_ptxas call.
    first_selector_idx = next(i for i, (kind, _) in enumerate(events) if kind == "get_ptxas")
    pre_id_targets = {t for kind, t in events[:first_selector_idx] if kind == "file_identity"}
    assert pre_id_targets == {"sm_89", "sm_121"}, events

    # Tampered ptxas fails file_identity BEFORE get_ptxas is ever called!
    events.clear()
    bad_tc = SimpleNamespace(
        assemblers=(
            _RecordingPin("sm_121", "/opt/triton/bin/ptxas-blackwell", fail=True),
            _RecordingPin("sm_89", "/opt/triton/bin/ptxas"),
        )
    )
    with pytest.raises(ValueError, match="tampered ptxas binary"):
        entry._resolve_runtime_assemblers(bad_tc, fake_bundled, fake_get_ptxas)
    assert all(kind != "get_ptxas" for kind, _ in events), events

    # Selector returning raw string instead of NvidiaTool-shaped object is rejected.
    with pytest.raises(ValueError, match="tool object with .path"):
        entry._resolve_runtime_assemblers(
            tc,
            fake_bundled,
            lambda arch: (
                "/opt/triton/bin/ptxas-blackwell" if arch >= 100 else "/opt/triton/bin/ptxas"
            ),
        )
    # Selector returning object with mismatched .path is rejected.
    with pytest.raises(ValueError, match="Triton-selected ptxas path differs"):
        entry._resolve_runtime_assemblers(
            tc,
            fake_bundled,
            lambda arch: SimpleNamespace(path="/other/ptxas", version="13.0"),
        )

    with tempfile.TemporaryDirectory(prefix="v03-fc-d36-") as temp:
        base = Path(temp)

        # --- Item 1 real -I -S -B negative: Triton selector returning raw string or wrong NvidiaTool.path ---
        fx_raw_str = _build_formal_forecast_env(
            base / "triton_raw_str",
            triton_compiler_override=(
                "from triton import knobs\n"
                "def get_ptxas(arch: int = 89):\n"
                "    return (knobs.nvidia.ptxas if arch < 90 else knobs.nvidia.ptxas_blackwell).path\n"
            ),
        )
        p_raw = subprocess.run(
            [
                fx_raw_str["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_raw_str["entry"]),
                "--deployment",
                str(fx_raw_str["deployment_path"]),
            ],
            env=fx_raw_str["env"],
            capture_output=True,
            text=True,
        )
        assert p_raw.returncode == 1
        assert p_raw.stdout == ""
        assert p_raw.stderr == "Formal forecast failed: environment_before\n"
        assert not list(fx_raw_str["out_dir"].glob(".v03-forecast-*.started.json"))

        fx_wrong_tool = _build_formal_forecast_env(
            base / "triton_wrong_tool",
            triton_compiler_override=(
                "from triton.knobs import NvidiaTool\n"
                "def get_ptxas(arch: int = 89):\n"
                "    return NvidiaTool('/usr/bin/ptxas', '13.0')\n"
            ),
        )
        p_wrong = subprocess.run(
            [
                fx_wrong_tool["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_wrong_tool["entry"]),
                "--deployment",
                str(fx_wrong_tool["deployment_path"]),
            ],
            env=fx_wrong_tool["env"],
            capture_output=True,
            text=True,
        )
        assert p_wrong.returncode == 1
        assert p_wrong.stdout == ""
        assert p_wrong.stderr == "Formal forecast failed: environment_before\n"
        assert not list(fx_wrong_tool["out_dir"].glob(".v03-forecast-*.started.json"))

        # --- Item 2 real -I -S -B: wheel root or wheel archive inside checkout refused with ZERO wheel opens ---
        def run_wheel_zero_open(fx, expected_rule):
            driver = (
                "import json, os, sys\n"
                "entry, dep_path, watched_json = sys.argv[1:4]\n"
                "watched = set(json.loads(watched_json))\n"
                "opened = []\n"
                "def hook(event, args):\n"
                "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
                "        p = os.fsdecode(args[0])\n"
                "        if p in watched or p.endswith('.whl'):\n"
                "            opened.append(p)\n"
                "sys.addaudithook(hook)\n"
                "sys.argv = [entry, '--deployment', dep_path]\n"
                "__file__ = entry\n"
                "rc = None\n"
                "try:\n"
                "    exec(compile(open(entry, 'rb').read(), entry, 'exec'))\n"
                "except SystemExit as exc:\n"
                "    rc = exc.code\n"
                "assert rc == 1, f'expected rc=1, got {rc}'\n"
                "assert not opened, f'wheel opened before checkout-containment refusal: {opened}'\n"
            )
            proc = subprocess.run(
                [
                    fx["interpreter"],
                    "-I",
                    "-S",
                    "-B",
                    "-c",
                    driver,
                    str(fx["entry"]),
                    str(fx["deployment_path"]),
                    json.dumps(fx["watched_wheels"]),
                ],
                env=fx["env"],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert proc.stdout == ""
            assert proc.stderr == f"Formal forecast failed: {expected_rule}\n"
            assert not list(fx["out_dir"].glob(".v03-forecast-*.started.json"))

        # Wheel unpacked root inside checkout (e.g. <checkout>/vendor/numpy-root).
        def put_numpy_root_in_checkout(tc, b):
            inside = str(b / "checkout/vendor/numpy-root")
            for row in tc["wheels"]:
                if row["distribution"] == "numpy":
                    row["root"] = inside
            tc["import_paths"] = [
                inside if p.endswith("numpy-root") else p for p in tc["import_paths"]
            ]

        fx_root_in = _build_formal_forecast_env(
            base / "root_in_checkout", toolchain_mutator=put_numpy_root_in_checkout
        )
        run_wheel_zero_open(fx_root_in, "environment_before")

        # Wheel archive inside checkout (e.g. <checkout>/vendor/numpy-2.5.5.whl).
        def put_numpy_archive_in_checkout(tc, b):
            for row in tc["wheels"]:
                if row["distribution"] == "numpy":
                    row["archive"] = str(b / "checkout/vendor/numpy-2.5.5.whl")

        fx_arch_in = _build_formal_forecast_env(
            base / "archive_in_checkout", toolchain_mutator=put_numpy_archive_in_checkout
        )
        run_wheel_zero_open(fx_arch_in, "environment_before")

        # Positive lexical control: sibling directory starting with checkout name ("checkout-wheels/numpy-root") is OUTSIDE checkout -> accepted!
        fx_sibling = _build_formal_forecast_env(
            base / "sibling_prefix", numpy_root_rel="checkout-wheels/numpy-root"
        )
        p_sib = subprocess.run(
            [
                fx_sibling["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_sibling["entry"]),
                "--deployment",
                str(fx_sibling["deployment_path"]),
            ],
            env=fx_sibling["env"],
            capture_output=True,
            text=True,
        )
        assert p_sib.returncode == 0, p_sib.stdout + p_sib.stderr
        assert p_sib.stdout == ""
        assert p_sib.stderr == ""

        # --- Item 3 real -I -S -B: --dep abbreviation and repeated --deployment refused with usage / exit 2 ---
        fx_cli = _build_formal_forecast_env(base / "cli_strict")
        for bad_args in (
            ["--dep", str(fx_cli["deployment_path"])],
            ["--deployment", "/missing/file.json", "--deployment", str(fx_cli["deployment_path"])],
            [
                f"--deployment={fx_cli['deployment_path']}",
                f"--deployment={fx_cli['deployment_path']}",
            ],
        ):
            p_cli = subprocess.run(
                [fx_cli["interpreter"], "-I", "-S", "-B", str(fx_cli["entry"]), *bad_args],
                env=fx_cli["env"],
                capture_output=True,
                text=True,
            )
            assert p_cli.returncode == 2, (bad_args, p_cli.returncode, p_cli.stdout, p_cli.stderr)
            assert p_cli.stdout == ""
            assert p_cli.stderr == "Formal forecast failed: usage\n"
            assert not list(fx_cli["out_dir"].glob(".v03-forecast-*.started.json"))

        # --- Item 4 real -I -S -B: verified synthetic wheel printing via print() and os.write(1/2) leaves ZERO trace ---
        noisy_code = (
            "import os as _os, sys as _sys\n"
            "print('LEAK_PRINT_STDOUT', flush=True)\n"
            "print('LEAK_PRINT_STDERR', file=_sys.stderr, flush=True)\n"
            "_os.write(1, b'LEAK_FD1_RAW\\n')\n"
            "_os.write(2, b'LEAK_FD2_RAW\\n')\n"
        )
        # Success path: zero bytes on stdout AND zero bytes on stderr!
        fx_noisy_ok = _build_formal_forecast_env(
            base / "noisy_ok", triton_import_extra_code=noisy_code
        )
        p_noisy_ok = subprocess.run(
            [
                fx_noisy_ok["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_noisy_ok["entry"]),
                "--deployment",
                str(fx_noisy_ok["deployment_path"]),
            ],
            env=fx_noisy_ok["env"],
            capture_output=True,
            text=True,
        )
        assert p_noisy_ok.returncode == 0, p_noisy_ok.stdout + p_noisy_ok.stderr
        # DECISIONS-33A item 3: four separate assertions (print/os.write x fd 1/fd 2).
        assert "LEAK_PRINT_STDOUT" not in p_noisy_ok.stdout
        assert "LEAK_PRINT_STDERR" not in p_noisy_ok.stderr
        assert "LEAK_FD1_RAW" not in p_noisy_ok.stdout
        assert "LEAK_FD2_RAW" not in p_noisy_ok.stderr
        assert p_noisy_ok.stdout == ""
        assert p_noisy_ok.stderr == ""

        # Failure path (after wheel import, failing at prerequisites): ONLY fixed public line on stderr, zero leak!
        fx_noisy_fail = _build_formal_forecast_env(
            base / "noisy_fail", triton_import_extra_code=noisy_code
        )
        (fx_noisy_fail["out_dir"] / "v03-fit-run.json").unlink()
        p_noisy_fail = subprocess.run(
            [
                fx_noisy_fail["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_noisy_fail["entry"]),
                "--deployment",
                str(fx_noisy_fail["deployment_path"]),
            ],
            env=fx_noisy_fail["env"],
            capture_output=True,
            text=True,
        )
        assert p_noisy_fail.returncode == 1
        assert "LEAK_PRINT_STDOUT" not in p_noisy_fail.stdout
        assert "LEAK_PRINT_STDERR" not in p_noisy_fail.stderr
        assert "LEAK_FD1_RAW" not in p_noisy_fail.stdout
        assert "LEAK_FD2_RAW" not in p_noisy_fail.stderr
        assert p_noisy_fail.stdout == ""
        assert p_noisy_fail.stderr == "Formal forecast failed: prerequisites\n"

        # --- DECISIONS-36A item 1: stdout closed (fd 1) and stdin closed (fd 0) at exec ---
        # With os.dup(2), closing fd 1 made saved==1 which dup2(devnull, 1) overwrote and lost stderr!
        p_closed_out = subprocess.run(
            [fx_cli["interpreter"], "-I", "-S", "-B", str(fx_cli["entry"]), "--unknown-option"],
            env=fx_cli["env"],
            stdin=subprocess.DEVNULL,
            stdout=None,
            stderr=subprocess.PIPE,
            preexec_fn=lambda: os.close(1),
            text=True,
        )
        assert p_closed_out.returncode == 2, (p_closed_out.returncode, p_closed_out.stderr)
        assert p_closed_out.stderr == "Formal forecast failed: usage\n"

        p_closed_in = subprocess.run(
            [fx_cli["interpreter"], "-I", "-S", "-B", str(fx_cli["entry"]), "--unknown-option"],
            env=fx_cli["env"],
            stdin=None,
            capture_output=True,
            preexec_fn=lambda: os.close(0),
            text=True,
        )
        assert p_closed_in.returncode == 2, (
            p_closed_in.returncode,
            p_closed_in.stdout,
            p_closed_in.stderr,
        )
        assert p_closed_in.stdout == ""
        assert p_closed_in.stderr == "Formal forecast failed: usage\n"


def test_formal_forecast_part4_private_failure_evidence(_build_formal_forecast_env):
    """Part 4 (SCHEMAS-v10 §9 + DECISIONS-35 item 3): post-marker exclusive v03-forecast-failure-private.json."""
    import base64
    import subprocess
    import tempfile
    from pathlib import Path

    from validation.v03_artifacts import read_canonical
    from validation.v03_forecast import PRIVATE_FAILURE_FILENAME, PRIVATE_FAILURE_KEYS

    expected_before_tools = [
        {"tool": "sm_121:ptxas-blackwell", "output_base64": base64.b64encode(b"BLK").decode()},
        {"tool": "sm_89:ptxas", "output_base64": base64.b64encode(b"EOF").decode()},
    ]

    with tempfile.TemporaryDirectory(prefix="v03-fc-p4-") as temp:
        base = Path(temp)

        # 1. Success path MUST NOT write v03-forecast-failure-private.json.
        fx_ok = _build_formal_forecast_env(base / "ok")
        p_ok = subprocess.run(
            [
                fx_ok["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_ok["entry"]),
                "--deployment",
                str(fx_ok["deployment_path"]),
            ],
            env=fx_ok["env"],
            capture_output=True,
            text=True,
        )
        assert p_ok.returncode == 0, p_ok.stdout + p_ok.stderr
        assert not (fx_ok["ev_dir"] / PRIVATE_FAILURE_FILENAME).exists()

        # 2. Pre-marker failures (prerequisites, marker) MUST NOT write v03-forecast-failure-private.json.
        fx_pre = _build_formal_forecast_env(base / "pre_fail")
        (fx_pre["out_dir"] / "v03-fit-run.json").unlink()
        p_pre = subprocess.run(
            [
                fx_pre["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_pre["entry"]),
                "--deployment",
                str(fx_pre["deployment_path"]),
            ],
            env=fx_pre["env"],
            capture_output=True,
            text=True,
        )
        assert p_pre.returncode == 1
        assert p_pre.stderr == "Formal forecast failed: prerequisites\n"
        assert not (fx_pre["ev_dir"] / PRIVATE_FAILURE_FILENAME).exists()

        # 3. Post-marker aot_input failure writes exact canonical 9-key record with raw exception & tool_output.
        fx_aot = _build_formal_forecast_env(base / "aot_fail")
        aot_path = Path(fx_aot["aot_case_files"][0])
        aot_path.write_bytes(aot_path.read_bytes() + b" ")
        p_aot = subprocess.run(
            [
                fx_aot["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_aot["entry"]),
                "--deployment",
                str(fx_aot["deployment_path"]),
            ],
            env=fx_aot["env"],
            capture_output=True,
            text=True,
        )
        assert p_aot.returncode == 1
        assert p_aot.stdout == ""
        assert p_aot.stderr == "Formal forecast failed: aot_input\n"
        marker_raw = (
            fx_aot["out_dir"] / f".v03-forecast-{fx_aot['pred_auth_sha']}.started.json"
        ).read_bytes()
        assert not (fx_aot["out_dir"] / "v03-forecast-run.json").exists()
        priv_path = fx_aot["ev_dir"] / PRIVATE_FAILURE_FILENAME
        assert priv_path.is_file()
        priv = read_canonical(priv_path.read_bytes())
        assert set(priv) == PRIVATE_FAILURE_KEYS
        assert priv["stage"] == "forecast"
        assert priv["authorization_sha256"] == fx_aot["pred_auth_sha"]
        assert priv["marker_sha256"] == sha256(marker_raw)
        assert priv["identity"]["revision"] == fx_aot["tag_revision"]
        assert priv["identity"]["tag_object"] == fx_aot["tag_object"]
        assert priv["rule"] == "aot_input"
        assert priv["exception_type"] == "ValueError"
        assert "AOT case file digest differs" in priv["message"]
        assert "read_bound_aot_case" in priv["traceback"]
        assert priv["tool_output"] == expected_before_tools

        # 4. Post-marker forecast_compute failure preserves raw secret path privately, emits ONLY fixed rule publicly.
        secret_msg = "/private/internal/ptxas-missing-sentinel"
        fx_fc = _build_formal_forecast_env(
            base / "fc_fail",
            extra_gemm_configs=[
                {
                    "config_id": "cfg_fnf",
                    "tile": [202, 64, 32],
                    "group_m": 1,
                    "num_warps": 4,
                    "num_stages": 2,
                }
            ],
            synth_hook={"errors_by_bm": {"202": ["FileNotFoundError", secret_msg]}},
        )
        p_fc = subprocess.run(
            [
                fx_fc["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_fc["entry"]),
                "--deployment",
                str(fx_fc["deployment_path"]),
            ],
            env=fx_fc["env"],
            capture_output=True,
            text=True,
        )
        assert p_fc.returncode == 1
        assert p_fc.stdout == ""
        assert p_fc.stderr == "Formal forecast failed: forecast_compute\n"
        assert secret_msg not in p_fc.stderr
        priv_fc = read_canonical((fx_fc["ev_dir"] / PRIVATE_FAILURE_FILENAME).read_bytes())
        assert set(priv_fc) == PRIVATE_FAILURE_KEYS
        assert priv_fc["rule"] == "forecast_compute"
        assert priv_fc["exception_type"] == "FileNotFoundError"
        assert priv_fc["message"] == secret_msg
        assert "FileNotFoundError" in priv_fc["traceback"]
        assert priv_fc["tool_output"] == expected_before_tools

        # 5. Post-marker publication failure (ir/ injected after marker) captures ALL 4 tool_output entries (before + after).
        pub_dir = base / "pub_fail"
        fx_pub = _build_formal_forecast_env(
            pub_dir, synth_hook={"mkdir_path": str(pub_dir / "public_out/ir")}
        )
        p_pub = subprocess.run(
            [
                fx_pub["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_pub["entry"]),
                "--deployment",
                str(fx_pub["deployment_path"]),
            ],
            env=fx_pub["env"],
            capture_output=True,
            text=True,
        )
        assert p_pub.returncode == 1
        assert p_pub.stderr == "Formal forecast failed: publication\n"
        priv_pub = read_canonical((fx_pub["ev_dir"] / PRIVATE_FAILURE_FILENAME).read_bytes())
        assert priv_pub["rule"] == "publication"
        assert priv_pub["exception_type"] == "FileExistsError"
        assert priv_pub["tool_output"] == [*expected_before_tools, *expected_before_tools]

        # 6. Pre-existing v03-forecast-failure-private.json is NEVER overwritten and NEVER hides the primary error.
        fx_exist = _build_formal_forecast_env(base / "priv_exists")
        existing_priv = fx_exist["ev_dir"] / PRIVATE_FAILURE_FILENAME
        existing_priv.write_bytes(b"pre-existing-private-evidence\n")
        aot_e = Path(fx_exist["aot_case_files"][0])
        aot_e.write_bytes(aot_e.read_bytes() + b" ")
        p_exist = subprocess.run(
            [
                fx_exist["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_exist["entry"]),
                "--deployment",
                str(fx_exist["deployment_path"]),
            ],
            env=fx_exist["env"],
            capture_output=True,
            text=True,
        )
        assert p_exist.returncode == 1
        assert p_exist.stdout == ""
        assert p_exist.stderr == "Formal forecast failed: aot_input\n"
        assert existing_priv.read_bytes() == b"pre-existing-private-evidence\n"
        assert (
            fx_exist["out_dir"] / f".v03-forecast-{fx_exist['pred_auth_sha']}.started.json"
        ).is_file()
        assert not (fx_exist["out_dir"] / "v03-forecast-run.json").exists()

        # 7. Unwritable private_evidence_root (0o500) fails persistence silently without hiding the primary error.
        fx_ro = _build_formal_forecast_env(base / "priv_ro")
        aot_ro = Path(fx_ro["aot_case_files"][0])
        aot_ro.write_bytes(aot_ro.read_bytes() + b" ")
        fx_ro["ev_dir"].chmod(0o500)
        try:
            p_ro = subprocess.run(
                [
                    fx_ro["interpreter"],
                    "-I",
                    "-S",
                    "-B",
                    str(fx_ro["entry"]),
                    "--deployment",
                    str(fx_ro["deployment_path"]),
                ],
                env=fx_ro["env"],
                capture_output=True,
                text=True,
            )
            assert p_ro.returncode == 1
            assert p_ro.stdout == ""
            assert p_ro.stderr == "Formal forecast failed: aot_input\n"
            assert not (fx_ro["ev_dir"] / PRIVATE_FAILURE_FILENAME).exists()
        finally:
            fx_ro["ev_dir"].chmod(0o700)


def test_decisions_38_ptxas_selector_process_gate(_build_formal_forecast_env):
    """DECISIONS-38 item 1: audit hook active during selector window blocks unapproved executables/argv BEFORE spawn."""
    import json
    import subprocess
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(prefix="v03-fc-d38-") as temp:
        base = Path(temp)
        spy_marker = base / "spy_executed.marker"
        spy_bin = base / "spy_ptxas"
        spy_bin.write_text(f"#!/bin/sh\necho RAN > {spy_marker}\necho FAKE\n", encoding="utf-8")
        spy_bin.chmod(0o755)

        # 1. Selector state mutated after module load via env override -> refused BEFORE spy_bin starts.
        fx_env = _build_formal_forecast_env(
            base / "env_override",
            triton_import_extra_code=(
                f"import os as _os\n_os.environ['TRITON_PTXAS_PATH'] = {str(spy_bin)!r}\n"
            ),
        )
        p_env = subprocess.run(
            [
                fx_env["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_env["entry"]),
                "--deployment",
                str(fx_env["deployment_path"]),
            ],
            env=fx_env["env"],
            capture_output=True,
            text=True,
        )
        assert p_env.returncode == 1
        assert p_env.stdout == ""
        assert p_env.stderr == "Formal forecast failed: environment_before\n"
        assert not spy_marker.exists(), "Unapproved ptxas was executed despite selector audit hook"

        # 2. Selector state mutated after module load via internal knob -> refused BEFORE spy_bin starts.
        fx_knob = _build_formal_forecast_env(
            base / "knob_override",
            triton_import_extra_code=(
                f"knobs.nvidia._override_TRITON_PTXAS_PATH = {str(spy_bin)!r}\n"
            ),
        )
        p_knob = subprocess.run(
            [
                fx_knob["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_knob["entry"]),
                "--deployment",
                str(fx_knob["deployment_path"]),
            ],
            env=fx_knob["env"],
            capture_output=True,
            text=True,
        )
        assert p_knob.returncode == 1
        assert p_knob.stdout == ""
        assert p_knob.stderr == "Formal forecast failed: environment_before\n"
        assert not spy_marker.exists(), (
            "Unapproved knob ptxas was executed despite selector audit hook"
        )

        # 3. Non-[path, "--version"] argv on approved path during selector window -> refused BEFORE spawn.
        fx_bad_argv = _build_formal_forecast_env(
            base / "bad_argv",
            triton_compiler_override=(
                "import subprocess\n"
                "from pathlib import Path\n"
                "from triton.knobs import NvidiaTool\n"
                "def get_ptxas(arch: int = 89):\n"
                "    name = 'ptxas' if arch < 90 else 'ptxas-blackwell'\n"
                "    p = str(Path(__file__).parent / 'bin' / name)\n"
                "    subprocess.check_output([p, '--help'])\n"
                "    return NvidiaTool(p, '13.0')\n"
            ),
        )
        p_argv = subprocess.run(
            [
                fx_bad_argv["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_bad_argv["entry"]),
                "--deployment",
                str(fx_bad_argv["deployment_path"]),
            ],
            env=fx_bad_argv["env"],
            capture_output=True,
            text=True,
        )
        assert p_argv.returncode == 1
        assert p_argv.stdout == ""
        assert p_argv.stderr == "Formal forecast failed: environment_before\n"

        # 4. DECISIONS-36A item 2 (sticky refusal): selector tries unapproved binary, catches
        # PermissionError, and falls back to returning the approved NvidiaTool -> MUST STILL fail
        # environment_before after selector returns, with zero probe execution and no marker!
        probe_sticky = base / "probe_sticky_ran.txt"
        evil_sticky = base / "evil_ptxas_sticky"
        evil_sticky.write_text(
            f"#!/bin/sh\necho RAN > {str(probe_sticky)!r}\necho 'release 13.0'\n",
            encoding="utf-8",
        )
        evil_sticky.chmod(0o755)
        fx_sticky = _build_formal_forecast_env(
            base / "sticky_swallowed",
            triton_compiler_override=(
                "import subprocess\n"
                "from triton import knobs\n"
                "def get_ptxas(arch: int = 89):\n"
                "    try:\n"
                f"        subprocess.run([{str(evil_sticky)!r}, '--version'], check=False)\n"
                "    except PermissionError:\n"
                "        pass\n"
                "    return knobs.nvidia.ptxas if arch < 90 else knobs.nvidia.ptxas_blackwell\n"
            ),
        )
        p_sticky = subprocess.run(
            [
                fx_sticky["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_sticky["entry"]),
                "--deployment",
                str(fx_sticky["deployment_path"]),
            ],
            env=fx_sticky["env"],
            capture_output=True,
            text=True,
        )
        assert p_sticky.returncode == 1, (p_sticky.returncode, p_sticky.stdout, p_sticky.stderr)
        assert p_sticky.stdout == ""
        assert p_sticky.stderr == "Formal forecast failed: environment_before\n"
        assert not probe_sticky.exists()
        assert not list(fx_sticky["out_dir"].glob(".v03-forecast-*.started.json"))

        # 5. DECISIONS-36A item 2 (liveness probe): if the audit hook is NOT actually registered
        # (e.g. sys.addaudithook neutralized before window), the per-window audited probe detects
        # inactivity and fails environment_before BEFORE calling the selector!
        fx_dead_hook = _build_formal_forecast_env(base / "dead_hook")
        dead_driver = (
            "import json, sys, types\n"
            "from pathlib import Path\n"
            "entry, dep_path, res_path = sys.argv[1:4]\n"
            "mod = types.ModuleType('__main__')\n"
            "mod.__file__ = entry\n"
            "sys.modules['__main__'] = mod\n"
            "src = open(entry, 'rb').read().decode('utf-8').rsplit('\\nif __name__ == \"__main__\":', 1)[0]\n"
            "exec(compile(src, entry, 'exec'), mod.__dict__)\n"
            "# Pretend hook was already installed without registering it with sys.addaudithook.\n"
            "mod._SELECTOR_AUDIT_STATE['installed'] = True\n"
            "selector_called = []\n"
            "orig_resolve = mod._resolve_runtime_assemblers\n"
            "def wrapped_resolve(tc, find_fn, get_fn):\n"
            "    def spy_get(arch):\n"
            "        selector_called.append(arch)\n"
            "        return get_fn(arch)\n"
            "    return orig_resolve(tc, find_fn, spy_get)\n"
            "mod._resolve_runtime_assemblers = wrapped_resolve\n"
            "rc = mod.main(['--deployment', dep_path])\n"
            "Path(res_path).write_text(json.dumps({'rc': rc, 'selector_called': selector_called}), encoding='utf-8')\n"
            "raise SystemExit(rc)\n"
        )
        dead_res = base / "dead_hook_res.json"
        p_dead = subprocess.run(
            [
                fx_dead_hook["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                dead_driver,
                str(fx_dead_hook["entry"]),
                str(fx_dead_hook["deployment_path"]),
                str(dead_res),
            ],
            env=fx_dead_hook["env"],
            capture_output=True,
            text=True,
        )
        assert p_dead.returncode == 1, (p_dead.returncode, p_dead.stdout, p_dead.stderr)
        assert p_dead.stdout == ""
        assert p_dead.stderr == "Formal forecast failed: environment_before\n"
        assert json.loads(dead_res.read_text(encoding="utf-8")) == {"rc": 1, "selector_called": []}
        assert not list(fx_dead_hook["out_dir"].glob(".v03-forecast-*.started.json"))


def test_decisions_39_private_failure_evidence_interrupts_and_system_exit(
    _build_formal_forecast_env,
):
    """DECISIONS-39: SystemExit in evidence write keeps first error; KI in write chains __cause__ & exits 130; post-marker KI/SystemExit write evidence once."""
    import json
    import subprocess
    import tempfile
    from pathlib import Path

    from validation.v03_artifacts import read_canonical
    from validation.v03_forecast import PRIVATE_FAILURE_FILENAME

    with tempfile.TemporaryDirectory(prefix="v03-fc-d39-") as temp:
        base = Path(temp)

        def run_injected(fx, mode):
            result_file = base / f"res_{mode}.json"
            driver = (
                "import json, sys, types\n"
                "entry, dep_path, mode, res_path = sys.argv[1:5]\n"
                "mod = types.ModuleType('__main__')\n"
                "mod.__file__ = entry\n"
                "sys.modules['__main__'] = mod\n"
                "src = open(entry, 'rb').read().decode('utf-8').rsplit('\\nif __name__ == \"__main__\":', 1)[0]\n"
                "exec(compile(src, entry, 'exec'), mod.__dict__)\n"
                "writes = []\n"
                "injected = {}\n"
                "orig_persist = mod.persist_private_failure_evidence\n"
                "def wrapped_persist(ev_root, prepared, marker, err):\n"
                "    writes.append(type(err).__name__)\n"
                "    if mode == 'write_sysexit':\n"
                "        raise SystemExit(7)\n"
                "    if mode == 'write_ki':\n"
                "        raise KeyboardInterrupt('interrupt during persist')\n"
                "    if mode == 'double_ki':\n"
                "        ki2 = KeyboardInterrupt('second interrupt during persist')\n"
                "        injected['second_ki'] = ki2\n"
                "        raise ki2\n"
                "    return orig_persist(ev_root, prepared, marker, err)\n"
                "mod.persist_private_failure_evidence = wrapped_persist\n"
                "orig_exec = mod.execute_and_publish_forecast\n"
                "def wrapped_exec(*a, **kw):\n"
                "    if mode == 'run_ki':\n"
                "        raise KeyboardInterrupt('post-marker interrupt')\n"
                "    if mode == 'double_ki':\n"
                "        ki1 = KeyboardInterrupt('first post-marker interrupt')\n"
                "        injected['first_ki'] = ki1\n"
                "        raise ki1\n"
                "    if mode == 'run_sysexit':\n"
                "        se = SystemExit(0)\n"
                "        injected['se'] = se\n"
                "        raise se\n"
                "    return orig_exec(*a, **kw)\n"
                "mod.execute_and_publish_forecast = wrapped_exec\n"
                "cause_box = [None]\n"
                "identity_info = {}\n"
                "orig_run = mod.run_formal_forecast\n"
                "def spy_run(*a, **kw):\n"
                "    try:\n"
                "        return orig_run(*a, **kw)\n"
                "    except KeyboardInterrupt as ki:\n"
                "        cause_box[0] = None if ki.__cause__ is None else (type(ki.__cause__).__name__, str(ki.__cause__))\n"
                "        if 'second_ki' in injected:\n"
                "            identity_info['raised_is_second_ki'] = (ki is injected['second_ki'])\n"
                "            identity_info['cause_is_first_ki'] = (ki.__cause__ is injected['first_ki'])\n"
                "        raise\n"
                "    except SystemExit as se:\n"
                "        if 'se' in injected:\n"
                "            identity_info['raised_is_same_se'] = (se is injected['se'])\n"
                "        raise\n"
                "mod.run_formal_forecast = spy_run\n"
                "rc = mod.main(['--deployment', dep_path])\n"
                "open(res_path, 'w', encoding='utf-8').write(json.dumps({'rc': rc, 'writes': writes, 'cause': cause_box[0], 'identity': identity_info}))\n"
                "raise SystemExit(rc)\n"
            )
            proc = subprocess.run(
                [
                    fx["interpreter"],
                    "-I",
                    "-S",
                    "-B",
                    "-c",
                    driver,
                    str(fx["entry"]),
                    str(fx["deployment_path"]),
                    mode,
                    str(result_file),
                ],
                env=fx["env"],
                capture_output=True,
                text=True,
            )
            return proc, json.loads(result_file.read_text(encoding="utf-8"))

        # 1. SystemExit injected into private evidence write on aot_input -> keeps aot_input, exit 1, 1 attempt.
        fx1 = _build_formal_forecast_env(base / "write_sysexit")
        p_aot = Path(fx1["aot_case_files"][0])
        p_aot.write_bytes(p_aot.read_bytes() + b" ")
        proc1, info1 = run_injected(fx1, "write_sysexit")
        assert proc1.returncode == 1
        assert proc1.stdout == ""
        assert proc1.stderr == "Formal forecast failed: aot_input\n"
        assert len(info1["writes"]) == 1

        # 2. KeyboardInterrupt injected into evidence write on aot_input -> KI with __cause__=aot_input, exit 130, 1 attempt.
        fx2 = _build_formal_forecast_env(base / "write_ki")
        p_aot2 = Path(fx2["aot_case_files"][0])
        p_aot2.write_bytes(p_aot2.read_bytes() + b" ")
        proc2, info2 = run_injected(fx2, "write_ki")
        assert proc2.returncode == 130
        assert proc2.stdout == ""
        assert proc2.stderr == "Formal forecast failed: interrupted\n"
        assert len(info2["writes"]) == 1
        assert info2["cause"] == ["ForecastRuleError", "Formal forecast failed: aot_input"]

        # 3. Post-marker KeyboardInterrupt -> writes evidence once recording KeyboardInterrupt, exits 130, no index.
        fx3 = _build_formal_forecast_env(base / "run_ki")
        proc3, info3 = run_injected(fx3, "run_ki")
        assert proc3.returncode == 130
        assert proc3.stdout == ""
        assert proc3.stderr == "Formal forecast failed: interrupted\n"
        assert info3["writes"] == ["KeyboardInterrupt"]
        priv3 = read_canonical((fx3["ev_dir"] / PRIVATE_FAILURE_FILENAME).read_bytes())
        assert priv3["rule"] == "unexpected"
        assert priv3["exception_type"] == "KeyboardInterrupt"
        assert "post-marker interrupt" in priv3["message"]
        assert not (fx3["out_dir"] / "v03-forecast-run.json").exists()

        # 4. Post-marker SystemExit -> writes evidence once recording SystemExit, runner re-raises
        # the EXACT same SystemExit object, CLI maps to fixed unexpected line and exit 1 (DECISIONS-36A item 3).
        fx4 = _build_formal_forecast_env(base / "run_sysexit")
        proc4, info4 = run_injected(fx4, "run_sysexit")
        assert proc4.returncode == 1
        assert proc4.stdout == ""
        assert proc4.stderr == "Formal forecast failed: unexpected\n"
        assert info4["writes"] == ["SystemExit"]
        assert info4["identity"] == {"raised_is_same_se": True}, info4
        priv4 = read_canonical((fx4["ev_dir"] / PRIVATE_FAILURE_FILENAME).read_bytes())
        assert priv4["rule"] == "unexpected"
        assert priv4["exception_type"] == "SystemExit"
        assert not (fx4["out_dir"] / "v03-forecast-run.json").exists()

        # 5. Double KeyboardInterrupt (first in stage, second during evidence write) -> raises second
        # KeyboardInterrupt with first as __cause__, public "interrupted", exit 130 (DECISIONS-36A item 3).
        fx5 = _build_formal_forecast_env(base / "double_ki")
        proc5, info5 = run_injected(fx5, "double_ki")
        assert proc5.returncode == 130
        assert proc5.stdout == ""
        assert proc5.stderr == "Formal forecast failed: interrupted\n"
        assert info5["writes"] == ["KeyboardInterrupt"]
        assert info5["cause"] == ["KeyboardInterrupt", "first post-marker interrupt"]
        assert info5["identity"] == {
            "raised_is_second_ki": True,
            "cause_is_first_ki": True,
        }, info5
        assert not (fx5["out_dir"] / "v03-forecast-run.json").exists()


def test_decisions_37_items_1_and_3_expected_outputs_and_file_name_delegation(
    _build_formal_forecast_env, monkeypatch
):
    """DECISIONS-37 items 1 & 3: publish_index binds self-checked bytes (refusing disk substitution)
    and _is_valid_aot_basename delegates directly to v03_artifacts.file_name."""
    import json
    import subprocess
    import tempfile
    from pathlib import Path

    from validation import v03_artifacts, v03_forecast
    from validation.v03_artifacts import read_canonical
    from validation.v03_forecast import PRIVATE_FAILURE_FILENAME

    # --- Item 3: exact agreement AND direct delegation to v03_artifacts.file_name ---
    samples = [
        "case_01.json",
        "a+b-c.0",
        "",
        ".",
        "..",
        "bad\x00name.json",
        "bad name.json",
        "sub/case.json",
        "sub\\case.json",
        "-leading.json",
        "+leading.json",
        "case\n.json",
        "café.json",
        123,
        None,
    ]
    for sample in samples:
        assert v03_forecast._is_valid_aot_basename(sample) is v03_artifacts.file_name(sample), (
            sample
        )

    called = []
    real_file_name = v03_artifacts.file_name

    def spy_file_name(value):
        called.append(value)
        return real_file_name(value)

    monkeypatch.setattr(v03_artifacts, "file_name", spy_file_name)
    assert v03_forecast._is_valid_aot_basename("ok_case.json") is True
    assert v03_forecast._is_valid_aot_basename("bad\x00.json") is False
    assert called == ["ok_case.json", "bad\x00.json"]
    monkeypatch.undo()

    # --- Item 1: real -I -S -B counterexample: replacing v03-sensitivity.json between
    # publish_exclusive and publish_index is refused, no index written, marker kept, evidence written ---
    with tempfile.TemporaryDirectory(prefix="v03-fc-d37-1-") as temp:
        base = Path(temp)
        fx = _build_formal_forecast_env(base / "tamper")
        info_file = base / "tamper_info.json"
        driver = (
            "import hashlib, json, os, sys, types\n"
            "from pathlib import Path\n"
            "entry, dep_path, out_dir, info_path = sys.argv[1:5]\n"
            "mod = types.ModuleType('__main__')\n"
            "mod.__file__ = entry\n"
            "sys.modules['__main__'] = mod\n"
            "src = open(entry, 'rb').read().decode('utf-8').rsplit('\\nif __name__ == \"__main__\":', 1)[0]\n"
            "exec(compile(src, entry, 'exec'), mod.__dict__)\n"
            "orig_exec = mod.execute_and_publish_forecast\n"
            "seen = {}\n"
            "def wrapped_exec(*a, **kw):\n"
            "    import validation.v03_approvals as app\n"
            "    real_pub = app.publish_index\n"
            "    def tamper_pub(root, stage, mk, expected):\n"
            "        sens_path = Path(out_dir) / 'v03-sensitivity.json'\n"
            "        seen['stage'] = stage\n"
            "        seen['expected'] = dict(expected)\n"
            "        seen['orig_sens_sha'] = hashlib.sha256(sens_path.read_bytes()).hexdigest()\n"
            "        tmp_path = Path(out_dir) / '.tamper-sens.tmp'\n"
            "        tmp_path.write_bytes(b'{}\\n')\n"
            "        os.replace(tmp_path, sens_path)\n"
            "        seen['called_real_pub'] = True\n"
            "        try:\n"
            "            return real_pub(root, stage, mk, expected)\n"
            "        except BaseException as exc:\n"
            "            seen['pub_exc'] = [type(exc).__name__, str(exc)]\n"
            "            raise\n"
            "    app.publish_index = tamper_pub\n"
            "    try:\n"
            "        return orig_exec(*a, **kw)\n"
            "    finally:\n"
            "        app.publish_index = real_pub\n"
            "mod.execute_and_publish_forecast = wrapped_exec\n"
            "rc = mod.main(['--deployment', dep_path])\n"
            "Path(info_path).write_text(json.dumps(seen), encoding='utf-8')\n"
            "raise SystemExit(rc)\n"
        )
        proc = subprocess.run(
            [
                fx["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                driver,
                str(fx["entry"]),
                str(fx["deployment_path"]),
                str(fx["out_dir"]),
                str(info_file),
            ],
            env=fx["env"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 1, (proc.returncode, proc.stdout, proc.stderr)
        assert proc.stdout == ""
        assert proc.stderr == "Formal forecast failed: publication\n"
        seen = json.loads(info_file.read_text(encoding="utf-8"))
        assert seen["stage"] == "forecast"
        assert set(seen["expected"]) == {
            "v03-predictions.json",
            "v03-sensitivity.json",
            "v03-ldmatrix-control.json",
            "v03-prediction-toolchain-receipt.json",
        }
        assert seen["expected"]["v03-sensitivity.json"] == seen["orig_sens_sha"]
        assert seen["called_real_pub"] is True
        assert seen["pub_exc"][0] == "AuthorityError", seen
        assert "v03-sensitivity.json" in seen["pub_exc"][1] or "differ" in seen["pub_exc"][1], seen
        assert not (fx["out_dir"] / "v03-forecast-run.json").exists()
        assert list(fx["out_dir"].glob(".v03-forecast-*.started.json"))
        priv = read_canonical((fx["ev_dir"] / PRIVATE_FAILURE_FILENAME).read_bytes())
        assert priv["rule"] == "publication"
