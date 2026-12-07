"""Test the runtime observer without an approved environment or real training input."""

import os
import subprocess
import sys
import typing
from hashlib import sha256
from importlib.machinery import all_suffixes
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from validation import v03_fit_environment as environment

_PRE_AUTHORIZATION = (
    "v03_fit_environment",
    "v03_approvals",
    "v03_artifacts",
    "v03_fit_closure",
    "v03_dependencies",
    "holdout",
)


def _stand_in_pre_authorization_modules(directory):
    """Supply regular placeholder sources for entry tests with a stub authority."""
    for module in _PRE_AUTHORIZATION:
        (directory / (module + ".py")).touch()


def _module_scan(monkeypatch, tmp_path, modules, *, valid_entry=True):
    entry = "validation/v03_fit_historical.py"
    file = tmp_path / entry
    file.parent.mkdir()
    file.write_bytes(b"tagged entry")
    runtime = SimpleNamespace(
        checkout=str(tmp_path),
        entry=entry,
        tagged={entry: sha256(file.read_bytes() if valid_entry else b"other bytes").hexdigest()},
        stdlib=[str(Path(typing.__file__).parent)],
        dependency_members={},
    )
    monkeypatch.setattr(environment, "sys", SimpleNamespace(modules=modules))
    return environment._RuntimeChecks._loaded_modules(runtime)


@pytest.mark.parametrize("name", ("typing.io", "typing.re"))
def test_loaded_modules_accepts_actual_typing_alias(monkeypatch, tmp_path, name):
    if name not in sys.modules:
        pytest.skip("This Python no longer registers the deprecated typing alias")
    assert _module_scan(monkeypatch, tmp_path, {"typing": typing, name: sys.modules[name]}) == set()


@pytest.mark.parametrize("name", ("typing.io", "typing.re"))
@pytest.mark.parametrize("spec", (None, SimpleNamespace(origin="built-in")))
def test_loaded_modules_rejects_same_name_typing_impostor(monkeypatch, tmp_path, name, spec):
    fake_alias = ModuleType(name)
    fake_alias.__spec__ = spec
    with pytest.raises(ValueError, match="typing alias lacks the approved identity"):
        _module_scan(monkeypatch, tmp_path, {"typing": typing, name: fake_alias})


def test_loaded_modules_rejects_alias_from_unapproved_typing_path(monkeypatch, tmp_path):
    fake_parent = ModuleType("typing")
    fake_parent.__file__ = str(tmp_path / "typing.py")
    fake_parent.io = ModuleType("typing.io")
    with pytest.raises(ValueError, match="outside the approved standard library"):
        _module_scan(monkeypatch, tmp_path, {"typing.io": fake_parent.io, "typing": fake_parent})


def test_loaded_modules_rejects_other_fileless_objects(monkeypatch, tmp_path):
    name = "typing.other"
    with pytest.raises(ValueError, match="lacks an approved file identity"):
        _module_scan(monkeypatch, tmp_path, {name: ModuleType(name)})


@pytest.mark.parametrize("valid_entry", (True, False))
def test_loaded_modules_checks_tagged_entry_with_multiprocessing_alias(
    monkeypatch, tmp_path, valid_entry
):
    main = ModuleType("__main__")
    main.__file__ = str(tmp_path / "validation/v03_fit_historical.py")
    modules = {"__mp_main__": main, "__main__": main}
    if valid_entry:
        assert _module_scan(monkeypatch, tmp_path, modules) == set()
    else:
        with pytest.raises(ValueError, match="differs from approved tagged code"):
            _module_scan(monkeypatch, tmp_path, modules, valid_entry=False)


def test_loaded_modules_rejects_multiprocessing_impostor(monkeypatch, tmp_path):
    main = ModuleType("__main__")
    main.__file__ = str(tmp_path / "validation/v03_fit_historical.py")
    fake_alias = ModuleType("__mp_main__")
    fake_alias.__file__ = main.__file__
    with pytest.raises(ValueError, match="multiprocessing alias differs from the tagged entry"):
        _module_scan(monkeypatch, tmp_path, {"__main__": main, "__mp_main__": fake_alias})


def test_loaded_modules_rejects_fileless_main_with_multiprocessing_alias(monkeypatch, tmp_path):
    fake_main = ModuleType("__main__")
    fake_main.__spec__ = SimpleNamespace(origin="built-in")
    with pytest.raises(ValueError, match="differs from approved tagged code"):
        _module_scan(monkeypatch, tmp_path, {"__mp_main__": fake_main, "__main__": fake_main})


def dispatch_table():
    return {
        operation: {signature: {"current": "BASE", "available": "FAST BASE"}}
        for operation, signature in environment._FLOAT64_DISPATCH.items()
    }


def test_observer_uses_exact_float64_signature(monkeypatch):
    table = dispatch_table()
    table["add"]["fff"] = {"current": "FAST", "available": "FAST BASE"}
    table["log"] = {"dd": {"current": "FAST", "available": "FAST BASE"}}
    monkeypatch.setattr(environment, "opt_func_info", lambda: table)
    observed = environment.numpy_dispatch()
    assert observed["add"] == {"signature": "ddd", "current": "BASE", "available": "FAST BASE"}
    assert "log" not in observed and "matmul" not in observed


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"available": "FAST"}, "inconsistent"),
        ({"current": ""}, "unavailable"),
        ({"current": None}, "unavailable"),
        ({"available": None}, "unavailable"),
    ],
)
def test_malformed_dispatch_observation_is_rejected(monkeypatch, change, reason):
    table = dispatch_table()
    table["minimum"]["ddd"].update(change)
    monkeypatch.setattr(environment, "opt_func_info", lambda: table)
    with pytest.raises(ValueError, match=f"dispatch is {reason} for minimum/ddd"):
        environment.numpy_dispatch()


def test_missing_float64_signature_is_not_filled_from_float32(monkeypatch):
    table = dispatch_table()
    table["sqrt"]["ff"] = table["sqrt"].pop("dd")
    monkeypatch.setattr(environment, "opt_func_info", lambda: table)
    with pytest.raises(ValueError, match="unavailable for sqrt/dd"):
        environment.numpy_dispatch()


def test_file_digest_is_bound_to_mapping_identity(tmp_path):
    library = tmp_path / "library"
    library.write_bytes(b"fixture")
    stat = library.stat()
    mapping = (library, stat.st_dev, stat.st_ino)
    assert environment._mapped_sha(mapping, "fixture") == sha256(b"fixture").hexdigest()
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"fixture")
    replacement.replace(library)
    with pytest.raises(ValueError, match="Mapped file changed for fixture"):
        environment._mapped_sha(mapping, "fixture")


@pytest.mark.parametrize("threads", [1, 2])
def test_openblas_identity_uses_vendor_getters_without_loading_a_new_library(monkeypatch, threads):
    values = {"get_config": b"fixture config", "get_corename": b"fixture dispatch"}
    values["get_num_threads"] = threads
    library = type(
        "Library",
        (),
        {
            f"scipy_openblas_{name}64_": (lambda value=value: value)
            for name, value in values.items()
        },
    )

    def check_load(path, *, mode):
        assert path == "fixture" and mode == os.RTLD_NOLOAD
        return library

    monkeypatch.setattr(environment.ctypes, "CDLL", check_load)
    if threads != 1:
        with pytest.raises(ValueError, match="one effective OpenBLAS worker"):
            environment._openblas_receipt("fixture")
    else:
        assert environment._openblas_receipt("fixture") == {
            "configuration": "fixture config",
            "corename": "fixture dispatch",
            "threads": 1,
        }


def test_absent_thread_environment_rejected_before_opening_mappings(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.setattr(
        environment, "_mapped_files", lambda: pytest.fail("unexpected mapping read")
    )
    with pytest.raises(ValueError, match="OPENBLAS_NUM_THREADS=1"):
        environment.observe_runtime()


def test_runtime_prototype_rejects_ambiguous_blas_library_mapping(tmp_path, monkeypatch):
    from types import SimpleNamespace

    core = tmp_path / "_multiarray_umath.so"
    linalg = tmp_path / "_umath_linalg.so"
    core.touch()
    linalg.touch()
    monkeypatch.setitem(
        environment.sys.modules,
        "numpy",
        SimpleNamespace(
            _core=SimpleNamespace(_multiarray_umath=SimpleNamespace(__file__=str(core))),
            linalg=SimpleNamespace(_umath_linalg=SimpleNamespace(__file__=str(linalg))),
        ),
    )

    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    paths = {
        Path(environment.sys.executable).resolve(),
        core.resolve(),
        linalg.resolve(),
        Path("libm.so.6"),
        Path("numpy.libs/libscipy_openblas64_fixture.so"),
        Path("numpy/linalg/lapack_lite.fixture.so"),
    }
    monkeypatch.setattr(environment, "_mapped_files", lambda: {(path, 1, 1) for path in paths})
    monkeypatch.setattr(
        environment.ctypes, "CDLL", lambda *args, **kwargs: pytest.fail("library queried")
    )
    with pytest.raises(ValueError, match="^Expected one mapped library for BLAS/LAPACK$"):
        environment.observe_runtime()


def test_exact_wheel_paths_and_record(tmp_path):
    import base64
    from zipfile import ZipFile

    wheel_path = tmp_path / "numpy.whl"
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    record = "numpy-2.5.5.dist-info/RECORD"
    files = {
        "numpy/__init__.py": b"# synthetic\n",
        "numpy-2.5.5.dist-info/METADATA": b"Name: numpy\nVersion: 2.5.5\n",
    }
    rows = []
    for path, value in files.items():
        digest = base64.urlsafe_b64encode(sha256(value).digest()).rstrip(b"=").decode("ascii")
        rows.append(f"{path},sha256={digest},{len(value)}\n")
    files[record] = ("".join(rows) + f"{record},,\n").encode()
    with ZipFile(wheel_path, "w") as wheel:
        for path, value in files.items():
            wheel.writestr(path, value)
            destination = unpacked / path
            destination.parent.mkdir(exist_ok=True)
            destination.write_bytes(value)
    identity = sha256(wheel_path.read_bytes()).hexdigest()
    members = environment._wheel_archive(str(wheel_path), identity, "numpy", "2.5.5")
    environment._require_extraction(str(unpacked), members)
    extra = unpacked / "validation.py"
    extra.write_text("# shadow")
    with pytest.raises(ValueError, match="shadow"):
        environment._require_extraction(str(unpacked), members)
    extra.unlink()
    with ZipFile(wheel_path, "a") as wheel:
        wheel.writestr("validation/__init__.py", "")
    with pytest.raises(ValueError, match="archive SHA"):
        environment._wheel_archive(str(wheel_path), identity, "numpy", "2.5.5")
    with pytest.raises(ValueError, match="shadow"):
        environment._wheel_archive(
            str(wheel_path), sha256(wheel_path.read_bytes()).hexdigest(), "numpy", "2.5.5"
        )


@pytest.mark.parametrize(
    "member", ["foo/../x.py", "numpy.pth", "validation.so", "a/__pycache__/x.pyc"]
)
def test_wheel_members_refuse_overrides(member):
    with pytest.raises(ValueError):
        environment._wheel_member(member)


def test_import_list_accepts_only_two_wheel_roots_and_checkout_last(monkeypatch):
    monkeypatch.setattr(environment, "_stdlib_roots", lambda: ["/example/stdlib"])
    monkeypatch.setattr(environment, "require_standard_zip", lambda *_: None)
    default = ["/example/stdlib", "/example/stdlib/lib-dynload"]
    wheel = "/private/numpy"
    formal = "/private/formal"
    checkout = "/private/checkout"
    for order in [(wheel, formal), (formal, wheel)]:
        approved = [*default, *order, checkout]
        assert environment._import_paths(approved, default, wheel, formal, checkout) == approved
    for rejected in (
        [checkout, *default, wheel, formal],
        [*reversed(default), wheel, formal, checkout],
        [*default, wheel, wheel, checkout],
        [*default, wheel, formal, "/private/unapproved", checkout],
    ):
        with pytest.raises(ValueError, match="import paths"):
            environment._import_paths(rejected, default, wheel, formal, checkout)


def test_private_observation_public_receipt_does_not_copy_private_paths():
    import json

    runtime = environment.ProducerRuntime.__new__(environment.ProducerRuntime)
    runtime.baseline = {"private": "/private/fixture", "cpu_dispatch": "private-fixture"}
    runtime.expectation_ref = {"path": "validation/v03-fit-environment.json", "sha256": "1" * 64}
    runtime.expected = {
        "python": {},
        "numpy": {},
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
        "libraries": {"libm": "2" * 64, "openblas": {"sha256": "3" * 64}},
        "openblas_version": "fixture",
    }
    runtime.runtime = {"runtime_expectation_sha256": "4" * 64}
    private, public = runtime.receipts("matrix", runtime.baseline, runtime.baseline)
    assert b"/private/fixture" in private and b"private-fixture" in private
    assert b"/private/fixture" not in public and b"private-fixture" not in public
    receipt = json.loads(public)
    assert receipt["private_environment_sha256"] == sha256(private).hexdigest()
    runtime.require_receipt(receipt, "matrix")
    receipt["runtime_expectation_sha256"] = "9" * 64
    with pytest.raises(ValueError, match="upstream producer environment"):
        runtime.require_receipt(receipt, "matrix")
    with pytest.raises(ValueError, match="observations differ"):
        runtime.receipts("fit", runtime.baseline, {**runtime.baseline, "cpu_dispatch": "new"})


def test_isolated_file_entry_loads_no_numerical_modules_before_authority(tmp_path):
    import subprocess
    import sys

    repo = tmp_path / "checkout"
    validation = repo / "validation"
    validation.mkdir(parents=True)
    entry = validation / "v03_fit_historical.py"
    real = Path(__file__).resolve().parents[2] / "validation" / entry.name
    entry.write_bytes(real.read_bytes())
    _stand_in_pre_authorization_modules(validation)
    (repo / "json.py").write_text("raise RuntimeError('checkout shadow was imported')\n")
    (validation / "v03_fit_environment.py").write_text(
        "import json\n"
        "import sys\n"
        "def run_producer(checkout, stage, deployment, default_paths):\n"
        "    assert stage == 'matrix'\n"
        "    assert sys.path == [*default_paths, checkout]\n"
        "    assert not any(name.split('.')[0] in ('numpy', 'virtualgpu', 'torch', 'triton')\n"
        "                   for name in sys.modules)\n"
        "    assert not json.__file__.startswith(checkout)\n"
        "    print('synthetic authority boundary reached')\n"
    )
    process = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(entry), "matrix", "/private/deployment.json"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert (process.returncode, process.stdout, process.stderr) == (
        0,
        "",
        "",
    )
    invalid = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            str(entry),
            "matrix",
            "/private/deployment.json",
            "/private/secret",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert invalid.returncode == 2
    assert "/private/" not in invalid.stdout + invalid.stderr


def test_tagged_source_binding_detects_missing_import_or_changed_checkout(tmp_path):
    checkout = str(tmp_path)
    contents = {
        "validation/v03_fit_environment.py": b"from validation import dependency\n",
        "validation/v03_fit_historical.py": b"",
        "validation/v03_historical_fit.py": b"",
        "validation/dependency.py": b"LIMIT = 1\n",
        "validation/legal_independent.py": b"",
    }
    for name, raw in contents.items():
        target = tmp_path / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(raw)
    hashes = {name: sha256(raw).hexdigest() for name, raw in contents.items()}
    fit = {name: digest for name, digest in hashes.items() if "independent" not in name}
    comparison = {"validation/legal_independent.py": hashes["validation/legal_independent.py"]}

    class History:
        pin = "main"

        def entry(self, revision, path):
            assert revision == "tag"
            return (b"100644", "synthetic") if path in contents else None

        def blob(self, revision, path):
            if revision == "main" and path == "validation/v03-approvals/attempt-2/matrix.json":
                return environment.canonical_json(
                    {"fit_code_sha256": fit, "comparison_code_sha256": comparison}
                )
            assert revision == "tag"
            return contents[path]

    history = History()
    assert environment._tagged_source_bindings(checkout, history, "tag")["fit"] == fit
    name = "validation/dependency.py"
    omitted = fit.pop(name)
    with pytest.raises(ValueError, match="recursive closure"):
        environment._tagged_source_bindings(checkout, history, "tag")
    fit[name] = omitted
    (tmp_path / name).write_bytes(b"LIMIT = 2\n")
    with pytest.raises(ValueError, match="running checkout"):
        environment._tagged_source_bindings(checkout, history, "tag")


@pytest.mark.parametrize("where", ("authorization", "deployment", "runtime"))
def test_producer_never_writes_private_failure_before_marker(tmp_path, monkeypatch, where):
    from types import SimpleNamespace

    from validation.v03_approvals import provision_root

    private = tmp_path / "evidence"
    private.mkdir()
    identity = {
        "path": str(private),
        "root_id_sha256": provision_root(str(private), "private_evidence"),
    }
    original = ValueError("/private/first failure")
    authority = SimpleNamespace(
        authorizations={"matrix": ({"fit_code_sha256": {}, "comparison_code_sha256": {}}, {})},
        deployment_sha256="a" * 64,
        extra={"fit": {}, "comparison": {}},
    )

    def verify_authority(*_, **kwargs):
        if where == "authorization":
            raise original
        return authority

    def verify_deployment(*_):
        if where == "deployment":
            raise original
        return {"private_evidence_root": identity}

    def fail_runtime(*_):
        raise original

    writes = []

    def refuse_write(*args):
        writes.append(args)
        pytest.fail("The unmarked stage tried to write private failure evidence")

    monkeypatch.setattr(environment, "Authority", SimpleNamespace)
    monkeypatch.setattr(environment, "read_authority", verify_authority)
    monkeypatch.setattr(environment, "load_deployment", verify_deployment)
    monkeypatch.setattr(environment, "_run_deployment", fail_runtime)
    monkeypatch.setattr(environment, "_check_bootstrap", lambda *_: None)
    monkeypatch.setattr(environment, "write_private_evidence", refuse_write)
    with pytest.raises(ValueError) as caught:
        environment.run_producer("/checkout", "matrix", "/private/deployment", ["/std"])
    assert caught.value is original
    assert writes == []
    assert not (private / "v03-matrix-failure.json").exists()


def test_command_line_interruption_hides_private_traceback(tmp_path):
    import subprocess
    import sys

    validation = tmp_path / "validation"
    validation.mkdir()
    entry = validation / "v03_fit_historical.py"
    entry.write_bytes(
        (Path(__file__).resolve().parents[2] / "validation" / entry.name).read_bytes()
    )
    _stand_in_pre_authorization_modules(validation)
    (validation / "v03_fit_environment.py").write_text(
        "def run_producer(*args):\n    raise KeyboardInterrupt('/private/sensitive')\n"
    )
    process = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(entry), "matrix", "/private/deployment"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert process.returncode == 130
    assert process.stdout == ""
    assert process.stderr == "Historical producer stopped; preserve any existing attempt evidence\n"


def _test_wheel(parent, directory, distribution, version, content):
    """Write an exact synthetic archive and its own complete extraction."""
    import base64
    from zipfile import ZipFile

    root = parent / directory
    root.mkdir()
    archive = parent / (directory + ".whl")
    record = f"{directory}-1.dist-info/RECORD"
    files = {
        **content,
        record.removesuffix("RECORD")
        + "METADATA": f"Name: {distribution}\nVersion: {version}\n".encode(),
    }
    rows = []
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
        rows.append(f"{name},sha256={digest},{len(data)}\n")
    files[record] = ("".join(rows) + f"{record},,\n").encode()
    with ZipFile(archive, "w") as wheel:
        for name, data in files.items():
            wheel.writestr(name, data)
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return str(archive), str(root), sha256(archive.read_bytes()).hexdigest()


def test_producer_dependency_gate_with_real_package_sources(tmp_path, monkeypatch):
    import subprocess
    import sys
    from types import SimpleNamespace

    checkout = Path(__file__).resolve().parents[2]
    package = {
        member.relative_to(checkout / "python").as_posix(): member.read_bytes()
        for member in (checkout / "python/virtualgpu").rglob("*.py")
    }
    package["virtualgpu/_core.py"] = b"__version__ = 'fixture'\n"
    formal_wheel, formal_root, formal_sha = _test_wheel(
        tmp_path, "formal", "virtualgpu", "1", package
    )
    json_wheel, json_root, json_sha = _test_wheel(
        tmp_path,
        "jsonschema",
        "jsonschema",
        "1",
        {"jsonschema/__init__.py": b"class Draft202012Validator: pass\n"},
    )
    numpy_content = {
        "numpy/core.so": b"fixture core",
        "numpy/linalg.so": b"fixture linalg",
        "numpy/openblas.so": b"fixture OpenBLAS",
    }
    np_wheel, np_root, np_sha = _test_wheel(tmp_path, "numpy", "numpy", "2.5.5", numpy_content)
    libs = {
        role: {
            "distribution": "numpy",
            "member": f"numpy/{name}.so",
            "sha256": sha256(numpy_content[f"numpy/{name}.so"]).hexdigest(),
        }
        for role, name in (
            ("numpy_core", "core"),
            ("numpy_linalg", "linalg"),
            ("openblas", "openblas"),
        )
    }
    expectation = {
        "python": {"version": "3.12.3", "implementation": "cpython", "executable_sha256": "1" * 64},
        "git": {},
        "numpy": {"version": "2.5.5", "wheel_sha256": np_sha},
        "libraries": {"libm": "2" * 64, **libs},
        "openblas_version": "fixture",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
        "dependency_wheels": [
            {"distribution": "jsonschema", "version": "1", "wheel_sha256": json_sha, "roles": []}
        ],
    }
    authority = SimpleNamespace(
        identity={"build": {"wheel_sha256": formal_sha}},
        expectation=environment.canonical_json(expectation),
        authorizations={"matrix": ({"environment_expectation": {}}, {})},
        extra={
            "tagged_sources": {
                f"python/{name}": sha256(data).hexdigest() for name, data in package.items()
            }
        },
    )
    modules = sorted(
        [name.removesuffix(".py").removesuffix("/__init__").replace("/", "."), name]
        for name in package
    )
    default = ["/fixture/stdlib"]
    runtime = {
        "interpreter": "/fixture/python",
        "numpy_wheel": np_wheel,
        "numpy_root": np_root,
        "formal_wheel": {
            "distribution": "virtualgpu",
            "version": "1",
            "archive": formal_wheel,
            "root": formal_root,
            "modules": modules,
        },
        "dependency_wheels": [],
        "libraries": {
            "libm": "/fixture/libm.so",
            **{role: f"{np_root}/{pin['member']}" for role, pin in libs.items()},
        },
        "standard_library": {"roots": default},
        "import_paths": [*default, formal_root, np_root, str(checkout)],
        "expectation": str(tmp_path / "v03-fit-private-runtime.json"),
        "runtime_expectation_sha256": "3" * 64,
    }
    deployment = {
        "checkout": str(checkout),
        "runtime": runtime,
        "input_roots": {"build": {"path": str(tmp_path)}},
        "output_root": {"path": str(tmp_path / "output")},
        "private_evidence_root": {"path": str(tmp_path / "evidence")},
    }
    monkeypatch.setattr(environment, "require_standard_zip", lambda *_: None)
    monkeypatch.setattr(environment, "_stdlib", lambda *_: default)
    monkeypatch.setattr(environment.ProducerRuntime, "_interpreter", lambda *_: None)
    monkeypatch.setattr(environment.ProducerRuntime, "_baseline", lambda *_: {})
    with pytest.raises(
        ValueError, match="^The deployed dependency wheels differ from the tagged pins$"
    ):
        environment.ProducerRuntime(authority, deployment, default)

    runtime["dependency_wheels"] = [
        {"distribution": "jsonschema", "wheel": json_wheel, "root": json_root}
    ]
    runtime["import_paths"].insert(-1, json_root)
    verified = environment.ProducerRuntime(authority, deployment, default)
    assert set(verified.dependency_members) == {json_root}
    assert list(verified.paths) == runtime["import_paths"]

    # Use the real checkout package bytes carried inside the synthetic wheel.
    # Only the native extension and the separately provided test dependency
    # are substitutes. Import succeeds with no ambient site-packages.
    probe = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            "import sys; sys.path.extend(sys.argv[1:]); "
            "from virtualgpu import _core; import jsonschema; "
            "assert _core.__version__ == 'fixture'; print(jsonschema.__file__)",
            formal_root,
            json_root,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert (probe.returncode, probe.stdout.strip()) == (0, f"{json_root}/jsonschema/__init__.py")
    Path(json_root, "jsonschema/__init__.py").write_text("modified\n")
    with pytest.raises(ValueError, match="Unpacked numerical wheel differs"):
        verified._wheels()


def test_dependency_native_members_are_checked_as_an_exact_set(tmp_path):
    member = "fixture/native.so"
    data = b"\x7fELFsynthetic"
    wheel, root, digest = _test_wheel(tmp_path, "dependency", "fixture", "1", {member: data})
    good = {member: sha256(data).hexdigest()}
    archive = environment._wheel_archive(wheel, digest, "fixture", "1", native_roles=good)
    environment._require_extraction(root, archive)
    for roles in ({}, {member: "2" * 64}, {**good, "fixture/extra.so": "3" * 64}):
        with pytest.raises(ValueError, match="native members differ"):
            environment._wheel_archive(wheel, digest, "fixture", "1", native_roles=roles)
    with pytest.raises(ValueError, match="archive SHA-256 differs"):
        environment._wheel_archive(wheel, "4" * 64, "fixture", "1", native_roles=good)


def test_dependency_roles_check_actual_mapped_identity(tmp_path):
    module = tmp_path / "native.so"
    module.write_bytes(b"fixture")
    status = module.stat()
    runtime = environment.ProducerRuntime.__new__(environment.ProducerRuntime)
    runtime.dependency_members = {str(tmp_path): {"native.so": ()}}
    runtime.dependency_native = {str(module): sha256(b"fixture").hexdigest()}
    mappings = {(module, status.st_dev, status.st_ino)}
    runtime._dependency_mappings(mappings, {str(module)})
    with pytest.raises(ValueError, match="no verified file mapping"):
        runtime._dependency_mappings(set(), {str(module)})
    module.write_bytes(b"changed")
    with pytest.raises(ValueError, match="native member differs"):
        runtime._dependency_mappings(mappings, {str(module)})


def test_dependency_wheels_cannot_shadow_another_wheel_or_the_checkout():
    with pytest.raises(ValueError, match="shadowing importable"):
        environment._require_disjoint_wheel_modules(
            {
                "/formal": {"virtualgpu/__init__.py": ()},
                "/dependency": {"virtualgpu.py": ()},
            }
        )
    with pytest.raises(ValueError, match="shadow repository"):
        environment._wheel_member("validation/__init__.py")


def test_dependency_pin_and_deployment_sets_are_exact_and_independently_ordered():
    pins = [
        {"distribution": name, "version": "1", "wheel_sha256": "a" * 64, "roles": []}
        for name in ("alpha", "beta")
    ]
    private = [
        {"distribution": "beta", "wheel": "/wheels/beta.whl", "root": "/extract/a"},
        {"distribution": "alpha", "wheel": "/wheels/alpha.whl", "root": "/extract/b"},
    ]
    ordered = environment._dependency_pins(pins)
    assert environment._dependency_paths(private, ordered) == (
        (private[0], pins[1]),
        (private[1], pins[0]),
    )
    with pytest.raises(ValueError, match="pins are not ordered"):
        environment._dependency_pins(list(reversed(pins)))
    with pytest.raises(ValueError, match="pin is invalid"):
        environment._dependency_pins([pins[0], pins[0]])
    with pytest.raises(ValueError, match="roots are not unique and ordered"):
        environment._dependency_paths(list(reversed(private)), ordered)
    with pytest.raises(ValueError, match="roots are not unique and ordered"):
        environment._dependency_paths(
            [private[0], {**private[1], "root": private[0]["root"]}], ordered
        )
    with pytest.raises(ValueError, match="differ from the tagged pins"):
        environment._dependency_paths(
            [private[0], {**private[1], "distribution": "gamma"}], ordered
        )


def test_dependency_path_order_requires_every_wheel_root_once(monkeypatch):
    monkeypatch.setattr(environment, "require_standard_zip", lambda *_: None)
    default = ["/stdlib"]
    wheel, formal, checkout = "/numpy", "/formal", "/checkout"
    deps = ("/dep-a", "/dep-b")
    good = [*default, deps[1], wheel, deps[0], formal, checkout]
    assert environment._import_paths(good, default, wheel, formal, checkout, deps) == good
    with pytest.raises(ValueError, match="approved import paths|Approved import paths"):
        environment._import_paths(good[1:], default, wheel, formal, checkout, deps)
    with pytest.raises(ValueError, match="Approved import paths"):
        environment._import_paths(
            [*good[:-1], "/other", checkout], default, wheel, formal, checkout, deps
        )
    with pytest.raises(ValueError, match="aliased wheel extraction roots"):
        environment._import_paths(good, default, wheel, formal, checkout, ("/formal/child",))


@pytest.mark.parametrize("package_dir", ["site-packages", "dist-packages"])
@pytest.mark.parametrize("role", ["numpy", "formal", "dependency"])
def test_import_paths_allow_package_directories_in_approved_wheel_roots(
    monkeypatch, package_dir, role
):
    monkeypatch.setattr(environment, "require_standard_zip", lambda *_: None)
    default, checkout = ["/stdlib"], "/checkout"
    roots = {"numpy": "/numpy", "formal": "/formal", "dependency": "/dependency"}
    roots[role] += f"/{package_dir}/wheel"
    paths = [*default, *roots.values(), checkout]
    assert (
        environment._import_paths(
            paths, default, roots["numpy"], roots["formal"], checkout, (roots["dependency"],)
        )
        == paths
    )


@pytest.mark.parametrize("package_dir", ["site-packages", "dist-packages"])
@pytest.mark.parametrize("role", ["default", "checkout"])
def test_import_paths_refuse_package_directories_outside_the_wheel_roots(
    monkeypatch, package_dir, role
):
    monkeypatch.setattr(environment, "require_standard_zip", lambda *_: None)
    default, checkout = ["/stdlib"], "/checkout"
    if role == "default":
        default.append(f"/stdlib/{package_dir}")
    else:
        checkout += f"/{package_dir}/worktree"
    with pytest.raises(ValueError, match="Approved import paths differ"):
        environment._import_paths(
            [*default, "/numpy", "/formal", checkout], default, "/numpy", "/formal", checkout
        )


@pytest.mark.parametrize("package_dir", ["site-packages", "dist-packages"])
def test_standard_library_still_refuses_package_directories(monkeypatch, package_dir):
    roots = [f"/stdlib/{package_dir}"]
    monkeypatch.setattr(environment, "_stdlib_roots", lambda: roots)
    with pytest.raises(ValueError, match="standard-library directory points to packages"):
        environment._stdlib({"roots": roots})


def _dependency_pin(distribution, roles=()):
    return {
        "distribution": distribution,
        "version": "1",
        "wheel_sha256": "a" * 64,
        "roles": list(roles),
    }


@pytest.mark.parametrize("name", ["X", "7", "Example.__-Pkg9"])
def test_tagged_and_private_dependency_names_admit_pep508_names(name):
    pin = _dependency_pin(name)
    row = {"distribution": name, "wheel": "/wheels/example.whl", "root": "/extract/example"}
    pins = environment._dependency_pins([pin])
    assert pins == {name: pin}
    assert environment._dependency_paths([row], pins) == ((row, pin),)


@pytest.mark.parametrize(
    "name",
    [
        None,
        "",
        " example",
        "two words",
        "-example",
        "example_",
        "Example.",
        "name+extra",
        "name\n",
        "\u0130demo",
    ],
)
def test_tagged_dependency_pins_reject_names_outside_pep508(name):
    with pytest.raises(ValueError, match="dependency wheel pin is invalid"):
        environment._dependency_pins([_dependency_pin(name)])


@pytest.mark.parametrize(
    "name",
    [
        None,
        "",
        " example",
        "two words",
        "-example",
        "example_",
        "Example.",
        "name+extra",
        "name\n",
        "\u0130demo",
    ],
)
def test_private_dependency_paths_check_pep508_names_independently(name):
    # Exercise the private reader's lexical guard even with a matching key.
    row = {"distribution": name, "wheel": "/wheels/example.whl", "root": "/extract/example"}
    with pytest.raises(ValueError, match="differ from the tagged pins"):
        environment._dependency_paths([row], {name: _dependency_pin(name)})


@pytest.mark.parametrize(
    "names",
    [
        ("Sample", "sample"),
        ("sample-pkg", "sample_pkg"),
        ("sample-pkg", "sample.__--pkg"),
        ("Example.__--Package", "example_package"),
    ],
)
def test_dependency_pin_rejects_pep503_aliases(names):
    with pytest.raises(ValueError, match="dependency wheel pin is invalid"):
        environment._dependency_pins([_dependency_pin(name) for name in sorted(names)])


@pytest.mark.parametrize("name", ["numpy", "NumPy", "virtualgpu", "VirtualGPU"])
def test_dependency_pin_rejects_reserved_names_after_normalization(name):
    with pytest.raises(ValueError, match="dependency wheel pin is invalid"):
        environment._dependency_pins([_dependency_pin(name)])


def test_dependency_paths_still_match_exact_declared_names():
    names = ["Example__Package", "example-other"]
    pins = environment._dependency_pins([_dependency_pin(name) for name in names])
    rows = [
        {"distribution": name, "wheel": f"/wheels/wheel-{i}.whl", "root": f"/extract/root-{i}"}
        for i, name in enumerate(names)
    ]
    assert list(pins) == names
    assert environment._dependency_paths(rows, pins) == tuple(
        (row, pins[name]) for row, name in zip(rows, names)
    )
    with pytest.raises(ValueError, match="differ from the tagged pins"):
        environment._dependency_paths(
            [{**rows[0], "distribution": "example-package"}, rows[1]], pins
        )


def test_private_dependency_paths_reject_duplicate_distributions():
    pins = environment._dependency_pins([_dependency_pin("example")])
    rows = [
        {"distribution": "example", "wheel": f"/wheels/wheel-{i}.whl", "root": f"/extract/root-{i}"}
        for i in range(2)
    ]
    with pytest.raises(ValueError, match="differ from the tagged pins"):
        environment._dependency_paths(rows, pins)


@pytest.mark.parametrize("fault", [None, "role-alias", "role-repeat", "member-repeat"])
def test_tagged_dependency_roles_match_distribution_and_unique_members(fault):
    distribution = "Sample__Package"
    first = {"distribution": distribution, "member": "sample/one.so", "sha256": "b" * 64}
    second = {"distribution": distribution, "member": "sample/two.so", "sha256": "c" * 64}
    choices = {
        None: (first, second),
        "role-alias": ({**first, "distribution": "sample-package"}, second),
        "role-repeat": (first, first.copy()),
        "member-repeat": (first, {**first, "sha256": "c" * 64}),
    }
    pin = _dependency_pin(distribution, choices[fault])
    if fault is None:
        assert environment._dependency_pins([pin]) == {distribution: pin}
    else:
        with pytest.raises(ValueError, match="dependency native role is invalid"):
            environment._dependency_pins([pin])


def test_dependency_cannot_shadow_standard_library():
    with pytest.raises(ValueError, match="shadowing importable"):
        environment._require_disjoint_wheel_modules({"/dependency": {"argparse.py": ()}})


def _provisioning_expectation():
    libraries = {
        role: {"distribution": "numpy", "member": f"numpy/{role}.so", "sha256": "3" * 64}
        for role in ("numpy_core", "numpy_linalg", "openblas")
    }
    return {
        "python": {"version": "3.12.3", "implementation": "cpython", "executable_sha256": "1" * 64},
        "git": {},
        "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
        "libraries": {"libm": "4" * 64, **libraries},
        "openblas_version": "fixture",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
        "dependency_wheels": [],
    }


@pytest.mark.parametrize("role", ("x", "extra_1", "extra_", "a0"))
def test_tagged_numerical_libraries_accept_literal_extra_role_names(role):
    expected = _provisioning_expectation()
    expected["libraries"][role] = {
        "distribution": "numpy",
        "member": "numpy.libs/extra.so",
        "sha256": "5" * 64,
    }
    assert environment._expectation(environment.canonical_json(expected)) == expected


@pytest.mark.parametrize(
    "role", ("", "Upper", "1abc", "_abc", "a-b", "a b", "a.b", "a\n", "\u00e9")
)
def test_tagged_numerical_libraries_reject_invalid_extra_role_names(role):
    expected = _provisioning_expectation()
    expected["libraries"][role] = {
        "distribution": "numpy",
        "member": "numpy.libs/extra.so",
        "sha256": "5" * 64,
    }
    with pytest.raises(ValueError, match="tagged numerical library roles differ"):
        environment._expectation(environment.canonical_json(expected))


@pytest.mark.parametrize(
    "member",
    (
        "sitecustomize.py",
        "usercustomize.py",
        "sitecustomize/__init__.py",
        "usercustomize.cpython-312-x86_64-linux-gnu.so",
    ),
)
def test_tagged_numerical_libraries_reject_startup_modules(member):
    expected = _provisioning_expectation()
    expected["libraries"]["openblas"]["member"] = member
    with pytest.raises(ValueError, match="tagged numerical wheel role names a startup module"):
        environment._expectation(environment.canonical_json(expected))


def _provisioning_tag(extra):
    from types import SimpleNamespace

    return SimpleNamespace(
        tag_identity={
            "revision": "a" * 40,
            "tag_object": "b" * 40,
            "profiles": {},
            "registrations": {},
        },
        expectation=environment.canonical_json(_provisioning_expectation()),
        extra=extra,
    )


def _real_formal_fixture(tmp_path):
    source = Path(__file__).resolve().parents[2] / "python"
    content = {
        file.relative_to(source).as_posix(): file.read_bytes()
        for file in (source / "virtualgpu").rglob("*.py")
    }
    native = "virtualgpu/_core.abi3.so"
    content[native] = b"synthetic native extension"
    content["formal-1.dist-info/WHEEL"] = b"Wheel-Version: 1.0\nGenerator: fixture\n"
    archive, root, digest = _test_wheel(tmp_path, "formal", "virtualgpu", "1", content)
    modules = sorted(
        [name.removesuffix(".py").removesuffix("/__init__").replace("/", "."), name]
        for name in content
        if name.endswith(".py")
    )
    modules.append(["virtualgpu._core", native])
    modules.sort()
    tagged = {
        "python/" + path: sha256(raw).hexdigest()
        for path, raw in content.items()
        if path.endswith(".py")
    }
    result = {
        "distribution": "virtualgpu",
        "version": "1",
        "archive": archive,
        "root": root,
        "modules": modules,
    }
    return result, digest, tagged


@pytest.mark.parametrize(
    "fault", [None, "wrong-wheel", "wrong-source", "wrong-metadata", "missing-core", "existing"]
)
def test_build_receipt_extends_verified_tag_identity_atomically(tmp_path, monkeypatch, fault):
    import json

    from validation.v03_approvals import provision_root

    wheel, wheel_sha, tagged = _real_formal_fixture(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    identity = {"path": str(output), "root_id_sha256": provision_root(str(output), "public_output")}
    tag = _provisioning_tag(tagged)
    path = tmp_path / "v03-fit-build-private.json"
    record = {
        "nonce": "6" * 32,
        "output_root": identity,
        "wheel": wheel,
        "expectation_sha256": sha256(tag.expectation).hexdigest(),
        "interpreter": "/private/python",
    }
    raw = environment.canonical_json(record)
    path.write_bytes(raw)
    receipt_path = output / "v03-fit-build-receipt.json"

    monkeypatch.setattr(environment, "_require_interpreter", lambda *_: None)
    if fault == "existing":
        receipt_path.write_bytes(b"prior receipt")
    if fault == "wrong-source":
        tagged["python/virtualgpu/profile.py"] = "f" * 64
    if fault == "wrong-metadata":
        Path(wheel["root"], "formal-1.dist-info/WHEEL").write_bytes(b"Changed build metadata\n")
    if fault == "missing-core":
        wheel["modules"] = [row for row in wheel["modules"] if row[0] != "virtualgpu._core"]
        path.write_bytes(environment.canonical_json(record))
    supplied = "/private/another.whl" if fault == "wrong-wheel" else wheel["archive"]

    def provision():
        environment._build_receipt(tag, "/checkout", str(output), supplied, str(path))

    if fault:
        reason = {
            "wrong-wheel": "private build record differs",
            "wrong-source": "source bytes differ",
            "wrong-metadata": "Unpacked numerical wheel differs",
            "missing-core": "Formal wheel module inventory differs",
            "existing": "exists",
        }[fault]
        expected = FileExistsError if fault == "existing" else ValueError
        with pytest.raises(expected, match=reason):
            provision()
        if fault == "existing":
            assert receipt_path.read_bytes() == b"prior receipt"
        else:
            assert not receipt_path.exists()
        return
    provision()
    receipt = json.loads(receipt_path.read_bytes())
    native = {
        "commit": "a" * 40,
        "dirty": False,
        "result_class": "formal",
        "wheel_sha256": wheel_sha,
    }
    assert receipt == {
        "identity": {**tag.tag_identity, "build": native},
        "environment_expectation": {
            "path": environment.EXPECTATION_PATH,
            "sha256": sha256(tag.expectation).hexdigest(),
        },
        "python": _provisioning_expectation()["python"],
        "private_build_sha256": sha256(raw).hexdigest(),
    }
    assert sorted(member.name for member in output.iterdir()) == [
        ".v03-root-id.json",
        "v03-fit-build-receipt.json",
    ]


def test_observe_runtime_is_tag_only_and_write_once(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from validation import v03_fit_historical

    checkout = str(Path(v03_fit_historical.__file__).parent.parent)
    wheel, wheel_sha, tagged = _real_formal_fixture(tmp_path)
    tag = _provisioning_tag(tagged)
    args = SimpleNamespace(
        command="observe-runtime",
        interpreter="/private/python",
        numpy_wheel="/private/numpy.whl",
        numpy_root="/private/numpy",
        formal_wheel=wheel["archive"],
        formal_root=wheel["root"],
        module=wheel["modules"],
        dependency_wheel=[],
        library=[["libm", "/private/libm"]],
        private_output=str(tmp_path),
    )
    observed = {"fixture": "observation of approved wheels"}

    class Snapshot:
        def __init__(self, identity, root, runtime, expected, sources, default, entry):
            assert root == checkout and runtime["formal_wheel"] == wheel and sources == tagged
            assert expected == _provisioning_expectation()
            assert identity["build"] == {
                "commit": tag.tag_identity["revision"],
                "dirty": False,
                "result_class": "formal",
                "wheel_sha256": wheel_sha,
            }
            assert entry == "validation/v03_fit_environment.py"
            self.paths = runtime["import_paths"]

        def snapshot(self):
            return observed

    monkeypatch.setattr(environment, "_check_bootstrap", lambda *_: None)
    monkeypatch.setattr(environment, "TagAuthority", SimpleNamespace)
    monkeypatch.setattr(environment, "_require_provision_entry", lambda *_: None)
    monkeypatch.setattr(environment, "read_tag", lambda _checkout, *, reader: tag)
    monkeypatch.setattr(
        environment, "read_authority", lambda *_: pytest.fail("stage approval was read")
    )
    monkeypatch.setattr(environment, "_RuntimeChecks", Snapshot)
    original = environment.sys.path[:]
    environment.run_provisioning(checkout, ["/stdlib"], args)
    assert environment.sys.path == original
    path = tmp_path / "v03-fit-private-runtime.json"
    raw = path.read_bytes()
    record = json.loads(raw)
    assert record == {
        "nonce": record["nonce"],
        "revision": "a" * 40,
        "formal_wheel_sha256": wheel_sha,
        "environment_expectation": {
            "path": environment.EXPECTATION_PATH,
            "sha256": sha256(tag.expectation).hexdigest(),
        },
        "observation": observed,
    }
    assert raw == environment.canonical_json(record)
    assert len(record["nonce"]) == 32
    with pytest.raises(FileExistsError):
        environment.run_provisioning(checkout, ["/stdlib"], args)
    assert path.read_bytes() == raw


def test_provisioning_requires_tag_authority_kind(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(environment, "_check_bootstrap", lambda *_: None)
    monkeypatch.setattr(
        environment, "read_tag", lambda *_args, **_kwargs: SimpleNamespace(tag_identity={})
    )
    with pytest.raises(ValueError, match="tag-only authority"):
        environment._tagged_provision_context("/checkout", ["/stdlib"])


def test_provision_file_bootstrap_uses_stdlib_before_checkout(tmp_path):
    import subprocess
    import sys

    repo = tmp_path / "checkout"
    validation = repo / "validation"
    validation.mkdir(parents=True)
    entry = validation / "entry.py"
    entry.write_bytes(
        (Path(__file__).resolve().parents[2] / "validation/v03_fit_environment.py").read_bytes()
    )
    _stand_in_pre_authorization_modules(validation)
    (repo / "csv.py").write_text("raise RuntimeError('shadowed standard library')\n")
    (validation / "v03_fit_environment.py").write_text(
        "import csv\nimport sys\n"
        "def run_provisioning(checkout, paths, args):\n"
        "    assert args.command == 'build-receipt'\n"
        "    assert sys.path == [*paths, checkout]\n"
        "    assert not csv.__file__.startswith(checkout)\n"
        "    assert not any(name.split('.')[0] in ('numpy', 'virtualgpu') for name in sys.modules)\n"
        "    print('synthetic tag callback boundary')\n"
    )
    process = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            str(entry),
            "build-receipt",
            "--public-output",
            "/private/output",
            "--formal-wheel",
            "/private/wheel",
            "--private-build",
            "/private/build",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert (process.returncode, process.stdout, process.stderr) == (
        0,
        "",
        "",
    )


def test_formal_wheel_cannot_select_between_two_members_with_the_same_import_name():
    members = {
        "virtualgpu/__init__.py": (),
        "virtualgpu/_core.abi3.so": (),
        "virtualgpu/_core.so": (),
    }
    declared = [
        ["virtualgpu", "virtualgpu/__init__.py"],
        ["virtualgpu._core", "virtualgpu/_core.abi3.so"],
    ]
    with pytest.raises(ValueError, match="shadowing module members"):
        environment._core_modules(declared, members)


def test_matrix_producer_rejects_a_tag_only_result_before_deployment(monkeypatch):
    monkeypatch.setattr(environment, "_check_bootstrap", lambda *_: None)
    monkeypatch.setattr(
        environment, "read_authority", lambda *_args, **_kwargs: _provisioning_tag({})
    )
    monkeypatch.setattr(
        environment, "load_deployment", lambda *_args: pytest.fail("deployment opened")
    )
    with pytest.raises(ValueError, match="requires a stage authority"):
        environment.run_producer(
            "/checkout", "matrix", "/private/v03-matrix-deployment.json", ["/stdlib"]
        )


def test_isolated_build_receipt_publishes_without_importing_any_wheel(tmp_path):
    import subprocess
    import sys

    from validation.v03_approvals import provision_root

    # The real bootstrap rejects symlinked standard-library ancestors. A uv
    # venv launcher can select a symlinked installation prefix even under -I.
    interpreter = str(Path(sys.executable).resolve(strict=True))
    checkout = Path(__file__).resolve().parents[2]
    entry = checkout / "validation/v03_fit_environment.py"
    wheel, _, tagged = _real_formal_fixture(tmp_path)
    tagged["validation/v03_fit_environment.py"] = sha256(entry.read_bytes()).hexdigest()
    output = tmp_path / "output"
    output.mkdir()
    root = {"path": str(output), "root_id_sha256": provision_root(str(output), "public_output")}
    expectation = _provisioning_expectation()
    expectation["dependency_wheels"] = [
        {"distribution": name, "version": "fixture", "wheel_sha256": "5" * 64, "roles": []}
        for name in (
            "attrs",
            "jsonschema",
            "jsonschema-specifications",
            "referencing",
            "rpds-py",
            "typing_extensions",
        )
    ]
    expectation_raw = environment.canonical_json(expectation)
    private = tmp_path / "v03-fit-build-private.json"
    private.write_bytes(
        environment.canonical_json(
            {
                "nonce": "6" * 32,
                "output_root": root,
                "wheel": wheel,
                "expectation_sha256": sha256(expectation_raw).hexdigest(),
                "interpreter": interpreter,
            }
        )
    )
    checkout_fixture = tmp_path / "checked-tag.json"
    checkout_fixture.write_bytes(
        environment.canonical_json({"tagged": tagged, "expectation": expectation})
    )
    script = """
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

checkout, entry, output, wheel, private, case = sys.argv[1:]
fixture = json.loads(Path(case).read_bytes())
sys.path.append(checkout)
from validation import v03_fit_environment as env
sys.path.pop()

banned = {
    'virtualgpu', '_core', 'numpy', 'attrs', 'attr', 'jsonschema', 'jsonschema_specifications',
    'referencing', 'rpds', 'typing_extensions',
}
attempts = []
class NoWheelImport:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition('.')[0] in banned:
            attempts.append(fullname)
            raise AssertionError('A wheel import was attempted')

sys.meta_path.insert(0, NoWheelImport())
env.TagAuthority = SimpleNamespace
env.read_tag = lambda checkout, reader: SimpleNamespace(
    tag_identity={'revision': 'a' * 40, 'tag_object': 'b' * 40, 'profiles': {}, 'registrations': {}},
    expectation=env.canonical_json(fixture['expectation']), extra=fixture['tagged'],
)
# The isolated runtime test substitutes prior tag/interpreter verification only.
env._require_interpreter = lambda *args: None
sys.argv = [entry, 'build-receipt', '--public-output', output, '--formal-wheel', wheel, '--private-build', private]
runpy.run_path(entry, run_name='__main__')
assert not attempts
assert banned.isdisjoint(name.partition('.')[0] for name in sys.modules)
assert (Path(output) / 'v03-fit-build-receipt.json').is_file()
print('static build receipt; no wheel imports')
"""
    process = subprocess.run(
        [
            interpreter,
            "-I",
            "-S",
            "-B",
            "-c",
            script,
            str(checkout),
            str(entry),
            str(output),
            wheel["archive"],
            str(private),
            str(checkout_fixture),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert (process.returncode, process.stdout, process.stderr) == (
        0,
        "",
        "",
    )


@pytest.mark.parametrize(
    "change",
    [
        None,
        {"commit": "9" * 40},
        {"dirty": True},
        {"dirty": 0},
        {"result_class": "diagnostic"},
        {"wheel_sha256": "2" * 64},
        "missing",
    ],
)
def test_producer_observe_compares_loaded_build_with_bound_receipt(monkeypatch, change):
    from types import SimpleNamespace

    runtime = environment.ProducerRuntime.__new__(environment.ProducerRuntime)
    expected = {"commit": "a" * 40, "dirty": False, "result_class": "formal"}
    runtime.identity = {"revision": "a" * 40, "build": {**expected, "wheel_sha256": "1" * 64}}
    runtime.expectation_ref = {"path": environment.EXPECTATION_PATH, "sha256": "2" * 64}
    runtime.expected = {"python": {"implementation": "cpython"}}
    receipt = {
        "identity": runtime.identity,
        "environment_expectation": runtime.expectation_ref,
        "python": runtime.expected["python"],
        "private_build_sha256": "3" * 64,
    }
    runtime.require_build(receipt)
    native = dict(expected)
    if change == "missing":
        native.pop("result_class")
    elif change is not None:
        native.update(change)
    module = SimpleNamespace(_core=SimpleNamespace(build_info=lambda: native))
    monkeypatch.setitem(environment.sys.modules, "virtualgpu", module)
    runtime._interpreter = lambda: None
    runtime._wheels = lambda: None
    runtime._loaded_modules = set
    runtime.paths = tuple(environment.sys.path)
    runtime.stdlib = ["/stdlib"]
    runtime.runtime = {"standard_library": {}}
    monkeypatch.setattr(environment, "_stdlib", lambda _: runtime.stdlib)
    monkeypatch.setattr(environment, "require_standard_zip", lambda *_: None)

    class ReachedNativeMapping(Exception):
        pass

    def mappings():
        if change is not None:
            pytest.fail("An invalid build reached mapping verification")
        raise ReachedNativeMapping

    monkeypatch.setattr(environment, "_mapped_files", mappings)
    if change is None:
        with pytest.raises(ReachedNativeMapping):
            runtime.observe()
    else:
        with pytest.raises(
            ValueError, match="^Loaded formal build differs from the approved build$"
        ):
            runtime.observe()


@pytest.mark.parametrize(
    "change",
    [
        {"commit": "9" * 40},
        {"dirty": 0},
        {"result_class": "diagnostic"},
        {"wheel_sha256": "9" * 64},
    ],
)
def test_authorized_runtime_rejects_build_receipt_identity_drift(change):
    runtime = environment.ProducerRuntime.__new__(environment.ProducerRuntime)
    build = {"commit": "a" * 40, "dirty": False, "result_class": "formal", "wheel_sha256": "1" * 64}
    runtime.identity = {"revision": "a" * 40, "build": build}
    runtime.expectation_ref = {"path": environment.EXPECTATION_PATH, "sha256": "2" * 64}
    runtime.expected = {"python": {"implementation": "cpython"}}
    receipt = {
        "identity": {**runtime.identity, "build": {**build, **change}},
        "environment_expectation": runtime.expectation_ref,
        "python": runtime.expected["python"],
        "private_build_sha256": "3" * 64,
    }
    with pytest.raises(ValueError, match="approved build receipt bindings differ"):
        runtime.require_build(receipt)


@pytest.mark.parametrize(
    "native_build",
    [
        {"commit": "9" * 40, "dirty": False, "result_class": "formal"},
        {"commit": "a" * 40, "dirty": True, "result_class": "formal"},
        {"commit": "a" * 40, "dirty": 0, "result_class": "formal"},
        {"commit": "a" * 40, "dirty": False, "result_class": "diagnostic"},
        {"commit": "a" * 40, "dirty": False},
        {"commit": "a" * 40, "dirty": False, "result_class": "formal", "extra": False},
    ],
    ids=["commit", "dirty", "dirty-type", "result-class", "missing", "extra"],
)
def test_observe_runtime_rejects_native_build_drift_before_publication(
    tmp_path, monkeypatch, native_build
):
    from types import SimpleNamespace

    from validation import v03_fit_historical

    checkout = str(Path(v03_fit_historical.__file__).parent.parent)
    wheel, _, tagged = _real_formal_fixture(tmp_path)
    tag = _provisioning_tag(tagged)
    args = SimpleNamespace(
        interpreter="/private/python",
        numpy_wheel="/private/numpy.whl",
        numpy_root="/private/numpy",
        formal_wheel=wheel["archive"],
        formal_root=wheel["root"],
        module=wheel["modules"],
        dependency_wheel=[],
        library=[
            [role, f"/private/{role}.so"]
            for role in ("libm", "numpy_core", "numpy_linalg", "openblas")
        ],
        private_output=str(tmp_path),
    )
    module = SimpleNamespace(_core=SimpleNamespace(build_info=lambda: native_build))
    monkeypatch.setitem(environment.sys.modules, "virtualgpu", module)
    monkeypatch.setattr(environment, "_stdlib_roots", lambda: ["/stdlib"])
    monkeypatch.setattr(environment, "_stdlib", lambda _: ["/stdlib"])
    monkeypatch.setattr(environment, "require_standard_zip", lambda *_: None)
    monkeypatch.setattr(environment._RuntimeChecks, "_interpreter", lambda self: None)
    monkeypatch.setattr(environment._RuntimeChecks, "_wheels", lambda self: None)
    monkeypatch.setattr(environment._RuntimeChecks, "_loaded_modules", lambda self: set())
    monkeypatch.setattr(
        environment,
        "_mapped_files",
        lambda: pytest.fail("An invalid build reached mapping verification"),
    )
    previous = environment.sys.path[:]
    with pytest.raises(ValueError, match="^Loaded formal build differs from the approved build$"):
        environment._observe_provisioning(tag, checkout, ["/stdlib"], args)
    assert environment.sys.path == previous
    assert not (tmp_path / "v03-fit-private-runtime.json").exists()


@pytest.fixture
def approved_build_runtime():
    runtime = environment.ProducerRuntime.__new__(environment.ProducerRuntime)
    runtime.identity = {
        "revision": "a" * 40,
        "build": {
            "commit": "a" * 40,
            "dirty": False,
            "result_class": "formal",
            "wheel_sha256": "1" * 64,
        },
    }
    runtime.expectation_ref = {"path": environment.EXPECTATION_PATH, "sha256": "2" * 64}
    runtime.expected = {"python": _provisioning_expectation()["python"]}
    return runtime


@pytest.mark.parametrize(
    "change",
    [
        None,
        {"identity": {"revision": "b" * 40}},
        {
            "environment_expectation": {
                "path": "validation/v03-fit-environment.json",
                "sha256": "4" * 64,
            }
        },
        {
            "python": {
                "implementation": "cpython",
                "version": "3.12.4",
                "executable_sha256": "1" * 64,
            }
        },
        {"private_build_sha256": "invalid"},
    ],
    ids=["valid", "identity", "expectation", "python", "private-digest"],
)
def test_require_build_checks_each_receipt_binding(approved_build_runtime, change):
    runtime = approved_build_runtime
    receipt = {
        "identity": runtime.identity,
        "environment_expectation": runtime.expectation_ref,
        "python": runtime.expected["python"],
        "private_build_sha256": "3" * 64,
    }
    if change is None:
        runtime.require_build(receipt)
    else:
        if "identity" in change:
            change = {"identity": {**runtime.identity, **change["identity"]}}
        with pytest.raises(ValueError, match="^The approved build receipt bindings differ$"):
            runtime.require_build({**receipt, **change})


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        (None, None),
        ("filename", "Wrong private runtime expectation reference"),
        ("sha", "Private runtime expectation SHA-256 differs"),
        ("nonce", "Private runtime expectation build identity differs"),
        ("revision", "Private runtime expectation build identity differs"),
        ("environment_expectation", "Private runtime expectation build identity differs"),
        ("formal_wheel_sha256", "Private runtime expectation build identity differs"),
        ("noncanonical", "JSON bytes are not canonical"),
    ],
)
def test_baseline_checks_bound_file_and_every_identity_field(
    tmp_path, approved_build_runtime, fault, reason
):
    runtime = approved_build_runtime
    record = {
        "nonce": "6" * 32,
        "revision": runtime.identity["revision"],
        "environment_expectation": runtime.expectation_ref,
        "formal_wheel_sha256": runtime.identity["build"]["wheel_sha256"],
        "observation": {"architecture": "x86_64"},
    }
    replacements = {
        "nonce": "6" * 31,
        "revision": "b" * 40,
        "environment_expectation": {"path": environment.EXPECTATION_PATH, "sha256": "4" * 64},
        "formal_wheel_sha256": "5" * 64,
    }
    if fault in replacements:
        record[fault] = replacements[fault]
    raw = environment.canonical_json(record)
    if fault == "noncanonical":
        raw = b" " + raw
    name = "v03-other-runtime.json" if fault == "filename" else "v03-fit-private-runtime.json"
    path = tmp_path / name
    path.write_bytes(raw)
    runtime.runtime = {
        "expectation": str(path),
        "runtime_expectation_sha256": "7" * 64 if fault == "sha" else sha256(raw).hexdigest(),
    }
    if reason is None:
        assert runtime._baseline() == record["observation"]
    else:
        with pytest.raises(ValueError, match=f"^{reason}$"):
            runtime._baseline()


@pytest.fixture
def separate_wheel_locations():
    return {
        "numpy_wheel": "/extract/numpy-archives/numpy.whl",
        "numpy_root": "/extract/numpy",
        "formal_wheel": {
            "distribution": "virtualgpu",
            "version": "1",
            "archive": "/archives/formal.whl",
            "root": "/extract/formal",
            "modules": [],
        },
        "dependency_wheels": [
            {"distribution": "alpha", "wheel": "/archives/alpha.whl", "root": "/extract/alpha"},
            {"distribution": "beta", "wheel": "/archives/beta.whl", "root": "/extract/beta"},
        ],
    }


def test_wheel_locations_allow_separate_paths_with_a_shared_string_prefix(separate_wheel_locations):
    environment._require_wheel_locations(separate_wheel_locations, "/checkout")


@pytest.mark.parametrize(
    ("path_fields", "path", "reason"),
    [
        (
            ("formal_wheel", "archive"),
            "/extract/numpy-archives/numpy.whl",
            "duplicate wheel archive",
        ),
        (("dependency_wheels", 0, "wheel"), "/archives/formal.whl", "duplicate wheel archive"),
        (("dependency_wheels", 1, "wheel"), "/archives/alpha.whl", "duplicate wheel archive"),
        (("formal_wheel", "root"), "/extract/numpy", "aliased wheel extraction roots"),
        (("formal_wheel", "root"), "/extract/numpy/child", "aliased wheel extraction roots"),
        (("dependency_wheels", 0, "root"), "/extract", "aliased wheel extraction roots"),
        (
            ("dependency_wheels", 1, "root"),
            "/extract/alpha/nested",
            "aliased wheel extraction roots",
        ),
        (("numpy_wheel",), "/extract/numpy", "lies within a wheel extraction root"),
        (("numpy_wheel",), "/extract/numpy/archive.whl", "lies within a wheel extraction root"),
        (
            ("formal_wheel", "archive"),
            "/extract/alpha/subdir/formal.whl",
            "lies within a wheel extraction root",
        ),
        (
            ("dependency_wheels", 1, "wheel"),
            "/extract/formal",
            "lies within a wheel extraction root",
        ),
        (
            ("dependency_wheels", 0, "wheel"),
            "/extract/alpha/subdir/../alpha.whl",
            "Invalid or duplicate wheel",
        ),
    ],
)
def test_wheel_locations_reject_aliases_and_containment(
    separate_wheel_locations, path_fields, path, reason
):
    owner = separate_wheel_locations
    for field in path_fields[:-1]:
        owner = owner[field]
    owner[path_fields[-1]] = path
    with pytest.raises(ValueError, match=reason):
        environment._require_wheel_locations(separate_wheel_locations, "/checkout")


def test_bound_runtime_refuses_archive_under_a_dependency_root(
    separate_wheel_locations, monkeypatch
):
    runtime = separate_wheel_locations
    runtime["formal_wheel"]["archive"] = "/extract/alpha/formal.whl"
    expected = {
        "dependency_wheels": [
            {"distribution": name, "version": "1", "wheel_sha256": "a" * 64, "roles": []}
            for name in ("alpha", "beta")
        ],
    }
    monkeypatch.setattr(
        environment,
        "read_private_file",
        lambda *_: pytest.fail("A wheel was opened before path validation"),
    )
    with pytest.raises(ValueError, match="lies within a wheel extraction root"):
        environment._RuntimeChecks({}, "/checkout", runtime, expected, {}, [], "fixture")


@pytest.mark.parametrize("conflict", ["archive", "root"])
def test_runtime_provisioning_checks_locations_before_opening_formal_wheel(monkeypatch, conflict):
    from types import SimpleNamespace

    archive, root = "/archives/formal.whl", "/extract/formal"
    args = SimpleNamespace(
        interpreter="/private/python",
        private_output="/private/evidence",
        numpy_wheel=archive if conflict == "archive" else "/archives/numpy.whl",
        numpy_root=root + "/numpy" if conflict == "root" else "/extract/numpy",
        formal_wheel=archive,
        formal_root=root,
        module=[],
        dependency_wheel=[],
        library=[],
    )
    monkeypatch.setattr(environment, "_stdlib_roots", lambda: ["/stdlib"])
    monkeypatch.setattr(
        environment,
        "read_private_file",
        lambda *_: pytest.fail("The formal wheel was opened before path validation"),
    )
    with pytest.raises(ValueError, match="duplicate wheel archive|aliased wheel extraction roots"):
        environment._observe_provisioning(None, "/checkout", ["/stdlib"], args)


def test_extracted_fit_closure_matches_previous_source_bytes_and_is_bound():
    from validation.v03_approvals import CODE_ROOTS
    from validation.v03_artifacts import canonical_json
    from validation.v03_dependencies import APPROVED_SITES, import_closure
    from validation.v03_fit_closure import tagged_fit_sources
    from validation.v03_score_code import SCORE_CODE

    checkout = Path(environment.__file__).resolve().parents[1]
    candidates = {
        path.relative_to(checkout).as_posix()
        for root in ("validation", "python/virtualgpu", "microbench")
        for path in (checkout / root).rglob("*.py")
    }

    class History:
        def entry(self, revision, path):
            assert revision == "synthetic"
            return (b"100644", "synthetic") if path in candidates else None

        def blob(self, revision, path):
            assert revision == "synthetic"
            return (checkout / path).read_bytes()

    roots = [path.removesuffix(".py").replace("/", ".") for path in CODE_ROOTS["fit_code_sha256"]]
    old_closure = import_closure(checkout, roots, candidates, APPROVED_SITES)
    expected_fit = {
        path: sha256((checkout / path).read_bytes()).hexdigest() for path in old_closure
    }
    expected_wheel = {
        path: sha256((checkout / path).read_bytes()).hexdigest()
        for path in candidates
        if path.startswith("python/virtualgpu/")
    }
    extracted = tagged_fit_sources(str(checkout), History(), "synthetic")
    assert canonical_json(extracted) == canonical_json(
        {"fit": expected_fit, "tagged_sources": expected_fit | expected_wheel}
    )
    new_module = "validation/v03_fit_closure.py"
    scoring = import_closure(checkout, ("validation.v03_score",), candidates, APPROVED_SITES)
    assert new_module in extracted["fit"] and new_module in scoring and scoring <= set(SCORE_CODE)


def _isolated_command(entry, stage, output):
    command = [sys.executable, "-I", "-S", "-B", str(entry), stage]
    if stage == "build-receipt":
        command.extend(
            (
                "--public-output",
                str(output),
                "--formal-wheel",
                "/unused/wheel",
                "--private-build",
                "/unused/build",
            )
        )
    elif stage == "observe-runtime":
        for name in ("interpreter", "numpy-wheel", "numpy-root", "formal-wheel", "formal-root"):
            command.extend(("--" + name, "/unused/" + name))
        command.extend(
            (
                "--private-output",
                str(output),
                "--module",
                "virtualgpu._core",
                "core.so",
                "--library",
                "libm",
                "/unused/libm",
            )
        )
    else:
        command.append("/unused/deployment")
    return command


def _entry_source(stage):
    if stage in ("matrix", "fit"):
        return Path(__file__).resolve().parents[2] / "validation" / "v03_fit_historical.py"
    return Path(environment.__file__)


def _entry_failure(stage):
    if stage in ("matrix", "fit"):
        return "Historical producer stopped; preserve any existing attempt evidence\n"
    return "Fitting environment provisioning stopped\n"


@pytest.mark.parametrize("stage", ("matrix", "fit", "build-receipt", "observe-runtime"))
def test_isolated_entries_refuse_untracked_validation_module(tmp_path, stage):
    checkout = tmp_path / "checkout"
    validation = checkout / "validation"
    validation.mkdir(parents=True)
    output = tmp_path / "output"
    output.mkdir()
    source = _entry_source(stage)
    entry = validation / source.name
    entry.write_bytes(source.read_bytes())
    _stand_in_pre_authorization_modules(validation)
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    subprocess.run(["git", "-C", str(checkout), "add", "validation"], check=True)
    marker = output / "imported"
    (checkout / "validation.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
    )
    assert (
        subprocess.check_output(
            ["git", "-C", str(checkout), "ls-files", "--others", "--exclude-standard"]
        )
        == b"validation.py\n"
    )

    process = subprocess.run(
        _isolated_command(entry, stage, output), check=False, capture_output=True, text=True
    )
    assert (process.returncode, process.stdout, process.stderr) == (1, "", _entry_failure(stage))
    assert list(output.iterdir()) == []
    assert {item.name for item in validation.iterdir()} == {
        entry.name,
        *(module + ".py" for module in _PRE_AUTHORIZATION),
    }


@pytest.mark.parametrize("stage", ("matrix", "build-receipt"))
@pytest.mark.parametrize("stem", ("validation", "validation/__init__"))
@pytest.mark.parametrize("suffix", all_suffixes())
def test_namespace_check_rejects_every_import_suffix_even_on_dangling_links(
    tmp_path, stage, stem, suffix
):
    if stage == "matrix":
        from validation.v03_fit_historical import _require_validation_namespace as check
    else:
        check = environment._require_validation_namespace
    (tmp_path / "validation").mkdir()
    _stand_in_pre_authorization_modules(tmp_path / "validation")
    check(str(tmp_path))
    (tmp_path / (stem + suffix)).symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError, match="namespace is shadowed"):
        check(str(tmp_path))


@pytest.mark.parametrize("stage", ("fit", "observe-runtime"))
def test_isolated_entry_refuses_linked_validation_directory(tmp_path, stage):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    real = tmp_path / "backing"
    real.mkdir()
    (real / "entry.py").write_bytes(_entry_source(stage).read_bytes())
    _stand_in_pre_authorization_modules(real)
    callable_name = "run_producer" if stage == "fit" else "run_provisioning"
    (real / "v03_fit_environment.py").write_text(f"def {callable_name}(*args):\n    pass\n")
    validation = checkout / "validation"
    validation.symlink_to(real, target_is_directory=True)
    output = tmp_path / "output"
    output.mkdir()
    process = subprocess.run(
        _isolated_command(validation / "entry.py", stage, output),
        check=False,
        capture_output=True,
        text=True,
    )
    assert (process.returncode, process.stdout, process.stderr) == (1, "", _entry_failure(stage))
    assert list(output.iterdir()) == []


@pytest.mark.parametrize("stage", ("matrix", "observe-runtime"))
@pytest.mark.parametrize(
    "raised", ("SystemExit(0)", "SystemExit(23)", "SystemExit(130)", "KeyboardInterrupt()")
)
@pytest.mark.parametrize("when", ("import", "run"))
def test_isolated_entries_treat_repository_system_exit_as_failure(tmp_path, stage, raised, when):
    validation = tmp_path / "validation"
    validation.mkdir()
    entry = validation / "entry.py"
    entry.write_bytes(_entry_source(stage).read_bytes())
    _stand_in_pre_authorization_modules(validation)
    callable_name = "run_producer" if stage == "matrix" else "run_provisioning"
    stub = (
        f"raise {raised}\n"
        if when == "import"
        else f"def {callable_name}(*args):\n    raise {raised}\n"
    )
    (validation / "v03_fit_environment.py").write_text(stub)
    process = subprocess.run(
        _isolated_command(entry, stage, tmp_path), check=False, capture_output=True, text=True
    )
    assert (process.returncode, process.stdout, process.stderr) == (
        130 if raised == "KeyboardInterrupt()" else 1,
        "",
        _entry_failure(stage),
    )


@pytest.mark.parametrize("stage", ("matrix", "fit", "build-receipt", "observe-runtime"))
@pytest.mark.parametrize("fails", (False, True))
def test_isolated_entry_suppresses_python_and_fd_writes(tmp_path, stage, fails):
    validation = tmp_path / "checkout" / "validation"
    validation.mkdir(parents=True)
    output = tmp_path / "public"
    output.mkdir()
    entry = validation / "entry.py"
    entry.write_bytes(_entry_source(stage).read_bytes())
    _stand_in_pre_authorization_modules(validation)
    wheel_root = tmp_path / "wheel"
    wheel_root.mkdir()
    member = wheel_root / "synthetic_library.py"
    raw = (
        b"import os, sys\n"
        b"print('synthetic stdout', flush=True)\n"
        b"print('synthetic stderr', file=sys.stderr, flush=True)\n"
        b"os.write(1, b'native stdout\\n')\n"
        b"os.write(2, b'native stderr\\n')\n"
    )
    member.write_bytes(raw)
    callable_name = (
        "run_provisioning" if stage in ("build-receipt", "observe-runtime") else "run_producer"
    )
    stub = (
        "from hashlib import sha256\nfrom pathlib import Path\nimport sys\n"
        f"def {callable_name}(*args):\n"
        f"    assert sha256(Path({str(member)!r}).read_bytes()).hexdigest() == {sha256(raw).hexdigest()!r}\n"
    )
    if stage == "build-receipt":
        # This static command has no wheel import. Exercise repository chatter instead.
        stub = raw.decode() + stub
    else:
        stub += f"    sys.path.append({str(wheel_root)!r})\n    import synthetic_library\n"
    stub += f"    Path({str(output / 'reached')!r}).touch()\n"
    if fails:
        stub += "    raise ValueError('private synthetic detail')\n"
    (validation / "v03_fit_environment.py").write_text(stub)

    process = subprocess.run(
        _isolated_command(entry, stage, output), check=False, capture_output=True, text=True
    )
    assert "synthetic stdout" not in process.stdout
    assert "synthetic stderr" not in process.stderr
    assert "native stdout" not in process.stdout
    assert "native stderr" not in process.stderr
    assert (process.returncode, process.stdout, process.stderr) == (
        1 if fails else 0,
        "",
        _entry_failure(stage) if fails else "",
    )
    assert (output / "reached").is_file()


@pytest.mark.parametrize(
    ("stage", "option", "extra"),
    (
        ("matrix", "", ("--dep", "other")),
        ("fit", "", ("--deployment", "first", "--deployment", "second")),
        ("build-receipt", "--public-output", ("--public-out",)),
        ("build-receipt", "", ("--formal-wheel=/unused/second",)),
        ("observe-runtime", "", ("--module", "another.module", "another.py")),
        ("observe-runtime", "--dependency-wheel", ("--dep",)),
        ("observe-runtime", "", ("--library", "openblas", "/unused/openblas")),
        (
            "observe-runtime",
            "",
            (
                "--dependency-wheel",
                "one",
                "/one.whl",
                "/one",
                "--dependency-wheel",
                "two",
                "/two.whl",
                "/two",
            ),
        ),
        ("observe-runtime", "", ("--dependency-wheel", "bad", "/incomplete.whl")),
    ),
)
def test_isolated_entries_reject_abbreviated_and_repeated_options(tmp_path, stage, option, extra):
    validation = tmp_path / "validation"
    validation.mkdir()
    entry = validation / "entry.py"
    entry.write_bytes(_entry_source(stage).read_bytes())
    command = _isolated_command(entry, stage, tmp_path)
    if option == "--dependency-wheel":
        command.extend((extra[0], "one", "/one.whl", "/one"))
    elif option:
        command[command.index(option)] = extra[0]
    else:
        command.extend(extra)
    (validation / "v03_fit_environment.py").write_text(
        "raise RuntimeError('usage error reached repository import')\n"
    )
    process = subprocess.run(command, check=False, capture_output=True, text=True)
    message = (
        "Use the fixed historical producer stage and its deployment path\n"
        if stage in ("matrix", "fit")
        else "Use the fixed fitting environment command and its required operands\n"
    )
    assert (process.returncode, process.stdout, process.stderr) == (2, "", message)


def test_observe_cli_declares_multiple_records_with_each_option_once(tmp_path):
    command = _isolated_command(tmp_path / "entry.py", "observe-runtime", tmp_path)
    library = command.index("--library")
    command[library:library] = ["virtualgpu.other", "other.py"]
    command.extend(
        (
            "openblas",
            "/shared/lib",
            "--dependency-wheel",
            "one",
            "/one.whl",
            "/one",
            "two",
            "/two.whl",
            "/two",
        )
    )
    result = environment._provisioning_arguments().parse_args(command[5:])
    assert result.module == [["virtualgpu._core", "core.so"], ["virtualgpu.other", "other.py"]]
    assert result.library == [["libm", "/unused/libm"], ["openblas", "/shared/lib"]]
    assert result.dependency_wheel == [["one", "/one.whl", "/one"], ["two", "/two.whl", "/two"]]


@pytest.mark.parametrize("role", ("numpy", "formal", "dependency"))
@pytest.mark.parametrize("kind", ("archive", "root"))
def test_wheel_location_checks_every_role_outside_checkout(separate_wheel_locations, role, kind):
    runtime = separate_wheel_locations
    if role == "numpy":
        runtime["numpy_wheel" if kind == "archive" else "numpy_root"] = "/checkout/inside"
    elif role == "formal":
        runtime["formal_wheel"][kind] = "/checkout/inside"
    else:
        runtime["dependency_wheels"][0]["wheel" if kind == "archive" else "root"] = (
            "/checkout/inside"
        )
    with pytest.raises(ValueError, match="wheels must be outside the checkout"):
        environment._require_wheel_locations(runtime, "/checkout")
    environment._require_wheel_locations(runtime, "/checkout-sibling")


_WHEEL_BOUNDARY_PROBE = """
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

source, fixture_name, *command = sys.argv[1:]
fixture = json.loads(Path(fixture_name).read_bytes())
sys.path.append(source)
from validation import v03_fit_environment as env
sys.path.pop()
env._check_bootstrap = lambda *_: None
env.Authority = SimpleNamespace
env.read_authority = lambda *a, **kw: SimpleNamespace(
    authorizations={"matrix": ({"environment_expectation": {}, "fit_code_sha256": {}, "comparison_code_sha256": {}}, {})},
    extra={"fit": {}, "comparison": {}, "tagged_sources": {}},
    deployment_sha256="0" * 64, identity={}, expectation=env.canonical_json(fixture["expectation"]),
)
env.load_deployment = lambda *_: fixture["deployment"]
env.open_root = lambda *_: SimpleNamespace(close=lambda: None)
env._require_interpreter = lambda *_: None
env._tagged_provision_context = lambda *_: SimpleNamespace(
    tag_identity={}, expectation=env.canonical_json(fixture["expectation"]), extra={}
)

def audit(event, args):
    if event == "open" and isinstance(args[0], str):
        if {"wheel-fixtures", "inside-wheel-root"} & set(args[0].split("/")):
            Path(fixture["opened"]).touch()
            raise AssertionError("wheel I/O happened before reader refused the path")

sys.addaudithook(audit)

def require_path_rejection(call):
    def invoke(*args):
        try:
            call(*args)
        except ValueError as error:
            if str(error) == fixture["reason"]:
                Path(fixture["rejected"]).touch()
            raise
    return invoke

env.run_producer = require_path_rejection(env.run_producer)
env.run_provisioning = require_path_rejection(env.run_provisioning)
sys.argv = command
runpy.run_path(command[0], run_name="__main__")
"""


@pytest.mark.parametrize("stage", ("matrix", "fit", "build-receipt", "observe-runtime"))
def test_isolated_entries_reject_inside_wheel_root_before_wheel_io(tmp_path, stage):
    checkout = tmp_path / "checkout"
    validation = checkout / "validation"
    validation.mkdir(parents=True)
    entry = validation / _entry_source(stage).name
    entry.write_bytes(_entry_source(stage).read_bytes())
    _stand_in_pre_authorization_modules(validation)
    outside = tmp_path / "wheel-fixtures"
    output = tmp_path / "output"
    output.mkdir()
    inside = str(checkout / "inside-wheel-root")
    expectation = _provisioning_expectation()
    wheel = {
        "archive": str(outside / "formal.whl"),
        "root": str(outside / "formal"),
        "distribution": "virtualgpu",
        "version": "fixture",
        "modules": [],
    }
    runtime = {
        "interpreter": sys.executable,
        "numpy_wheel": str(outside / "numpy.whl"),
        "numpy_root": inside,
        "formal_wheel": wheel,
        "dependency_wheels": [],
        "libraries": {},
        "standard_library": {},
        "import_paths": [],
        "expectation": str(tmp_path / "runtime.json"),
        "runtime_expectation_sha256": "4" * 64,
    }
    deployment = {
        "checkout": str(checkout),
        "output_root": {"path": str(output)},
        "private_evidence_root": {"path": str(tmp_path / "evidence")},
        "input_roots": {"build": {"path": str(outside)}},
        "runtime": runtime,
    }
    command = _isolated_command(entry, stage, output)
    reason = "The numerical wheels must be outside the checkout"
    if stage == "build-receipt":
        private = tmp_path / "v03-fit-build-private.json"
        private.write_bytes(
            environment.canonical_json(
                {
                    "nonce": "4" * 32,
                    "output_root": {"path": str(output), "root_id_sha256": "4" * 64},
                    "wheel": {**wheel, "root": inside},
                    "interpreter": sys.executable,
                    "expectation_sha256": sha256(
                        environment.canonical_json(expectation)
                    ).hexdigest(),
                }
            )
        )
        command[command.index("--private-build") + 1] = str(private)
        command[command.index("--formal-wheel") + 1] = wheel["archive"]
        reason = "The private build record differs from the provisioning inputs"
    elif stage == "observe-runtime":
        command[command.index("--numpy-root") + 1] = inside
        command[command.index("--numpy-wheel") + 1] = runtime["numpy_wheel"]
        command[command.index("--formal-root") + 1] = wheel["root"]
        command[command.index("--formal-wheel") + 1] = wheel["archive"]
    opened = tmp_path / "opened"
    rejected = tmp_path / "rejected"
    fixture = tmp_path / "fixture.json"
    fixture.write_bytes(
        environment.canonical_json(
            {
                "deployment": deployment,
                "expectation": expectation,
                "reason": reason,
                "opened": str(opened),
                "rejected": str(rejected),
            }
        )
    )
    process = subprocess.run(
        [
            *command[:4],
            "-c",
            _WHEEL_BOUNDARY_PROBE,
            str(Path(environment.__file__).resolve().parents[1]),
            str(fixture),
            *command[4:],
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert (process.returncode, process.stdout, process.stderr) == (1, "", _entry_failure(stage))
    assert rejected.is_file()
    assert not opened.exists()
    assert list(output.iterdir()) == []


_PRE_AUTHORIZATION_IMPORT_PROBE = """
import runpy
import sys
from pathlib import Path

native_marker, *command = sys.argv[1:]

def audit(event, args):
    if event == "import" and args[0] == "validation.holdout" and args[1] is not None:
        Path(native_marker).touch()

sys.addaudithook(audit)
sys.argv = command
runpy.run_path(command[0], run_name="__main__")
"""


@pytest.mark.parametrize("stage", ("matrix", "fit", "build-receipt", "observe-runtime"))
@pytest.mark.parametrize("kind", ("package", "bytecode", "extension", "source-link"))
def test_isolated_entries_refuse_pre_authorization_module_shadows(tmp_path, stage, kind):
    from importlib.machinery import EXTENSION_SUFFIXES
    from py_compile import compile as compile_bytecode

    validation = tmp_path / "checkout" / "validation"
    validation.mkdir(parents=True)
    _stand_in_pre_authorization_modules(validation)
    entry = validation / "entry.py"
    entry.write_bytes(_entry_source(stage).read_bytes())
    output = tmp_path / "output"
    output.mkdir()
    shadow_marker = output / "shadow-executed"
    fallback_marker = output / "source-imported"
    native_marker = output / "native-load-attempted"
    payload = f"from pathlib import Path\nPath({str(shadow_marker)!r}).touch()\n"
    helper = validation / "holdout.py"
    helper.write_text(f"from pathlib import Path\nPath({str(fallback_marker)!r}).touch()\n")
    (validation / "v03_fit_environment.py").write_text("from validation import holdout\n")
    if kind == "package":
        package = validation / "holdout"
        package.mkdir()
        (package / "__init__.py").write_text(payload)
    elif kind == "extension":
        # This inert native candidate is observed by the audit hook before dlopen.
        (validation / ("holdout" + EXTENSION_SUFFIXES[0])).write_text(payload)
    else:
        source = tmp_path / "marker_source.py"
        source.write_text(payload)
        if kind == "bytecode":
            compile_bytecode(str(source), cfile=str(validation / "holdout.pyc"), doraise=True)
        else:
            helper.unlink()
            helper.symlink_to(source)

    command = _isolated_command(entry, stage, output)
    process = subprocess.run(
        [*command[:4], "-c", _PRE_AUTHORIZATION_IMPORT_PROBE, str(native_marker), *command[4:]],
        check=False,
        capture_output=True,
        text=True,
    )
    assert not shadow_marker.exists()
    assert not fallback_marker.exists()
    assert not native_marker.exists()
    assert (process.returncode, process.stdout, process.stderr) == (1, "", _entry_failure(stage))


@pytest.mark.parametrize("stage", ("matrix", "build-receipt"))
@pytest.mark.parametrize("module", _PRE_AUTHORIZATION)
def test_each_pre_authorization_module_requires_regular_source(tmp_path, stage, module):
    from validation import v03_fit_historical as historical

    check = (
        historical._require_validation_namespace
        if stage == "matrix"
        else environment._require_validation_namespace
    )
    validation = tmp_path / "validation"
    validation.mkdir()
    _stand_in_pre_authorization_modules(validation)
    check(str(tmp_path))
    source = validation / (module + ".py")
    source.unlink()
    with pytest.raises(FileNotFoundError):
        check(str(tmp_path))
    source.mkdir()
    with pytest.raises(ValueError, match="Expected a regular pre-authorization module"):
        check(str(tmp_path))


_EARLY_INTERRUPT_PROBE = """
import os
import runpy
import signal
import sys
from pathlib import Path

marker, *command = sys.argv[1:]
assert "argparse" not in sys.modules

class InterruptOnArgparse:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "argparse":
            Path(marker).touch()
            os.kill(os.getpid(), signal.SIGINT)

sys.meta_path.insert(0, InterruptOnArgparse())
sys.argv = command
runpy.run_path(command[0], run_name="__main__")
"""


@pytest.mark.parametrize("stage", ("matrix", "fit", "build-receipt", "observe-runtime"))
def test_isolated_entry_handles_sigint_before_main_silently(tmp_path, stage):
    validation = tmp_path / "validation"
    validation.mkdir()
    entry = validation / "entry.py"
    entry.write_bytes(_entry_source(stage).read_bytes())
    marker = tmp_path / "interrupted"
    command = _isolated_command(entry, stage, tmp_path)
    process = subprocess.run(
        [*command[:4], "-c", _EARLY_INTERRUPT_PROBE, str(marker), *command[4:]],
        check=False,
        capture_output=True,
        text=True,
    )
    assert marker.is_file()
    assert (process.returncode, process.stdout, process.stderr) == (130, "", "")


@pytest.mark.parametrize("stage", ("matrix", "observe-runtime"))
def test_isolated_entry_restores_the_python_sigint_handler(tmp_path, stage):
    validation = tmp_path / "validation"
    validation.mkdir()
    _stand_in_pre_authorization_modules(validation)
    entry = validation / "entry.py"
    entry.write_bytes(_entry_source(stage).read_bytes())
    callable_name = "run_producer" if stage == "matrix" else "run_provisioning"
    (validation / "v03_fit_environment.py").write_text(
        "import os, signal\n"
        "assert signal.getsignal(signal.SIGINT) is signal.default_int_handler\n"
        f"def {callable_name}(*args):\n    os.kill(os.getpid(), signal.SIGINT)\n"
    )
    process = subprocess.run(
        _isolated_command(entry, stage, tmp_path), check=False, capture_output=True, text=True
    )
    assert (process.returncode, process.stdout, process.stderr) == (130, "", _entry_failure(stage))


_MARKED_FAILURE_PROBE = """
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

checkout, workspace, stage, phase, first_kind, write_kind, *imports = sys.argv[1:]
sys.path.extend([*imports, checkout + "/python", checkout])
from validation import v03_approvals as approvals, v03_fit_environment as env, v03_fit_historical as fit
sys.path.pop()
workspace = Path(workspace)
output = workspace / "output"
private = workspace / "evidence"
output.mkdir()
private.mkdir()

def root(path, purpose):
    return {"path": str(path), "root_id_sha256": approvals.provision_root(str(path), purpose)}

identity = {
    "revision": "1" * 40, "tag_object": "2" * 40, "profiles": approvals.PROFILES,
    "build": {"commit": "1" * 40, "dirty": False, "result_class": "formal", "wheel_sha256": "3" * 64},
    "registrations": {
        name: {"commit": "4" * 40, "path": path, "sha256": "5" * 64}
        for name, path in approvals.REGISTRATION_PATHS.items()
    },
}
authorization = {"path": approvals.APPROVALS[stage][0], "commit": "6" * 40, "sha256": "7" * 64}
authority = SimpleNamespace(
    identity=identity, authorization=authorization, revision=identity["revision"],
    deployment_sha256="8" * 64,
    authorizations={"matrix": ({
        "historical_inputs_sha256": fit.MANIFEST_SHA256,
        "build_receipt": {},
        "fit_code_sha256": {},
        "comparison_code_sha256": {},
    }, {})},
    extra={"fit": {}, "comparison": {}, "historical_history": SimpleNamespace(history_sha256="9" * 64)},
)
deployment = {
    "output_root": root(output, "public_output"),
    "private_evidence_root": root(private, "private_evidence"), "input_roots": {},
}
marker = output / approvals.marker_name(stage, authorization["sha256"])
first = {
    "ordinary": ValueError("/private/first stage error"),
    "system-exit": SystemExit("/private/first stage exit"),
    "interrupt": KeyboardInterrupt("/private/first stage interrupt"),
}[first_kind]
cause = OSError("/private/source cause")
writer = env.write_private_evidence
if write_kind == "existing":
    (private / f"v03-{stage}-failure.json").write_bytes(b"previous evidence")

def fail(*args):
    assert marker.exists() is (phase == "after")
    raise first from cause

def write(evidence, stage, name, raw):
    with (workspace / "attempts.jsonl").open("ab") as stream:
        stream.write(raw)
    assert marker.is_file()
    if write_kind == "system-exit":
        raise SystemExit("/private/secondary exit")
    if write_kind == "interrupt":
        raise KeyboardInterrupt("/private/secondary interrupt")
    if write_kind == "io-error":
        raise OSError("/private/secondary I/O failure")
    return writer(evidence, stage, name, raw)

env._check_bootstrap = lambda *_: None
env.Authority = SimpleNamespace
env.read_authority = lambda *args, **kwargs: authority
env.load_deployment = lambda *_: deployment
env.ProducerRuntime = lambda *_: SimpleNamespace(
    paths=sys.path[:], require_build=lambda _: None,
    observe=fail if phase == "before" else lambda: {},
)
fit._read_bound_artifact = lambda *_: {}
fit._fit_prerequisites = lambda *_: None
fit._planned_sources = fail
fit.solve_families = fail
env.write_private_evidence = write
if phase == "cleanup":
    open_root = env.open_root

    def open_with_failing_close(ref, purpose):
        opened = open_root(ref, purpose)
        if purpose == "public_output":
            close = opened.close

            def close_and_fail():
                close()
                raise first

            opened.close = close_and_fail
        return opened

    def mark_only(stage, auth, deployment, root, evidence, runtime, *, on_started):
        approvals.reserve_marker(root, stage, auth.identity, auth.deployment_sha256, auth.authorization)
        on_started()

    env.open_root = open_with_failing_close
    fit.produce_stage = mark_only

run = env.run_producer

def verify_escape(*args):
    try:
        run(*args)
    except BaseException as error:
        diagnostic = {
            "escaped_type": type(error).__name__, "is_first": error is first,
            "cause_is_first": error.__cause__ is first, "first_cause_preserved": first.__cause__ is cause,
        }
        (workspace / "escaped.json").write_bytes(env.canonical_json(diagnostic))
        raise

env.run_producer = verify_escape
entry = checkout + "/validation/v03_fit_historical.py"
sys.argv = [entry, stage, "/fixture/deployment"]
runpy.run_path(entry, run_name="__main__")
"""


@pytest.mark.parametrize("stage", ("matrix", "fit"))
@pytest.mark.parametrize(
    ("phase", "first_kind", "write_kind", "status"),
    (
        ("before", "system-exit", "none", 1),
        ("before", "interrupt", "none", 130),
        ("after", "system-exit", "none", 1),
        ("after", "interrupt", "none", 130),
        ("after", "ordinary", "system-exit", 1),
        ("after", "interrupt", "system-exit", 130),
        ("after", "ordinary", "interrupt", 130),
        ("after", "system-exit", "interrupt", 130),
        ("after", "ordinary", "io-error", 1),
        ("after", "ordinary", "existing", 1),
        ("cleanup", "system-exit", "none", 1),
        ("cleanup", "interrupt", "none", 130),
    ),
)
def test_isolated_producer_keeps_first_failure_and_records_once(
    tmp_path, stage, phase, first_kind, write_kind, status
):
    import json

    checkout = Path(environment.__file__).resolve().parents[1]
    module_roots = [
        path
        for path in sys.path
        if Path(path).is_absolute()
        and ("site-packages" in Path(path).parts or "dist-packages" in Path(path).parts)
    ]
    process = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            _MARKED_FAILURE_PROBE,
            str(checkout),
            str(tmp_path),
            stage,
            phase,
            first_kind,
            write_kind,
            *module_roots,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert (process.returncode, process.stdout, process.stderr) == (
        status,
        "",
        _entry_failure(stage),
    )
    attempt = tmp_path / "attempts.jsonl"
    marked = phase != "before"
    assert attempt.exists() is marked
    assert len(list((tmp_path / "output").glob("*.started.json"))) == marked
    assert not (tmp_path / "output" / f"v03-{stage}-run.json").exists()
    published = tmp_path / "evidence" / f"v03-{stage}-failure.json"
    assert published.exists() is (marked and write_kind in ("none", "existing"))
    original_type = {
        "ordinary": "ValueError",
        "system-exit": "SystemExit",
        "interrupt": "KeyboardInterrupt",
    }[first_kind]
    if attempt.exists():
        (line,) = attempt.read_bytes().splitlines(keepends=True)
        record = json.loads(line)
        assert line == environment.canonical_json(record)
        assert record.keys() == {"stage", "public_reason", "exception"}
        assert record["stage"] == stage
        assert record["public_reason"] + "\n" == _entry_failure(stage)
        assert ("/private/source cause" in "".join(record["exception"])) == (phase != "cleanup")
        assert record["exception"][-1].startswith(original_type + ": /private/first stage")
        assert "secondary" not in "".join(record["exception"])
        if published.exists():
            assert published.read_bytes() == (
                b"previous evidence" if write_kind == "existing" else line
            )
    assert json.loads((tmp_path / "escaped.json").read_bytes()) == {
        "escaped_type": "KeyboardInterrupt" if write_kind == "interrupt" else original_type,
        "is_first": write_kind != "interrupt",
        "cause_is_first": write_kind == "interrupt",
        "first_cause_preserved": phase != "cleanup",
    }


_COLD_IMPORT_PROBE = """
import sys
from posix import read, write

module, ready, release, *command = sys.argv[1:]
assert module not in sys.modules

class HoldImport:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == module:
            write(int(ready), b"1")
            read(int(release), 1)

with open(command[0], "rb") as source:
    entry = compile(source.read(), command[0], "exec")
sys.meta_path.insert(0, HoldImport())
sys.argv = command
exec(entry, {"__name__": "__main__", "__file__": command[0]})
"""


@pytest.mark.parametrize("stage", ("matrix", "fit", "build-receipt", "observe-runtime"))
@pytest.mark.parametrize("module", ("os", "signal"))
def test_isolated_entry_interrupts_during_cold_import(tmp_path, stage, module):
    import random
    import select
    import signal
    import time

    validation = tmp_path / "validation"
    validation.mkdir()
    _stand_in_pre_authorization_modules(validation)
    entry = validation / "entry.py"
    entry.write_bytes(_entry_source(stage).read_bytes())
    (validation / "v03_fit_environment.py").write_text(
        "def run_producer(*args): pass\ndef run_provisioning(*args): pass\n"
    )
    command = _isolated_command(entry, stage, tmp_path)
    delays = random.Random(33)

    for attempt in range(16):
        ready_read, ready_write = os.pipe()
        release_read, release_write = os.pipe()
        try:
            with subprocess.Popen(
                [
                    *command[:4],
                    "-c",
                    _COLD_IMPORT_PROBE,
                    module,
                    str(ready_write),
                    str(release_read),
                    *command[4:],
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                pass_fds=(ready_write, release_read),
            ) as process:
                try:
                    assert select.select([ready_read], [], [], 5)[0]
                    assert os.read(ready_read, 1) == b"1"
                    if attempt == 0:
                        os.write(release_write, b"1")
                    else:
                        time.sleep(delays.uniform(0.0, 0.03))
                        process.send_signal(signal.SIGINT)
                    stdout, stderr = process.communicate(timeout=5)
                    assert (process.returncode, stdout, stderr) == (
                        0 if attempt == 0 else 130,
                        b"",
                        b"",
                    )
                finally:
                    if process.poll() is None:
                        process.kill()
        finally:
            for descriptor in (ready_read, ready_write, release_read, release_write):
                os.close(descriptor)


_CLOSE_STANDARD_DESCRIPTOR = """
import os
import sys

os.close(int(sys.argv[1]))
os.execv(sys.executable, [sys.executable, *sys.argv[2:]])
"""


_RUN_WITH_CLOSED_DESCRIPTOR = """
import os
import runpy
import sys

descriptor = int(sys.argv[1])
sys.argv = sys.argv[2:]

def close_before_main(frame, event, arg):
    if event == "call" and frame.f_code.co_name == "_main" and frame.f_globals.get("__name__") == "__main__":
        sys.setprofile(None)
        os.close(descriptor)

sys.setprofile(close_before_main)
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@pytest.mark.parametrize("stage", ("matrix", "fit", "build-receipt", "observe-runtime"))
@pytest.mark.parametrize("closed_fd", (0, 1), ids=("closed-stdin", "closed-stdout"))
@pytest.mark.parametrize("invalid_option", (True, False), ids=("usage", "runtime"))
def test_isolated_entry_keeps_fixed_stderr_with_a_closed_standard_descriptor(
    tmp_path, stage, closed_fd, invalid_option
):
    validation = tmp_path / "validation"
    validation.mkdir()
    _stand_in_pre_authorization_modules(validation)
    entry = validation / "entry.py"
    entry.write_bytes(_entry_source(stage).read_bytes())
    (validation / "v03_fit_environment.py").write_text(
        "def fail(*args):\n"
        "    raise ValueError('/private/runtime error')\n"
        "run_producer = run_provisioning = fail\n"
    )
    command = _isolated_command(entry, stage, tmp_path)
    if invalid_option:
        launcher = _CLOSE_STANDARD_DESCRIPTOR
        arguments = [*command[1:], "--invalid-option"]
    else:
        launcher = _RUN_WITH_CLOSED_DESCRIPTOR
        arguments = command[4:]
    process = subprocess.run(
        [*command[:4], "-c", launcher, str(closed_fd), *arguments],
        stdin=subprocess.DEVNULL,
        check=False,
        capture_output=True,
        text=True,
    )
    if invalid_option:
        message = (
            "Use the fixed historical producer stage and its deployment path\n"
            if stage in ("matrix", "fit")
            else "Use the fixed fitting environment command and its required operands\n"
        )
        assert (process.returncode, process.stdout, process.stderr) == (2, "", message)
    else:
        assert (process.returncode, process.stdout, process.stderr) == (
            1,
            "",
            _entry_failure(stage),
        )
