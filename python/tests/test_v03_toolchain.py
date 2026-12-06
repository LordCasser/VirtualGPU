"""Exercise audited wheel, import, environment and assembler bindings with local fixtures."""

import csv
import hashlib
import io
import stat
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo

import pytest

from validation.v03_ptxas import PtxasPin
from validation.v03_toolchain import (
    NativePin,
    WheelPin,
    _encoded,
    observe_ptxas,
    require_unchanged_toolchain,
    verify_environment,
    verify_imports,
    verify_startup,
    verify_toolchain,
)


@pytest.fixture
def wheel(tmp_path):
    files = {"triton/__init__.py": b"version = '3.9.0'\n", "triton/_C/native.so": b"fake ELF"}
    files["triton-3.9.0.dist-info/METADATA"] = b"Name: triton\nVersion: 3.9.0\n"
    record = "triton-3.9.0.dist-info/RECORD"
    rows = io.StringIO()
    writer = csv.writer(rows)
    writer.writerows(
        (name, f"sha256={_encoded(hashlib.sha256(raw).digest())}", len(raw))
        for name, raw in files.items()
    )
    writer.writerow((record, "", ""))
    files[record] = rows.getvalue().encode()
    root = tmp_path / "unpacked"
    source = tmp_path / "fixture.whl"
    with ZipFile(source, "w") as handle:
        for name, raw in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            entry = ZipInfo(name)
            entry.external_attr = (stat.S_IFREG | 0o644) << 16
            handle.writestr(entry, raw)
    return WheelPin(
        source,
        hashlib.sha256(source.read_bytes()).hexdigest(),
        root,
        "triton",
        "3.9.0",
        (("triton", "triton/__init__.py"), ("triton._C.native", "triton/_C/native.so")),
    )


@pytest.mark.parametrize("mutation", ["extra", "missing", "changed", "bytecode", "pth", "link"])
def test_reject_wheel_tree_mutation(tmp_path, wheel, mutation):
    assert len(wheel.verify()) == 4
    path = wheel.root / "triton/_C/native.so"
    if mutation == "missing":
        path.unlink()
    elif mutation == "changed":
        path.write_bytes(b"other bytes")
    elif mutation == "link":
        source = tmp_path / "private"
        source.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(source)
    else:
        name = {"extra": "extra.so", "bytecode": "__pycache__/foo.pyc", "pth": "external.pth"}[
            mutation
        ]
        extra = wheel.root / name
        extra.parent.mkdir(exist_ok=True)
        extra.write_bytes(b"extra content")
    with pytest.raises(ValueError, match="[Ww]heel"):
        wheel.verify()


def test_reject_path_shadow_and_unreviewed_environment(wheel, tmp_path):
    package = wheel.root / "triton"
    modules = {
        "triton": SimpleNamespace(__file__=str(package / "__init__.py"), __path__=[str(package)]),
        "triton._C.native": SimpleNamespace(__file__=str(package / "_C/native.so")),
    }
    paths = (str(wheel.root),)
    verify_imports((wheel,), modules, paths, paths)
    with pytest.raises(ValueError, match="import path"):
        verify_imports((wheel,), modules, (str(tmp_path), *paths), paths)
    modules["triton"].__file__ = str(tmp_path / "__init__.py")
    with pytest.raises(ValueError, match="import origin"):
        verify_imports((wheel,), modules, paths, paths)
    frozen = {"TRITON_BACKENDS_IN_TREE": "1", "CUDA_VISIBLE_DEVICES": ""}
    verify_environment(frozen, frozen)
    with pytest.raises(ValueError, match="environment"):
        verify_environment({**frozen, "PTXAS_OPTIONS": "-g"}, frozen)
    with pytest.raises(ValueError, match="unreviewed override"):
        verify_environment({"PYTHONPATH": str(tmp_path)}, {"PYTHONPATH": str(tmp_path)})


def test_reject_two_assemblers_and_detect_boundary_changes(tmp_path):
    tool = tmp_path / "ptxas"
    tool.write_bytes(b'#!/bin/sh\nprintf full\nprintf " version" >&2\n')
    tool.chmod(0o700)
    pin = PtxasPin(tool, hashlib.sha256(tool.read_bytes()).hexdigest(), b"full version", "sm_89")
    before = observe_ptxas(pin, tool, tool)
    with pytest.raises(ValueError, match="same frozen"):
        observe_ptxas(pin, tool, tmp_path / "different")
    with pytest.raises(ValueError, match="complete ptxas version"):
        observe_ptxas(replace(pin, version_output=b"short"), tool, tool)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(tool.read_bytes())
    replacement.chmod(0o700)
    replacement.replace(tool)
    after = observe_ptxas(pin, tool, tool)
    with pytest.raises(ValueError, match="identities changed"):
        require_unchanged_toolchain(before, after)


@pytest.mark.parametrize("mutation", ["missing-row", "wrong-size", "wrong-digest"])
def test_reject_inconsistent_wheel_record(wheel, tmp_path, mutation):
    source = tmp_path / "bad.whl"
    with ZipFile(wheel.archive) as original, ZipFile(source, "w") as changed:
        for member in original.infolist():
            raw = original.read(member)
            if member.filename.endswith("/RECORD"):
                lines = raw.splitlines(keepends=True)
                if mutation == "missing-row":
                    del lines[0]
                elif mutation == "wrong-size":
                    lines[0] = lines[0].rsplit(b",", 1)[0] + b",0\r\n"
                else:
                    lines[0] = lines[0].replace(b"sha256=", b"sha256=A")
                raw = b"".join(lines)
            changed.writestr(member, raw)
    pin = replace(wheel, archive=source, sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="RECORD"):
        pin.verify()


def test_dedicated_startup_checks_isolation_and_empty_cache(tmp_path):
    flags = SimpleNamespace(isolated=True, no_site=True, dont_write_bytecode=True)
    environment = {"TRITON_BACKENDS_IN_TREE": "1", "CUDA_VISIBLE_DEVICES": ""}
    for key in ("HOME", "TMPDIR", "TRITON_CACHE_DIR"):
        path = tmp_path / key
        path.mkdir(mode=0o700)
        environment[key] = str(path)
    paths = (str(tmp_path),)
    verify_startup(flags, environment, dict(environment), paths, paths)
    flags.no_site = False
    with pytest.raises(ValueError, match="dedicated Python"):
        verify_startup(flags, environment, dict(environment), paths, paths)
    flags.no_site = True
    (Path(environment["TRITON_CACHE_DIR"]) / "unreviewed").touch()
    with pytest.raises(ValueError, match="TRITON_CACHE_DIR"):
        verify_startup(flags, environment, dict(environment), paths, paths)


def test_reviewed_distribution_version_is_required(wheel):
    with pytest.raises(ValueError, match="audited identity"):
        replace(wheel, version="3.9.1").verify()


def test_native_boundary_check_detects_change(wheel, tmp_path):
    native = tmp_path / "library.so"
    native.write_bytes(b"original")
    pins = (NativePin(native, hashlib.sha256(native.read_bytes()).hexdigest()),)
    paths = (str(wheel.root),)
    modules = {
        name: SimpleNamespace(
            __file__=str(wheel.root / path), __path__=[str(wheel.root / "triton")]
        )
        for name, path in wheel.module_files
    }
    frozen = {"TRITON_BACKENDS_IN_TREE": "1", "CUDA_VISIBLE_DEVICES": ""}
    before = verify_toolchain((wheel,), modules, paths, paths, dict(frozen), frozen, (), pins)
    assert before == verify_toolchain(
        (wheel,), modules, paths, paths, dict(frozen), frozen, (), pins
    )
    native.write_bytes(b"modified")
    with pytest.raises(ValueError, match="Native toolchain file"):
        verify_toolchain((wheel,), modules, paths, paths, dict(frozen), frozen, (), pins)


SENTINEL = "private-sentinel"
STARTUP = {"isolated": True, "no_site": True, "dont_write_bytecode": True}
PUBLIC_ENVIRONMENT = {
    "CUDA_VISIBLE_DEVICES": "",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "TRITON_BACKENDS_IN_TREE": "1",
    "TZ": "UTC",
}
REVIEWED = ("validation/v03_forecast.py",)
IDENTITY = {
    "revision": "1" * 40,
    "tag_object": "2" * 40,
    "build": {"commit": "1" * 40, "dirty": False, "result_class": "formal"},
}


def _wheel(directory, distribution, version, files, *, wheel_tag="py3-none-any"):
    files = dict(files)
    files[f"{distribution}-{version}.dist-info/METADATA"] = (
        f"Name: {distribution}\nVersion: {version}\n".encode()
    )
    files[f"{distribution}-{version}.dist-info/WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: fixture\nRoot-Is-Purelib: true\nTag: {wheel_tag}\n".encode()
    )
    record = f"{distribution}-{version}.dist-info/RECORD"
    rows = io.StringIO()
    writer = csv.writer(rows)
    writer.writerows(
        (name, f"sha256={_encoded(hashlib.sha256(raw).digest())}", len(raw))
        for name, raw in files.items()
    )
    writer.writerow((record, "", ""))
    files[record] = rows.getvalue().encode()
    root = directory / f"{distribution}-unpacked"
    archive = directory / f"{distribution}.whl"
    with ZipFile(archive, "w") as handle:
        for name, raw in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            entry = ZipInfo(name)
            entry.external_attr = (stat.S_IFREG | 0o644) << 16
            handle.writestr(entry, raw)
    return archive, root


def _module(path, package=False):
    module = SimpleNamespace(__file__=str(path), __spec__=SimpleNamespace(origin=str(path)))
    if package:
        module.__path__ = [str(path.parent)]
    return module


@pytest.fixture
def bound_toolchain(tmp_path):
    """A complete synthetic expectation, private binding and matching process state."""
    import base64

    from validation.v03_artifacts import canonical_json

    tmp_path = tmp_path / SENTINEL
    tmp_path.mkdir()

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    layout = {
        "numpy": {"numpy/__init__.py": b"value = 1\n", "numpy/linalg.py": b"value = 2\n"},
        "triton": {"triton/__init__.py": b"value = 1\n"},
        "virtualgpu": {"virtualgpu/__init__.py": b"", "virtualgpu/_core.abi3.so": b"native"},
    }
    bound = {
        "numpy": [["numpy", "numpy/__init__.py"]],
        "triton": [["triton", "triton/__init__.py"]],
        "virtualgpu": [
            ["virtualgpu", "virtualgpu/__init__.py"],
            ["virtualgpu._core", "virtualgpu/_core.abi3.so"],
        ],
    }
    modules, expected, local, paths = {}, [], [], []
    for distribution, files in layout.items():
        archive, root = _wheel(tmp_path, distribution, "1.0", files)
        paths.append(str(root))
        for name in files:
            dotted = name.removesuffix(".py").removesuffix(".abi3.so").replace("/", ".")
            package = dotted.endswith(".__init__")
            modules[dotted.removesuffix(".__init__")] = _module(root / name, package)
        row = {
            "distribution": distribution,
            "archive": str(archive),
            "root": str(root),
            "modules": bound[distribution],
        }
        if distribution == "virtualgpu":
            core = {**row, "version": "1.0"}
        else:
            local.append(row)
            expected.append(
                {"distribution": distribution, "version": "1.0", "sha256": digest(archive)}
            )
    repository, library = tmp_path / "checkout", tmp_path / "lib"
    for path in (repository / REVIEWED[0], library / "json/__init__.py", library / "os.py"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    modules["validation.v03_forecast"] = _module(repository / REVIEWED[0])
    modules["json"] = _module(library / "json/__init__.py", True)
    modules["os"] = SimpleNamespace(
        __file__=str(library / "os.py"), __spec__=SimpleNamespace(origin="frozen")
    )
    modules["sys"] = SimpleNamespace(__spec__=SimpleNamespace(origin="built-in"))
    assemblers, selected, assembler_rows = [], {}, []
    for target, basename in (("sm_121", "ptxas-blackwell"), ("sm_89", "ptxas")):
        tool = tmp_path / target / basename
        tool.parent.mkdir()
        tool.write_bytes(f"#!/bin/sh\nprintf '{basename} {SENTINEL}'\n".encode())
        tool.chmod(0o700)
        output = f"{basename} {SENTINEL}".encode()
        assemblers.append(
            {
                "target": target,
                "basename": basename,
                "sha256": digest(tool),
                "version_output_sha256": hashlib.sha256(output).hexdigest(),
            }
        )
        assembler_rows.append(
            {
                "target": target,
                "path": str(tool),
                "version_output": base64.b64encode(output).decode(),
            }
        )
        selected[target] = (tool, tool)
    interpreter = tmp_path / "python"
    interpreter.write_bytes(b"interpreter")
    private = {}
    for key in ("HOME", "TMPDIR", "TRITON_CACHE_DIR"):
        (tmp_path / key).mkdir(mode=0o700)
        private[key] = str(tmp_path / key)
    private["PATH"] = str(tmp_path / "sm_89")
    expectation = {
        "status": "prediction_toolchain_expected",
        "core": {"dirty": False, "result_class": "formal"},
        "git": {"executable": "/usr/bin/git", "sha256": "a" * 64},
        "python": {"implementation": "cpython", "version": "3.12.3"},
        "startup_flags": dict(STARTUP),
        "wheels": expected,
        "assemblers": assemblers,
        "native_files": [{"role": "interpreter", "sha256": digest(interpreter)}],
        "environment": dict(PUBLIC_ENVIRONMENT),
    }
    binding = {
        "wheels": local,
        "core": core,
        "import_paths": paths,
        "repository": {"root": str(repository), "revision": IDENTITY["revision"]},
        "standard_library": {"roots": [str(library)]},
        "reviewed_sources": [
            {
                "module": "validation.v03_forecast",
                "path": REVIEWED[0],
                "sha256": digest(repository / REVIEWED[0]),
            }
        ],
        "assemblers": assembler_rows,
        "native_files": [{"role": "interpreter", "path": str(interpreter)}],
        "environment": private,
    }
    runtime = SimpleNamespace(
        flags=SimpleNamespace(isolated=1, no_site=1, dont_write_bytecode=1),
        environment={**PUBLIC_ENVIRONMENT, **private},
        import_paths=list(paths),
        modules=modules,
        implementation="cpython",
        version="3.12.3",
        executable=str(interpreter),
        standard_library=[str(library)],
        assemblers=selected,
    )
    return expectation, binding, runtime, canonical_json


def CHECKOUT(binding):
    return Path(binding["repository"]["root"])


def _loaded(bound_toolchain):
    from validation.v03_toolchain import load_expectation, load_private_binding

    expectation, binding, runtime, encode = bound_toolchain
    public = load_expectation(encode(expectation))
    return public, load_private_binding(encode(binding), public), runtime


def test_matching_toolchain_produces_a_receipt_without_private_values(bound_toolchain):
    from validation.v03_toolchain import (
        load_private_binding,
        observe_boundary,
        toolchain_receipt,
        verify_receipt,
    )

    expectation, binding, runtime, encode = bound_toolchain
    public_raw, private_raw = encode(expectation), encode(binding)
    deployment_sha = hashlib.sha256(private_raw).hexdigest()
    public, toolchain, _ = _loaded(bound_toolchain)
    assert load_private_binding(binding, public) == toolchain
    before = observe_boundary(public, toolchain, runtime)
    require_unchanged_toolchain(before, observe_boundary(public, toolchain, runtime))
    core = before[1]
    assert core == hashlib.sha256(Path(binding["core"]["archive"]).read_bytes()).hexdigest()
    receipt = toolchain_receipt(public_raw, deployment_sha, "3" * 64, IDENTITY, core)
    assert verify_receipt(receipt, public_raw, IDENTITY) == receipt
    assert (
        verify_receipt(
            receipt,
            public_raw,
            IDENTITY,
            expected_authorization_sha256="3" * 64,
            expected_deployment_sha256=deployment_sha,
            expected_core_wheel_sha256=core,
        )
        == receipt
    )
    published = encode(receipt).decode()
    assert SENTINEL not in published
    assert "private_binding_sha256" not in receipt
    assert receipt["deployment_sha256"] == deployment_sha
    flags = {**receipt["observed"]["startup_flags"], "no_site": 1}
    for change in (
        {"extra": "/private/path"},
        {"observed": {**receipt["observed"], "wheels": []}},
        {"observed": {**receipt["observed"], "startup_flags": flags}},
        {"build": {**IDENTITY["build"], "dirty": True}},
        {"build": {**IDENTITY["build"], "dirty": 0}},
        {"build": {**IDENTITY["build"], "path": "/private/build"}},
        {"build": "formal"},
        {"boundary_checks": {"before": "matched"}},
        {"core_wheel_sha256": "unknown"},
        {"deployment_sha256": "not-a-digest"},
        {"authorization_sha256": "/private/authorization"},
        {"expectation_sha256": "4" * 64},
    ):
        with pytest.raises(ValueError, match="Toolchain receipt"):
            verify_receipt({**receipt, **change}, public_raw, IDENTITY)
    for kw in (
        {"expected_authorization_sha256": "4" * 64},
        {"expected_deployment_sha256": "4" * 64},
        {"expected_core_wheel_sha256": "4" * 64},
    ):
        with pytest.raises(ValueError, match="Toolchain receipt"):
            verify_receipt(receipt, public_raw, IDENTITY, **kw)
    invalid = (
        {**IDENTITY, "tag_object": "/private/tag"},
        {**IDENTITY, "build": {**IDENTITY["build"], "dirty": 0}},
    )
    for identity in ({**IDENTITY, "tag_object": "5" * 40}, *invalid):
        with pytest.raises(ValueError, match="Toolchain receipt"):
            verify_receipt(receipt, public_raw, identity)
    for identity in invalid:
        with pytest.raises(ValueError, match="Toolchain receipt"):
            toolchain_receipt(public_raw, deployment_sha, "3" * 64, identity, core)
    with pytest.raises(ValueError, match="Toolchain receipt"):
        toolchain_receipt(public_raw, deployment_sha, "/private/authorization", IDENTITY, core)
    with pytest.raises(ValueError, match="Toolchain receipt"):
        toolchain_receipt(public_raw, "/private/deployment", "3" * 64, IDENTITY, core)


@pytest.mark.parametrize(
    "change",
    (
        "unknown-field",
        "status",
        "time-zone",
        "locale",
        "visible-device",
        "startup-off",
        "startup-integer",
        "startup-extra",
        "implementation",
        "python-version-text",
        "unsorted-wheels",
        "duplicate-wheel",
        "short-digest",
        "uppercase-digest",
        "missing-target",
        "role-unregistered",
        "role-path",
        "role-control",
        "distribution-path",
        "distribution-control",
        "version-path",
        "version-text",
        "path-field",
        "integer-version",
    ),
)
def test_expectation_with_unreviewed_content_is_rejected(bound_toolchain, change):
    from validation.v03_toolchain import load_expectation

    expectation, _, _, encode = bound_toolchain
    environment, flags = expectation["environment"], expectation["startup_flags"]
    wheel, native = expectation["wheels"][0], expectation["native_files"][0]
    if change == "unknown-field":
        expectation["hostname"] = "fixture"
    if change == "status":
        expectation["status"] = "fixture"
    if change == "time-zone":
        environment["TZ"] = "Local/Zone"
    if change == "locale":
        environment["LANG"] = "C"
    if change == "visible-device":
        environment["CUDA_VISIBLE_DEVICES"] = "0"
    if change == "startup-off":
        flags["no_site"] = False
    if change == "startup-integer":
        flags["isolated"] = 1
    if change == "startup-extra":
        flags["safe_path"] = True
    if change == "implementation":
        expectation["python"]["implementation"] = "/opt/private/python"
    if change == "python-version-text":
        expectation["python"]["version"] = "3.12.3 (main)"
    if change == "unsorted-wheels":
        expectation["wheels"].reverse()
    if change == "duplicate-wheel":
        expectation["wheels"].append(expectation["wheels"][-1])
    if change == "short-digest":
        wheel["sha256"] = "abc"
    if change == "uppercase-digest":
        wheel["sha256"] = wheel["sha256"].upper().replace("0", "A")
    if change == "missing-target":
        expectation["assemblers"].pop()
    if change == "role-unregistered":
        native["role"] = "loader"
    if change == "role-path":
        expectation["native_files"].insert(0, {**native, "role": "/private/lib/libm.so.6"})
    if change == "role-control":
        native["role"] = "interpreter\n"
    if change == "distribution-path":
        wheel["distribution"] = "/private/wheels/numpy"
    if change == "distribution-control":
        wheel["distribution"] = "num\x1bpy"
    if change == "version-path":
        wheel["version"] = "1.0/../private"
    if change == "version-text":
        wheel["version"] = "built on a private host"
    if change == "path-field":
        wheel["archive"] = "/private/wheel"
    if change == "integer-version":
        wheel["version"] = 1
    with pytest.raises(ValueError, match="expectation|Wheels|Assemblers|Native") as caught:
        load_expectation(encode(expectation))
    assert "/private" not in str(caught.value)


@pytest.mark.parametrize(
    "raw",
    (b"", b"[]", b'{"status": 1, "status": 2}', b'{"status": NaN}', b'{"status": 1e999}'),
)
def test_expectation_requires_strict_json(raw):
    from validation.v03_toolchain import load_expectation

    with pytest.raises(ValueError):
        load_expectation(raw)


@pytest.mark.parametrize(
    "change",
    (
        "extra-nonce",
        "extra-wheel",
        "role",
        "version-output",
        "environment",
        "modules-short",
        "modules-duplicate",
        "modules-unsorted",
        "module-name",
        "core-field",
        "core-without-native",
        "core-modules-empty",
        "import-path-empty",
        "import-path-duplicate",
        "import-path-relative",
        "import-paths-none",
        "library-list-legacy",
        "library-empty",
        "library-relative",
        "repository-bad-rev",
        "reviewed-sources-empty",
        "reviewed-sources-unsorted",
        "reviewed-sources-main",
        "space-in-archive",
        "quote-in-root",
        "comma-in-assembler",
        "unicode-in-native",
        "dot-segment-in-import-path",
        "double-slash-in-library",
        "trailing-slash-in-home",
        "colon-in-cache",
        "relative-entry-in-path-list",
    ),
)
def test_private_binding_must_cover_exactly_the_expectation(bound_toolchain, change):
    from validation.v03_toolchain import load_expectation, load_private_binding

    expectation, binding, _, encode = bound_toolchain
    wheel, core, paths = binding["wheels"][0], binding["core"], binding["import_paths"]
    if change == "extra-nonce":
        binding["nonce"] = "ab" * 16
    if change == "extra-wheel":
        binding["wheels"].append({**wheel, "distribution": "zzz"})
    if change == "role":
        binding["native_files"][0]["role"] = "loader"
    if change == "version-output":
        binding["assemblers"][0]["version_output"] = "b3RoZXI="
    if change == "environment":
        binding["environment"]["LD_PRELOAD"] = "/private/library.so"
    if change == "modules-short":
        wheel["modules"] = [["numpy"]]
    if change == "modules-duplicate":
        wheel["modules"] = wheel["modules"] * 2
    if change == "modules-unsorted":
        core["modules"] = list(reversed(core["modules"]))
    if change == "module-name":
        wheel["modules"] = [["/private/numpy", "numpy/__init__.py"]]
    if change == "core-field":
        del core["version"]
    if change == "core-without-native":
        core["modules"] = core["modules"][:1]
    if change == "core-modules-empty":
        core["modules"] = []
    if change == "import-path-empty":
        paths.append("")
    if change == "import-path-duplicate":
        paths.append(paths[0])
    if change == "import-path-relative":
        paths[0] = "relative/root"
    if change == "import-paths-none":
        paths.clear()
    if change == "library-list-legacy":
        binding["standard_library"] = list(binding["standard_library"]["roots"])
    if change == "library-empty":
        binding["standard_library"] = {"roots": []}
    if change == "library-relative":
        binding["standard_library"] = {"roots": ["lib"]}
    if change == "repository-bad-rev":
        binding["repository"]["revision"] = "not-a-commit"
    if change == "reviewed-sources-empty":
        binding["reviewed_sources"] = []
    if change == "reviewed-sources-unsorted":
        entry = binding["reviewed_sources"][0]
        binding["reviewed_sources"] = [
            {**entry, "module": "validation.z_mod"},
            {**entry, "module": "validation.a_mod"},
        ]
    if change == "reviewed-sources-main":
        binding["reviewed_sources"][0]["module"] = "__main__"
    if change == "space-in-archive":
        wheel["archive"] = "/srv/my wheels/numpy.whl"
    if change == "quote-in-root":
        core["root"] = "/srv/it's/unpacked"
    if change == "comma-in-assembler":
        binding["assemblers"][0]["path"] = "/srv/a,b/ptxas-blackwell"
    if change == "unicode-in-native":
        binding["native_files"][0]["path"] = "/srv/pyth\u00f6n"
    if change == "dot-segment-in-import-path":
        paths[0] = "/srv/a/../b"
    if change == "double-slash-in-library":
        binding["standard_library"] = {"roots": ["/usr//lib"]}
    if change == "trailing-slash-in-home":
        binding["environment"]["HOME"] = "/srv/home/"
    if change == "colon-in-cache":
        binding["environment"]["TRITON_CACHE_DIR"] = "/srv/cache:other"
    if change == "relative-entry-in-path-list":
        binding["environment"]["PATH"] = "/usr/bin:bin"
    with pytest.raises(ValueError, match="Private toolchain binding") as caught:
        load_private_binding(encode(binding), load_expectation(encode(expectation)))
    assert "/private" not in str(caught.value) and SENTINEL not in str(caught.value)


@pytest.mark.parametrize(
    ("change", "rule"),
    (
        ("flags", "interpreter"),
        ("flag-two", "interpreter"),
        ("version", "interpreter"),
        ("executable", "interpreter"),
        ("standard-library-elsewhere", "interpreter"),
        ("standard-library-extra", "interpreter"),
        ("environment", "environment"),
        ("wheel-archive", "wheels"),
        ("wheel-missing", "wheels"),
        ("core-extra-file", "wheels"),
        ("import-path-added", "wheel-modules"),
        ("import-path-repeated", "wheel-modules"),
        ("bound-module-elsewhere", "wheel-modules"),
        ("bound-module-not-loaded", "wheel-modules"),
        ("core-not-loaded", "wheel-modules"),
        ("module-outside", "loaded-modules"),
        ("module-unreviewed-source", "loaded-modules"),
        ("module-site-packages", "loaded-modules"),
        ("module-symlink", "loaded-modules"),
        ("module-relative", "loaded-modules"),
        ("module-namespace", "loaded-modules"),
        ("module-without-origin", "loaded-modules"),
        ("module-not-in-wheel", "wheel-modules"),
        ("assembler-selected", "assemblers"),
        ("assembler-output", "assemblers"),
        ("native-changed", "native-files"),
    ),
)
def test_process_that_differs_from_the_expectation_is_rejected(bound_toolchain, change, rule):
    from validation.v03_toolchain import ToolchainMismatch, observe_boundary

    _, binding, _, _ = bound_toolchain
    public, toolchain, runtime = _loaded(bound_toolchain)
    root = CHECKOUT(binding).parent
    library = Path(binding["standard_library"]["roots"][0])
    modules = runtime.modules
    if change == "flags":
        runtime.flags.no_site = 0
    if change == "flag-two":
        runtime.flags.isolated = 2
    if change == "version":
        runtime.version = "3.12.9"
    if change == "executable":
        runtime.executable = str(root / "other-python")
    if change == "standard-library-elsewhere":
        runtime.standard_library = [str(root / "other-lib")]
    if change == "standard-library-extra":
        runtime.standard_library.append(str(root / "lib-dynload"))
    if change == "environment":
        runtime.environment["PTXAS_OPTIONS"] = "-g"
    if change == "wheel-archive":
        Path(binding["wheels"][0]["archive"]).write_bytes(b"replaced")
    if change == "wheel-missing":
        Path(binding["wheels"][0]["archive"]).unlink()
    if change == "core-extra-file":
        (Path(binding["core"]["root"]) / "virtualgpu/extra.py").write_bytes(b"unreviewed")
    if change == "import-path-added":
        runtime.import_paths.insert(0, str(root))
    if change == "import-path-repeated":
        runtime.import_paths.append(runtime.import_paths[0])
    if change == "bound-module-elsewhere":
        (root / "numpy").mkdir()
        (root / "numpy/__init__.py").write_bytes(b"")
        modules["numpy"] = _module(root / "numpy/__init__.py", True)
    if change == "bound-module-not-loaded":
        del modules["triton"]
    if change == "core-not-loaded":
        del modules["virtualgpu._core"]
    if change == "module-outside":
        (root / "helper.py").write_bytes(b"")
        modules["helper"] = _module(root / "helper.py")
    if change == "module-unreviewed-source":
        path = CHECKOUT(binding) / "validation/unreviewed.py"
        path.write_bytes(b"")
        modules["validation.unreviewed"] = _module(path)
    if change == "module-site-packages":
        path = library / "site-packages/extra/__init__.py"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"")
        modules["extra"] = _module(path, True)
    if change == "module-symlink":
        (library / "alias.py").symlink_to(library / "os.py")
        modules["alias"] = _module(library / "alias.py")
    if change == "module-relative":
        modules["relative"] = SimpleNamespace(__file__="os.py", __spec__=None)
    if change == "module-namespace":
        modules["space"] = SimpleNamespace(
            __path__=[str(library)], __spec__=SimpleNamespace(origin=None)
        )
    if change == "module-without-origin":
        modules["unknown"] = SimpleNamespace()
    if change == "module-not-in-wheel":
        path = Path(binding["wheels"][0]["root"]) / "numpy/linalg.py"
        modules["numpy.other"] = _module(path.with_name("missing.py"))
    if change == "assembler-selected":
        runtime.assemblers["sm_89"] = (root / "elsewhere", root / "elsewhere")
    if change == "assembler-output":
        tool = Path(binding["assemblers"][0]["path"])
        tool.write_bytes(tool.read_bytes())
        tool.write_bytes(b"#!/bin/sh\nprintf 'raw tool output'\n")
    if change == "native-changed":
        Path(binding["native_files"][0]["path"]).write_bytes(b"other interpreter")
    with pytest.raises(ToolchainMismatch) as caught:
        observe_boundary(public, toolchain, runtime)
    assert str(caught.value) == f"Prediction toolchain check failed: {rule}"
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert caught.value.detail is not None


def test_empty_module_binding_cannot_hide_a_package_loaded_elsewhere(bound_toolchain):
    """An earlier binding with no modules let a loaded package come from any directory."""
    from validation.v03_toolchain import (
        ToolchainMismatch,
        load_expectation,
        load_private_binding,
        observe_boundary,
    )

    expectation, binding, runtime, encode = bound_toolchain
    public = load_expectation(encode(expectation))
    # Core wheel MUST still declare registered modules; third-party wheel with importable Python
    # modules declaring modules=[] is accepted syntactically by load_private_binding (DECISIONS-43)
    # and rejected at wheel verification before any import.
    unbound_core = {**binding, "core": {**binding["core"], "modules": []}}
    with pytest.raises(ValueError, match="registered module files"):
        load_private_binding(encode(unbound_core), public)
    unbound = {**binding, "wheels": [{**wheel, "modules": []} for wheel in binding["wheels"]]}
    unbound_tc = load_private_binding(encode(unbound), public)
    with pytest.raises(ToolchainMismatch, match="wheels") as exc_info:
        observe_boundary(public, unbound_tc, runtime)
    assert "importable Python module" in str(exc_info.value.detail)
    _, toolchain, _ = _loaded(bound_toolchain)
    outside = CHECKOUT(binding).parent / "outside/triton/__init__.py"
    outside.parent.mkdir(parents=True)
    outside.write_bytes(b"")
    runtime.modules["triton.runtime"] = _module(outside)
    with pytest.raises(ToolchainMismatch, match="wheel-modules"):
        observe_boundary(public, toolchain, runtime)


@pytest.mark.parametrize("target", ("wheel-member", "wheel-archive", "assembler", "native"))
def test_same_bytes_in_a_replaced_file_change_the_boundary_identity(bound_toolchain, target):
    from validation.v03_toolchain import observe_boundary

    _, binding, _, _ = bound_toolchain
    public, toolchain, runtime = _loaded(bound_toolchain)
    before = observe_boundary(public, toolchain, runtime)
    path = {
        "wheel-member": Path(binding["wheels"][0]["root"]) / "numpy/linalg.py",
        "wheel-archive": Path(binding["core"]["archive"]),
        "assembler": Path(binding["assemblers"][1]["path"]),
        "native": Path(binding["native_files"][0]["path"]),
    }[target]
    copy = path.with_name(path.name + ".copy")
    copy.write_bytes(path.read_bytes())
    copy.chmod(path.stat().st_mode)
    copy.replace(path)
    after = observe_boundary(public, toolchain, runtime)
    with pytest.raises(ValueError, match="identities changed"):
        require_unchanged_toolchain(before, after)


@pytest.mark.parametrize("record", ("expectation", "binding"))
@pytest.mark.parametrize("encoding", ("bom", "utf-16", "utf-16-le", "utf-32-be", "surrogate"))
def test_toolchain_records_must_be_strict_utf8(bound_toolchain, record, encoding):
    from validation.v03_toolchain import load_expectation, load_private_binding

    expectation, binding, _, encode = bound_toolchain
    public = load_expectation(encode(expectation))
    load_private_binding(encode(binding), public)
    raw = encode(expectation if record == "expectation" else binding)
    if encoding == "bom":
        raw = b"\xef\xbb\xbf" + raw
    elif encoding == "surrogate":
        raw = raw.replace(b'"status"', b'"st\xed\xa0\x80"').replace(
            b'"wheels"', b'"wh\xed\xa0\x80"'
        )
    else:
        raw = raw.decode().encode(encoding)
    with pytest.raises(ValueError, match="Invalid JSON|UTF-8|canonical"):
        if record == "expectation":
            load_expectation(raw)
        else:
            load_private_binding(raw, public)


PATH_FIELDS = (
    "wheel-archive",
    "wheel-root",
    "core-archive",
    "core-root",
    "import-path",
    "repository-root",
    "assembler",
    "native",
    "HOME",
    "TMPDIR",
    "TRITON_CACHE_DIR",
    "PATH-first",
    "PATH-last",
    "standard-library",
)
BAD_SPELLINGS = {
    "double-slash": "/fixture//payload",
    "leading-double-slash": "//fixture/payload",
    "dot-level": "/fixture/./payload",
    "parent-level": "/fixture/../payload",
    "trailing-slash": "/fixture/payload/",
    "trailing-dot-level": "/fixture/payload/.",
    "root-only": "/",
    "relative": "fixture/payload",
    "empty": "",
    "space": "/fixture/pay load",
    "non-ascii": "/fixture/paýload",
    "control": "/fixture/pay\x1fload",
    "newline": "/fixture/payload\n",
    "comma": "/fixture/pay,load",
    "colon": "/fixture/pay:load",
    "quote": "/fixture/pay'load",
    "backslash": "/fixture/pay\\load",
    "leading-plus": "/fixture/+payload",
    "leading-hyphen": "/fixture/-payload",
    "leading-hyphen-first-level": "/-fixture/payload",
}
GOOD_SPELLINGS = ("/fixture/payload", "/fixture/.cache/pay_load", "/f/a+b/c-d/e.f", "/0/1.2-3+4")


def _set_path(binding, field, value):
    if field.startswith("wheel-"):
        binding["wheels"][0][field.removeprefix("wheel-")] = value
    elif field.startswith("core-"):
        binding["core"][field.removeprefix("core-")] = value
    elif field == "import-path":
        binding["import_paths"][1] = value
    elif field == "repository-root":
        binding["repository"]["root"] = value
    elif field == "assembler":
        binding["assemblers"][0]["path"] = value
    elif field == "native":
        binding["native_files"][0]["path"] = value
    elif field == "PATH-first":
        binding["environment"]["PATH"] = f"{value}:/usr/bin"
    elif field == "PATH-last":
        binding["environment"]["PATH"] = f"/usr/bin:{value}"
    elif field == "standard-library":
        binding["standard_library"] = {"roots": [value]}
    else:
        binding["environment"][field] = value


@pytest.mark.parametrize("field", PATH_FIELDS)
@pytest.mark.parametrize("spelling", sorted(BAD_SPELLINGS))
def test_every_bound_path_is_checked_as_written(bound_toolchain, field, spelling):
    from validation.v03_toolchain import load_expectation, load_private_binding

    expectation, binding, _, encode = bound_toolchain
    value = BAD_SPELLINGS[spelling]
    if field.startswith("PATH-") and spelling == "colon":
        value = "/fixture/payload::/other"
    _set_path(binding, field, value)
    with pytest.raises(ValueError, match="Private toolchain binding") as caught:
        load_private_binding(encode(binding), load_expectation(encode(expectation)))
    assert "fixture" not in str(caught.value) and "payload" not in str(caught.value)


@pytest.mark.parametrize("field", PATH_FIELDS)
@pytest.mark.parametrize("value", GOOD_SPELLINGS)
def test_every_bound_path_accepts_the_registered_characters(bound_toolchain, field, value):
    from validation.v03_toolchain import load_expectation, load_private_binding

    expectation, binding, _, encode = bound_toolchain
    _set_path(binding, field, value)
    toolchain = load_private_binding(encode(binding), load_expectation(encode(expectation)))
    assert toolchain.environment["PATH"].split(":")[0]


@pytest.mark.parametrize(
    "value",
    (
        "/usr/lib/site-packages",
        "/opt/dist-packages/python3",
        "/site-packages",
        "/usr/lib/python3.12/site-packages",
    ),
)
def test_a_package_directory_cannot_be_bound_as_the_standard_library(bound_toolchain, value):
    from validation.v03_toolchain import load_expectation, load_private_binding

    expectation, binding, _, encode = bound_toolchain
    binding["standard_library"] = {"roots": [value]}
    with pytest.raises(ValueError, match="Private toolchain binding"):
        load_private_binding(encode(binding), load_expectation(encode(expectation)))


@pytest.mark.parametrize(
    "change",
    (
        "duplicate",
        "dot-level",
        "double-slash",
        "trailing-slash",
        "missing-directory",
        "extra-directory",
        "wrong-order",
        "not-a-list",
        "not-text",
        "absent-on-disk",
        "regular-file",
        "symlink-root",
        "symlink-ancestor",
        "replaced-by-symlink",
    ),
)
def test_standard_library_directories_are_compared_as_written(bound_toolchain, change):
    from validation.v03_toolchain import (
        ToolchainMismatch,
        load_expectation,
        load_private_binding,
        observe_boundary,
    )

    expectation, binding, runtime, encode = bound_toolchain
    public = load_expectation(encode(expectation))
    library = Path(binding["standard_library"]["roots"][0])
    second = library.parent / "lib-dynload"
    second.mkdir()
    binding["standard_library"] = {"roots": [str(library), str(second)]}
    runtime.standard_library = [str(library), str(second)]
    if change in ("symlink-root", "symlink-ancestor"):
        real = library.parent / "real"
        (real / "nested").mkdir(parents=True)
        link = library.parent / "link"
        link.symlink_to(real / "nested" if change == "symlink-root" else real)
        bound = str(link) if change == "symlink-root" else str(link / "nested")
        binding["standard_library"] = {"roots": [str(library), bound]}
        runtime.standard_library = [str(library), bound]
    toolchain = load_private_binding(encode(binding), public)
    if change not in ("symlink-root", "symlink-ancestor"):
        observe_boundary(public, toolchain, runtime)
    observed = runtime.standard_library
    if change == "duplicate":
        observed.append(observed[0])
    if change == "dot-level":
        observed[1] = str(library.parent / "." / "lib-dynload").replace(
            "/lib-dynload", "/./lib-dynload"
        )
    if change == "double-slash":
        observed[1] = str(second).replace("/lib-dynload", "//lib-dynload")
    if change == "trailing-slash":
        observed[1] += "/"
    if change == "missing-directory":
        observed.pop()
    if change == "extra-directory":
        (library.parent / "other").mkdir()
        observed.append(str(library.parent / "other"))
    if change == "wrong-order":
        observed.reverse()
    if change == "not-a-list":
        runtime.standard_library = tuple(observed)
    if change == "not-text":
        observed[1] = second
    if change == "absent-on-disk":
        second.rmdir()
    if change == "regular-file":
        second.rmdir()
        second.write_bytes(b"")
    if change == "replaced-by-symlink":
        second.rmdir()
        (library.parent / "moved").mkdir()
        second.symlink_to(library.parent / "moved")
    with pytest.raises(ToolchainMismatch, match="interpreter") as caught:
        observe_boundary(public, toolchain, runtime)
    assert SENTINEL not in str(caught.value)


def test_expectation_schema_v10_core_git_canonical_and_pep508_503_names(bound_toolchain):
    import copy
    import json

    from validation.v03_toolchain import load_expectation

    expectation, _, _, encode = bound_toolchain
    # Positive: numpy is allowed in forecast wheels, canonical bytes pass.
    parsed = load_expectation(encode(expectation))
    assert any(row["distribution"] == "numpy" for row in parsed["wheels"])

    # Non-canonical JSON (extra whitespace / missing newline / unsorted keys) rejected.
    non_canonical = json.dumps(expectation, indent=2).encode()
    with pytest.raises(ValueError):
        load_expectation(non_canonical)
    with pytest.raises(ValueError):
        load_expectation(encode(expectation).rstrip(b"\n"))

    # Invalid core and git pins rejected.
    bad_mutations = [
        lambda e: e.pop("core"),
        lambda e: e["core"].update({"dirty": True}),
        lambda e: e["core"].update({"dirty": 0}),
        lambda e: e["core"].update({"result_class": "dev"}),
        lambda e: e["core"].update({"extra": 1}),
        lambda e: e.pop("git"),
        lambda e: e["git"].update({"executable": "/usr/local/bin/git"}),
        lambda e: e["git"].update({"sha256": "bad"}),
        lambda e: e["git"].update({"extra": 1}),
    ]
    for mutate in bad_mutations:
        case = copy.deepcopy(expectation)
        mutate(case)
        with pytest.raises(ValueError, match="Toolchain expectation"):
            load_expectation(encode(case))

    # Invalid PEP 508 distribution names rejected.
    for bad_name in ("-bad", "bad-", "bad name", "bad/name", ""):
        case = copy.deepcopy(expectation)
        case["wheels"][0]["distribution"] = bad_name
        case["wheels"].sort(key=lambda r: r["distribution"])
        with pytest.raises(ValueError):
            load_expectation(encode(case))

    # PEP 503 normalized duplicates rejected.
    dup_case = copy.deepcopy(expectation)
    dup_case["wheels"] = [
        {"distribution": "Foo-Bar", "version": "1.0", "sha256": "b" * 64},
        {"distribution": "foo_bar", "version": "1.0", "sha256": "c" * 64},
    ]
    with pytest.raises(ValueError, match="invalid distribution name"):
        load_expectation(encode(dup_case))

    # Positive: 65-character valid PEP 508 distribution name accepted (DECISIONS-35 item 1).
    long_name = "a" * 65
    long_case = copy.deepcopy(expectation)
    long_case["wheels"].append({"distribution": long_name, "version": "1.0", "sha256": "e" * 64})
    long_case["wheels"].sort(key=lambda r: r["distribution"])
    assert any(
        row["distribution"] == long_name for row in load_expectation(encode(long_case))["wheels"]
    )

    # Reserved virtualgpu (in any PEP 503 spelling) is rejected in third-party wheels.
    for bad_vgpu in ("virtualgpu", "VirtualGPU", "VIRTUALGPU"):
        case = copy.deepcopy(expectation)
        case["wheels"].append({"distribution": bad_vgpu, "version": "1.0", "sha256": "d" * 64})
        case["wheels"].sort(key=lambda r: r["distribution"])
        with pytest.raises(ValueError, match="invalid distribution name"):
            load_expectation(encode(case))


def test_private_binding_decisions29c_disjointness_and_decisions32_package_dirs(bound_toolchain):
    import copy
    import sys

    from validation.v03_toolchain import load_expectation, load_private_binding

    expectation, binding, _, encode = bound_toolchain
    public = load_expectation(encode(expectation))

    # DECISIONS-29C positive: shared prefix that is NOT component containment must be accepted.
    prefix_ok = copy.deepcopy(binding)
    prefix_ok["core"]["root"] = "/srv/w"
    prefix_ok["core"]["archive"] = "/srv/w.whl"
    prefix_ok["wheels"][0]["root"] = "/srv/w2"
    prefix_ok["wheels"][0]["archive"] = "/srv/w2.whl"
    prefix_ok["wheels"][1]["root"] = "/srv/w3"
    prefix_ok["wheels"][1]["archive"] = "/srv/w3.whl"
    prefix_ok["import_paths"] = ["/srv/w", "/srv/w2", "/srv/w3"]
    load_private_binding(prefix_ok, public)

    # DECISIONS-29C negative cases must reject with ZERO wheel file opens.
    bad_29c = []
    # Duplicate archive path (third-party == core)
    c1 = copy.deepcopy(binding)
    c1["wheels"][0]["archive"] = c1["core"]["archive"]
    bad_29c.append(c1)
    # Equal wheel roots
    c2 = copy.deepcopy(binding)
    c2["wheels"][0]["root"] = c2["core"]["root"]
    bad_29c.append(c2)
    # Nested wheel root (third-party inside core)
    c3 = copy.deepcopy(binding)
    c3["wheels"][0]["root"] = c3["core"]["root"] + "/nested"
    bad_29c.append(c3)
    # Archive inside a wheel root
    c4 = copy.deepcopy(binding)
    c4["wheels"][0]["archive"] = c4["core"]["root"] + "/numpy.whl"
    bad_29c.append(c4)
    # Core archive inside third-party root
    c5 = copy.deepcopy(binding)
    c5["core"]["archive"] = c5["wheels"][1]["root"] + "/virtualgpu.whl"
    bad_29c.append(c5)

    opened_wheels = []

    def _audit(event, args):
        if event == "open" and args and isinstance(args[0], (str, Path)):
            if str(args[0]).endswith(".whl"):
                opened_wheels.append(str(args[0]))

    sys.addaudithook(_audit)
    for bad in bad_29c:
        opened_wheels.clear()
        with pytest.raises(ValueError, match="Private toolchain binding"):
            load_private_binding(bad, public)
        assert opened_wheels == []

    # DECISIONS-32 item 1: approved wheel roots may contain site-packages/dist-packages.
    sp_ok = copy.deepcopy(binding)
    sp_root = "/opt/venv/lib/python3.12/site-packages"
    dp_root = "/opt/venv/lib/python3.12/dist-packages"
    sp_ok["wheels"][0]["root"] = sp_root
    sp_ok["wheels"][1]["root"] = dp_root
    sp_ok["import_paths"] = [sp_root, dp_root, sp_ok["core"]["root"]]
    load_private_binding(sp_ok, public)

    # DECISIONS-32 item 1 negative: non-wheel import_path containing site-packages is refused.
    sp_bad = copy.deepcopy(binding)
    sp_bad["import_paths"].append("/usr/lib/python3/dist-packages")
    with pytest.raises(ValueError, match="non-wheel import_path"):
        load_private_binding(sp_bad, public)

    # expected_checkout / expected_revision checks.
    load_private_binding(
        binding,
        public,
        expected_checkout=binding["repository"]["root"],
        expected_revision=binding["repository"]["revision"],
    )
    with pytest.raises(ValueError, match="repository root differs"):
        load_private_binding(binding, public, expected_checkout="/other/checkout")
    with pytest.raises(ValueError, match="repository revision differs"):
        load_private_binding(binding, public, expected_revision="f" * 40)


def test_observe_boundary_x86_64_gate_audit_hook_zero_wheel_opens(bound_toolchain, monkeypatch):
    import platform
    import sys

    from validation.v03_toolchain import (
        ToolchainMismatch,
        observe_boundary,
        verify_wheel_interpreter_tag,
    )

    public, toolchain, runtime = _loaded(bound_toolchain)
    opened_wheels = []

    def _audit(event, args):
        if event == "open" and args and isinstance(args[0], (str, Path)):
            if str(args[0]).endswith(".whl"):
                opened_wheels.append(str(args[0]))

    sys.addaudithook(_audit)

    # Simulated 32-bit CPython userspace on 64-bit x86_64 kernel: zero wheel opens.
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(sys, "maxsize", 2**31 - 1)
    opened_wheels.clear()
    with pytest.raises(ToolchainMismatch, match="interpreter"):
        observe_boundary(public, toolchain, runtime)
    assert opened_wheels == []
    with pytest.raises(ValueError, match="64-bit x86_64 Linux interpreter"):
        verify_wheel_interpreter_tag(str(toolchain.wheels[0].archive))
    assert opened_wheels == []

    # Simulated aarch64 64-bit host: zero wheel opens.
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(sys, "maxsize", 2**63 - 1)
    opened_wheels.clear()
    with pytest.raises(ToolchainMismatch, match="interpreter"):
        observe_boundary(public, toolchain, runtime)
    assert opened_wheels == []


def test_observe_boundary_wheel_tags_forbidden_members_core_sha_and_tag_blobs(
    bound_toolchain, tmp_path
):
    from validation.v03_toolchain import (
        ToolchainMismatch,
        load_expectation,
        load_private_binding,
        observe_boundary,
    )

    expectation, binding, runtime, encode = bound_toolchain
    public, toolchain, _ = _loaded(bound_toolchain)

    # Positive: expected_core_wheel_sha256 + tag_blobs match.
    core_sha = hashlib.sha256(Path(binding["core"]["archive"]).read_bytes()).hexdigest()
    checkout = Path(binding["repository"]["root"])
    tag_blobs = {
        "python/virtualgpu/__init__.py": b"",
        REVIEWED[0]: (checkout / REVIEWED[0]).read_bytes(),
    }
    observe_boundary(
        public,
        toolchain,
        runtime,
        expected_core_wheel_sha256=core_sha,
        tag_blobs=tag_blobs,
        allowed_source_paths=frozenset({REVIEWED[0]}),
    )

    # Wrong expected_core_wheel_sha256 rejected.
    with pytest.raises(ToolchainMismatch, match="wheels"):
        observe_boundary(public, toolchain, runtime, expected_core_wheel_sha256="0" * 64)

    # Tampered tagged virtualgpu Python source rejected.
    with pytest.raises(ToolchainMismatch, match="wheels"):
        observe_boundary(
            public,
            toolchain,
            runtime,
            tag_blobs={**tag_blobs, "python/virtualgpu/__init__.py": b"# tampered\n"},
        )

    # Incompatible wheel tags rejected.
    for bad_tag in (
        "cp311-cp311-linux_x86_64",
        "cp312-cp312-manylinux_02_017_x86_64",
        "cp312-cp312-manylinux_2_4_x86_64",
        "cp312-cp312-win_amd64",
    ):
        case_dir = tmp_path / bad_tag
        case_dir.mkdir()
        bad_whl, bad_root = _wheel(
            case_dir,
            "triton",
            "1.0",
            {"triton/__init__.py": b"value = 1\n"},
            wheel_tag=bad_tag,
        )
        exp2 = {
            **expectation,
            "wheels": [
                expectation["wheels"][0],
                {
                    "distribution": "triton",
                    "version": "1.0",
                    "sha256": hashlib.sha256(bad_whl.read_bytes()).hexdigest(),
                },
            ],
        }
        bnd2 = {
            **binding,
            "wheels": [
                binding["wheels"][0],
                {
                    "distribution": "triton",
                    "archive": str(bad_whl),
                    "root": str(bad_root),
                    "modules": [["triton", "triton/__init__.py"]],
                },
            ],
            "import_paths": [binding["import_paths"][0], str(bad_root), binding["import_paths"][2]],
        }
        p2 = load_expectation(encode(exp2))
        t2 = load_private_binding(bnd2, p2)
        rt2 = SimpleNamespace(**{**vars(runtime), "import_paths": list(bnd2["import_paths"])})
        with pytest.raises(ToolchainMismatch, match="wheels"):
            observe_boundary(p2, t2, rt2)

    # Forbidden top-level packages in third-party wheels (validation, virtualgpu, sitecustomize).
    for label, extra_member in (
        ("validation", "validation/evil.py"),
        ("virtualgpu", "virtualgpu/evil.py"),
        ("sitecustomize", "sitecustomize.py"),
    ):
        case_dir = tmp_path / f"forbid-{label}"
        case_dir.mkdir()
        bad_whl, bad_root = _wheel(
            case_dir,
            "triton",
            "1.0",
            {"triton/__init__.py": b"value = 1\n", extra_member: b"x = 1\n"},
        )
        exp2 = {
            **expectation,
            "wheels": [
                expectation["wheels"][0],
                {
                    "distribution": "triton",
                    "version": "1.0",
                    "sha256": hashlib.sha256(bad_whl.read_bytes()).hexdigest(),
                },
            ],
        }
        bnd2 = {
            **binding,
            "wheels": [
                binding["wheels"][0],
                {
                    "distribution": "triton",
                    "archive": str(bad_whl),
                    "root": str(bad_root),
                    "modules": [["triton", "triton/__init__.py"]],
                },
            ],
            "import_paths": [binding["import_paths"][0], str(bad_root), binding["import_paths"][2]],
        }
        p2 = load_expectation(encode(exp2))
        t2 = load_private_binding(bnd2, p2)
        rt2 = SimpleNamespace(**{**vars(runtime), "import_paths": list(bnd2["import_paths"])})
        with pytest.raises(ToolchainMismatch, match="wheels"):
            observe_boundary(p2, t2, rt2)

    # Forbidden top-level validation package inside core wheel rejected.
    core_dir = tmp_path / "forbid-core-validation"
    core_dir.mkdir()
    bad_core_whl, bad_core_root = _wheel(
        core_dir,
        "virtualgpu",
        "1.0",
        {
            "virtualgpu/__init__.py": b"",
            "virtualgpu/_core.abi3.so": b"native",
            "validation/evil.py": b"x = 1\n",
        },
    )
    bnd_core = {
        **binding,
        "core": {
            **binding["core"],
            "archive": str(bad_core_whl),
            "root": str(bad_core_root),
        },
        "import_paths": [*binding["import_paths"][:2], str(bad_core_root)],
    }
    t_core = load_private_binding(bnd_core, public)
    rt_core = SimpleNamespace(**{**vars(runtime), "import_paths": list(bnd_core["import_paths"])})
    with pytest.raises(ToolchainMismatch, match="wheels"):
        observe_boundary(public, t_core, rt_core)


def test_observe_boundary_typing_and_mp_main_rules(bound_toolchain):
    import typing as _typing
    from unittest.mock import patch

    from validation.v03_toolchain import (
        ToolchainMismatch,
        load_expectation,
        load_private_binding,
        observe_boundary,
    )

    expectation, binding, runtime, encode = bound_toolchain
    typing_real = Path(_typing.__file__).resolve()
    binding["standard_library"]["roots"].append(str(typing_real.parent))
    runtime.standard_library.append(str(typing_real.parent))
    public = load_expectation(encode(expectation))
    toolchain = load_private_binding(binding, public)

    checkout = Path(binding["repository"]["root"])
    entry_file = str(checkout / REVIEWED[0])
    main_mod = SimpleNamespace(__file__=entry_file)
    orig_refs = (_typing, _typing.io, _typing.re)

    # Positive: matching __main__ == __mp_main__ and authentic bootstrap typing / typing.io / typing.re.
    runtime.modules["__main__"] = main_mod
    runtime.modules["__mp_main__"] = main_mod
    runtime.modules["typing"] = _typing
    runtime.modules["typing.io"] = _typing.io
    runtime.modules["typing.re"] = _typing.re
    with patch.object(_typing, "__file__", str(typing_real)):
        observe_boundary(public, toolchain, runtime, expected_typing_refs=orig_refs)

        # Spoofed typing.io / mutated typing.io rejected.
        fake_io = SimpleNamespace(__file__=None, __spec__=None)
        bad_rt = SimpleNamespace(
            **{**vars(runtime), "modules": {**runtime.modules, "typing.io": fake_io}}
        )
        with pytest.raises(ToolchainMismatch, match="loaded-modules"):
            observe_boundary(public, toolchain, bad_rt, expected_typing_refs=orig_refs)

        with patch.object(_typing, "io", fake_io):
            with pytest.raises(ToolchainMismatch, match="loaded-modules"):
                observe_boundary(public, toolchain, runtime, expected_typing_refs=orig_refs)

        # Spoofed __mp_main__ (distinct object, stdlib file, or built-in origin) rejected.
        for bad_mp in (
            SimpleNamespace(__file__=entry_file),
            SimpleNamespace(__file__=str(typing_real)),
            SimpleNamespace(__file__=None, __spec__=SimpleNamespace(origin="built-in")),
        ):
            bad_rt = SimpleNamespace(
                **{**vars(runtime), "modules": {**runtime.modules, "__mp_main__": bad_mp}}
            )
            with pytest.raises(ToolchainMismatch, match="loaded-modules"):
                observe_boundary(public, toolchain, bad_rt, expected_typing_refs=orig_refs)

        # Spoofed __main__ claiming stdlib or built-in origin rejected.
        for bad_main in (
            SimpleNamespace(__file__=str(typing_real)),
            SimpleNamespace(__file__=None, __spec__=SimpleNamespace(origin="built-in")),
        ):
            bad_rt = SimpleNamespace(
                **{
                    **vars(runtime),
                    "modules": {
                        **runtime.modules,
                        "__main__": bad_main,
                        "__mp_main__": bad_main,
                    },
                }
            )
            with pytest.raises(ToolchainMismatch, match="loaded-modules"):
                observe_boundary(public, toolchain, bad_rt, expected_typing_refs=orig_refs)


def test_private_binding_rejects_non_canonical_base64_version_output(bound_toolchain):
    """DECISIONS-35 item 2: B base64 must round-trip identically; non-zero padding bits refused."""
    import copy

    from validation.v03_toolchain import (
        decode_canonical_base64,
        load_expectation,
        load_private_binding,
    )

    expectation, binding, _, encode = bound_toolchain

    # Direct helper checks: "YR==" decodes to b"a" just like canonical "YQ==", and "YWJ=" decodes
    # to b"ab" just like canonical "YWI=", but both have non-zero padding bits and must be refused.
    assert decode_canonical_base64("YQ==") == b"a"
    assert decode_canonical_base64("YWI=") == b"ab"
    for non_canonical in ("YR==", "YWJ=", "YQ==\n", " YQ==", "YQ=", "YQ==\u00e9"):
        with pytest.raises(ValueError, match="base64"):
            decode_canonical_base64(non_canonical)

    # Full private binding check with matching SHA-256 for b"a": canonical "YQ==" accepted,
    # non-canonical "YR==" refused (11's counterexample).
    sha_a = hashlib.sha256(b"a").hexdigest()
    exp_a = copy.deepcopy(expectation)
    exp_a["assemblers"][0]["version_output_sha256"] = sha_a
    public_a = load_expectation(encode(exp_a))

    bnd_ok = copy.deepcopy(binding)
    bnd_ok["assemblers"][0]["version_output"] = "YQ=="
    loaded = load_private_binding(bnd_ok, public_a)
    assert loaded.assemblers[0].version_output == b"a"

    for bad_b64 in ("YR==", "YQ==\n", " YQ=="):
        bnd_bad = copy.deepcopy(binding)
        bnd_bad["assemblers"][0]["version_output"] = bad_b64
        with pytest.raises(ValueError, match="Private toolchain binding: invalid version output"):
            load_private_binding(bnd_bad, public_a)


def test_observe_boundary_tool_outputs_records_single_merged_stream_field(bound_toolchain):
    import base64

    from validation.v03_toolchain import observe_boundary

    public, toolchain, runtime = _loaded(bound_toolchain)
    captured = []
    observe_boundary(public, toolchain, runtime, tool_outputs=captured)
    assert len(captured) == 2
    assert [row["tool"] for row in captured] == ["sm_121:ptxas-blackwell", "sm_89:ptxas"]
    for row in captured:
        assert set(row) == {"tool", "output_base64"}
        assert SENTINEL not in row["tool"]
        assert base64.b64decode(row["output_base64"]).endswith(SENTINEL.encode())


def test_geometry_delegates_shared_checks_to_v03_toolchain():
    from validation import v03_near_l2_diagnostic as diag
    from validation import v03_toolchain

    assert (
        diag._require_approved_x86_64_interpreter
        is v03_toolchain.require_approved_x86_64_interpreter
    )
    assert diag._host_glibc_version is v03_toolchain.host_glibc_version
    assert (
        diag._linux_x86_64_platform_tag_compatible
        is v03_toolchain.linux_x86_64_platform_tag_compatible
    )
    assert diag._wheel_tag_compatible is v03_toolchain.wheel_tag_compatible
    assert diag._verify_wheel_interpreter_tag is v03_toolchain.verify_wheel_interpreter_tag
    assert diag._normalize_distribution_name is v03_toolchain.normalize_distribution_name
    assert (
        diag._is_valid_pep508_distribution_name is v03_toolchain.is_valid_pep508_distribution_name
    )
    assert diag._path_is_equal_or_inside is v03_toolchain.path_is_equal_or_inside
    assert (
        diag._check_wheel_path_and_root_disjointness
        is v03_toolchain.check_wheel_path_and_root_disjointness
    )
    assert diag._verify_standard_library_roots is v03_toolchain.verify_standard_library_roots
    assert diag._verify_reviewed_sources is v03_toolchain.verify_reviewed_sources
    assert diag._verify_bootstrap_typing_refs is v03_toolchain.verify_bootstrap_typing_refs


def test_decisions_36_wheel_paths_outside_checkout(bound_toolchain):
    import copy

    from validation.v03_toolchain import (
        check_wheel_paths_outside_checkout,
        load_expectation,
        load_private_binding,
    )

    # Pure lexical component-wise checks: sibling prefix allowed, equal/inside/enclosing refused.
    check_wheel_paths_outside_checkout(
        "/opt/work/checkout",
        ["/opt/work/checkout-wheels/pkg.whl"],
        ["/opt/work/checkout-wheels/pkg-root"],
    )
    for bad_archives, bad_roots in (
        (["/opt/work/checkout/pkg.whl"], ["/opt/wheels/root"]),
        (["/opt/wheels/pkg.whl"], ["/opt/work/checkout/vendor/root"]),
        (["/opt/wheels/pkg.whl"], ["/opt/work/checkout"]),
        (["/opt/wheels/pkg.whl"], ["/opt/work"]),
    ):
        with pytest.raises(ValueError, match="outside the checkout"):
            check_wheel_paths_outside_checkout("/opt/work/checkout", bad_archives, bad_roots)

    expectation, binding, _, encode = bound_toolchain
    public_a = load_expectation(encode(expectation))
    repo = binding["repository"]["root"]
    for mutate in (
        lambda b: b["core"].update({"root": f"{repo}/vendor/core"}),
        lambda b: b["core"].update({"archive": f"{repo}/vendor/core.whl"}),
        lambda b: b["wheels"][0].update({"root": f"{repo}/vendor/triton"}),
        lambda b: b["wheels"][0].update({"archive": f"{repo}/vendor/triton.whl"}),
    ):
        bad = copy.deepcopy(binding)
        mutate(bad)
        with pytest.raises(ValueError, match="outside the checkout"):
            load_private_binding(bad, public_a)


def _make_minimal_elf64_dso(sym_name: bytes) -> bytes:
    """Build a tiny valid ELF64 x86_64 ET_DYN binary with one defined symbol in .dynsym."""
    import struct

    strtab = b"\x00" + sym_name + b"\x00"
    sym_undef = b"\x00" * 24
    sym_def = struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0, 0)
    dynsym = sym_undef + sym_def
    ehdr_size = 64
    strtab_off = ehdr_size
    dynsym_off = strtab_off + len(strtab)
    shoff = dynsym_off + len(dynsym)
    ehdr = bytearray(ehdr_size)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = 2  # ELFCLASS64
    ehdr[5] = 1  # ELFDATA2LSB
    ehdr[6] = 1  # EV_CURRENT
    struct.pack_into("<HHIQQQIHHHHHH", ehdr, 16, 3, 62, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 3, 0)
    sh_null = b"\x00" * 64
    sh_str = struct.pack("<IIQQQQIIQQ", 0, 3, 0, 0, strtab_off, len(strtab), 0, 0, 1, 0)
    sh_dyn = struct.pack("<IIQQQQIIQQ", 0, 11, 0, 0, dynsym_off, len(dynsym), 1, 1, 8, 24)
    return bytes(ehdr) + strtab + dynsym + sh_null + sh_str + sh_dyn


def test_decisions_43_py3_none_tags_native_only_wheels_and_proc_maps(tmp_path, bound_toolchain):
    """DECISIONS-43: py3-none native Linux x86_64 wheel tags, modules=[] only for non-importable
    native-only wheels, and /proc/self/maps verification at both observation boundaries."""
    import copy
    import errno
    import hashlib
    import mmap
    import os
    from unittest.mock import patch

    import validation.v03_toolchain as tc_mod
    from validation.v03_toolchain import (
        ToolchainMismatch,
        _encoded,
        _is_elf64_x86_64_dso,
        load_expectation,
        load_private_binding,
        observe_boundary,
        require_native_only_wheel,
        verify_mapped_wheel_files,
        verify_toolchain_wheels,
        verify_wheel_interpreter_tag,
        wheel_tag_compatible,
    )

    # 1. Tag widening: py3-none-{linux_x86_64, manylinux*_x86_64} admitted ONLY when allow_native_only_py3_none=True.
    kw = {
        "py_major": 3,
        "py_minor": 12,
        "is_cpython": True,
        "plat_system": "linux",
        "machine": "x86_64",
        "maxsize": 2**63 - 1,
        "glibc_version": (2, 39),
    }
    kw_native = {**kw, "allow_native_only_py3_none": True}
    for ok_tag in (
        "py3-none-linux_x86_64",
        "py3-none-manylinux1_x86_64",
        "py3-none-manylinux2010_x86_64",
        "py3-none-manylinux2014_x86_64",
        "py3-none-manylinux_2_5_x86_64",
        "py3-none-manylinux_2_27_x86_64",
        "py3-none-manylinux_2_39_x86_64",
    ):
        assert not wheel_tag_compatible(ok_tag, **kw), ok_tag
        assert wheel_tag_compatible(ok_tag, **kw_native), ok_tag
    for bad_tag in (
        "py312-none-linux_x86_64",
        "py312-none-manylinux_2_17_x86_64",
        "py2-none-linux_x86_64",
        "py2-none-manylinux_2_17_x86_64",
        "cp312-none-linux_x86_64",
        "cp312-none-manylinux_2_17_x86_64",
        "py3-none-manylinux_2_40_x86_64",
        "py3-none-manylinux_2_017_x86_64",
        "py3-none-manylinux_2_4_x86_64",
        "py3-none-musllinux_1_1_x86_64",
        "py3-none-manylinux_2_27_aarch64",
        "py3-none-win_amd64",
    ):
        assert not wheel_tag_compatible(bad_tag, **kw_native), bad_tag
    assert wheel_tag_compatible("py3-none-linux_x86_64", **{**kw_native, "glibc_version": None})
    assert not wheel_tag_compatible(
        "py3-none-manylinux_2_17_x86_64", **{**kw_native, "glibc_version": None}
    )

    # 2. require_native_only_wheel: rejects importable .py/.cpython*.so/.abi3.so, PyInit .so/.so.1, non-ELF .so/.so.1, no-native
    dso_clean = _make_minimal_elf64_dso(b"cudaGetErrorString")
    dso_pyinit = _make_minimal_elf64_dso(b"PyInit_evil")

    def build_tree(name, files_map):
        r = tmp_path / name
        r.mkdir(parents=True)
        members = {}
        for rel, raw in files_map.items():
            p = r / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
            members[rel] = (_encoded(hashlib.sha256(raw).digest()), False)
        return r, members

    ok_root, ok_members = build_tree(
        "native_ok",
        {
            "nvidia/cu13/lib/libdemo.so.13": dso_clean,
            "nvidia/cu13/lib/libhelper.so": dso_clean,
            "nvidia_demo-1.0.dist-info/METADATA": b"Name: nvidia-demo\nVersion: 1.0\n",
        },
    )
    verified_libs = require_native_only_wheel(ok_root, ok_members)
    assert verified_libs == frozenset(
        {"nvidia/cu13/lib/libdemo.so.13", "nvidia/cu13/lib/libhelper.so"}
    )

    for label, bad_files in (
        ("has_py", {"nvidia/cu13/lib/libdemo.so.13": dso_clean, "nvidia/mod.py": b"x = 1\n"}),
        ("has_cpython_so", {"nvidia/mod.cpython-312-x86_64-linux-gnu.so": dso_clean}),
        ("has_abi3_so", {"nvidia/mod.abi3.so": dso_clean}),
        ("has_top_so", {"mod.so": dso_clean}),
        ("has_pyinit_lib_so", {"nvidia/cu13/lib/libevil.so": dso_pyinit}),
        ("has_pyinit_versioned_so", {"nvidia/cu13/lib/libevil.so.1": dso_pyinit}),
        ("has_non_elf_lib_so", {"nvidia/cu13/lib/libgarbage.so": b"not an elf"}),
        ("has_non_elf_versioned_so", {"nvidia/cu13/lib/listed.so.1": b"fixture"}),
        ("has_no_native", {"nvidia/cu13/include/foo.h": b"// header\n"}),
    ):
        r, m = build_tree(f"bad_{label}", bad_files)
        with pytest.raises(ValueError, match="modules=\\[\\]"):
            require_native_only_wheel(r, m)

    # 3. Full observe_boundary with a py3-none-manylinux_2_27_x86_64 native-only wheel + REAL mmap -> /proc/self/maps!
    expectation, binding, runtime, encode = bound_toolchain
    nv_dir = tmp_path / "nv_demo"
    nv_dir.mkdir()
    so_rel = "nvidia/cu13/lib/libdemo.so.13"
    so_bytes = dso_clean.ljust(4096, b"\x00")
    nv_whl, nv_root = _wheel(
        nv_dir,
        "nvidia-demo",
        "1.0.0",
        {so_rel: so_bytes},
        wheel_tag="py3-none-manylinux_2_27_x86_64",
    )
    nv_sha = hashlib.sha256(nv_whl.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="incompatible with the interpreter"):
        verify_wheel_interpreter_tag(nv_whl.read_bytes())
    verify_wheel_interpreter_tag(nv_whl.read_bytes(), allow_native_only_py3_none=True)

    # 3a0. Non-native wheel (declares Python modules) with py3-none-linux_x86_64 is REJECTED by verify_toolchain_wheels!
    py_bad_dir = tmp_path / "py_bad_tag"
    py_bad_dir.mkdir()
    py_bad_whl, py_bad_root = _wheel(
        py_bad_dir,
        "bad-py-tag",
        "1.0.0",
        {"bad_py_tag/__init__.py": b"x = 1\n"},
        wheel_tag="py3-none-linux_x86_64",
    )
    py_bad_sha = hashlib.sha256(py_bad_whl.read_bytes()).hexdigest()
    exp_bad = copy.deepcopy(expectation)
    exp_bad["wheels"] = sorted(
        [
            *exp_bad["wheels"],
            {"distribution": "bad-py-tag", "version": "1.0.0", "sha256": py_bad_sha},
        ],
        key=lambda r: r["distribution"],
    )
    bind_bad = copy.deepcopy(binding)
    bind_bad["wheels"] = sorted(
        [
            *bind_bad["wheels"],
            {
                "distribution": "bad-py-tag",
                "archive": str(py_bad_whl),
                "root": str(py_bad_root),
                "modules": [["bad_py_tag", "bad_py_tag/__init__.py"]],
            },
        ],
        key=lambda r: r["distribution"],
    )
    bind_bad["import_paths"] = [*bind_bad["import_paths"], str(py_bad_root)]
    tc_bad = load_private_binding(encode(bind_bad), load_expectation(encode(exp_bad)))
    with pytest.raises(ValueError, match="incompatible with the interpreter"):
        verify_toolchain_wheels(tc_bad)

    exp2 = copy.deepcopy(expectation)
    exp2["wheels"] = sorted(
        [
            *exp2["wheels"],
            {"distribution": "nvidia-demo", "version": "1.0.0", "sha256": nv_sha},
        ],
        key=lambda r: r["distribution"],
    )
    bind2 = copy.deepcopy(binding)
    bind2["wheels"] = sorted(
        [
            *bind2["wheels"],
            {
                "distribution": "nvidia-demo",
                "archive": str(nv_whl),
                "root": str(nv_root),
                "modules": [],
            },
        ],
        key=lambda r: r["distribution"],
    )
    bind2["import_paths"] = [*bind2["import_paths"], str(nv_root)]
    runtime2 = copy.copy(runtime)
    runtime2.import_paths = list(bind2["import_paths"])

    public2 = load_expectation(encode(exp2))
    tc2 = load_private_binding(encode(bind2), public2)

    # 3a. Before mapping the native-only wheel's .so -> observe_boundary refuses (mapped-files).
    with pytest.raises(ToolchainMismatch, match="mapped-files") as exc_unmapped:
        observe_boundary(public2, tc2, runtime2)
    assert "no verified native library mapped" in str(exc_unmapped.value.detail)

    # 3a2. Non-ELF listed.so.1 mapped in /proc/self/maps MUST NOT satisfy native-only evidence!
    fake_native_root, fake_native_members = build_tree(
        "fake_native_mapped", {"listed.so.1": b"fixture".ljust(4096, b"\x00")}
    )
    fake_listed = fake_native_root / "listed.so.1"
    with fake_listed.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ):
        with pytest.raises(ValueError, match="no verified native library mapped"):
            verify_mapped_wheel_files(
                {fake_native_root: fake_native_members}, native_only_roots={fake_native_root}
            )

    # 3b. Map the RECORD member via real mmap.mmap so /proc/self/maps lists it -> BOTH boundaries pass!
    so_path = nv_root / so_rel
    with so_path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        assert mm[:4] == b"\x7fELF"
        before_stamps, core_sha_before = observe_boundary(public2, tc2, runtime2)
        after_stamps, core_sha_after = observe_boundary(public2, tc2, runtime2)
        assert before_stamps == after_stamps
        assert core_sha_before == core_sha_after

        # 3c. Synthetic maps_path with an unlisted file mapped under ANY approved root (both native-only
        #     and normal Python wheel root) -> refused at observation boundary!
        real_maps = Path("/proc/self/maps").read_text(encoding="utf-8")
        triton_root = next(w["root"] for w in binding["wheels"] if w["distribution"] == "triton")
        for label, bad_line in (
            (
                "unlisted_in_native_root",
                f"7f0000000000-7f0000001000 r--p 00000000 00:00 1 {nv_root}/nvidia/cu13/lib/unlisted.so\n",
            ),
            (
                "unlisted_in_python_root",
                f"7f0000000000-7f0000001000 r--p 00000000 00:00 1 {triton_root}/triton/unlisted.so\n",
            ),
            (
                "deleted_in_native_root",
                f"7f0000000000-7f0000001000 r--p 00000000 00:00 1 {so_path} (deleted)\n",
            ),
        ):
            fake_maps = tmp_path / f"maps_{label}"
            fake_maps.write_text(real_maps + bad_line, encoding="utf-8")
            with pytest.raises(ToolchainMismatch, match="mapped-files"):
                observe_boundary(public2, tc2, runtime2, maps_path=str(fake_maps))

        # 3d. Direct verify_mapped_wheel_files rejects SHA mismatch even when filename is in RECORD.
        tampered_members = {so_rel: ("0" * 43, False)}
        with pytest.raises(ValueError, match="digest differs from RECORD"):
            verify_mapped_wheel_files({nv_root: tampered_members}, native_only_roots={nv_root})

        # 3e. Releases descriptor ownership: injected EIO on os.read / os.pread never leaks fd!
        real_open = os.open
        leaked_fds = []

        def tracking_open(*args, **kwargs):
            fd = real_open(*args, **kwargs)
            leaked_fds.append(fd)
            return fd

        with (
            patch.object(tc_mod.os, "open", side_effect=tracking_open),
            patch.object(tc_mod.os, "read", side_effect=OSError(errno.EIO, "injected read EIO")),
        ):
            with pytest.raises(OSError) as exc_info:
                verify_mapped_wheel_files(
                    {nv_root: {so_rel: (_encoded(hashlib.sha256(so_bytes).digest()), False)}}
                )
            assert exc_info.value.errno == errno.EIO
        assert leaked_fds
        for fd in leaked_fds:
            with pytest.raises(OSError) as fstat_err:
                os.fstat(fd)
            assert fstat_err.value.errno == errno.EBADF

        leaked_elf_fds = []

        def tracking_elf_open(*args, **kwargs):
            fd = real_open(*args, **kwargs)
            leaked_elf_fds.append(fd)
            return fd

        with (
            patch.object(tc_mod.os, "open", side_effect=tracking_elf_open),
            patch.object(tc_mod.os, "pread", side_effect=OSError(errno.EIO, "injected pread EIO")),
        ):
            with pytest.raises(OSError) as exc_info:
                _is_elf64_x86_64_dso(so_path)
            assert exc_info.value.errno == errno.EIO
        assert len(leaked_elf_fds) == 1
        with pytest.raises(OSError) as fstat_err:
            os.fstat(leaked_elf_fds[0])
        assert fstat_err.value.errno == errno.EBADF


def test_decisions_44_runtime_created_modules_and_unloaded_wheel_rejection(
    tmp_path, bound_toolchain
):
    """DECISIONS-44 & 44A: positive & negative tests for shapes (a)-(d), two stdlib wrappers, and unloaded wheels."""
    import contextlib
    import copy
    import functools
    import importlib.machinery
    import mmap
    import types
    from unittest.mock import patch

    import validation.v03_toolchain as tc_mod
    from validation.v03_toolchain import (
        ToolchainMismatch,
        load_expectation,
        load_private_binding,
        observe_boundary,
        verify_process_loaded_modules,
    )

    expectation, binding, runtime, encode = bound_toolchain
    triton_root = Path(next(w["root"] for w in binding["wheels"] if w["distribution"] == "triton"))
    numpy_root = Path(next(w["root"] for w in binding["wheels"] if w["distribution"] == "numpy"))

    # Build a synthetic verified wheel root with:
    # - pkg/__init__.py
    # - pkg/_ext/libext.so (verified RECORD extension)
    # - pkg/_proxy_base.py, pkg/_proxy.py, pkg/_classes.py (verified RECORD Python files)
    # - pkg/_unlisted.py (exists on disk, NOT in RECORD)
    pkg_root = tmp_path / "pkg_root"
    pkg_dir = pkg_root / "pkg"
    ext_dir = pkg_dir / "_ext"
    ext_dir.mkdir(parents=True)
    pkg_init = pkg_dir / "__init__.py"
    pkg_init.write_text("# pkg\n", encoding="utf-8")
    ext_so = ext_dir / "libext.so"
    ext_so.write_bytes(_make_minimal_elf64_dso(b"PyInit_libext").ljust(4096, b"\x00"))
    no_pyinit_so = ext_dir / "no_pyinit.so"
    no_pyinit_so.write_bytes(_make_minimal_elf64_dso(b"cos").ljust(4096, b"\x00"))
    wrong_pyinit_so = ext_dir / "wrong_pyinit.so"
    wrong_pyinit_so.write_bytes(_make_minimal_elf64_dso(b"PyInit_other").ljust(4096, b"\x00"))
    unmapped_elf_so = ext_dir / "unmapped.so"
    unmapped_elf_so.write_bytes(_make_minimal_elf64_dso(b"PyInit_unmapped").ljust(4096, b"\x00"))
    non_elf_so = ext_dir / "non_elf.so"
    non_elf_so.write_bytes(b"not an elf".ljust(4096, b"\x00"))
    fake_ext_py = ext_dir / "fake_ext.py"
    fake_ext_py.write_text("# regular py\n", encoding="utf-8")
    elf_disguised_as_py = ext_dir / "elf_as_py.py"
    elf_disguised_as_py.write_bytes(_make_minimal_elf64_dso(b"PyInit_fake").ljust(4096, b"\x00"))
    unlisted_so = ext_dir / "unlisted.so"
    unlisted_so.write_bytes(_make_minimal_elf64_dso(b"PyInit_unlisted").ljust(4096, b"\x00"))
    empty_ns_dir = pkg_dir / "_empty_ns"
    empty_ns_dir.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_ns = outside_dir / "pkg" / "_ext"
    outside_ns.mkdir(parents=True)
    outside_so = outside_dir / "outside.so"
    outside_so.write_bytes(b"\x7fELFfake")
    outside_py = outside_dir / "evil_proxy.py"
    outside_py.write_text(
        "import types\nclass EvilMod(types.ModuleType):\n    def __init__(self, n):\n        super().__init__(n)\n",
        encoding="utf-8",
    )

    proxy_base_py = pkg_dir / "_proxy_base.py"
    proxy_base_py.write_text(
        "import types\n"
        "class BaseProxy(types.ModuleType):\n"
        "    def __init__(self, name):\n"
        "        super().__init__(name)\n",
        encoding="utf-8",
    )
    proxy_py = pkg_dir / "_proxy.py"
    proxy_py.write_text(
        "import contextlib, functools\n"
        "class VerifiedProxy(BaseProxy):\n"
        "    def __init__(self, name):\n"
        "        super().__init__(name)\n"
        "    def __getattr__(self, attr):\n"
        "        raise AssertionError(f'must never invoke __getattr__({attr!r})')\n"
        "    @contextlib.contextmanager\n"
        "    def scoped(self):\n"
        "        yield\n"
        "    @functools.lru_cache(maxsize=4)\n"
        "    def cached(self, x):\n"
        "        return x + 1\n",
        encoding="utf-8",
    )
    classes_py = pkg_dir / "_classes.py"
    classes_py.write_text(
        "import types\n"
        "class ClassesProxy(types.ModuleType):\n"
        "    __file__ = '_classes.py'\n"
        "    def __init__(self, name):\n"
        "        super().__init__(name)\n"
        "    def __getattr__(self, attr):\n"
        "        raise AssertionError(f'must never invoke __getattr__({attr!r})')\n",
        encoding="utf-8",
    )
    unlisted_py = pkg_dir / "_unlisted.py"
    unlisted_py.write_text(
        "import types\n"
        "class UnlistedProxy(types.ModuleType):\n"
        "    def __init__(self, name):\n"
        "        super().__init__(name)\n",
        encoding="utf-8",
    )

    # Second root for cross-root PEP 420 namespace package (`shared_ns`)
    ns_root_a = tmp_path / "ns_root_a"
    ns_root_b = tmp_path / "ns_root_b"
    (ns_root_a / "shared_ns").mkdir(parents=True)
    (ns_root_b / "shared_ns").mkdir(parents=True)
    (ns_root_a / "shared_ns" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (ns_root_b / "shared_ns" / "b.py").write_text("y = 2\n", encoding="utf-8")
    (outside_dir / "shared_ns").mkdir()

    def _members(root, rels):
        return {
            rel: (_encoded(hashlib.sha256((root / rel).read_bytes()).digest()), False)
            for rel in rels
        }

    pkg_members = _members(
        pkg_root,
        [
            "pkg/__init__.py",
            "pkg/_ext/libext.so",
            "pkg/_ext/no_pyinit.so",
            "pkg/_ext/wrong_pyinit.so",
            "pkg/_ext/unmapped.so",
            "pkg/_ext/non_elf.so",
            "pkg/_ext/fake_ext.py",
            "pkg/_ext/elf_as_py.py",
            "pkg/_proxy_base.py",
            "pkg/_proxy.py",
            "pkg/_classes.py",
        ],
    )
    ns_a_members = _members(ns_root_a, ["shared_ns/a.py"])
    ns_b_members = _members(ns_root_b, ["shared_ns/b.py"])

    extra_roots = {
        str(pkg_root): pkg_members,
        str(ns_root_a): ns_a_members,
        str(ns_root_b): ns_b_members,
    }
    wheel_roots_map = {pkg_root: pkg_members, ns_root_a: ns_a_members, ns_root_b: ns_b_members}
    ctx_real = Path(contextlib.__file__).resolve()
    stdlib_roots = [str(ctx_real.parent)]
    checkout = tmp_path / "checkout"
    checkout.mkdir()

    pkg_mod = types.ModuleType("pkg")
    pkg_mod.__file__ = str(pkg_init)
    pkg_mod.__path__ = [str(pkg_dir)]

    ext_mod = types.ModuleType("pkg._ext.libext")
    ext_mod.__file__ = str(ext_so)
    ext_mod.__spec__ = importlib.machinery.ModuleSpec(
        "pkg._ext.libext",
        importlib.machinery.ExtensionFileLoader("pkg._ext.libext", str(ext_so)),
        origin=str(ext_so),
    )

    def make_ns(mod_name, paths, *, loader=None):
        m = types.ModuleType(mod_name)
        m.__file__ = None
        ns_loader = (
            loader if loader is not None else object.__new__(importlib.machinery.NamespaceLoader)
        )
        spec = importlib.machinery.ModuleSpec(mod_name, ns_loader, is_package=True)
        spec.submodule_search_locations = list(paths)
        m.__spec__ = spec
        m.__path__ = list(paths)
        return m

    def make_c_sub(mod_name):
        m = types.ModuleType(mod_name)
        m.__spec__ = None
        return m

    # Compile proxy classes with their real on-disk filenames so co_filename matches RECORD paths.
    proxy_ns = {"__name__": "pkg._proxy_base"}
    exec(compile(proxy_base_py.read_text(encoding="utf-8"), str(proxy_base_py), "exec"), proxy_ns)
    proxy_ns["__name__"] = "pkg._proxy"
    exec(compile(proxy_py.read_text(encoding="utf-8"), str(proxy_py), "exec"), proxy_ns)
    classes_ns = {"__name__": "pkg._classes"}
    exec(compile(classes_py.read_text(encoding="utf-8"), str(classes_py), "exec"), classes_ns)
    outside_ns_dict = {"__name__": "pkg._evil"}
    exec(compile(outside_py.read_text(encoding="utf-8"), str(outside_py), "exec"), outside_ns_dict)
    unlisted_ns_dict = {"__name__": "pkg._unlisted"}
    exec(
        compile(unlisted_py.read_text(encoding="utf-8"), str(unlisted_py), "exec"), unlisted_ns_dict
    )

    pkg_pin = WheelPin(
        distribution="pkg",
        version="1.0.0",
        archive=tmp_path / "pkg.whl",
        root=pkg_root,
        sha256="0" * 64,
        module_files=(("pkg", "pkg/__init__.py"),),
    )
    paths = (str(pkg_root),)

    def check_all(mods):
        verify_imports(
            (pkg_pin,),
            mods,
            paths,
            paths,
            wheel_roots=wheel_roots_map,
            standard_library=stdlib_roots,
        )
        verify_process_loaded_modules(
            mods,
            None,
            None,
            str(checkout),
            {},
            {},
            stdlib_roots,
            extra_wheel_roots=extra_roots,
        )

    # --- Positive cases for (a), (b), (c), (d) all together ---
    ns_single = make_ns("pkg._ext", [str(ext_dir)])
    ns_cross = make_ns("shared_ns", [str(ns_root_a / "shared_ns"), str(ns_root_b / "shared_ns")])
    sub_direct = make_c_sub("pkg._ext.libext.ir")
    sub_nested = make_c_sub("pkg._ext.libext.passes")
    sub_deep = make_c_sub("pkg._ext.libext.passes.opt")
    sub_depth3 = make_c_sub("pkg._ext.libext.passes.opt.leaf")
    cy_rt = make_c_sub("cython_runtime")
    cy_ver = make_c_sub("_cython_3_2_9")
    proxy_inst = proxy_ns["VerifiedProxy"]("pkg._proxy")
    classes_inst = classes_ns["ClassesProxy"]("pkg.classes")

    good_mods = {
        "pkg": pkg_mod,
        "pkg._ext": ns_single,
        "shared_ns": ns_cross,
        "pkg._ext.libext": ext_mod,
        "pkg._ext.libext.ir": sub_direct,
        "pkg._ext.libext.passes": sub_nested,
        "pkg._ext.libext.passes.opt": sub_deep,
        "pkg._ext.libext.passes.opt.leaf": sub_depth3,
        "cython_runtime": cy_rt,
        "_cython_3_2_9": cy_ver,
        "pkg._proxy": proxy_inst,
        "pkg.classes": classes_inst,
    }
    # Before ext_so is mapped in /proc/self/maps, D44(b) and D44(c) MUST reject!
    with pytest.raises(ValueError, match="Nested module origin"):
        verify_imports(
            (pkg_pin,),
            good_mods,
            paths,
            paths,
            wheel_roots=wheel_roots_map,
            standard_library=stdlib_roots,
        )
    with pytest.raises(ValueError, match="no reviewed origin"):
        verify_process_loaded_modules(
            good_mods,
            None,
            None,
            str(checkout),
            {},
            {},
            stdlib_roots,
            extra_wheel_roots=extra_roots,
        )

    # Keep ext_so mapped in /proc/self/maps and contextlib.__file__ canonical across all positive & negative checks.
    with contextlib.ExitStack() as stack:
        ext_fh = stack.enter_context(ext_so.open("rb"))
        stack.enter_context(mmap.mmap(ext_fh.fileno(), 0, access=mmap.ACCESS_READ))
        stack.enter_context(patch.object(tc_mod._STDLIB_CONTEXTLIB, "__file__", str(ctx_real)))
        check_all(good_mods)

        # --- DECISIONS-44A negative tests for stdlib wrappers in D44(d) ---
        valid_inner = proxy_ns["VerifiedProxy"].scoped.__wrapped__
        outside_inner_ns = {"__name__": "pkg._evil"}
        exec(
            compile(
                "def out_gen(self):\n    yield\ndef out_fn(self, x):\n    return x\n",
                str(outside_py),
                "exec",
            ),
            outside_inner_ns,
        )

        # 44a1: contextmanager-shaped function with DIFFERENT code object (both exec'd dict AND real contextlib.__dict__) -> REJECTED!
        ctx_copy_ns = {"__name__": "contextlib"}
        exec(compile(ctx_real.read_text(encoding="utf-8"), str(ctx_real), "exec"), ctx_copy_ns)
        forged_cm = ctx_copy_ns["contextmanager"](valid_inner)
        forged_same_globals = types.FunctionType(
            forged_cm.__code__,
            tc_mod._STDLIB_CONTEXTLIB.__dict__,
            closure=forged_cm.__closure__,
        )
        forged_same_globals.__wrapped__ = valid_inner
        for label, bad_cm in (
            ("exec_copy", forged_cm),
            ("same_globals_diff_code", forged_same_globals),
        ):
            forged_cm_cls = type(
                f"ForgedCmProxy_{label}",
                (proxy_ns["BaseProxy"],),
                {"__module__": "pkg._proxy", "scoped": bad_cm},
            )
            with pytest.raises(ValueError, match=f"pkg\\.forged_cm_{label}"):
                verify_process_loaded_modules(
                    dict(
                        good_mods,
                        **{f"pkg.forged_cm_{label}": forged_cm_cls(f"pkg.forged_cm_{label}")},
                    ),
                    None,
                    None,
                    str(checkout),
                    {},
                    {},
                    stdlib_roots,
                    extra_wheel_roots=extra_roots,
                )

        # 44a2: nested wrappers (cm(cm(valid)), lru_cache(cm(valid)), cm(lru_cache(valid))) -> ALL REJECTED!
        for label, nested_wrapper in (
            ("cm_cm", contextlib.contextmanager(contextlib.contextmanager(valid_inner))),
            ("lru_cm", functools.lru_cache(maxsize=2)(contextlib.contextmanager(valid_inner))),
            ("cm_lru", contextlib.contextmanager(functools.lru_cache(maxsize=2)(valid_inner))),
        ):
            nested_cls = type(
                f"Nested_{label}",
                (proxy_ns["BaseProxy"],),
                {"__module__": "pkg._proxy", "bad": nested_wrapper},
            )
            with pytest.raises(ValueError, match="no reviewed origin"):
                verify_process_loaded_modules(
                    dict(good_mods, **{f"pkg.nested_{label}": nested_cls(f"pkg.nested_{label}")}),
                    None,
                    None,
                    str(checkout),
                    {},
                    {},
                    stdlib_roots,
                    extra_wheel_roots=extra_roots,
                )

        # 44a3: real contextmanager / lru_cache wrapping an inner function OUTSIDE the wheel root -> REJECTED!
        for label, out_wrapped in (
            ("cm_out", contextlib.contextmanager(outside_inner_ns["out_gen"])),
            ("lru_out", functools.lru_cache(maxsize=2)(outside_inner_ns["out_fn"])),
        ):
            out_cls = type(
                f"Out_{label}",
                (proxy_ns["BaseProxy"],),
                {"__module__": "pkg._proxy", "bad": out_wrapped},
            )
            with pytest.raises(ValueError, match="no reviewed origin"):
                verify_process_loaded_modules(
                    dict(good_mods, **{f"pkg.out_{label}": out_cls(f"pkg.out_{label}")}),
                    None,
                    None,
                    str(checkout),
                    {},
                    {},
                    stdlib_roots,
                    extra_wheel_roots=extra_roots,
                )

        # 44a4: real contextmanager(outside_fn) with spoofed __wrapped__ = valid_inner -> REJECTED!
        spoofed_cm = contextlib.contextmanager(outside_inner_ns["out_gen"])
        spoofed_cm.__wrapped__ = valid_inner
        spoofed_cm_cls = type(
            "SpoofedCm",
            (proxy_ns["BaseProxy"],),
            {"__module__": "pkg._proxy", "bad": spoofed_cm},
        )
        with pytest.raises(ValueError, match="no reviewed origin"):
            verify_process_loaded_modules(
                dict(good_mods, **{"pkg.spoofed_cm": spoofed_cm_cls("pkg.spoofed_cm")}),
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        # 44b3: real lru_cache(outside_fn) with spoofed __wrapped__ = valid_inner -> REJECTED via gc.get_referents!
        spoofed_lru = functools.lru_cache(maxsize=2)(outside_inner_ns["out_fn"])
        spoofed_lru.__wrapped__ = valid_inner
        spoofed_lru_cls = type(
            "SpoofedLru",
            (proxy_ns["BaseProxy"],),
            {"__module__": "pkg._proxy", "bad": spoofed_lru},
        )
        with pytest.raises(ValueError, match="pkg\\.spoofed_lru"):
            verify_process_loaded_modules(
                dict(good_mods, **{"pkg.spoofed_lru": spoofed_lru_cls("pkg.spoofed_lru")}),
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        # 44b5: multi-level extension submodule negative cases (depth > 3, Python func in child/ancestor, missing ancestor)
        bad_depth4 = dict(
            good_mods,
            **{
                "pkg._ext.libext.passes.opt.leaf.too_deep": make_c_sub(
                    "pkg._ext.libext.passes.opt.leaf.too_deep"
                )
            },
        )
        with pytest.raises(ValueError, match="too_deep"):
            verify_imports(
                (pkg_pin,),
                bad_depth4,
                paths,
                paths,
                wheel_roots=wheel_roots_map,
                standard_library=stdlib_roots,
            )
        with pytest.raises(ValueError, match="too_deep"):
            verify_process_loaded_modules(
                bad_depth4,
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        bad_child_fn_mod = make_c_sub("pkg._ext.libext.fn_child")
        bad_child_fn_mod.evil = lambda: 1
        with pytest.raises(ValueError, match="fn_child"):
            verify_process_loaded_modules(
                dict(good_mods, **{"pkg._ext.libext.fn_child": bad_child_fn_mod}),
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        bad_anc_fn_mod = make_c_sub("pkg._ext.libext.fn_anc")
        bad_anc_fn_mod.evil = lambda: 2
        bad_anc_leaf = make_c_sub("pkg._ext.libext.fn_anc.leaf")
        bad_anc_mods = dict(
            good_mods,
            **{
                "pkg._ext.libext.fn_anc": bad_anc_fn_mod,
                "pkg._ext.libext.fn_anc.leaf": bad_anc_leaf,
            },
        )
        assert not tc_mod._is_approved_extension_submodule(
            "pkg._ext.libext.fn_anc.leaf",
            bad_anc_leaf,
            bad_anc_mods,
            tuple(wheel_roots_map.items()),
            tc_mod._mapped_non_deleted_paths(),
        )
        with pytest.raises(ValueError, match="fn_anc"):
            verify_process_loaded_modules(
                bad_anc_mods,
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        with pytest.raises(ValueError, match="missing_mid\\.leaf"):
            verify_process_loaded_modules(
                dict(
                    good_mods,
                    **{
                        "pkg._ext.libext.missing_mid.leaf": make_c_sub(
                            "pkg._ext.libext.missing_mid.leaf"
                        )
                    },
                ),
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        # 44a5: non-exempt decorator (plain functools.wraps around valid wheel function) -> REJECTED!
        @functools.wraps(valid_inner)
        def other_wrapper(*a, **kw):
            return valid_inner(*a, **kw)

        other_wrap_cls = type(
            "OtherWrap",
            (proxy_ns["BaseProxy"],),
            {"__module__": "pkg._proxy", "bad": other_wrapper},
        )
        with pytest.raises(ValueError, match="no reviewed origin"):
            verify_process_loaded_modules(
                dict(good_mods, **{"pkg.other_wrap": other_wrap_cls("pkg.other_wrap")}),
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        # d3. Relative __file__ does not equal defining file's basename (checked with ext_so mapped so failure is on d3).
        wrong_rel_cls = classes_ns["ClassesProxy"]
        wrong_rel_inst = wrong_rel_cls("pkg.wrong_rel")
        object.__getattribute__(wrong_rel_inst, "__dict__")["__file__"] = "other.py"
        bad_d_rel = dict(good_mods, **{"pkg.wrong_rel": wrong_rel_inst})
        with pytest.raises(ValueError, match="Nested module origin"):
            verify_imports(
                (pkg_pin,),
                bad_d_rel,
                paths,
                paths,
                wheel_roots=wheel_roots_map,
                standard_library=stdlib_roots,
            )
        with pytest.raises(ValueError, match="ordinary absolute file"):
            verify_process_loaded_modules(
                bad_d_rel,
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        # --- Negative cases for (a): namespace packages ---
        # a1. Outside approved wheel root
        bad_ns_outside = dict(good_mods, **{"pkg._ext": make_ns("pkg._ext", [str(outside_ns)])})
        with pytest.raises(ValueError, match="pkg\\._ext"):
            verify_imports(
                (pkg_pin,),
                bad_ns_outside,
                paths,
                paths,
                wheel_roots=wheel_roots_map,
                standard_library=stdlib_roots,
            )
        with pytest.raises(ValueError, match="pkg\\._ext"):
            verify_process_loaded_modules(
                bad_ns_outside,
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        # a2. Cross-root namespace with one approved entry and one outside entry
        bad_ns_cross = dict(
            good_mods,
            shared_ns=make_ns(
                "shared_ns", [str(ns_root_a / "shared_ns"), str(outside_dir / "shared_ns")]
            ),
        )
        with pytest.raises(ValueError, match="shared_ns"):
            verify_process_loaded_modules(
                bad_ns_cross,
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        # a3. Directory inside approved root with NO RECORD members under it
        bad_ns_empty = dict(
            good_mods, **{"pkg._empty_ns": make_ns("pkg._empty_ns", [str(empty_ns_dir)])}
        )
        with pytest.raises(ValueError, match="pkg\\._empty_ns"):
            verify_imports(
                (pkg_pin,),
                bad_ns_empty,
                paths,
                paths,
                wheel_roots=wheel_roots_map,
                standard_library=stdlib_roots,
            )
        with pytest.raises(ValueError, match="pkg\\._empty_ns"):
            verify_process_loaded_modules(
                bad_ns_empty,
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        # a4. Wrong loader (not NamespaceLoader)
        bad_ns_loader = dict(
            good_mods, **{"pkg._ext": make_ns("pkg._ext", [str(ext_dir)], loader=object())}
        )
        with pytest.raises(ValueError, match="pkg\\._ext"):
            verify_process_loaded_modules(
                bad_ns_loader,
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        # b3. Submodule under pure-Python .py module (not ExtensionFileLoader)
        bad_b_py = dict(good_mods, **{"pkg.forged_c": make_c_sub("pkg.forged_c")})
        with pytest.raises(ValueError, match="pkg\\.forged_c"):
            verify_imports(
                (pkg_pin,),
                bad_b_py,
                paths,
                paths,
                wheel_roots=wheel_roots_map,
                standard_library=stdlib_roots,
            )
        with pytest.raises(ValueError, match="pkg\\.forged_c"):
            verify_process_loaded_modules(
                bad_b_py,
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        # c2. Python function stuffed into _cython_3_2_9 dict -> rejected!
        cy_with_fn = make_c_sub("_cython_3_2_9")
        cy_with_fn.sneaky = lambda: 42
        bad_c_fn = dict(good_mods, _cython_3_2_9=cy_with_fn)
        with pytest.raises(ValueError, match="_cython_3_2_9"):
            verify_process_loaded_modules(
                bad_c_fn,
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        # c3. Non-matching name -> rejected!
        bad_c_name = dict(good_mods, _cython_evil=make_c_sub("_cython_evil"))
        with pytest.raises(ValueError, match="_cython_evil"):
            verify_process_loaded_modules(
                bad_c_name,
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        # d1. Subclass defined OUTSIDE approved root -> rejected!
        bad_d_outside = dict(good_mods, **{"pkg.evil": outside_ns_dict["EvilMod"]("pkg.evil")})
        with pytest.raises(ValueError, match="pkg\\.evil"):
            verify_imports(
                (pkg_pin,),
                bad_d_outside,
                paths,
                paths,
                wheel_roots=wheel_roots_map,
                standard_library=stdlib_roots,
            )
        with pytest.raises(ValueError, match="pkg\\.evil"):
            verify_process_loaded_modules(
                bad_d_outside,
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        # d2. Subclass defined in UNVERIFIED .py inside approved root (not in RECORD) -> rejected!
        bad_d_unlisted = dict(
            good_mods, **{"pkg.unlisted": unlisted_ns_dict["UnlistedProxy"]("pkg.unlisted")}
        )
        with pytest.raises(ValueError, match="pkg\\.unlisted"):
            verify_imports(
                (pkg_pin,),
                bad_d_unlisted,
                paths,
                paths,
                wheel_roots=wheel_roots_map,
                standard_library=stdlib_roots,
            )
        with pytest.raises(ValueError, match="pkg\\.unlisted"):
            verify_process_loaded_modules(
                bad_d_unlisted,
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        # d4. Empty subclass with zero methods -> rejected!
        class EmptySub(types.ModuleType):
            pass

        bad_d_empty = dict(good_mods, **{"pkg.empty_sub": EmptySub("pkg.empty_sub")})
        with pytest.raises(ValueError, match="pkg\\.empty_sub"):
            verify_process_loaded_modules(
                bad_d_empty,
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        # d5. Unverified Python function stuffed into verified proxy instance __dict__ -> rejected!
        sneaky_proxy = proxy_ns["VerifiedProxy"]("pkg.sneaky")
        object.__getattribute__(sneaky_proxy, "__dict__")["evil_fn"] = lambda: 1
        bad_d_inst_fn = dict(good_mods, **{"pkg.sneaky": sneaky_proxy})
        with pytest.raises(ValueError, match="pkg\\.sneaky"):
            verify_process_loaded_modules(
                bad_d_inst_fn,
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        # d6. Subclass inheriting verified proxy but defined in outside module or with outside descriptor -> rejected!
        class EvilChild(proxy_ns["BaseProxy"]):
            pass

        bad_d_child = dict(good_mods, **{"pkg.evil_child": EvilChild("pkg.evil_child")})
        with pytest.raises(ValueError, match="pkg\\.evil_child"):
            verify_process_loaded_modules(
                bad_d_child,
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

        class EvilDesc:
            def __init__(self, fn):
                self.getter = fn

            def __get__(self, obj, cls=None):
                return self.getter()

        class EvilDescChild(proxy_ns["BaseProxy"]):
            __module__ = "pkg._evil_desc"
            prop = EvilDesc(lambda: 99)

        bad_d_desc = dict(good_mods, **{"pkg.evil_desc": EvilDescChild("pkg.evil_desc")})
        with pytest.raises(ValueError, match="pkg\\.evil_desc"):
            verify_process_loaded_modules(
                bad_d_desc,
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

    # --- Anti-spoofing negative cases with ext_so UNMAPPED ---
    # D44(b)/(c) anti-spoofing: regular .py styled as ExtensionFileLoader -> REJECTED!
    py_as_ext = types.ModuleType("pkg._ext.fake_ext")
    py_as_ext.__file__ = str(fake_ext_py)
    py_as_ext.__spec__ = importlib.machinery.ModuleSpec(
        "pkg._ext.fake_ext",
        importlib.machinery.ExtensionFileLoader("pkg._ext.fake_ext", str(fake_ext_py)),
        origin=str(fake_ext_py),
    )
    with fake_ext_py.open("rb") as pf, mmap.mmap(pf.fileno(), 0, access=mmap.ACCESS_READ):
        for bad_spoof in (
            {
                "pkg": pkg_mod,
                "pkg._ext": ns_single,
                "pkg._ext.fake_ext": py_as_ext,
                "pkg._ext.fake_ext.child": make_c_sub("pkg._ext.fake_ext.child"),
            },
            {
                "pkg": pkg_mod,
                "pkg._ext": ns_single,
                "pkg._ext.fake_ext": py_as_ext,
                "cython_runtime": make_c_sub("cython_runtime"),
            },
        ):
            with pytest.raises(ValueError, match="no reviewed origin"):
                verify_process_loaded_modules(
                    bad_spoof,
                    None,
                    None,
                    str(checkout),
                    {},
                    {},
                    stdlib_roots,
                    extra_wheel_roots=extra_roots,
                )

    # D44B #1: mapped ELF64 DSO with NO PyInit_* or WRONG PyInit_<name> -> REJECTED for both child & cython_runtime!
    for so_file, mod_name in (
        (no_pyinit_so, "pkg._ext.no_pyinit"),
        (wrong_pyinit_so, "pkg._ext.wrong_pyinit"),
    ):
        dso_mod = types.ModuleType(mod_name)
        dso_mod.__file__ = str(so_file)
        dso_mod.__spec__ = importlib.machinery.ModuleSpec(
            mod_name,
            importlib.machinery.ExtensionFileLoader(mod_name, str(so_file)),
            origin=str(so_file),
        )
        with so_file.open("rb") as df, mmap.mmap(df.fileno(), 0, access=mmap.ACCESS_READ):
            for bad_dso_mods, target_pat in (
                (
                    {
                        "pkg": pkg_mod,
                        "pkg._ext": ns_single,
                        mod_name: dso_mod,
                        f"{mod_name}.child": make_c_sub(f"{mod_name}.child"),
                    },
                    f"{mod_name.replace('.', chr(92) + '.')}\\.child",
                ),
                (
                    {
                        "pkg": pkg_mod,
                        "pkg._ext": ns_single,
                        mod_name: dso_mod,
                        "cython_runtime": make_c_sub("cython_runtime"),
                    },
                    "cython_runtime",
                ),
            ):
                with pytest.raises(ValueError, match=target_pat):
                    verify_process_loaded_modules(
                        bad_dso_mods,
                        None,
                        None,
                        str(checkout),
                        {},
                        {},
                        stdlib_roots,
                        extra_wheel_roots=extra_roots,
                    )

    # D44(b)/(c) anti-spoofing: even ELF bytes with non-extension .py suffix mapped in /proc/self/maps -> REJECTED!
    elf_py_mod = types.ModuleType("pkg._ext.elf_as_py")
    elf_py_mod.__file__ = str(elf_disguised_as_py)
    elf_py_mod.__spec__ = importlib.machinery.ModuleSpec(
        "pkg._ext.elf_as_py",
        importlib.machinery.ExtensionFileLoader("pkg._ext.elf_as_py", str(elf_disguised_as_py)),
        origin=str(elf_disguised_as_py),
    )
    with elf_disguised_as_py.open("rb") as ef, mmap.mmap(ef.fileno(), 0, access=mmap.ACCESS_READ):
        with pytest.raises(ValueError, match="pkg\\._ext\\.elf_as_py\\.child"):
            verify_process_loaded_modules(
                {
                    "pkg": pkg_mod,
                    "pkg._ext": ns_single,
                    "pkg._ext.elf_as_py": elf_py_mod,
                    "pkg._ext.elf_as_py.child": make_c_sub("pkg._ext.elf_as_py.child"),
                },
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

    # D44(b)/(c) anti-spoofing: non-ELF .so even when mapped in /proc/self/maps -> REJECTED!
    non_elf_mod = types.ModuleType("pkg._ext.non_elf")
    non_elf_mod.__file__ = str(non_elf_so)
    non_elf_mod.__spec__ = importlib.machinery.ModuleSpec(
        "pkg._ext.non_elf",
        importlib.machinery.ExtensionFileLoader("pkg._ext.non_elf", str(non_elf_so)),
        origin=str(non_elf_so),
    )
    with non_elf_so.open("rb") as nf, mmap.mmap(nf.fileno(), 0, access=mmap.ACCESS_READ):
        with pytest.raises(ValueError, match="pkg\\._ext\\.non_elf\\.child"):
            verify_process_loaded_modules(
                {
                    "pkg": pkg_mod,
                    "pkg._ext": ns_single,
                    "pkg._ext.non_elf": non_elf_mod,
                    "pkg._ext.non_elf.child": make_c_sub("pkg._ext.non_elf.child"),
                },
                None,
                None,
                str(checkout),
                {},
                {},
                stdlib_roots,
                extra_wheel_roots=extra_roots,
            )

    # D44(b)/(c) anti-spoofing: real ELF64 .so in RECORD but NOT mapped in /proc/self/maps -> REJECTED!
    unmapped_mod = types.ModuleType("pkg._ext.unmapped")
    unmapped_mod.__file__ = str(unmapped_elf_so)
    unmapped_mod.__spec__ = importlib.machinery.ModuleSpec(
        "pkg._ext.unmapped",
        importlib.machinery.ExtensionFileLoader("pkg._ext.unmapped", str(unmapped_elf_so)),
        origin=str(unmapped_elf_so),
    )
    with pytest.raises(ValueError, match="pkg\\._ext\\.unmapped\\.child"):
        verify_process_loaded_modules(
            {
                "pkg": pkg_mod,
                "pkg._ext": ns_single,
                "pkg._ext.unmapped": unmapped_mod,
                "pkg._ext.unmapped.child": make_c_sub("pkg._ext.unmapped.child"),
            },
            None,
            None,
            str(checkout),
            {},
            {},
            stdlib_roots,
            extra_wheel_roots=extra_roots,
        )

    # b1. Ancestor extension outside approved root
    ext_outside = types.ModuleType("outside_ext")
    ext_outside.__file__ = str(outside_so)
    ext_outside.__spec__ = importlib.machinery.ModuleSpec(
        "outside_ext",
        importlib.machinery.ExtensionFileLoader("outside_ext", str(outside_so)),
        origin=str(outside_so),
    )
    bad_b_outside = {
        "pkg": pkg_mod,
        "outside_ext": ext_outside,
        "outside_ext.sub": make_c_sub("outside_ext.sub"),
    }
    with pytest.raises(ValueError):
        verify_process_loaded_modules(
            bad_b_outside,
            None,
            None,
            str(checkout),
            {},
            {},
            stdlib_roots,
            extra_wheel_roots=extra_roots,
        )

    # b2. Ancestor extension inside approved root but NOT in RECORD
    ext_unlisted = types.ModuleType("pkg._ext.unlisted")
    ext_unlisted.__file__ = str(unlisted_so)
    ext_unlisted.__spec__ = importlib.machinery.ModuleSpec(
        "pkg._ext.unlisted",
        importlib.machinery.ExtensionFileLoader("pkg._ext.unlisted", str(unlisted_so)),
        origin=str(unlisted_so),
    )
    bad_b_unlisted = {
        "pkg": pkg_mod,
        "pkg._ext": ns_single,
        "pkg._ext.unlisted": ext_unlisted,
        "pkg._ext.unlisted.sub": make_c_sub("pkg._ext.unlisted.sub"),
    }
    with pytest.raises(ValueError, match="Nested module origin"):
        verify_imports(
            (pkg_pin,),
            bad_b_unlisted,
            paths,
            paths,
            wheel_roots=wheel_roots_map,
            standard_library=stdlib_roots,
        )

    # c1. No approved extension loaded -> rejected!
    bad_c_no_ext = {"pkg": pkg_mod, "cython_runtime": make_c_sub("cython_runtime")}
    with pytest.raises(ValueError, match="cython_runtime"):
        verify_process_loaded_modules(
            bad_c_no_ext,
            None,
            None,
            str(checkout),
            {},
            {},
            stdlib_roots,
            extra_wheel_roots=extra_roots,
        )

    # --- Item 2: listed wheel with declared top-level module not loaded fails observe_boundary ---
    public = load_expectation(encode(expectation))
    tc = load_private_binding(encode(binding), public)
    runtime_missing = copy.copy(runtime)
    runtime_missing.modules = {k: v for k, v in runtime.modules.items() if k != "numpy"}
    with pytest.raises(ToolchainMismatch, match="wheel-modules"):
        observe_boundary(public, tc, runtime_missing)
    assert triton_root.is_dir() and numpy_root.is_dir()
