"""Verify the approved numerical runtime at the historical producer boundaries."""

# ruff: noqa: E402
import _signal
from posix import _exit

# Both os and signal can still be unloaded at isolated startup.
if __name__ == "__main__":
    _signal.signal(_signal.SIGINT, lambda *_: _exit(130))

import argparse
import base64
import csv
import ctypes
import fcntl
import io
import os
import platform
import re
import signal
import stat
import sys
import sysconfig
import traceback
from email.parser import BytesHeaderParser
from hashlib import file_digest, sha256
from importlib.machinery import EXTENSION_SUFFIXES, all_suffixes
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

if __name__ != "__main__":
    from validation.v03_approvals import (
        Authority,
        TagAuthority,
        load_deployment,
        open_root,
        read_authority,
        read_tag,
        require_standard_zip,
        write_private_evidence,
    )
    from validation.v03_artifacts import (
        ReleaseFailed,
        Releases,
        canonical_json,
        open_directory,
        private_path,
        publish_exclusive,
        read_canonical,
        read_private_file,
        read_regular,
    )
    from validation.v03_fit_closure import tagged_fit_sources

EXPECTATION_PATH = "validation/v03-fit-environment.json"
PUBLIC_FAILURE = "Historical producer stopped; preserve any existing attempt evidence"

# These are registered NumPy loops, not an instruction-level trace. In
# particular, the float64 ufunc entries do not attest the reduction kernels.
_FLOAT64_DISPATCH = {
    "add": "ddd",
    "divide": "ddd",
    "maximum": "ddd",
    "minimum": "ddd",
    "multiply": "ddd",
    "sqrt": "dd",
    "subtract": "ddd",
}

# The mapped OpenBLAS configuration describes its runtime dispatch. It does
# not identify each kernel entered by an individual BLAS or LAPACK call.
_OPENBLAS_GETTERS = {
    "configuration": ("get_config", ctypes.c_char_p),
    "corename": ("get_corename", ctypes.c_char_p),
    "threads": ("get_num_threads", ctypes.c_int),
}


def opt_func_info():
    from numpy.lib.introspect import opt_func_info as inspect

    return inspect()


def numpy_dispatch():
    """Return the selected and available targets for the relevant float64 loops."""
    info = opt_func_info()
    result = {}
    for operation, signature in _FLOAT64_DISPATCH.items():
        entry = info.get(operation, {}).get(signature, {})
        current, available = entry.get("current"), entry.get("available")
        if type(current) is not str or not current or type(available) is not str or not available:
            raise ValueError(f"NumPy dispatch is unavailable for {operation}/{signature}")
        if current not in available.split():
            raise ValueError(f"NumPy dispatch is inconsistent for {operation}/{signature}")
        result[operation] = {"signature": signature, "current": current, "available": available}
    return result


def _mapped_files():
    """Keep only the private paths and kernel file identities of file mappings."""
    files = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith("/"):
            continue
        major, minor = (int(part, 16) for part in fields[3].split(":"))
        files.add((Path(fields[5]), os.makedev(major, minor), int(fields[4])))
    return files


def _only_match(files, role, matches):
    matched = [item for item in files if matches(item[0])]
    if len(matched) != 1:
        raise ValueError(f"Expected one mapped library for {role}")
    return matched[0]


def _mapped_sha(mapping, role):
    path, device, inode = mapping
    try:
        with path.open("rb") as stream:
            identity = os.fstat(stream.fileno())
            if (identity.st_dev, identity.st_ino) != (device, inode):
                raise ValueError(f"Mapped file changed for {role}")
            return file_digest(stream, "sha256").hexdigest()
    except OSError:
        raise ValueError(f"Unable to hash mapped file for {role}") from None


def _openblas_receipt(path):
    try:
        library = ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD)
        result = {}
        for field, (symbol, result_type) in _OPENBLAS_GETTERS.items():
            fn = getattr(library, f"scipy_openblas_{symbol}64_")
            fn.argtypes = ()
            fn.restype = result_type
            value = fn()
            result[field] = value.decode("ascii") if result_type is ctypes.c_char_p else value
    except (OSError, AttributeError, TypeError, UnicodeError):
        raise ValueError("Unable to query the mapped OpenBLAS runtime") from None
    if not result["configuration"] or not result["corename"]:
        raise ValueError("OpenBLAS runtime identity is unavailable")
    if result["threads"] != 1:
        raise ValueError("Expected one effective OpenBLAS worker")
    return result


def observe_runtime():
    """Query a private snapshot using the loaded modules and vendor runtime getters.

    No formal stage consumes this prototype. The expected environment file,
    public projection, and cross-stage identity checks require reviewed schemas.
    OMP_NUM_THREADS is checked only as an environment setting. The worker
    count is queried from the loaded OpenBLAS library.
    """
    if any(os.environ.get(key) != "1" for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")):
        raise ValueError(
            "Expected environment settings OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1"
        )
    import numpy as np

    files = _mapped_files()
    interpreter = Path(sys.executable).resolve(strict=True)
    core = Path(np._core._multiarray_umath.__file__).resolve(strict=True)
    linalg = Path(np.linalg._umath_linalg.__file__).resolve(strict=True)
    libraries = {
        "interpreter": _only_match(files, "interpreter", lambda p: p == interpreter),
        "libm": _only_match(files, "libm", lambda p: bool(re.fullmatch(r"libm\.so\.\d+", p.name))),
        "openblas": _only_match(
            files, "BLAS/LAPACK", lambda p: bool(re.search(r"blas|lapack", p.name, re.I))
        ),
        "numpy_core": _only_match(files, "NumPy core", lambda p: p == core),
        "numpy_linalg": _only_match(files, "NumPy linalg", lambda p: p == linalg),
    }
    blas_path = libraries["openblas"][0]
    if blas_path.parent.name != "numpy.libs" or not blas_path.name.startswith(
        "libscipy_openblas64_"
    ):
        raise ValueError("Unexpected mapped BLAS/LAPACK library")
    return {
        "python": {
            "implementation": sys.implementation.name,
            "version": tuple(sys.version_info[:3]),
        },
        "numpy": np.__version__,
        "mapped_sha256": {role: _mapped_sha(mapping, role) for role, mapping in libraries.items()},
        "numpy_dispatch": numpy_dispatch(),
        "openblas": _openblas_receipt(blas_path),
    }


def _shape(record, fields, label):
    if type(record) is not dict or record.keys() != set(fields):
        raise ValueError(f"Unexpected {label} fields")
    return record


def _digest(value):
    return type(value) is str and len(value) == 64 and re.fullmatch("[0-9a-f]+", value) is not None


def _expectation(raw):
    expected = _shape(
        read_canonical(raw),
        ("python", "git", "numpy", "libraries", "openblas_version", "threads", "dependency_wheels"),
        "tagged numerical expectation",
    )
    python = _shape(
        expected["python"], ("implementation", "version", "executable_sha256"), "Python pin"
    )
    numpy = _shape(expected["numpy"], ("version", "wheel_sha256"), "NumPy pin")
    threads = _shape(expected["threads"], ("openblas", "omp_num_threads_env"), "thread pin")
    if (
        (python["implementation"], python["version"]) != ("cpython", "3.12.3")
        or not _digest(python["executable_sha256"])
        or numpy["version"] != "2.5.5"
        or not _digest(numpy["wheel_sha256"])
        or type(expected["openblas_version"]) is not str
        or not expected["openblas_version"]
        or type(threads["openblas"]) is not int
        or threads != {"openblas": 1, "omp_num_threads_env": "1"}
    ):
        raise ValueError("The tagged numerical runtime pins differ")
    libraries = expected["libraries"]
    if (
        type(libraries) is not dict
        or not {"libm", "numpy_core", "numpy_linalg", "openblas"} <= libraries.keys()
        or any(re.fullmatch(r"[a-z][a-z0-9_]*", role) is None for role in libraries)
        or not _digest(libraries["libm"])
    ):
        raise ValueError("The tagged numerical library roles differ")
    for role, pin in libraries.items():
        if role == "libm":
            continue
        _shape(pin, ("distribution", "member", "sha256"), "wheel library role")
        if pin["distribution"] != "numpy" or not _digest(pin["sha256"]):
            raise ValueError("The tagged numerical wheel role differs")
        member = _wheel_member(pin["member"])
        top = member.partition("/")[0].partition(".")[0]
        if top in ("sitecustomize", "usercustomize"):
            raise ValueError("The tagged numerical wheel role names a startup module")
    _dependency_pins(expected["dependency_wheels"])
    return expected


def _distribution_name(name):
    return (
        type(name) is str
        and re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", name) is not None
    )


def _dependency_pins(rows):
    if type(rows) is not list:
        raise ValueError("The tagged dependency wheel list is invalid")
    pins = {}
    normalized_names = set()
    for row in rows:
        _shape(row, ("distribution", "version", "wheel_sha256", "roles"), "dependency wheel pin")
        distribution = row["distribution"]
        if (
            not _distribution_name(distribution)
            or distribution in pins
            or type(row["version"]) is not str
            or not row["version"]
            or not _digest(row["wheel_sha256"])
            or type(row["roles"]) is not list
        ):
            raise ValueError("The tagged dependency wheel pin is invalid")
        normalized_name = re.sub(r"[-_.]+", "-", distribution).lower()
        if normalized_name in normalized_names or normalized_name in ("numpy", "virtualgpu"):
            raise ValueError("The tagged dependency wheel pin is invalid")
        normalized_names.add(normalized_name)
        members = set()
        for role in row["roles"]:
            _shape(role, ("distribution", "member", "sha256"), "dependency native role")
            member = _wheel_member(role["member"])
            if (
                role["distribution"] != distribution
                or not _digest(role["sha256"])
                or member in members
            ):
                raise ValueError("The tagged dependency native role is invalid")
            members.add(member)
        pins[distribution] = row
    if list(pins) != sorted(pins):
        raise ValueError("The tagged dependency wheel pins are not ordered")
    return pins


def _dependency_paths(rows, pins):
    if type(rows) is not list:
        raise ValueError("The deployed dependency wheel list is invalid")
    seen = set()
    roots = []
    for row in rows:
        _shape(row, ("distribution", "wheel", "root"), "deployed dependency wheel")
        name = row["distribution"]
        if (
            not _distribution_name(name)
            or name not in pins
            or name in seen
            or not private_path(row["wheel"])
            or not private_path(row["root"])
        ):
            raise ValueError("The deployed dependency wheels differ from the tagged pins")
        seen.add(name)
        roots.append(row["root"])
    if seen != pins.keys():
        raise ValueError("The deployed dependency wheels differ from the tagged pins")
    if roots != sorted(set(roots)):
        raise ValueError("The deployed dependency wheel roots are not unique and ordered")
    return tuple((row, pins[row["distribution"]]) for row in rows)


def _wheel_member(name):
    if type(name) is not str:
        raise ValueError("Noncanonical wheel member")
    path = PurePosixPath(name)
    if (
        not path.parts
        or name != path.as_posix()
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or "\x00" in name
        or "__pycache__" in path.parts
        or path.suffix in (".pyc", ".pth", ".egg-link")
        or any(part.startswith("__editable__") or part.endswith(".data") for part in path.parts)
        or path.name == "direct_url.json"
    ):
        raise ValueError("Noncanonical wheel member")
    if path.parts[0] == "validation" or path.parts[0].split(".")[0] == "validation":
        raise ValueError("A numerical wheel would shadow repository validation modules")
    return name


def _wheel_archive(path, expected_digest, distribution, version, *, native_roles=None):
    raw = read_private_file(path)
    if sha256(raw).hexdigest() != expected_digest:
        raise ValueError("Numerical wheel archive SHA-256 differs")
    members = {}
    names = set()
    native = {}
    with ZipFile(io.BytesIO(raw)) as wheel:
        for entry in wheel.infolist():
            name = _wheel_member(
                entry.filename.removesuffix("/") if entry.is_dir() else entry.filename
            )
            mode = entry.external_attr >> 16
            if name in names or stat.S_IFMT(mode) not in (
                0,
                stat.S_IFDIR if entry.is_dir() else stat.S_IFREG,
            ):
                raise ValueError("Duplicate or special wheel member")
            names.add(name)
            if not entry.is_dir():
                with wheel.open(entry) as stream:
                    header = stream.read(4) if native_roles is not None else None
                    if header is not None:
                        stream.seek(0)
                    digest = file_digest(stream, "sha256").digest()
                if header == b"\x7fELF" or (
                    native_roles is not None and re.search(r"\.so(?:\..+)?$", name)
                ):
                    native[name] = digest.hex()
                members[name] = (digest, entry.file_size, bool(mode & 0o111))
        records = [name for name in members if name.endswith(".dist-info/RECORD")]
        if len(records) != 1 or len(PurePosixPath(records[0]).parts) != 2:
            raise ValueError("Numerical wheel needs one RECORD")
        record = records[0]
        metadata_name = record.removesuffix("RECORD") + "METADATA"
        if metadata_name not in members:
            raise ValueError("Numerical wheel is missing METADATA")
        metadata = BytesHeaderParser().parsebytes(wheel.read(metadata_name))
        if metadata.get_all("Name") != [distribution] or metadata.get_all("Version") != [version]:
            raise ValueError("Numerical wheel distribution or version differs")
        _require_record(wheel.read(record).decode("utf-8"), record, members)
    if native_roles is not None and native != native_roles:
        raise ValueError("Dependency wheel native members differ from the tagged roles")
    return members


def _require_record(text, record, members):
    seen = set()
    for row in csv.reader(io.StringIO(text), strict=True):
        if len(row) != 3 or row[0] in seen or row[0] not in members:
            raise ValueError("Numerical wheel RECORD members differ")
        name, digest, size = row
        actual, length, _ = members[name]
        encoded = base64.urlsafe_b64encode(actual).decode("ascii").rstrip("=")
        expected = ("", "") if name == record else ("sha256=" + encoded, str(length))
        if (digest, size) != expected:
            raise ValueError("Numerical wheel RECORD digest or size differs")
        seen.add(name)
    if seen != members.keys():
        raise ValueError("Numerical wheel RECORD is incomplete")


def _tree_members(directory, prefix, result):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    for name in os.listdir(directory):
        relative = _wheel_member(prefix + name)
        details = os.stat(name, dir_fd=directory, follow_symlinks=False)
        with Releases(lambda: ReleaseFailed("Wheel entry could not be closed")) as held:
            if stat.S_ISDIR(details.st_mode):
                child = held.acquire(os.open, name, flags | os.O_DIRECTORY, dir_fd=directory)
                _tree_members(child, relative + "/", result)
                continue
            if not stat.S_ISREG(details.st_mode):
                raise ValueError("Unpacked wheel has a link or special file")
            descriptor = held.acquire(os.open, name, flags, dir_fd=directory)
            opened = os.fstat(descriptor)
            if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (
                details.st_dev,
                details.st_ino,
            ):
                raise ValueError("Unpacked wheel entry was replaced")
            digest = sha256()
            while chunk := os.read(descriptor, 1 << 20):
                digest.update(chunk)
            result[relative] = (digest.digest(), opened.st_size, bool(opened.st_mode & 0o111))


def _require_extraction(root, members):
    extracted = {}
    with Releases(lambda: ReleaseFailed("Wheel directory could not be closed")) as held:
        directory = held.acquire(open_directory, root)
        _tree_members(directory, "", extracted)
    if extracted != members:
        raise ValueError("Unpacked numerical wheel differs from the verified archive")


def _wheel_module(member):
    if member.endswith("/__init__.py"):
        return member.removesuffix("/__init__.py").replace("/", ".")
    suffix = next((suffix for suffix in EXTENSION_SUFFIXES if member.endswith(suffix)), ".py")
    if member.endswith(suffix):
        return member.removesuffix(suffix).replace("/", ".")
    return None


def _require_disjoint_wheel_modules(wheels):
    """No wheel may claim an importable package or module of another wheel."""
    owners = {}
    for root, members in wheels.items():
        for member in members:
            module = _wheel_module(member)
            if module is None:
                continue
            package = module.partition(".")[0]
            if package.isidentifier() and (
                package in sys.stdlib_module_names or owners.setdefault(package, root) != root
            ):
                raise ValueError("Approved wheel roots contain shadowing importable modules")


def _core_modules(rows, members):
    declared = {}
    if type(rows) is not list:
        raise ValueError("Invalid formal wheel module list")
    for row in rows:
        if type(row) is not list or len(row) != 2:
            raise ValueError("Invalid formal wheel module binding")
        module, member = row
        if (
            type(module) is not str
            or type(member) is not str
            or module in declared
            or member not in members
            or _wheel_module(member) != module
            or (module != "virtualgpu" and not module.startswith("virtualgpu."))
        ):
            raise ValueError("Invalid formal wheel module binding")
        declared[module] = member
    expected = {}
    for name in members:
        module = _wheel_module(name)
        if not name.startswith("virtualgpu/") or module is None:
            continue
        if module in expected:
            raise ValueError("The formal wheel contains shadowing module members")
        expected[module] = name
    if (
        list(declared) != sorted(declared)
        or declared != expected
        or "virtualgpu._core" not in declared
    ):
        raise ValueError("Formal wheel module inventory differs")
    return declared


def _stdlib_roots():
    stdlib, platstdlib = (sysconfig.get_path(name) for name in ("stdlib", "platstdlib"))
    if not all(private_path(path) for path in (stdlib, platstdlib)):
        raise ValueError("Interpreter standard-library paths are unavailable")
    return list(dict.fromkeys((stdlib, platstdlib, platstdlib + "/lib-dynload")))


def _stdlib(declared):
    roots = _stdlib_roots()
    if _shape(declared, ("roots",), "standard library")["roots"] != roots:
        raise ValueError("Declared standard-library directory list differs")
    for path in roots:
        if {"site-packages", "dist-packages"} & set(path.split("/")):
            raise ValueError("A standard-library directory points to packages")
        with Releases(
            lambda: ReleaseFailed("Standard-library directory could not be closed")
        ) as held:
            held.acquire(open_directory, path)
    return roots


def _require_disjoint_wheel_roots(roots):
    if not all(private_path(root) for root in roots) or any(
        _inside(left, right)
        for i, left in enumerate(roots)
        for j, right in enumerate(roots)
        if i != j
    ):
        raise ValueError("Invalid or aliased wheel extraction roots")


def _require_wheel_locations(runtime, checkout):
    """Check relationships between canonical wheel paths without resolving them."""
    core = runtime["formal_wheel"]
    dependencies = runtime["dependency_wheels"]
    roots = (runtime["numpy_root"], core["root"], *(row["root"] for row in dependencies))
    archives = (runtime["numpy_wheel"], core["archive"], *(row["wheel"] for row in dependencies))
    _require_disjoint_wheel_roots(roots)
    if not all(private_path(archive) for archive in archives) or len(archives) != len(
        set(archives)
    ):
        raise ValueError("Invalid or duplicate wheel archive paths")
    if any(_inside(path, checkout) for path in (*roots, *archives)):
        raise ValueError("The numerical wheels must be outside the checkout")
    if any(_inside(archive, root) for archive in archives for root in roots):
        raise ValueError("A wheel archive path lies within a wheel extraction root")


def _import_paths(paths, default_paths, numpy_root, core_root, checkout, dependency_roots=()):
    roots = (numpy_root, core_root, *dependency_roots)
    _require_disjoint_wheel_roots(roots)
    if (
        type(paths) is not list
        or not all(private_path(path) for path in paths)
        or len(paths) != len(default_paths) + len(roots) + 1
        or len(set(paths)) != len(paths)
        or paths[: len(default_paths)] != default_paths
        or paths[-1] != checkout
        or set(roots) != set(paths[len(default_paths) : -1])
        or any(
            {"site-packages", "dist-packages"} & set(path.split("/"))
            for path in (*default_paths, checkout)
        )
    ):
        raise ValueError("Approved import paths differ from the isolated startup order")
    require_standard_zip(paths, _stdlib_roots()[0])
    return paths


def _inside(path, root):
    return path == root or path.startswith(root + "/")


def _private_core(value):
    return _shape(value, ("distribution", "version", "archive", "root", "modules"), "formal wheel")


def _require_interpreter(interpreter, expected):
    if (
        not private_path(interpreter)
        or sys.executable != interpreter
        or sys.implementation.name != expected["implementation"]
        or platform.python_version() != expected["version"]
        or platform.machine() != "x86_64"
        or sha256(read_private_file(interpreter)).hexdigest() != expected["executable_sha256"]
    ):
        raise ValueError("The actual interpreter differs from the approved interpreter")


def _declared_build(revision, wheel_sha256):
    return {
        "commit": revision,
        "dirty": False,
        "result_class": "formal",
        "wheel_sha256": wheel_sha256,
    }


def _require_native_build(build, declared):
    """Match the loaded fields. The archive SHA is checked against wheel bytes."""
    expected = {key: declared[key] for key in ("commit", "dirty", "result_class")}
    if type(build) is not dict or build != expected or build["dirty"] is not False:
        raise ValueError("Loaded formal build differs from the approved build")


def _verified_core(wheel, digest, tagged):
    members = _wheel_archive(wheel["archive"], digest, wheel["distribution"], wheel["version"])
    _require_extraction(wheel["root"], members)
    modules = _core_modules(wheel["modules"], members)
    for member in modules.values():
        if member.endswith(".py") and tagged.get("python/" + member) != members[member][0].hex():
            raise ValueError("Formal wheel source bytes differ from the tagged source")
    return modules, members


class _RuntimeChecks:
    """Approved wheel and observation bindings used before and after one stage."""

    def __init__(self, identity, checkout, runtime, expected, tagged, default_paths, entry):
        self.identity = identity
        self.checkout = checkout
        self.runtime = runtime
        self.expected = expected
        self.tagged = tagged
        self.entry = entry
        self.core = _private_core(runtime["formal_wheel"])
        self.dependencies = _dependency_paths(
            runtime["dependency_wheels"], _dependency_pins(self.expected["dependency_wheels"])
        )
        _require_wheel_locations(runtime, checkout)
        self.paths = tuple(
            _import_paths(
                runtime["import_paths"],
                default_paths,
                runtime["numpy_root"],
                self.core["root"],
                self.checkout,
                tuple(row["root"] for row, _ in self.dependencies),
            )
        )
        self.stdlib = _stdlib(runtime["standard_library"])
        libraries = runtime["libraries"]
        if type(libraries) is not dict or libraries.keys() != self.expected["libraries"].keys():
            raise ValueError("Approved numerical library path roles differ")
        if not all(
            private_path(path)
            for path in (
                runtime["interpreter"],
                runtime["numpy_wheel"],
                self.core["archive"],
                *libraries.values(),
            )
        ):
            raise ValueError("Noncanonical numerical runtime path")
        if _inside(runtime["interpreter"], self.checkout):
            raise ValueError("The numerical runtime must be outside the checkout")
        self.numpy_args = (
            runtime["numpy_wheel"],
            self.expected["numpy"]["wheel_sha256"],
            "numpy",
            "2.5.5",
        )
        self._wheels()
        self._interpreter()

    def _wheels(self):
        numpy = _wheel_archive(*self.numpy_args)
        self.modules, core = _verified_core(
            self.core, self.identity["build"]["wheel_sha256"], self.tagged
        )
        _require_extraction(self.runtime["numpy_root"], numpy)
        for name, pin in self.expected["libraries"].items():
            if name == "libm":
                continue
            member = pin["member"]
            if (
                member not in numpy
                or numpy[member][0].hex() != pin["sha256"]
                or self.runtime["libraries"][name] != self.runtime["numpy_root"] + "/" + member
            ):
                raise ValueError(
                    "Approved numerical library does not match its verified wheel member"
                )
        self.numpy_members = numpy
        self.core_members = core
        self.dependency_members = {}
        self.dependency_native = {}
        for row, pin in self.dependencies:
            root = row["root"]
            roles = {role["member"]: role["sha256"] for role in pin["roles"]}
            members = _wheel_archive(
                row["wheel"],
                pin["wheel_sha256"],
                pin["distribution"],
                pin["version"],
                native_roles=roles,
            )
            _require_extraction(root, members)
            self.dependency_members[root] = members
            self.dependency_native.update(
                {root + "/" + name: digest for name, digest in roles.items()}
            )
        _require_disjoint_wheel_modules(
            {
                self.runtime["numpy_root"]: numpy,
                self.core["root"]: core,
                **self.dependency_members,
            }
        )

    def _interpreter(self):
        _require_interpreter(self.runtime["interpreter"], self.expected["python"])

    def snapshot(self):
        """Observe the fully checked runtime at one computation boundary."""
        import numpy as np
        from virtualgpu import _core

        self._interpreter()
        if (
            tuple(sys.path) != self.paths
            or _stdlib(self.runtime["standard_library"]) != self.stdlib
        ):
            raise ValueError("Producer import paths changed after admission")
        require_standard_zip(sys.path, self.stdlib[0])
        self._wheels()
        loaded_native = self._loaded_modules()
        _require_native_build(_core.build_info(), self.identity["build"])
        mappings = _mapped_files()
        member = self.modules["virtualgpu._core"]
        native_path = self.core["root"] + "/" + member
        native = _only_match(mappings, "formal core", lambda path: str(path) == native_path)
        if _mapped_private_digest(native) != self.core_members[member][0].hex():
            raise ValueError("Mapped formal core differs from the verified wheel")
        self._dependency_mappings(mappings, loaded_native)
        if np.__version__ != self.expected["numpy"]["version"] or any(
            os.environ.get(name) != "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
        ):
            raise ValueError("NumPy version or observed thread settings differ")
        libraries = self._libraries(mappings)
        blas = _openblas_receipt(libraries["openblas"]["path"])
        # The binary's upstream configuration and architecture selection are
        # verified through the complete observation, not guessed from a wheel name.
        dispatch = {
            operation: {"signature": value["signature"], "current": value["current"]}
            for operation, value in numpy_dispatch().items()
        }
        observed = {
            "python": {
                "path": sys.executable,
                "implementation": sys.implementation.name,
                "version": platform.python_version(),
                "sha256": self.expected["python"]["executable_sha256"],
            },
            "numpy": self.expected["numpy"],
            "libraries": libraries,
            "architecture": platform.machine(),
            "threads": {
                "openblas": blas["threads"],
                "omp_num_threads_env": os.environ["OMP_NUM_THREADS"],
            },
            "numpy_dispatch": dispatch,
            "openblas": blas,
        }
        return observed

    def _libraries(self, mappings):
        paths = self.runtime["libraries"]
        numerical = {
            str(path)
            for path, _, _ in mappings
            if _inside(str(path), self.runtime["numpy_root"])
            or re.search(r"blas|lapack|^libm\.so", path.name, re.IGNORECASE)
        }
        if len(set(paths.values())) != len(paths) or numerical != set(paths.values()):
            raise ValueError("Relevant numerical mappings differ from the approved roles")
        result = {}
        for role, path in paths.items():
            mapping = _only_match(
                mappings, role, lambda candidate, expected=path: str(candidate) == expected
            )
            digest = _mapped_private_digest(mapping)
            pin = self.expected["libraries"][role]
            if digest != (pin if type(pin) is str else pin["sha256"]):
                raise ValueError("Mapped numerical library SHA-256 differs")
            result[role] = {"path": path, "sha256": digest}
        return result

    def _dependency_mappings(self, mappings, loaded_native):
        seen = set()
        for mapping in mappings:
            path = str(mapping[0])
            if any(_inside(path, root) for root in self.dependency_members):
                if (
                    path in seen
                    or path not in self.dependency_native
                    or _mapped_private_digest(mapping) != self.dependency_native[path]
                ):
                    raise ValueError(
                        "A mapped dependency native member differs from its approved wheel"
                    )
                seen.add(path)
        if not loaded_native <= seen:
            raise ValueError("A loaded dependency native module has no verified file mapping")

    def _loaded_modules(self):
        loaded_roots = set()
        loaded_native = set()
        for name, module in tuple(sys.modules.items()):
            if module is None:
                continue
            origin = getattr(module, "__file__", None)
            if name in ("typing.io", "typing.re"):
                parent_typing = sys.modules.get("typing")
                attr = name.split(".", 1)[1]
                if (
                    origin is not None
                    or getattr(module, "__spec__", None) is not None
                    or getattr(parent_typing, attr, None) is not module
                ):
                    raise ValueError("A loaded typing alias lacks the approved identity")
                _stdlib_module(getattr(parent_typing, "__file__", None), self.stdlib)
                continue
            if name == "__mp_main__":
                if module is not sys.modules.get("__main__"):
                    raise ValueError("The multiprocessing alias differs from the tagged entry")
                continue
            if name == "validation" and origin is None:
                if list(module.__path__) != [self.checkout + "/validation"]:
                    raise ValueError("The validation namespace contains another path")
                continue
            if origin is None and name != "__main__":
                if getattr(getattr(module, "__spec__", None), "origin", None) not in (
                    "built-in",
                    "frozen",
                ):
                    raise ValueError("A loaded module lacks an approved file identity")
                continue
            if name == "__main__" or name.startswith("validation."):
                relative = origin.removeprefix(self.checkout + "/") if type(origin) is str else ""
                expected = self.tagged.get(relative)
                if (
                    not expected
                    or name != "__main__"
                    and _wheel_module(relative) != name
                    or name == "__main__"
                    and relative != self.entry
                    or sha256(read_private_file(self.checkout + "/" + relative)).hexdigest()
                    != expected
                ):
                    raise ValueError("A loaded repository module differs from approved tagged code")
                continue
            if name == "virtualgpu" or name.startswith("virtualgpu."):
                member = self.modules.get(name)
                if not member or origin != self.core["root"] + "/" + member:
                    raise ValueError("A loaded formal wheel module has another origin")
                continue
            if name == "numpy" or name.startswith("numpy."):
                prefix = self.runtime["numpy_root"] + "/"
                if (
                    type(origin) is not str
                    or not origin.startswith(prefix)
                    or origin[len(prefix) :] not in self.numpy_members
                ):
                    raise ValueError("A loaded NumPy module has another origin")
                continue
            dependency_root = next(
                (
                    root
                    for root in self.dependency_members
                    if type(origin) is str and origin.startswith(root + "/")
                ),
                None,
            )
            if dependency_root is not None:
                member = origin[len(dependency_root) + 1 :]
                if member not in self.dependency_members[dependency_root]:
                    raise ValueError("A loaded dependency module differs from the verified wheel")
                loaded_roots.add(dependency_root)
                if origin in self.dependency_native:
                    loaded_native.add(origin)
                continue
            _stdlib_module(origin, self.stdlib)
        if loaded_roots != self.dependency_members.keys():
            raise ValueError(
                "The approved dependency wheels differ from the actually loaded wheels"
            )
        return loaded_native


class ProducerRuntime(_RuntimeChecks):
    """Verify producer observations against the fixed prior baseline."""

    def __init__(self, authority, deployment, default_paths):
        checkout = deployment["checkout"]
        runtime = _shape(
            deployment["runtime"],
            (
                "interpreter",
                "numpy_wheel",
                "numpy_root",
                "formal_wheel",
                "dependency_wheels",
                "libraries",
                "standard_library",
                "import_paths",
                "expectation",
                "runtime_expectation_sha256",
            ),
            "producer runtime",
        )
        matrix_approval, _ = authority.authorizations["matrix"]
        self.expectation_ref = matrix_approval["environment_expectation"]
        target = runtime["expectation"]
        roots = [deployment[key]["path"] for key in ("output_root", "private_evidence_root")]
        if not private_path(target) or any(_inside(target, root) for root in roots + [checkout]):
            raise ValueError("Private runtime consensus path is in an excluded root")
        build = deployment["input_roots"]["build"]["path"]
        core = _private_core(runtime["formal_wheel"])
        archive = core["archive"]
        if not private_path(archive) or archive == build or not _inside(archive, build):
            raise ValueError("The formal wheel is outside the approved build input root")
        super().__init__(
            authority.identity,
            checkout,
            runtime,
            _expectation(authority.expectation),
            authority.extra["tagged_sources"],
            default_paths,
            "validation/v03_fit_historical.py",
        )
        self.baseline = self._baseline()

    def observe(self):
        observed = self.snapshot()
        if canonical_json(observed) != canonical_json(self.baseline):
            raise ValueError("Numerical runtime observations differ from the approved baseline")
        return observed

    def _baseline(self):
        path, digest = self.runtime["expectation"], self.runtime["runtime_expectation_sha256"]
        if path.rpartition("/")[2] != "v03-fit-private-runtime.json" or not _digest(digest):
            raise ValueError("Wrong private runtime expectation reference")
        raw = read_private_file(path)
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Private runtime expectation SHA-256 differs")
        value = _shape(
            read_canonical(raw),
            (
                "nonce",
                "revision",
                "environment_expectation",
                "formal_wheel_sha256",
                "observation",
            ),
            "private runtime expectation",
        )
        if (
            type(value["nonce"]) is not str
            or re.fullmatch("[0-9a-f]{32}", value["nonce"]) is None
            or value["revision"] != self.identity["revision"]
            or value["environment_expectation"] != self.expectation_ref
            or value["formal_wheel_sha256"] != self.identity["build"]["wheel_sha256"]
        ):
            raise ValueError("Private runtime expectation build identity differs")
        return value["observation"]

    def require_build(self, receipt):
        _shape(
            receipt,
            ("identity", "environment_expectation", "python", "private_build_sha256"),
            "build receipt",
        )
        if (
            canonical_json(receipt["identity"]) != canonical_json(self.identity)
            or receipt["environment_expectation"] != self.expectation_ref
            or receipt["python"] != self.expected["python"]
            or not _digest(receipt["private_build_sha256"])
        ):
            raise ValueError("The approved build receipt bindings differ")

    def require_receipt(self, receipt, stage):
        expected = self._receipt_fields(stage)
        if (
            type(receipt) is not dict
            or receipt.keys() != expected.keys() | {"private_environment_sha256"}
            or any(receipt[key] != value for key, value in expected.items())
            or type(receipt["threads"]["openblas"]) is not int
            or not _digest(receipt["private_environment_sha256"])
        ):
            raise ValueError("The upstream producer environment differs")

    def _receipt_fields(self, stage):
        return {
            "stage": stage,
            "expectation": self.expectation_ref,
            "python": self.expected["python"],
            "numpy": self.expected["numpy"],
            "threads": self.expected["threads"],
            "libraries": {
                role: pin if type(pin) is str else pin["sha256"]
                for role, pin in self.expected["libraries"].items()
            },
            "openblas_version": self.expected["openblas_version"],
            "runtime_expectation_sha256": self.runtime["runtime_expectation_sha256"],
        }

    def receipts(self, stage, before, after):
        if canonical_json(before) != canonical_json(self.baseline) or canonical_json(
            after
        ) != canonical_json(before):
            raise ValueError("Numerical runtime observations differ from the approved baseline")
        private = canonical_json(
            {
                "stage": stage,
                "nonce": os.urandom(16).hex(),
                "before": before,
                "after": after,
                "runtime_expectation_sha256": self.runtime["runtime_expectation_sha256"],
            }
        )
        public = {
            **self._receipt_fields(stage),
            "private_environment_sha256": sha256(private).hexdigest(),
        }
        return private, canonical_json(public)


def _mapped_private_digest(mapping):
    path, device, inode = mapping
    parent, _, name = str(path).rpartition("/")
    with Releases(lambda: ReleaseFailed("Mapped library directory could not be closed")) as held:
        directory = held.acquire(open_directory, parent)
        raw, identity = read_regular(directory, name)
    if identity != (device, inode):
        raise ValueError("A mapped library file was replaced")
    return sha256(raw).hexdigest()


def _stdlib_module(origin, roots):
    if (
        not private_path(origin)
        or not any(_inside(origin, root) for root in roots)
        or {"site-packages", "dist-packages"} & set(origin.split("/"))
    ):
        raise ValueError("A loaded module is outside the approved standard library")
    parent, _, name = origin.rpartition("/")
    with Releases(
        lambda: ReleaseFailed("Standard-library module directory could not be closed")
    ) as held:
        directory = held.acquire(open_directory, parent)
        if not stat.S_ISREG(os.stat(name, dir_fd=directory, follow_symlinks=False).st_mode):
            raise ValueError("Standard-library module path is not a regular file")


_MATRIX_AUTHORIZATION = "validation/v03-approvals/matrix.json"
_FREEZE_V02 = "validation/v02-freeze-amendment.json"
_LEGACY_SEALS = (
    "validation/attention-holdout-seal.json",
    "validation/v02-gb10-attention-seal.json",
    "validation/v02-gb10-gemm-seal.json",
    "validation/v02-rtx4070-gemm-seal.json",
    "validation/v02-rtx4070-gemm-retry.json",
)
_TAG_HISTORICAL_PATHS = (
    "validation/v03-holdout-history.json",
    "validation/attention-suite.json",
    "validation/holdout-seal.json",
    "validation/phase2-gb10-seal.json",
    "docs/results/analysis/v0.3-r1-speed-ir-sha256.tsv",
)


class _HistoricalGitEvidence:
    """Copy only the public historical metadata while the checked reader is open."""

    def __init__(self, history, revision):
        from validation.v03_approvals import PROFILES
        from validation.v03_artifacts import strict_json

        self.pin = history.pin
        self.tag = history.legacy_tag()
        legacy = self.tag[1]
        self.addition = history.introduction(_FREEZE_V02)
        self.freeze_entry = history.entry(self.pin, _FREEZE_V02)
        self.ancestry = {
            (commit, legacy): history.reaches(commit, legacy)
            for commit in (self.pin, self.addition)
        }
        release = strict_json(history.blob(revision, "validation/v03-manifest-release.json"))
        self.history_sha256 = release["inputs"]["history"]
        if not _digest(self.history_sha256):
            raise ValueError("Invalid tagged historical inventory digest")
        self.blobs = {
            (commit, path): history.blob(commit, path)
            for commit, paths in (
                (revision, (*_TAG_HISTORICAL_PATHS, *(pin["path"] for pin in PROFILES.values()))),
                (
                    legacy,
                    (
                        *_LEGACY_SEALS,
                        "validation/attention-suite.json",
                        "validation/v02-gemm-holdout.json",
                        "validation/v02-attention-holdout.json",
                        "profiles/gb10.json",
                        "profiles/rtx4070.json",
                    ),
                ),
                (self.pin, (*_LEGACY_SEALS, _FREEZE_V02, "validation/v02-frozen-fit.json")),
            )
            for path in paths
        }

    def legacy_tag(self):
        return self.tag

    def blob(self, revision, path):
        return self.blobs[revision, path]

    def entry(self, revision, path):
        return {(self.pin, _FREEZE_V02): self.freeze_entry}[revision, path]

    def introduction(self, path):
        return {_FREEZE_V02: self.addition}[path]

    def reaches(self, descendant, ancestor):
        return self.ancestry[descendant, ancestor]


def _tagged_source_bindings(checkout, history, revision):
    """Compare both authorized maps with the tag and the producer closure."""
    bindings = tagged_fit_sources(checkout, history, revision)
    record = read_canonical(history.blob(history.pin, _MATRIX_AUTHORIZATION))
    fit = record["fit_code_sha256"]
    comparison = record["comparison_code_sha256"]
    if bindings["fit"] != fit:
        raise ValueError("The approved fitting code map differs from the recursive closure")
    for path in fit.keys() & comparison.keys():
        if fit[path] != comparison[path]:
            raise ValueError("Producer and independent code binding disagrees on a shared path")
    for path, digest in comparison.items():
        if sha256(history.blob(revision, path)).hexdigest() != digest:
            raise ValueError("An approved source binding differs from the tag")
    return {**bindings, "comparison": comparison}


def _check_bootstrap(checkout, default_paths):
    if not private_path(checkout) or sys.path != [*default_paths, checkout]:
        raise ValueError("Invalid producer bootstrap import order")
    roots = _stdlib_roots()
    require_standard_zip(default_paths, roots[0])
    for name, module in tuple(sys.modules.items()):
        origin = getattr(module, "__file__", None)
        if origin is not None and name != "__main__" and not name.startswith("validation."):
            _stdlib_module(origin, roots)


def run_producer(checkout, stage, deployment_path, default_paths):
    """Run the entry against the fixed main-authorized paths and no substitutes."""
    if stage not in ("matrix", "fit"):
        raise ValueError("Invalid producer bootstrap stage")
    _check_bootstrap(checkout, default_paths)

    def reader(history, tag_object, revision):
        verified = _tagged_source_bindings(checkout, history, revision)
        if stage == "matrix":
            verified["historical_history"] = _HistoricalGitEvidence(history, revision)
        return verified

    authority = read_authority(checkout, stage, reader=reader)
    if type(authority) is not Authority:
        raise ValueError("The producer requires a stage authority")
    approval, _ = authority.authorizations["matrix"]
    if any(authority.extra[key] != approval[key + "_code_sha256"] for key in ("fit", "comparison")):
        raise ValueError("The source bindings differ from the verified authority")
    deployment = load_deployment(deployment_path, stage, authority.deployment_sha256, checkout)
    with Releases(lambda: ReleaseFailed("Producer evidence directory could not be closed")) as held:
        evidence = open_root(deployment["private_evidence_root"], "private_evidence")
        held.hold("private evidence", evidence.close)
        return _run_deployment(stage, authority, deployment, evidence, default_paths)


def _run_deployment(stage, authority, deployment, evidence, default_paths):
    environment = ProducerRuntime(authority, deployment, default_paths)
    sys.path[:] = environment.paths
    from validation.v03_fit_historical import produce_stage

    started = False

    def note_start():
        nonlocal started
        started = True

    try:
        with Releases(
            lambda: ReleaseFailed("Producer output directory could not be closed")
        ) as held:
            output = open_root(deployment["output_root"], "public_output")
            held.hold("public output", output.close)
            return produce_stage(
                stage, authority, deployment, output, evidence, environment, on_started=note_start
            )
    except BaseException as error:
        if started:
            _save_failure(evidence, stage, error)
        raise


def _save_failure(evidence, stage, error):
    """Attempt one private publication without replacing the original failure."""
    try:
        raw = canonical_json(
            {
                "stage": stage,
                "public_reason": PUBLIC_FAILURE,
                "exception": traceback.format_exception(error),
            }
        )
        write_private_evidence(evidence, stage, f"v03-{stage}-failure.json", raw)
    except KeyboardInterrupt as interrupt:
        if interrupt is error:
            raise
        raise interrupt from error
    except BaseException:
        # An error during publication cannot replace the stage failure.
        pass


_PROVISION_ENTRY = "validation/v03_fit_environment.py"
_BUILD_PRIVATE = "v03-fit-build-private.json"
_BUILD_RECEIPT = "v03-fit-build-receipt.json"
_RUNTIME_PRIVATE = "v03-fit-private-runtime.json"


def _tagged_provision_context(checkout, default_paths):
    _check_bootstrap(checkout, default_paths)

    def reader(history, tag_object, revision):
        return tagged_fit_sources(checkout, history, revision)["tagged_sources"]

    tag = read_tag(checkout, reader=reader)
    if type(tag) is not TagAuthority:
        raise ValueError("Provisioning requires a tag-only authority")
    _require_provision_entry(checkout, tag.extra)
    return tag


def _require_provision_entry(checkout, tagged):
    path = checkout + "/" + _PROVISION_ENTRY
    main = sys.modules.get("__main__")
    if getattr(main, "__file__", None) != path or (
        sha256(read_private_file(path)).hexdigest() != tagged.get(_PROVISION_ENTRY)
    ):
        raise ValueError("The provisioning entry differs from the verified tag")


def _environment_reference(tag):
    return {"path": EXPECTATION_PATH, "sha256": sha256(tag.expectation).hexdigest()}


def _build_receipt(tag, checkout, output, wheel_path, private_pathname):
    identity = tag.tag_identity
    expectation = _expectation(tag.expectation)
    reference = _environment_reference(tag)
    if (
        any(
            not private_path(path) or _inside(path, checkout)
            for path in (output, wheel_path, private_pathname)
        )
        or _inside(private_pathname, output)
        or private_pathname.rpartition("/")[2] != _BUILD_PRIVATE
    ):
        raise ValueError("The build receipt paths are not canonical or private")
    raw = read_private_file(private_pathname)
    record = _shape(
        read_canonical(raw),
        ("nonce", "output_root", "wheel", "expectation_sha256", "interpreter"),
        "private build record",
    )
    root_identity = _shape(record["output_root"], ("path", "root_id_sha256"), "build output root")
    wheel = _private_core(record["wheel"])
    if (
        type(record["nonce"]) is not str
        or re.fullmatch("[0-9a-f]{32}", record["nonce"]) is None
        or record["expectation_sha256"] != reference["sha256"]
        or root_identity["path"] != output
        or wheel["archive"] != wheel_path
        or wheel["distribution"] != "virtualgpu"
        or not private_path(wheel["root"])
        or _inside(wheel["root"], checkout)
    ):
        raise ValueError("The private build record differs from the provisioning inputs")
    _require_interpreter(record["interpreter"], expectation["python"])
    wheel_sha = sha256(read_private_file(wheel_path)).hexdigest()
    modules, _ = _verified_core(wheel, wheel_sha, tag.extra)
    core = modules["virtualgpu._core"]
    if not core.endswith(tuple(EXTENSION_SUFFIXES)):
        raise ValueError("The formal wheel core is not a native member")
    with Releases(lambda: ReleaseFailed("Build receipt directory could not be closed")) as held:
        root = open_root(root_identity, "public_output")
        held.hold("build receipt output", root.close)
        receipt = {
            "identity": {
                **identity,
                # This is the agreed build of the verified tag. The loaded
                # extension proves its embedded identity during observation.
                "build": _declared_build(identity["revision"], wheel_sha),
            },
            "environment_expectation": reference,
            "python": expectation["python"],
            "private_build_sha256": sha256(raw).hexdigest(),
        }
        root.recheck()
        publish_exclusive(root.descriptor, _BUILD_RECEIPT, canonical_json(receipt))


def _archive_version(raw, distribution):
    with ZipFile(io.BytesIO(raw)) as wheel:
        names = [name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")]
        if len(names) != 1:
            raise ValueError("The formal wheel does not contain one METADATA member")
        metadata = BytesHeaderParser().parsebytes(wheel.read(names[0]))
    versions = metadata.get_all("Version")
    if (
        metadata.get_all("Name") != [distribution]
        or versions is None
        or len(versions) != 1
        or not versions[0]
    ):
        raise ValueError("The formal wheel distribution or version is unavailable")
    return versions[0]


def _observe_provisioning(tag, checkout, default_paths, args):
    if not private_path(args.private_output) or _inside(args.private_output, checkout):
        raise ValueError("The runtime observation output must be outside the checkout")
    if len(dict(args.library)) != len(args.library):
        raise ValueError("The runtime observation has duplicate library roles")
    formal = {
        "distribution": "virtualgpu",
        "archive": args.formal_wheel,
        "root": args.formal_root,
        "modules": args.module,
    }
    dependencies = [
        {"distribution": name, "wheel": wheel, "root": root}
        for name, wheel, root in getattr(args, "dependency_wheel", ())
    ]
    runtime = {
        "interpreter": args.interpreter,
        "numpy_wheel": args.numpy_wheel,
        "numpy_root": args.numpy_root,
        "formal_wheel": formal,
        "dependency_wheels": dependencies,
        "libraries": dict(args.library),
        "standard_library": {"roots": _stdlib_roots()},
        "import_paths": [
            *default_paths,
            args.numpy_root,
            args.formal_root,
            *(row["root"] for row in dependencies),
            checkout,
        ],
    }
    _require_wheel_locations(runtime, checkout)
    wheel_raw = read_private_file(args.formal_wheel)
    wheel_sha = sha256(wheel_raw).hexdigest()
    formal["version"] = _archive_version(wheel_raw, "virtualgpu")
    tag_identity = tag.tag_identity
    identity = {
        **tag_identity,
        "build": _declared_build(tag_identity["revision"], wheel_sha),
    }
    checked = _RuntimeChecks(
        identity,
        checkout,
        runtime,
        _expectation(tag.expectation),
        tag.extra,
        default_paths,
        _PROVISION_ENTRY,
    )
    previous = sys.path[:]
    try:
        sys.path[:] = checked.paths
        # Load the producer's closure before sampling the observation, just as
        # the matrix and fit entry do. Importing it does not compute any rows.
        from validation import v03_fit_historical

        if v03_fit_historical.__file__ != checkout + "/validation/v03_fit_historical.py":
            raise ValueError("The producer module was loaded from a different checkout")
        observed = checked.snapshot()
    finally:
        sys.path[:] = previous
    record = {
        "nonce": os.urandom(16).hex(),
        "revision": tag_identity["revision"],
        "environment_expectation": _environment_reference(tag),
        "formal_wheel_sha256": wheel_sha,
        "observation": observed,
    }
    with Releases(
        lambda: ReleaseFailed("Runtime observation directory could not be closed")
    ) as held:
        directory = held.acquire(open_directory, args.private_output)
        publish_exclusive(directory, _RUNTIME_PRIVATE, canonical_json(record))


def run_provisioning(checkout, default_paths, args):
    if args.command not in ("build-receipt", "observe-runtime"):
        raise ValueError("Unknown provisioning command")
    tag = _tagged_provision_context(checkout, default_paths)
    if args.command == "build-receipt":
        _build_receipt(tag, checkout, args.public_output, args.formal_wheel, args.private_build)
    else:
        _observe_provisioning(tag, checkout, default_paths, args)


class _ProvisionArguments(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, allow_abbrev=False, **kwargs)

    def error(self, message):
        self.exit(2, "Use the fixed fitting environment command and its required operands\n")


class _StoreOnce(argparse.Action):
    def __init__(self, option_strings, dest, *, group_width=0, **kwargs):
        kwargs["default"] = argparse.SUPPRESS
        super().__init__(option_strings, dest, **kwargs)
        self.group_width = group_width

    def __call__(self, parser, namespace, values, option_string=None):
        if hasattr(namespace, self.dest):
            parser.error("Duplicate option")
        if self.group_width:
            if len(values) % self.group_width:
                parser.error("Incomplete option group")
            values = [
                values[start : start + self.group_width]
                for start in range(0, len(values), self.group_width)
            ]
        setattr(namespace, self.dest, values)


def _provisioning_arguments():
    parser = _ProvisionArguments(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser(
        "build-receipt",
        description=(
            "Publish a static receipt for the verified tag and wheel bytes. "
            "The declared build commit, dirty status and result class are confirmed "
            "by the native build_info checks in observe-runtime and matrix/fit."
        ),
    )
    for option in ("public-output", "formal-wheel", "private-build"):
        build.add_argument("--" + option, required=True, action=_StoreOnce)
    observe = commands.add_parser("observe-runtime")
    for option in (
        "interpreter",
        "numpy-wheel",
        "numpy-root",
        "formal-wheel",
        "formal-root",
        "private-output",
    ):
        observe.add_argument("--" + option, required=True, action=_StoreOnce)
    observe.add_argument("--module", nargs="+", action=_StoreOnce, group_width=2, required=True)
    observe.add_argument("--library", nargs="+", action=_StoreOnce, group_width=2, required=True)
    observe.add_argument("--dependency-wheel", nargs="+", action=_StoreOnce, group_width=3)
    return parser


def _require_validation_namespace(checkout):
    # This check runs before importing anything from the checkout.
    validation = Path(checkout) / "validation"
    if not stat.S_ISDIR(validation.lstat().st_mode):
        raise ValueError("Expected a real validation directory")
    # Fixed transitive imports used by the two fitting authorization paths.
    modules = (
        "v03_fit_environment",
        "v03_approvals",
        "v03_artifacts",
        "v03_fit_closure",
        "v03_dependencies",
        "holdout",
    )
    suffixes = all_suffixes()
    alternatives = [
        stem.with_name(stem.name + suffix)
        for stem in (validation, validation / "__init__")
        for suffix in suffixes
    ]
    for name in modules:
        if not stat.S_ISREG((validation / (name + ".py")).lstat().st_mode):
            raise ValueError("Expected a regular pre-authorization module")
        alternatives.append(validation / name)
        alternatives.extend(validation / (name + suffix) for suffix in suffixes if suffix != ".py")
    for alternative in alternatives:
        try:
            alternative.lstat()
        except FileNotFoundError:
            continue
        raise ValueError("The validation namespace is shadowed")


def _silence_output():
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        os.dup2(null, 2)
    finally:
        if null > 2:
            os.close(null)


def _main():
    signal.signal(signal.SIGINT, signal.default_int_handler)
    parser = _provisioning_arguments()
    args = parser.parse_args()
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        parser.exit(1, "Fitting environment provisioning requires -I -S -B\n")
    checkout = str(Path(__file__).absolute().parents[1])
    default_paths = list(sys.path)
    if checkout in default_paths:
        parser.exit(1, "Unexpected fitting environment import paths\n")
    failure = "Fitting environment provisioning stopped"
    stderr = fcntl.fcntl(2, fcntl.F_DUPFD_CLOEXEC, 3)
    try:
        _require_validation_namespace(checkout)
        _silence_output()
        sys.path.append(checkout)
        from validation.v03_fit_environment import run_provisioning

        run_provisioning(checkout, default_paths, args)
    except (Exception, SystemExit, KeyboardInterrupt) as error:
        os.write(stderr, (failure + "\n").encode("utf-8"))
        raise SystemExit(130 if isinstance(error, KeyboardInterrupt) else 1) from None
    finally:
        os.close(stderr)


if __name__ == "__main__":
    _main()
