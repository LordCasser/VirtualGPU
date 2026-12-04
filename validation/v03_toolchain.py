"""Verify the private, directly unpacked prediction toolchain before and after use."""

import base64
import csv
import hashlib
import io
import json
import os
import platform
import re
import stat
import sys
import sysconfig
import typing as _STDLIB_TYPING
from dataclasses import dataclass
from email.parser import BytesHeaderParser
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from validation.v03_artifacts import (
    Releases,
    open_directory,
    private_path,
    read_canonical,
    read_private_file,
)
from validation.v03_ptxas import TARGETS as PTXAS_TARGETS
from validation.v03_ptxas import PtxasPin
from validation.v03_score_code import SCORE_CODE as SCORE_CODE

# Empty private directories, the in-wheel backend, and ordinary process settings.
# An explicit freeze must still supply and match each value used by the runner.
ENVIRONMENT_KEYS = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "HOME",
        "LANG",
        "LC_ALL",
        "PATH",
        "TMPDIR",
        "TZ",
        "TRITON_BACKENDS_IN_TREE",
        "TRITON_CACHE_DIR",
    }
)

# Pin bootstrap stdlib typing and its deprecated io/re aliases once before any wheel is loaded.
STDLIB_TYPING_REFS = (
    _STDLIB_TYPING,
    getattr(_STDLIB_TYPING, "io", None),
    getattr(_STDLIB_TYPING, "re", None),
)

APPROVED_ARCH = "x86_64"
APPROVED_MAXSIZE = 2**63 - 1
_ABI3_PY_TAG_RE = re.compile(r"cp3([2-9]|[1-9][0-9]+)")
_MANYLINUX_2_RE = re.compile(r"manylinux_2_([5-9]|[1-9][0-9]+)_x86_64")
_GLIBC_VERSION_RE = re.compile(r"glibc (0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:\.[0-9]+)?")
_UNSET = object()

PEP503_RUN_RE = re.compile(r"[-_.]+")
PEP508_NAME_RE = re.compile(r"([A-Za-z0-9]|[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9])", re.ASCII)
_REPO_COMPONENT_RE = re.compile(r"[A-Za-z0-9._][A-Za-z0-9._+-]*")


def require_approved_x86_64_interpreter(*, plat_system=None, machine=None, maxsize=None):
    """Require a 64-bit x86_64 Linux interpreter before any platform or wheel tag check."""
    if plat_system is None:
        plat_system = sys.platform
    if machine is None:
        machine = platform.machine()
    if maxsize is None:
        maxsize = sys.maxsize
    if plat_system != "linux" or machine != APPROVED_ARCH or maxsize != APPROVED_MAXSIZE:
        raise ValueError(
            "Requires a 64-bit x86_64 Linux interpreter "
            "(platform.machine() == 'x86_64' and sys.maxsize == 2**63 - 1)"
        )


def host_glibc_version():
    """Return host glibc (major, minor) from CS_GNU_LIBC_VERSION, or None if unavailable."""
    try:
        raw = os.confstr("CS_GNU_LIBC_VERSION")
    except (AttributeError, ValueError, OSError):
        return None
    if type(raw) is not str:
        return None
    match = _GLIBC_VERSION_RE.fullmatch(raw)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def linux_x86_64_platform_tag_compatible(plat_tag, glibc_version):
    """Accept only closed canonical Linux x86_64 platform tags compatible with host glibc."""
    if plat_tag == "linux_x86_64":
        return True
    if (
        glibc_version is None
        or type(glibc_version) is not tuple
        or len(glibc_version) != 2
        or type(glibc_version[0]) is not int
        or type(glibc_version[1]) is not int
        or glibc_version[0] != 2
    ):
        return False
    glibc_minor = glibc_version[1]
    legacy = {
        "manylinux1_x86_64": 5,
        "manylinux2010_x86_64": 12,
        "manylinux2014_x86_64": 17,
    }
    if plat_tag in legacy:
        return glibc_minor >= legacy[plat_tag]
    ml_match = _MANYLINUX_2_RE.fullmatch(plat_tag)
    if ml_match is not None:
        req_minor = int(ml_match.group(1))
        return 5 <= req_minor <= glibc_minor
    return False


def wheel_tag_compatible(
    tag,
    *,
    py_major=None,
    py_minor=None,
    is_cpython=None,
    plat_system=None,
    machine=None,
    maxsize=None,
    glibc_version=_UNSET,
):
    """Check one wheel Tag against the closed approved allowlist for 64-bit x86_64 Linux CPython."""
    if py_major is None:
        py_major = sys.version_info.major
    if py_minor is None:
        py_minor = sys.version_info.minor
    if is_cpython is None:
        is_cpython = platform.python_implementation().lower() == "cpython"
    if plat_system is None:
        plat_system = sys.platform
    if machine is None:
        machine = platform.machine()
    if maxsize is None:
        maxsize = sys.maxsize
    if glibc_version is _UNSET:
        glibc_version = host_glibc_version()
    if (
        plat_system != "linux"
        or machine != APPROVED_ARCH
        or maxsize != APPROVED_MAXSIZE
        or not is_cpython
        or type(tag) is not str
        or tag.count("-") != 2
    ):
        return False
    py_tag, abi_tag, plat_tag = tag.split("-")
    cp_exact = f"cp{py_major}{py_minor}"

    if abi_tag == "none":
        return plat_tag == "any" and py_tag in (f"py{py_major}", f"py{py_major}{py_minor}")
    if plat_tag == "any":
        return False
    if abi_tag == cp_exact:
        return py_tag == cp_exact and linux_x86_64_platform_tag_compatible(plat_tag, glibc_version)
    if abi_tag == "abi3":
        if py_major != 3:
            return False
        match = _ABI3_PY_TAG_RE.fullmatch(py_tag)
        if match is None or not (2 <= int(match.group(1)) <= py_minor):
            return False
        return linux_x86_64_platform_tag_compatible(plat_tag, glibc_version)
    return False


def verify_wheel_interpreter_tag(
    archive_source,
    *,
    py_major=None,
    py_minor=None,
    is_cpython=None,
    plat_system=None,
    machine=None,
    maxsize=None,
    glibc_version=_UNSET,
):
    """Require 64-bit x86_64 Linux interpreter and at least one compatible Tag in .dist-info/WHEEL."""
    require_approved_x86_64_interpreter(plat_system=plat_system, machine=machine, maxsize=maxsize)
    zip_target = (
        io.BytesIO(archive_source)
        if isinstance(archive_source, (bytes, bytearray))
        else Path(archive_source)
    )
    with ZipFile(zip_target) as archive:
        names = [item.filename for item in archive.infolist() if not item.is_dir()]
        wheels = [name for name in names if name.endswith(".dist-info/WHEEL")]
        if len(wheels) != 1 or len(PurePosixPath(wheels[0]).parts) != 2:
            raise ValueError("Wheel requires a unique .dist-info/WHEEL file")
        meta = BytesHeaderParser().parsebytes(archive.read(wheels[0]))
    tags = meta.get_all("Tag")
    if not tags or not any(
        wheel_tag_compatible(
            tag.strip(),
            py_major=py_major,
            py_minor=py_minor,
            is_cpython=is_cpython,
            plat_system=plat_system,
            machine=machine,
            maxsize=maxsize,
            glibc_version=glibc_version,
        )
        for tag in tags
    ):
        raise ValueError("Wheel Python/ABI/platform tag is incompatible with the interpreter")


def normalize_distribution_name(name):
    """PEP 503 distribution name normalization: lowercase; runs of '-', '_', '.' -> '-'."""
    return PEP503_RUN_RE.sub("-", name).lower()


def is_valid_pep508_distribution_name(name):
    """DECISIONS-32 item 2: ASCII PEP 508 distribution name pattern."""
    return type(name) is str and PEP508_NAME_RE.fullmatch(name) is not None


def check_wheel_distribution_names(names, *, forbidden_normalized=frozenset({"virtualgpu"})):
    """Enforce PEP 508 spelling, exact uniqueness, PEP 503 uniqueness, and forbidden names."""
    seen_exact = set()
    seen_normalized = set()
    for dist in names:
        if not is_valid_pep508_distribution_name(dist):
            raise ValueError(f"Invalid PEP 508 distribution name: {dist!r}")
        if dist in seen_exact:
            raise ValueError(f"Duplicate distribution name: {dist}")
        norm = normalize_distribution_name(dist)
        if norm in forbidden_normalized:
            raise ValueError(f"Reserved distribution name is disallowed: {dist}")
        if norm in seen_normalized:
            raise ValueError(f"Duplicate PEP 503 normalized distribution: {dist}")
        seen_exact.add(dist)
        seen_normalized.add(norm)


def path_is_equal_or_inside(path_str, root_str):
    """Return True iff normalized POSIX path_str equals or lies inside root_str (component-wise)."""
    path_parts = PurePosixPath(path_str).parts
    root_parts = PurePosixPath(root_str).parts
    return len(path_parts) >= len(root_parts) and path_parts[: len(root_parts)] == root_parts


def check_wheel_path_and_root_disjointness(wheel_paths, wheel_roots):
    """Enforce DECISIONS-29C item 1 on normalized POSIX wheel paths and roots (component-wise)."""
    if len(set(wheel_paths)) != len(wheel_paths):
        raise ValueError("Wheel archive paths must be pairwise distinct")
    for index, root_a in enumerate(wheel_roots):
        for root_b in wheel_roots[index + 1 :]:
            if path_is_equal_or_inside(root_a, root_b) or path_is_equal_or_inside(root_b, root_a):
                raise ValueError(
                    "Wheel roots must not equal, contain, or lie inside another wheel root"
                )
    for wheel_path in wheel_paths:
        for wheel_root in wheel_roots:
            if path_is_equal_or_inside(wheel_path, wheel_root):
                raise ValueError("Wheel archive path must not equal or lie inside any wheel root")


def check_wheel_paths_outside_checkout(checkout, wheel_paths, wheel_roots):
    """Enforce DECISIONS-36 item 2: every wheel archive and unpacked root must lie outside checkout."""
    for wheel_path in wheel_paths:
        if path_is_equal_or_inside(wheel_path, checkout) or path_is_equal_or_inside(
            checkout, wheel_path
        ):
            raise ValueError("Wheel archive path must lie outside the checkout")
    for wheel_root in wheel_roots:
        if path_is_equal_or_inside(wheel_root, checkout) or path_is_equal_or_inside(
            checkout, wheel_root
        ):
            raise ValueError("Wheel root must lie outside the checkout")


def require_no_validation_package_members(members, *, label="Approved wheel"):
    """DECISIONS-29 item 5 / 29C item 2: no wheel may contain a top-level validation package."""
    for member in members:
        top = PurePosixPath(member).parts[0]
        if top == "validation" or top.startswith("validation."):
            raise ValueError(f"{label} must not contain a validation package or module")


def actual_standard_library():
    """Derive SCHEMAS-v10 §5 ordered standard-library roots without resolving symlinks."""
    stdlib = sysconfig.get_path("stdlib")
    platstdlib = sysconfig.get_path("platstdlib")
    candidates = [stdlib, platstdlib, f"{platstdlib}/lib-dynload"]
    ordered = []
    for item in candidates:
        if type(item) is not str or not item:
            raise ValueError("Interpreter could not report standard library roots")
        if item not in ordered:
            ordered.append(item)
    return ordered


def repo_relative_path(value):
    """SCHEMAS-v10 §1 component grammar for repository-relative source file paths."""
    if type(value) is not str or not value or value.startswith("/"):
        return False
    parts = value.split("/")
    return all(
        _REPO_COMPONENT_RE.fullmatch(part) is not None and part not in (".", "..") for part in parts
    )


def verify_real_directory(path):
    """Verify a canonical private path opens as a real directory without following symlinks."""
    if not private_path(path):
        raise ValueError("Directory path is not written canonically")
    with Releases(lambda: ValueError("Directory descriptor could not be closed")) as held:
        held.acquire(open_directory, path)


def verify_standard_library_roots(standard_library, actual_stdlib):
    """Verify StandardLibrary = {roots: str[]} against the running interpreter's real directories."""
    if type(standard_library) is not dict or set(standard_library) != {"roots"}:
        raise ValueError("StandardLibrary must contain exact key roots")
    roots = standard_library["roots"]
    if (
        type(roots) is not list
        or not roots
        or any(type(item) is not str for item in roots)
        or len(set(roots)) != len(roots)
    ):
        raise ValueError("StandardLibrary roots must be a non-empty list of unique strings")
    for item in roots:
        if PACKAGE_DIRECTORIES & set(item.split("/")):
            raise ValueError("StandardLibrary root may not name a package directory")
        verify_real_directory(item)
    if roots != actual_stdlib:
        raise ValueError("StandardLibrary roots differ from the running interpreter")


def verify_import_paths(
    import_paths,
    default_sys_path,
    wheel_roots,
    checkout,
    actual_stdlib,
    *,
    label="Geometry",
):
    """Verify import_paths order, standard zip absence, and DECISIONS-32 item 1 package-dir rules."""
    from validation.v03_approvals import require_standard_zip

    if (
        type(import_paths) is not list
        or not import_paths
        or any(type(item) is not str for item in import_paths)
        or len(set(import_paths)) != len(import_paths)
    ):
        raise ValueError(f"{label} import_paths must be a non-empty list of unique strings")
    roots = [wheel_roots] if type(wheel_roots) is str else list(wheel_roots)
    approved_wheel_roots = set(roots)
    for item in default_sys_path:
        if type(item) is not str or (PACKAGE_DIRECTORIES & set(item.split("/"))):
            raise ValueError("Default interpreter import path may not include a package directory")
    for item in import_paths:
        if item not in approved_wheel_roots and (PACKAGE_DIRECTORIES & set(item.split("/"))):
            raise ValueError(
                f"{label} import_paths outside approved wheel roots may not include a package directory"
            )
    require_standard_zip(default_sys_path, actual_stdlib[0])
    zip_entry = require_standard_zip(import_paths, actual_stdlib[0])
    if (
        len(set(roots)) != len(roots)
        or checkout in roots
        or any(root in default_sys_path for root in roots)
    ):
        raise ValueError(f"{label} wheel roots must be distinct from defaults and checkout")
    expected_len = len(default_sys_path) + len(roots) + 1
    if (
        len(import_paths) != expected_len
        or import_paths[: len(default_sys_path)] != list(default_sys_path)
        or import_paths[-1] != checkout
    ):
        raise ValueError(
            f"{label} import_paths must keep default paths first, wheel roots in the middle, and checkout last"
        )
    middle = import_paths[len(default_sys_path) : -1]
    if len(middle) != len(set(middle)) or set(middle) != set(roots):
        raise ValueError(
            f"{label} import_paths must include the core wheel root and every dependency root once each"
        )
    for item in import_paths:
        if item != zip_entry:
            verify_real_directory(item)


def verify_reviewed_sources(reviewed_sources, checkout, tag_blobs, allowed_paths):
    """Verify ReviewedSources against exact tag blobs and working tree bytes."""
    from validation.v03_approvals import read_checkout_file

    if type(reviewed_sources) is not list or not reviewed_sources:
        raise ValueError("ReviewedSources must be a non-empty list")
    by_module = {}
    by_path = {}
    seen_modules = []
    for entry in reviewed_sources:
        if type(entry) is not dict or set(entry) != {"module", "path", "sha256"}:
            raise ValueError("ReviewedSource must contain exact keys module, path, sha256")
        mod = entry["module"]
        rel = entry["path"]
        digest = entry["sha256"]
        if mod in ("__main__", "__mp_main__"):
            raise ValueError(f"Reserved entry module name cannot appear in reviewed_sources: {mod}")
        if (
            type(mod) is not str
            or MODULE.fullmatch(mod) is None
            or not repo_relative_path(rel)
            or type(digest) is not str
            or DIGEST.fullmatch(digest) is None
        ):
            raise ValueError("ReviewedSource has invalid module, path, or sha256")
        if rel not in allowed_paths or rel not in tag_blobs:
            raise ValueError(f"ReviewedSource path is outside the approved closure: {rel}")
        if hashlib.sha256(tag_blobs[rel]).hexdigest() != digest:
            raise ValueError(f"ReviewedSource digest differs from tag blob: {rel}")
        working = read_checkout_file(checkout, rel)
        if hashlib.sha256(working).hexdigest() != digest:
            raise ValueError(f"Checkout source differs from tag blob: {rel}")
        seen_modules.append(mod)
        by_module[mod] = (rel, digest)
        by_path[rel] = digest
    if seen_modules != sorted(set(seen_modules)):
        raise ValueError("ReviewedSources must be unique and sorted by module")
    return by_module, by_path


def verify_bootstrap_typing_refs(expected_typing_refs=STDLIB_TYPING_REFS):
    """Verify sys.modules typing and typing.io/re match the pre-wheel-load pinned references."""
    expected_typing, expected_typing_io, expected_typing_re = expected_typing_refs
    if (
        sys.modules.get("typing") is not expected_typing
        or expected_typing_io is None
        or expected_typing_re is None
        or getattr(expected_typing, "io", None) is not expected_typing_io
        or getattr(expected_typing, "re", None) is not expected_typing_re
        or ("typing.io" in sys.modules and sys.modules["typing.io"] is not expected_typing_io)
        or ("typing.re" in sys.modules and sys.modules["typing.re"] is not expected_typing_re)
    ):
        raise ValueError("Stdlib typing or its io/re aliases were altered before loading wheels")


def verify_stdlib_typing_file(typing_module, stdlib_paths):
    """Check that bootstrap stdlib typing.__file__ is an ordinary file inside stdlib_paths."""
    parent_file = getattr(typing_module, "__file__", None)
    if type(parent_file) is not str:
        return False
    parent_path = Path(parent_file)
    return (
        parent_path.is_absolute()
        and parent_path.resolve() == parent_path
        and parent_path.is_file()
        and not (PACKAGE_DIRECTORIES & set(parent_path.parts))
        and any(parent_path.is_relative_to(root) for root in stdlib_paths)
    )


def verify_process_loaded_modules(
    modules,
    core_root,
    core_members,
    checkout,
    reviewed_by_module,
    reviewed_by_path,
    actual_stdlib,
    *,
    entry_relative_path=None,
    extra_wheel_roots=None,
    forbidden_top_modules=frozenset(),
    expected_typing_refs=STDLIB_TYPING_REFS,
):
    """Verify every loaded module against core wheel, extra wheels, reviewed sources, and stdlib."""
    from validation.v03_approvals import read_checkout_file

    expected_typing, expected_typing_io, expected_typing_re = expected_typing_refs
    core_root_path = Path(core_root) if core_root is not None else None
    extra_root_pairs = (
        tuple((Path(root), members) for root, members in extra_wheel_roots.items())
        if extra_wheel_roots
        else ()
    )
    checkout_path = Path(checkout)
    stdlib_paths = tuple(Path(item) for item in actual_stdlib)
    for name, module in list(modules.items()):
        top = name.partition(".")[0]
        if top in forbidden_top_modules:
            raise ValueError(f"Forbidden package loaded in geometry process: {name}")
        # Unconditionally verify reserved __main__ / __mp_main__ BEFORE any origin classification.
        if name in ("__main__", "__mp_main__"):
            main_mod = modules.get("__main__")
            if name == "__mp_main__" and (main_mod is None or module is not main_mod):
                raise ValueError("Loaded __mp_main__ must be the exact __main__ entry module")
            entry_origin = getattr(module, "__file__", None)
            if type(entry_origin) is not str:
                raise ValueError(f"Entry {name} file is not an ordinary reviewed entry script")
            entry_path = Path(entry_origin)
            if (
                not entry_path.is_absolute()
                or entry_path.resolve() != entry_path
                or not entry_path.is_file()
                or not entry_path.is_relative_to(checkout_path)
            ):
                raise ValueError(f"Entry {name} file is outside the reviewed checkout")
            rel = entry_path.relative_to(checkout_path).as_posix()
            if (
                entry_relative_path is not None and rel != entry_relative_path
            ) or rel not in reviewed_by_path:
                raise ValueError(f"Entry {name} file differs from the approved entry script")
            expected_sha = reviewed_by_path[rel]
            if expected_sha is not None:
                working = read_checkout_file(checkout, rel)
                if hashlib.sha256(working).hexdigest() != expected_sha:
                    raise ValueError(f"Entry {name} file changed from reviewed digest")
            continue
        # Verify stdlib typing and its io/re aliases against pre-wheel-load pinned references.
        if name == "typing":
            if (
                module is not expected_typing
                or expected_typing_io is None
                or expected_typing_re is None
                or getattr(module, "io", None) is not expected_typing_io
                or getattr(module, "re", None) is not expected_typing_re
            ):
                raise ValueError(
                    "Loaded typing module or its io/re attributes differ from bootstrap stdlib typing"
                )
        if name in ("typing.io", "typing.re"):
            sub = name.partition(".")[2]
            expected_alias = expected_typing_io if sub == "io" else expected_typing_re
            if (
                expected_alias is None
                or module is not expected_alias
                or getattr(module, "__file__", None) is not None
                or getattr(module, "__spec__", None) is not None
                or modules.get("typing") is not expected_typing
                or getattr(expected_typing, sub, None) is not expected_alias
                or not verify_stdlib_typing_file(expected_typing, stdlib_paths)
            ):
                raise ValueError(f"Loaded {name} differs from bootstrap stdlib typing alias")
            continue
        origin = getattr(module, "__file__", None)
        if origin is None:
            spec_origin = getattr(getattr(module, "__spec__", None), "origin", None)
            if name == "validation" and spec_origin is None:
                if list(getattr(module, "__path__", ())) != [f"{checkout}/validation"]:
                    raise ValueError("Namespace package validation path differs from checkout")
                continue
            if spec_origin not in BUILTIN_ORIGINS:
                raise ValueError(f"Loaded module has no reviewed origin: {name}")
            continue
        if type(origin) is not str:
            raise ValueError(f"Loaded module has non-string __file__: {name}")
        path = Path(origin)
        if not path.is_absolute() or path.resolve() != path or not path.is_file():
            raise ValueError(f"Loaded module is not an ordinary absolute file: {name}")
        if core_root_path is not None and top == "virtualgpu":
            if not path.is_relative_to(core_root_path):
                raise ValueError(
                    f"virtualgpu module was not loaded from the verified core wheel: {name}"
                )
            rel = path.relative_to(core_root_path).as_posix()
            if rel not in core_members:
                raise ValueError(f"virtualgpu module is absent from verified wheel members: {name}")
            continue
        if core_root_path is not None and path.is_relative_to(core_root_path):
            rel = path.relative_to(core_root_path).as_posix()
            if rel not in core_members:
                raise ValueError(f"Wheel module is absent from verified members: {name}")
            continue
        matched_extra = False
        for dep_root_path, dep_members in extra_root_pairs:
            if path.is_relative_to(dep_root_path):
                rel = path.relative_to(dep_root_path).as_posix()
                if rel not in dep_members:
                    raise ValueError(
                        f"Dependency wheel module is absent from verified members: {name}"
                    )
                matched_extra = True
                break
        if matched_extra:
            continue
        if path.is_relative_to(checkout_path):
            rel = path.relative_to(checkout_path).as_posix()
            if rel not in reviewed_by_path:
                raise ValueError(f"Loaded repository module is not in reviewed_sources: {name}")
            expected_sha = reviewed_by_path[rel]
            if reviewed_by_module is not None:
                expected = reviewed_by_module.get(name)
                if expected != (rel, expected_sha):
                    raise ValueError(f"Loaded repository module mapping mismatch: {name}")
            if expected_sha is not None:
                working = read_checkout_file(checkout, rel)
                if hashlib.sha256(working).hexdigest() != expected_sha:
                    raise ValueError(f"Loaded repository file changed from reviewed digest: {name}")
            continue
        if PACKAGE_DIRECTORIES & set(path.parts) or not any(
            path.is_relative_to(root) for root in stdlib_paths
        ):
            raise ValueError(f"Loaded module is outside the reviewed toolchain: {name}")


@dataclass(frozen=True)
class WheelPin:
    archive: Path
    sha256: str
    root: Path
    distribution: str
    version: str
    # Distribution and import names can differ, and native modules may be nested.
    module_files: tuple[tuple[str, str], ...]

    def verify(self):
        with self.archive.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != self.sha256:
                raise ValueError("Wheel archive SHA-256 mismatch")
            source.seek(0)
            members = wheel_members(source, self.distribution, self.version)
        if _directory_files(self.root) != members:
            raise ValueError(
                "Unpacked wheel file tree, mode or bytes differ from the reviewed wheel"
            )
        for module, name in self.module_files:
            if not module or name not in members:
                raise ValueError("Invalid wheel module binding")
        return members


def _encoded(digest):
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _member_name(name):
    path = PurePosixPath(name)
    if (
        not path.parts
        or name != path.as_posix()
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or "\x00" in name
    ):
        raise ValueError("Noncanonical wheel entry")
    if (
        "__pycache__" in path.parts
        or path.suffix in (".pyc", ".pth", ".egg-link")
        or any(part.startswith("__editable__") or part.endswith(".data") for part in path.parts)
        or path.name == "direct_url.json"
    ):
        raise ValueError("Wheel entry requires an unregistered install or import mechanism")
    return name


def wheel_members(source, distribution, version):
    files = {}
    with ZipFile(source) as archive:
        for item in archive.infolist():
            name = _member_name(item.filename.removesuffix("/") if item.is_dir() else item.filename)
            mode = item.external_attr >> 16
            kind = stat.S_IFMT(mode)
            if kind not in (0, stat.S_IFDIR if item.is_dir() else stat.S_IFREG):
                raise ValueError("Wheel contains a special file")
            if item.is_dir():
                continue
            if name in files:
                raise ValueError("Duplicate wheel entry")
            with archive.open(item) as stream:
                files[name] = (
                    _encoded(hashlib.file_digest(stream, "sha256").digest()),
                    item.file_size,
                    bool(mode & 0o111),
                )
        records = [name for name in files if name.endswith(".dist-info/RECORD")]
        if len(records) != 1 or len(PurePosixPath(records[0]).parts) != 2:
            raise ValueError("Wheel requires a unique RECORD")
        record = records[0]
        metadata_name = record.removesuffix("RECORD") + "METADATA"
        if metadata_name not in files:
            raise ValueError("Wheel METADATA is missing")
        metadata = BytesHeaderParser().parsebytes(archive.read(metadata_name))
        if metadata.get_all("Name") != [distribution] or metadata.get_all("Version") != [version]:
            raise ValueError("Wheel name or version differs from its audited identity")
        rows = archive.read(record).decode("utf-8")
    entries = {}
    for name, digest, size in csv.reader(io.StringIO(rows)):
        _member_name(name)
        if name in entries or name not in files:
            raise ValueError("Wheel RECORD contains a duplicate or absent entry")
        file_digest, length, executable = files[name]
        expected = ("", "") if name == record else ("sha256=" + file_digest, str(length))
        if (digest, size) != expected:
            raise ValueError("Wheel RECORD digest or size mismatch")
        entries[name] = (file_digest, executable)
    if entries.keys() != files.keys():
        raise ValueError("Wheel contains entries absent from RECORD")
    return entries


def _directory_files(root):
    if not root.is_absolute() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("Wheel root must be an absolute ordinary directory")
    files = {}
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            name = _member_name(path.relative_to(root).as_posix())
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                pending.append(path)
            elif stat.S_ISREG(mode):
                with path.open("rb") as stream:
                    files[name] = (
                        _encoded(hashlib.file_digest(stream, "sha256").digest()),
                        bool(mode & 0o111),
                    )
            else:
                raise ValueError("Unpacked wheel contains a link or special file")
    return files


def verify_imports(wheels, modules, import_paths, expected_paths):
    if tuple(import_paths) != tuple(expected_paths):
        raise ValueError("Unreviewed Python import path")
    bindings = {name: wheel.root / path for wheel in wheels for name, path in wheel.module_files}
    if len(bindings) != sum(len(wheel.module_files) for wheel in wheels):
        raise ValueError("Overlapping wheel module bindings")
    for name, path in bindings.items():
        module = modules.get(name)
        if module is None or getattr(module, "__file__", None) != str(path):
            raise ValueError(f"Package import origin differs from the reviewed wheel: {name}")
        if path.name == "__init__.py" and list(getattr(module, "__path__", ())) != [
            str(path.parent)
        ]:
            raise ValueError(f"Package import search path differs from the reviewed wheel: {name}")
    for name, module in modules.items():
        parents = [package for package in bindings if name.startswith(package + ".")]
        if parents and name not in bindings:
            parent = bindings[max(parents, key=len)].parent
            origin = getattr(module, "__file__", None)
            if (
                not origin
                or not Path(origin).is_relative_to(parent)
                or Path(origin).resolve() != Path(origin)
                or not Path(origin).is_file()
            ):
                raise ValueError(f"Nested module origin differs from the reviewed wheel: {name}")


def verify_environment(environment, frozen_environment):
    # The dedicated process gets an exact allowlist, including loader variables.
    if set(frozen_environment) - ENVIRONMENT_KEYS:
        raise ValueError("The toolchain environment admits an unreviewed override")
    if frozen_environment.get("TRITON_BACKENDS_IN_TREE") != "1":
        raise ValueError("Prediction requires the reviewed in-wheel backend")
    if frozen_environment.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Prediction requires an empty CUDA_VISIBLE_DEVICES")
    if dict(environment) != dict(frozen_environment):
        raise ValueError("The prediction environment differs from its freeze")


def verify_startup(flags, environment, frozen_environment, import_paths, expected_paths):
    if not (flags.isolated and flags.no_site and flags.dont_write_bytecode):
        raise ValueError("Use a dedicated Python process with -I -S -B")
    verify_environment(environment, frozen_environment)
    if tuple(import_paths) != tuple(expected_paths):
        raise ValueError("Unreviewed Python import path")
    roots = []
    for key in ("HOME", "TMPDIR", "TRITON_CACHE_DIR"):
        value = environment.get(key)
        if not value:
            raise ValueError(f"Missing private prediction directory: {key}")
        path = Path(value)
        if (
            not path.is_absolute()
            or path.resolve() != path
            or not path.is_dir()
            or path.stat().st_mode & 0o077
            or any(path.iterdir())
        ):
            raise ValueError(f"Prediction directory must be empty and private: {key}")
        roots.append(path)
    if len(set(roots)) != len(roots):
        raise ValueError("Prediction HOME, temporary files and cache need distinct directories")


@dataclass(frozen=True)
class NativePin:
    """Private identity for a reviewed interpreter, loader or library outside a wheel."""

    path: Path
    sha256: str

    def verify(self):
        if not self.path.is_absolute() or self.path.resolve(strict=True) != self.path:
            raise ValueError("A native toolchain path must name an ordinary absolute file")
        fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("Invalid native toolchain file")
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            after = self.path.stat(follow_symlinks=False)
            identity = _file_stamp(before)
            if (
                _file_stamp(after) != identity
                or _file_stamp(os.fstat(stream.fileno())) != identity
                or digest != self.sha256
            ):
                raise ValueError("Native toolchain file changed or digest mismatch")
        return identity


def _file_stamp(info):
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def observe_ptxas(pin, triton_path, bundled_path, *, tool_outputs=None):
    if any(Path(path) != pin.path for path in (triton_path, bundled_path)):
        raise ValueError("Triton and the verbose assembler must select the same frozen ptxas")
    return pin.probe_version(tool_outputs=tool_outputs)


def verify_toolchain(
    wheels,
    modules,
    import_paths,
    expected_paths,
    environment,
    frozen_environment,
    assemblers,
    native_files,
):
    """Observe the verified toolchain at one boundary of the dedicated process."""
    verify_environment(environment, frozen_environment)
    for wheel in wheels:
        wheel.verify()
    verify_imports(wheels, modules, import_paths, expected_paths)
    return (
        tuple(observe_ptxas(*assembler) for assembler in assemblers),
        tuple(pin.verify() for pin in native_files),
    )


def require_unchanged_toolchain(before, after):
    if before != after:
        raise ValueError("Prediction toolchain file identities changed during the run")


# Tagged public expectation, private local binding and published receipt (SCHEMAS-v10 §9 A/B/C).
EXPECTATION = "validation/v03-prediction-toolchain.json"
EXPECTATION_STATUS = "prediction_toolchain_expected"
RECEIPT_STATUS = "prediction_toolchain_observed"
STARTUP_FLAGS = ("isolated", "no_site", "dont_write_bytecode")
# Fixed values keep the receipt free of locale, time zone and directory names.
PUBLIC_ENVIRONMENT = {
    "CUDA_VISIBLE_DEVICES": "",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "TRITON_BACKENDS_IN_TREE": "1",
    "TZ": "UTC",
}
PRIVATE_ENVIRONMENT = ENVIRONMENT_KEYS - PUBLIC_ENVIRONMENT.keys()
OBSERVED_FIELDS = ("python", "startup_flags", "wheels", "assemblers", "native_files", "environment")
EXPECTATION_FIELDS = ("status", "core", "git", *OBSERVED_FIELDS)
PRIVATE_TOOLCHAIN_FIELDS = (
    "wheels",
    "core",
    "import_paths",
    "repository",
    "standard_library",
    "reviewed_sources",
    "assemblers",
    "native_files",
    "environment",
)
RECEIPT_SCOPE = "Public projection. Private paths were verified only by the forecast process."
BOUNDARY_CHECKS = {"before": "matched", "after": "matched"}
# Roles are fixed names. A further role needs its own registered name here first.
NATIVE_ROLES = frozenset({"interpreter"})
CORE_MODULE = "virtualgpu._core"
DISTRIBUTION = PEP508_NAME_RE
VERSION = re.compile(r"[0-9]+(?:\.[0-9]+){0,3}[a-z0-9.+-]{0,24}")
PYTHON_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
MODULE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
COMMIT = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")
BUILTIN_ORIGINS = ("built-in", "frozen")


SAFE_PATH = re.compile(r"(?:/[A-Za-z0-9._][A-Za-z0-9._+-]*)+")
PACKAGE_DIRECTORIES = frozenset({"site-packages", "dist-packages"})


def safe_path(value):
    """A bound private path as written: ASCII, absolute, normalized, unambiguous."""
    return (
        type(value) is str
        and SAFE_PATH.fullmatch(value) is not None
        and not {".", ".."} & set(value.split("/"))
    )


def _path(value):
    if not safe_path(value):
        raise ValueError("Private toolchain binding: a bound path is not written canonically")
    return Path(value)


def _real_directory(value):
    """Require an existing directory that no symlink leads to at any level."""
    if not safe_path(value):
        raise ValueError("Directory is not written canonically")
    current = "/"
    for part in value.split("/")[1:]:
        current = os.path.join(current, part)
        if not stat.S_ISDIR(os.lstat(current).st_mode):
            raise ValueError("Directory path passes through a link or a file")


class ToolchainMismatch(ValueError):
    """Names only the failed rule. The cause is kept in `detail` for private evidence."""

    def __init__(self, rule, detail=None):
        super().__init__(f"Prediction toolchain check failed: {rule}")
        self.rule = rule
        self.detail = detail


def _checked(rule, check):
    # Operating system and tool errors quote private paths and raw tool output.
    try:
        return check()
    except Exception as error:
        raise ToolchainMismatch(rule, error) from None


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _text(pattern, value):
    return type(value) is str and pattern.fullmatch(value) is not None


def _json_object(raw, keys, label):
    record = read_canonical(raw)
    if type(record) is not dict or record.keys() != set(keys):
        raise ValueError(f"{label}: unexpected fields")
    return record


def _rows(rows, fields, key, label):
    """Require a nonempty list of text records in ascending order of a unique key."""
    if (
        type(rows) is not list
        or not rows
        or any(
            type(row) is not dict
            or row.keys() != set(fields)
            or any(type(value) is not str or not value for value in row.values())
            for row in rows
        )
    ):
        raise ValueError(f"{label}: unexpected records")
    names = [row[key] for row in rows]
    if names != sorted(set(names)):
        raise ValueError(f"{label}: records must be unique and sorted by {key}")
    return rows


def formal_build(build, revision):
    """Require the three-field formal build identity of one commit, with exact types."""
    if (
        type(build) is not dict
        or build.keys() != {"commit", "dirty", "result_class"}
        or not _text(COMMIT, revision)
        or build["commit"] != revision
        or build["dirty"] is not False
        or build["result_class"] != "formal"
    ):
        raise ValueError("Toolchain receipt: expected the formal build of the tagged revision")
    return build


def load_expectation(raw):
    """Parse canonical tagged validation/v03-prediction-toolchain.json (SCHEMAS-v10 §9 A)."""
    record = _json_object(raw, EXPECTATION_FIELDS, "Toolchain expectation")
    core, git_pin = record["core"], record["git"]
    if (
        type(core) is not dict
        or core.keys() != {"dirty", "result_class"}
        or core["dirty"] is not False
        or core["result_class"] != "formal"
    ):
        raise ValueError("Toolchain expectation: invalid core rule")
    if (
        type(git_pin) is not dict
        or git_pin.keys() != {"executable", "sha256"}
        or git_pin["executable"] != "/usr/bin/git"
        or not _text(DIGEST, git_pin["sha256"])
    ):
        raise ValueError("Toolchain expectation: invalid git pin")
    python, flags = record["python"], record["startup_flags"]
    if (
        record["status"] != EXPECTATION_STATUS
        or record["environment"] != PUBLIC_ENVIRONMENT
        or type(flags) is not dict
        or flags.keys() != set(STARTUP_FLAGS)
        or any(value is not True for value in flags.values())
        or type(python) is not dict
        or python.keys() != {"implementation", "version"}
        or python["implementation"] != "cpython"
        or not _text(PYTHON_VERSION, python["version"])
    ):
        raise ValueError("Toolchain expectation: unexpected status, interpreter or settings")
    wheels = _rows(
        record["wheels"], ("distribution", "version", "sha256"), "distribution", "Wheels"
    )
    assemblers = _rows(
        record["assemblers"],
        ("target", "basename", "sha256", "version_output_sha256"),
        "target",
        "Assemblers",
    )
    natives = _rows(record["native_files"], ("role", "sha256"), "role", "Native files")
    try:
        # Forecast wheels must allow numpy (no separate numpy_root), while forbidding virtualgpu.
        check_wheel_distribution_names(
            [row["distribution"] for row in wheels],
            forbidden_normalized=frozenset({"virtualgpu"}),
        )
    except ValueError as err:
        raise ValueError("Toolchain expectation: invalid distribution name") from err
    if any(not _text(VERSION, row["version"]) for row in wheels):
        raise ValueError("Toolchain expectation: invalid distribution version")
    digests = [row["sha256"] for row in (*wheels, *assemblers, *natives)]
    digests += [row["version_output_sha256"] for row in assemblers]
    if not all(_text(DIGEST, digest) for digest in digests):
        raise ValueError("Toolchain expectation: expected SHA-256 digests")
    if [(row["target"], row["basename"]) for row in assemblers] != sorted(
        (target, basename) for target, (basename, _) in PTXAS_TARGETS.items()
    ):
        raise ValueError("Toolchain expectation: expected one assembler for each registered target")
    roles = {row["role"] for row in natives}
    if not roles <= NATIVE_ROLES or "interpreter" not in roles:
        raise ValueError("Toolchain expectation: native files need registered roles")
    return record


@dataclass(frozen=True)
class PrivateToolchain:
    wheels: tuple
    core: dict
    import_paths: tuple
    repository: tuple
    assemblers: tuple
    native_files: tuple
    interpreter: Path
    environment: dict
    standard_library: tuple
    reviewed_sources: tuple


def _modules(rows):
    """A wheel must name the sorted unique modules that the forecast loads from it."""
    if (
        type(rows) is not list
        or not rows
        or any(
            type(row) is not list
            or len(row) != 2
            or not _text(MODULE, row[0])
            or type(row[1]) is not str
            or not row[1]
            for row in rows
        )
    ):
        raise ValueError("Private toolchain binding: expected registered module files")
    names = [row[0] for row in rows]
    if names != sorted(set(names)):
        raise ValueError(
            "Private toolchain binding: module files must be unique and sorted by module"
        )
    return tuple(map(tuple, rows))


def _directories(paths):
    if (
        type(paths) is not list
        or not paths
        or not all(map(safe_path, paths))
        or len(set(paths)) != len(paths)
    ):
        raise ValueError("Private toolchain binding: expected distinct canonical directories")
    return tuple(paths)


def decode_canonical_base64(value):
    """Decode standard base64 strictly and require exact canonical re-encoding (DECISIONS-35)."""
    if type(value) is not str:
        raise ValueError("Invalid base64 text")
    try:
        decoded = base64.b64decode(value.encode("ascii"), validate=True)
    except (UnicodeEncodeError, ValueError):
        raise ValueError("Invalid base64 text") from None
    if base64.b64encode(decoded).decode("ascii") != value:
        raise ValueError("Non-canonical base64 text")
    return decoded


def _checked_private_reviewed_sources(rows):
    """Zero-I/O structural validation of ReviewedSources in ForecastPrivateToolchain."""
    if type(rows) is not list or not rows:
        raise ValueError("Private toolchain binding: reviewed_sources must be a non-empty list")
    parsed = []
    seen_modules = []
    for entry in rows:
        if type(entry) is not dict or entry.keys() != {"module", "path", "sha256"}:
            raise ValueError("Private toolchain binding: invalid reviewed_sources entry")
        mod, rel, digest = entry["module"], entry["path"], entry["sha256"]
        if (
            not _text(MODULE, mod)
            or mod in ("__main__", "__mp_main__")
            or not repo_relative_path(rel)
            or not _text(DIGEST, digest)
        ):
            raise ValueError("Private toolchain binding: invalid reviewed_sources fields")
        seen_modules.append(mod)
        parsed.append((mod, rel, digest))
    if seen_modules != sorted(set(seen_modules)):
        raise ValueError(
            "Private toolchain binding: reviewed_sources must be unique and sorted by module"
        )
    return tuple(parsed)


def load_private_binding(source, expectation, *, expected_checkout=None, expected_revision=None):
    """Validate ForecastPrivateToolchain (SCHEMAS-v10 §9 B) embedded in deployment['toolchain'].

    Accepts either canonical JSON bytes or the already-decoded dict from load_deployment().
    Enforces DECISIONS-29C (disjoint wheel paths/roots), DECISIONS-29D/32 (PEP 508/503 names,
    no virtualgpu in third-party wheels), and DECISIONS-32 item 1 (package dirs allowed in
    approved wheel roots only) BEFORE opening any wheel or directory.
    """
    if isinstance(source, (bytes, bytearray)):
        record = _json_object(source, PRIVATE_TOOLCHAIN_FIELDS, "Private toolchain binding")
    elif type(source) is dict:
        if source.keys() != set(PRIVATE_TOOLCHAIN_FIELDS):
            raise ValueError("Private toolchain binding: unexpected fields")
        record = source
    else:
        raise ValueError("Private toolchain binding: expected bytes or dict")

    environment = record["environment"]
    if (
        type(environment) is not dict
        or environment.keys() != PRIVATE_ENVIRONMENT
        or not all(type(value) is str for value in environment.values())
    ):
        raise ValueError("Private toolchain binding: unexpected private environment")

    repository = record["repository"]
    if (
        type(repository) is not dict
        or repository.keys() != {"root", "revision"}
        or not safe_path(repository["root"])
        or not _text(COMMIT, repository["revision"])
    ):
        raise ValueError("Private toolchain binding: invalid repository")
    repo_root, repo_rev = repository["root"], repository["revision"]
    if expected_checkout is not None and repo_root != expected_checkout:
        raise ValueError("Private toolchain binding: repository root differs from checkout")
    if expected_revision is not None and repo_rev != expected_revision:
        raise ValueError("Private toolchain binding: repository revision differs from tag")

    def local(name, fields, key):
        rows, public = record[name], expectation[name]
        if (
            type(rows) is not list
            or any(type(row) is not dict or row.keys() != set(fields) for row in rows)
            or [row[key] for row in rows] != [row[key] for row in public]
            or any(type(row[f]) is not str for row in rows for f in fields if f != "modules")
        ):
            raise ValueError(f"Private toolchain binding: {name} differ from the expectation")
        return zip(public, rows, strict=True)

    try:
        check_wheel_distribution_names(
            [row["distribution"] for row in record["wheels"]]
            if type(record["wheels"]) is list
            and all(type(r) is dict and "distribution" in r for r in record["wheels"])
            else (),
            forbidden_normalized=frozenset({"virtualgpu"}),
        )
    except ValueError as err:
        raise ValueError("Private toolchain binding: invalid wheel distribution names") from err

    wheels = tuple(
        WheelPin(
            _path(row["archive"]),
            public["sha256"],
            _path(row["root"]),
            public["distribution"],
            public["version"],
            _modules(row["modules"]),
        )
        for public, row in local(
            "wheels", ("distribution", "archive", "root", "modules"), "distribution"
        )
    )
    assemblers = []
    for public, row in local("assemblers", ("target", "path", "version_output"), "target"):
        try:
            output = decode_canonical_base64(row["version_output"])
        except ValueError:
            raise ValueError("Private toolchain binding: invalid version output") from None
        if hashlib.sha256(output).hexdigest() != public["version_output_sha256"]:
            raise ValueError("Private toolchain binding: assembler version output differs")
        assemblers.append(PtxasPin(_path(row["path"]), public["sha256"], output, public["target"]))
    natives = {
        public["role"]: NativePin(_path(row["path"]), public["sha256"])
        for public, row in local("native_files", ("role", "path"), "role")
    }
    core = record["core"]
    core_fields = {"distribution", "version", "archive", "root", "modules"}
    if (
        type(core) is not dict
        or core.keys() != core_fields
        or any(type(core[f]) is not str for f in core_fields - {"modules"})
        or not is_valid_pep508_distribution_name(core["distribution"])
        or not _text(VERSION, core["version"])
    ):
        raise ValueError("Private toolchain binding: unexpected core wheel record")
    core = dict(core, modules=_modules(core["modules"]))
    if CORE_MODULE not in dict(core["modules"]):
        raise ValueError("Private toolchain binding: the core wheel must bind the native core")
    # Every remaining path is checked as written, before it is used anywhere.
    for value in (core["archive"], core["root"], *environment["PATH"].split(":")):
        _path(value)
    for key in PRIVATE_ENVIRONMENT - {"PATH"}:
        _path(environment[key])

    # DECISIONS-29C item 1 & DECISIONS-36 item 2: zero-I/O disjointness and outside-checkout checks.
    wheel_archives = [core["archive"], *(str(pin.archive) for pin in wheels)]
    wheel_roots = [core["root"], *(str(pin.root) for pin in wheels)]
    try:
        check_wheel_path_and_root_disjointness(wheel_archives, wheel_roots)
        check_wheel_paths_outside_checkout(repo_root, wheel_archives, wheel_roots)
    except ValueError as err:
        raise ValueError(f"Private toolchain binding: {err}") from None

    std_obj = record["standard_library"]
    if type(std_obj) is not dict or std_obj.keys() != {"roots"}:
        raise ValueError("Private toolchain binding: standard_library must contain exact key roots")
    library = _directories(std_obj["roots"])
    if any(PACKAGE_DIRECTORIES & set(path.split("/")) for path in library):
        raise ValueError("Private toolchain binding: a package directory is not a standard library")

    import_paths = _directories(record["import_paths"])
    # DECISIONS-32 item 1: approved wheel roots may contain site-packages/dist-packages;
    # remaining import_paths (defaults, checkout, etc.) may not.
    approved_wheel_roots = set(wheel_roots)
    if any(
        path not in approved_wheel_roots and (PACKAGE_DIRECTORIES & set(path.split("/")))
        for path in import_paths
    ):
        raise ValueError(
            "Private toolchain binding: non-wheel import_path may not name a package directory"
        )
    reviewed_sources = _checked_private_reviewed_sources(record["reviewed_sources"])
    return PrivateToolchain(
        wheels,
        core,
        import_paths,
        (repo_root, repo_rev),
        tuple(assemblers),
        tuple(natives.values()),
        natives["interpreter"].path,
        {**PUBLIC_ENVIRONMENT, **environment},
        library,
        reviewed_sources,
    )


def verify_loaded_modules(
    modules,
    wheels,
    repository,
    reviewed_sources,
    standard_library,
    *,
    core_root=None,
    reviewed_by_module=None,
    entry_relative_path="validation/v03_forecast.py",
    expected_typing_refs=STDLIB_TYPING_REFS,
):
    """Attribute every loaded module to a verified wheel, reviewed source or the standard library."""
    core_root_path = Path(core_root) if core_root is not None else None
    core_members = wheels[core_root_path] if core_root_path is not None else None
    extra_roots = {
        str(root): members
        for root, members in wheels.items()
        if core_root_path is None or root != core_root_path
    }
    reviewed_by_path = (
        dict(reviewed_sources)
        if isinstance(reviewed_sources, dict)
        else {rel: None for rel in reviewed_sources}
    )
    verify_process_loaded_modules(
        modules,
        str(core_root_path) if core_root_path is not None else None,
        core_members,
        str(repository),
        reviewed_by_module,
        reviewed_by_path,
        standard_library,
        entry_relative_path=entry_relative_path,
        extra_wheel_roots=extra_roots,
        expected_typing_refs=expected_typing_refs,
    )


def _tree_stamps(pin):
    files = [pin.archive, *(path for path in pin.root.rglob("*") if not path.is_dir())]
    return tuple(sorted((str(path), _file_stamp(path.lstat())) for path in files))


def verify_toolchain_wheels(toolchain, *, expected_core_wheel_sha256=None, tag_blobs=None):
    """Verify all approved wheel archives, tags, unpacked trees, forbidden packages, and core tag blobs.

    Runs 64-bit x86_64 interpreter gate and DECISIONS-29C path/root disjointness BEFORE opening any wheel.
    Safe to call prior to mutating sys.path or importing any wheel module.
    """
    require_approved_x86_64_interpreter()
    core = toolchain.core
    wheel_archives = [core["archive"], *(str(pin.archive) for pin in toolchain.wheels)]
    wheel_roots = [core["root"], *(str(pin.root) for pin in toolchain.wheels)]
    check_wheel_path_and_root_disjointness(wheel_archives, wheel_roots)

    core_raw = read_private_file(core["archive"])
    digest = hashlib.sha256(core_raw).hexdigest()
    if expected_core_wheel_sha256 is not None and digest != expected_core_wheel_sha256:
        raise ValueError("Core wheel archive SHA-256 differs from approved identity")
    core_pin = WheelPin(
        Path(core["archive"]),
        digest,
        Path(core["root"]),
        core["distribution"],
        core["version"],
        core["modules"],
    )
    pins = (*toolchain.wheels, core_pin)
    roots = {}
    for pin in pins:
        raw = core_raw if pin is core_pin else read_private_file(str(pin.archive))
        verify_wheel_interpreter_tag(raw)
        members = pin.verify()
        require_no_validation_package_members(
            members, label="Approved core wheel" if pin is core_pin else "Approved wheel"
        )
        if pin is not core_pin:
            for member in members:
                top = PurePosixPath(member).parts[0]
                if top == "virtualgpu" or top.startswith("virtualgpu."):
                    raise ValueError(
                        "Approved third-party wheel must not contain virtualgpu package"
                    )
                if top in ("sitecustomize", "usercustomize") or top.startswith(
                    ("sitecustomize.", "usercustomize.")
                ):
                    raise ValueError(
                        "Approved third-party wheel must not contain sitecustomize/usercustomize"
                    )
        elif tag_blobs is not None:
            if "virtualgpu/__init__.py" not in members:
                raise ValueError("Approved core wheel must include virtualgpu/__init__.py")
            for member in sorted(members):
                if PurePosixPath(member).parts[0] == "virtualgpu" and member.endswith(".py"):
                    tag_key = f"python/{member}"
                    if tag_key not in tag_blobs:
                        raise ValueError(f"Missing tagged blob: {tag_key}")
                    if members[member][0] != _encoded(hashlib.sha256(tag_blobs[tag_key]).digest()):
                        raise ValueError(f"Wheel Python source differs from tagged {tag_key}")
        roots[pin.root] = members
    if len(roots) != len(pins):
        raise ValueError("Wheel roots overlap")
    return pins, roots, digest


def observe_boundary(
    expectation,
    toolchain,
    runtime,
    *,
    expected_core_wheel_sha256=None,
    tag_blobs=None,
    allowed_source_paths=None,
    entry_relative_path="validation/v03_forecast.py",
    expected_typing_refs=STDLIB_TYPING_REFS,
    tool_outputs=None,
):
    """Verify the running process against both records at one boundary of the forecast.

    Enforces 64-bit x86_64 interpreter width, DECISIONS-29C wheel path/root disjointness,
    and wheel Python/ABI/platform tag compatibility BEFORE opening any wheel or directory.
    Returns file identities to compare across the run and the core wheel SHA-256.
    """

    def interpreter():
        require_approved_x86_64_interpreter()
        flags = {name: getattr(runtime.flags, name) == 1 for name in STARTUP_FLAGS}
        python = {"implementation": runtime.implementation, "version": runtime.version}
        if (
            flags != expectation["startup_flags"]
            or python != expectation["python"]
            or runtime.executable != str(toolchain.interpreter)
            # The exact list as the interpreter reports it. No set or Path hides a difference.
            or type(runtime.standard_library) is not list
            or runtime.standard_library != list(toolchain.standard_library)
        ):
            raise ValueError("Interpreter differs")
        for directory in toolchain.standard_library:
            _real_directory(directory)

    def wheels():
        return verify_toolchain_wheels(
            toolchain,
            expected_core_wheel_sha256=expected_core_wheel_sha256,
            tag_blobs=tag_blobs,
        )

    def loaded_modules():
        repo_root = toolchain.repository[0]
        core_root = Path(toolchain.core["root"])
        if tag_blobs is not None and allowed_source_paths is not None:
            reviewed_rows = [
                {"module": mod, "path": rel, "sha256": sha}
                for mod, rel, sha in toolchain.reviewed_sources
            ]
            reviewed_by_module, reviewed_by_path = verify_reviewed_sources(
                reviewed_rows, repo_root, tag_blobs, allowed_source_paths
            )
            extra_roots = {
                str(root): members for root, members in roots.items() if root != core_root
            }
            verify_process_loaded_modules(
                runtime.modules,
                str(core_root),
                roots[core_root],
                repo_root,
                reviewed_by_module,
                reviewed_by_path,
                toolchain.standard_library,
                entry_relative_path=entry_relative_path,
                extra_wheel_roots=extra_roots,
                expected_typing_refs=expected_typing_refs,
            )
            return
        reviewed_by_module = {mod: (rel, sha) for mod, rel, sha in toolchain.reviewed_sources}
        reviewed_by_path = {rel: sha for _, rel, sha in toolchain.reviewed_sources}
        verify_loaded_modules(
            runtime.modules,
            roots,
            repo_root,
            reviewed_by_path,
            toolchain.standard_library,
            core_root=core_root,
            reviewed_by_module=reviewed_by_module,
            entry_relative_path=entry_relative_path,
            expected_typing_refs=expected_typing_refs,
        )

    _checked("interpreter", interpreter)
    _checked("environment", lambda: verify_environment(runtime.environment, toolchain.environment))
    pins, roots, core_sha256 = _checked("wheels", wheels)
    _checked(
        "wheel-modules",
        lambda: verify_imports(pins, runtime.modules, runtime.import_paths, toolchain.import_paths),
    )
    _checked("loaded-modules", loaded_modules)
    stamps = (
        _checked("wheel-files", lambda: tuple(map(_tree_stamps, pins))),
        _checked(
            "assemblers",
            lambda: tuple(
                observe_ptxas(pin, *runtime.assemblers[pin.target], tool_outputs=tool_outputs)
                for pin in toolchain.assemblers
            ),
        ),
        _checked("native-files", lambda: tuple(pin.verify() for pin in toolchain.native_files)),
    )
    return stamps, core_sha256


def toolchain_receipt(
    expectation_raw, deployment_sha256, authorization_sha256, identity, core_sha256
):
    """Describe a toolchain that matched its expectation before and after the forecast (SCHEMAS-v10 §9 C)."""
    expectation = load_expectation(expectation_raw)
    receipt = {
        "status": RECEIPT_STATUS,
        "scope": RECEIPT_SCOPE,
        "revision": identity["revision"],
        "tag_object": identity["tag_object"],
        "build": formal_build(identity["build"], identity["revision"]),
        "authorization_sha256": authorization_sha256,
        "expectation_sha256": hashlib.sha256(expectation_raw).hexdigest(),
        "deployment_sha256": deployment_sha256,
        "core_wheel_sha256": core_sha256,
        "observed": {field: expectation[field] for field in OBSERVED_FIELDS},
        "boundary_checks": BOUNDARY_CHECKS,
    }
    return verify_receipt(
        receipt,
        expectation_raw,
        identity,
        expected_authorization_sha256=authorization_sha256,
        expected_deployment_sha256=deployment_sha256,
        expected_core_wheel_sha256=core_sha256,
    )


RECEIPT_FIELDS = frozenset(
    {
        "status",
        "scope",
        "revision",
        "tag_object",
        "build",
        "authorization_sha256",
        "expectation_sha256",
        "deployment_sha256",
        "core_wheel_sha256",
        "observed",
        "boundary_checks",
    }
)


def verify_receipt(
    receipt,
    expectation_raw,
    identity,
    *,
    expected_authorization_sha256=None,
    expected_deployment_sha256=None,
    expected_core_wheel_sha256=None,
):
    """Check the published projection (SCHEMAS-v10 §9 C). Readers cannot reverify private paths."""
    expectation = load_expectation(expectation_raw)
    if type(receipt) is not dict or receipt.keys() != RECEIPT_FIELDS:
        raise ValueError("Toolchain receipt: unexpected fields")
    if not _text(COMMIT, identity["tag_object"]):
        raise ValueError("Toolchain receipt: expected the published tag object")
    expected = {
        "status": RECEIPT_STATUS,
        "scope": RECEIPT_SCOPE,
        "revision": identity["revision"],
        "tag_object": identity["tag_object"],
        "expectation_sha256": hashlib.sha256(expectation_raw).hexdigest(),
        "boundary_checks": BOUNDARY_CHECKS,
    }
    observed = {field: expectation[field] for field in OBSERVED_FIELDS}
    # Compare serialized values so that 1 cannot stand in for true.
    if _canonical(receipt["observed"]) != _canonical(observed):
        raise ValueError("Toolchain receipt differs from the tagged expectation or the freeze")
    formal_build(identity["build"], identity["revision"])
    formal_build(receipt["build"], identity["revision"])
    if any(receipt[key] != value for key, value in expected.items()):
        raise ValueError("Toolchain receipt differs from the tagged expectation or the freeze")
    for key in ("authorization_sha256", "deployment_sha256", "core_wheel_sha256"):
        if not _text(DIGEST, receipt[key]):
            raise ValueError(f"Toolchain receipt: expected a SHA-256 digest for {key}")
    if (
        expected_authorization_sha256 is not None
        and receipt["authorization_sha256"] != expected_authorization_sha256
    ):
        raise ValueError("Toolchain receipt: authorization_sha256 differs from expected")
    if (
        expected_deployment_sha256 is not None
        and receipt["deployment_sha256"] != expected_deployment_sha256
    ):
        raise ValueError("Toolchain receipt: deployment_sha256 differs from expected")
    if (
        expected_core_wheel_sha256 is not None
        and receipt["core_wheel_sha256"] != expected_core_wheel_sha256
    ):
        raise ValueError("Toolchain receipt: core_wheel_sha256 differs from expected")
    return receipt
