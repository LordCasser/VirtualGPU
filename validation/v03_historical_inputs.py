"""Load the fixed audit copy of the authorized historical training evidence."""

import hashlib
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType

MANIFEST_SHA256 = "e0128ad31f379973ea23bc06572dd1040bf4a348670bae1c04ee05dffd26c79b"
REPORT_COUNT = 261
MANIFEST_LINE = re.compile(r"([0-9a-f]{64})  ([^\s]+)")


def checked_name(value):
    path = PurePosixPath(value)
    if (
        not path.parts
        or value != path.as_posix()
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in value
        or "\0" in value
        or any(marker in part.casefold() for part in path.parts for marker in ("v03", "v0.3"))
    ):
        raise ValueError("Unapproved historical input path")
    return path


def _open_file(root, relative):
    parts = checked_name(relative).parts
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(root, directory_flags)
    try:
        for component in parts[:-1]:
            child = os.open(component, directory_flags, dir_fd=directory)
            os.close(directory)
            directory = child
        file = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        if not stat.S_ISREG(os.fstat(file).st_mode):
            os.close(file)
            raise ValueError(f"Historical input must be a regular file: {relative}")
        return os.fdopen(file, "rb")
    finally:
        os.close(directory)


def _report_files(root):
    pending = [root / "reports"]
    files = set()
    while pending:
        for path in pending.pop().iterdir():
            name = path.relative_to(root).as_posix()
            checked_name(name)
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                pending.append(path)
            elif stat.S_ISREG(mode):
                files.add(name)
            else:
                raise ValueError(f"Unexpected historical report entry: {name}")
    return files


@dataclass(frozen=True)
class HistoricalInputs:
    root: Path
    manifest_sha256: str
    files: Mapping[str, str]

    def read(self, relative):
        checked_name(relative)
        if relative not in self.files:
            raise ValueError("Input is absent from the historical manifest")
        try:
            with _open_file(self.root, relative) as stream:
                raw = stream.read()
        except OSError:
            raise ValueError("Unable to read the bound historical entry") from None
        if hashlib.sha256(raw).hexdigest() != self.files[relative]:
            raise ValueError(f"Historical input SHA-256 mismatch: {relative}")
        return raw


def _verified_copy(root, manifest_sha256, report_count):
    if not root.is_absolute() or root.resolve(strict=True) != root:
        raise ValueError("Historical audit root must be an absolute ordinary directory")
    with _open_file(root, "SHA256SUMS") as stream:
        raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError("Historical manifest SHA-256 mismatch")

    files = {}
    reports = set()
    for line in raw.decode("ascii").splitlines():
        match = MANIFEST_LINE.fullmatch(line)
        if match is None:
            raise ValueError("Malformed historical manifest entry")
        digest, relative = match.groups()
        path = checked_name(relative)
        if relative in files:
            raise ValueError(f"Duplicate historical manifest entry: {relative}")
        if path.parts[0] == "reports":
            if path.parts[:2] != ("reports", "results") or path.suffix != ".json":
                raise ValueError(f"Invalid historical report path: {relative}")
            reports.add(relative)
        files[relative] = digest

    if (root / "reports").is_symlink():
        raise ValueError("Historical reports directory must not be a symlink")
    if len(reports) != report_count or _report_files(root) != reports:
        raise ValueError("Missing or extra historical reports")
    for relative, digest in files.items():
        with _open_file(root, relative) as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Historical input SHA-256 mismatch: {relative}")
    return HistoricalInputs(root, manifest_sha256, MappingProxyType(files))


def verify_historical_inputs(root):
    """Verify the approved report copy at the caller-supplied absolute path."""
    try:
        return _verified_copy(Path(root).expanduser(), MANIFEST_SHA256, REPORT_COUNT)
    except (OSError, RuntimeError):
        raise ValueError("Unable to verify the historical input copy") from None
