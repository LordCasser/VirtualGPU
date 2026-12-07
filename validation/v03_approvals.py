"""Shared authority layer for the formal v0.3 stages after the tag.

Everything here runs before a stage is authorized, so it imports the standard
library and standard-library-only helpers. It never imports the capture plan.

A producer calls ``read_authority(checkout, stage, reader)`` once. That function
admits the repository, checks the installed Git against the checkout's
expectation, pins published main, reads and validates history, reads the
authorizations and runs ``reader`` on the open history. It returns only after the
Git batch process ended cleanly and the repository was rechecked. Nothing read
from history exists outside it before that final check. The reader and history
classes are internal. The underscore names the supported interface. It is not a
security boundary.

Then: ``load_deployment`` with the digest from the authorization, ``open_root``,
``read_run`` for upstream stages, ``reserve_marker`` before real inputs are read,
and ``publish_index`` last.

The checks detect inconsistency. Git still reaches the repository by path, so a
replacement between two checks, a change inside the same inode, a replaced Git
program between its check and its start, and Git's own path resolution are not
excluded. Nor is a controlled host, a copied output root that is run elsewhere,
or a marker that someone deleted.
"""

import hashlib
import os
import re
import selectors
import signal
import stat
import subprocess
import sys
from datetime import datetime, timezone

from validation.v03_artifacts import (
    ReleaseFailed,
    Releases,
    canonical_json,
    create_exclusive,
    open_directory,
    private_path,
    publish_exclusive,
    read_canonical,
    read_private_file,
    read_regular,
)

GIT = "/usr/bin/git"
# Search path of the Git processes started here. Not taken from the environment or a deployment.
GIT_PATH = "/usr/bin:/bin"
ORIGIN_URL = "https://github.com/VirtualGPU/VirtualGPU.git"
GIT_CONFIG = (
    "[core]\n"
    "\trepositoryformatversion = 0\n"
    "\tfilemode = true\n"
    "\tbare = false\n"
    "\tlogallrefupdates = true\n"
    '[remote "origin"]\n'
    f"\turl = {ORIGIN_URL}\n"
    "\tfetch = +refs/heads/*:refs/remotes/origin/*\n"
    '[branch "main"]\n'
    "\tremote = origin\n"
    "\tmerge = refs/heads/main\n"
).encode()
MAIN_REF = "refs/remotes/origin/main"
TAG_REF = "refs/tags/v0.3-final-2"
LEGACY_TAG_REF = "refs/tags/v0.2-final"
# The published v0.2 tag: its annotated tag object and the commit that it names.
LEGACY_TAG = {
    "tag_object": "ea2ced7e13023f528b859e7ad8860f9373d773e8",
    "revision": "e70824b9c3ea5d6818a5bef306ee21c9e5d2d74a",
}
STDOUT_LIMIT = 64 * 1024 * 1024
STDERR_LIMIT = 64 * 1024

COMMIT = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")
NONCE = re.compile(r"[0-9a-f]{32}")
STAGE_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}\+00:00")
REPOSITORY_PATH = re.compile(r"[A-Za-z0-9._][A-Za-z0-9._+-]*(?:/[A-Za-z0-9._][A-Za-z0-9._+-]*)*")
REGULAR_MODES = (b"100644", b"100755")

STAGES = ("matrix", "fit", "forecast", "geometry")
APPROVALS = {
    "matrix": ("validation/v03-approvals/attempt-2/matrix.json", "matrix_approved"),
    "fit": ("validation/v03-approvals/attempt-2/fit.json", "fit_approved"),
    "prediction": ("validation/v03-approvals/attempt-2/prediction.json", "prediction_approved"),
}
STAGE_APPROVAL = {
    "matrix": "matrix",
    "fit": "fit",
    "forecast": "prediction",
    "geometry": "prediction",
}
STAGE_OUTPUTS = {
    "matrix": (
        "v03-fit-matrix.json",
        "v03-fit-row-inventory.json",
        "v03-matrix-environment-receipt.json",
    ),
    "fit": ("v03-fit-bundle.json", "v03-fit-environment-receipt.json"),
    "forecast": (
        "v03-ldmatrix-control.json",
        "v03-prediction-toolchain-receipt.json",
        "v03-predictions.json",
        "v03-sensitivity.json",
    ),
    "geometry": ("v03-near-l2-geometry.json",),
}
INPUT_ROLES = {
    "matrix": {"historical_inputs", "historical_ir", "build"},
    "fit": {"historical_inputs", "historical_ir", "build"},
    "forecast": {"aot"},
    "geometry": set(),
}
STAGE_PRIVATE_KEY = {
    "matrix": "runtime",
    "fit": "runtime",
    "forecast": "toolchain",
    "geometry": "environment",
}
ROOT_ID = ".v03-root-id.json"
ROOT_SCHEMA = "v03-root-id-v1"
ROOT_PURPOSES = ("public_output", "private_evidence")

RELEASE = "validation/v03-manifest-release.json"
SCORE_APPROVAL = "validation/v03-score-approval-attempt-2.json"
FIT_EXPECTATION = "validation/v03-fit-environment.json"
TOOLCHAIN_EXPECTATION = "validation/v03-prediction-toolchain.json"
STAGE_EXPECTATION = {
    "matrix": FIT_EXPECTATION,
    "fit": FIT_EXPECTATION,
    "forecast": TOOLCHAIN_EXPECTATION,
    "geometry": TOOLCHAIN_EXPECTATION,
}
# What read_authority reads for each caller: the last authorization and the expectation file.
# Freeze has no authorization, marker, index, evidence or deployment of its own. It reads
# again what prediction was given, so it is listed here and in no stage table.
AUTHORITY_READERS = {
    **{stage: (STAGE_APPROVAL[stage], STAGE_EXPECTATION[stage]) for stage in STAGES},
    "freeze": ("prediction", TOOLCHAIN_EXPECTATION),
}
# Each reference role has one path. A reference to any other path is refused.
REFERENCE_PATHS = {
    "environment_expectation": FIT_EXPECTATION,
    "build_receipt": "v03-fit-build-receipt.json",
    "matrix_run": "v03-matrix-run.json",
    "matrix": "v03-fit-matrix.json",
    "row_inventory": "v03-fit-row-inventory.json",
    "stage1_receipt": "v03-fit-stage1-receipt.json",
    "fit_run": "v03-fit-run.json",
    "fits": "v03-fit-bundle.json",
    "stage2_receipt": "v03-fit-stage2-receipt.json",
    "forecast_run": "v03-forecast-run.json",
}
CODE_ROOTS = {
    "fit_code_sha256": (
        "validation/v03_fit_environment.py",
        "validation/v03_fit_historical.py",
        "validation/v03_historical_fit.py",
    ),
    "comparison_code_sha256": ("validation/v03_check_fit.py", "validation/v03_fit_checker.py"),
}

REGISTRATION_PATHS = {
    "scope": "validation/v03-training-profile-amendment.md",
    "execution": "validation/v03-training-execution-amendment.md",
}
# Each registration is pinned to the commit that added it on main and to its bytes.
REGISTRATIONS = {
    "scope": {
        "commit": "df3bb765aa50a23d767a5d4ea985d182c584ddd7",
        "path": REGISTRATION_PATHS["scope"],
        "sha256": "c28b92dafabcf34da8fd551a2f33c0ca7ca21c06752ac6c5a2ea689f9a29b9e3",
    },
    "execution": {
        "commit": "111a0fec8a5b0bc2185ff8cb4e3851ac57720b7e",
        "path": REGISTRATION_PATHS["execution"],
        "sha256": "a5ddec0c5c37c0a98e7f26c376b776310265755005bd9410021bd07aec0b65ce",
    },
}
PROFILES = {
    "gb10": {
        "path": "profiles/gb10-0.23.0.json",
        "sha256": "f5fa8ecccc7900bf409a2c06f6119fd57c1c915c5d97d537d152335612ab0006",
    },
    "rtx4070": {
        "path": "validation/v03-prediction-profiles/rtx4070-carry-over.json",
        "sha256": "507149c3f2a56d38eff34eba1561a7a445eb9a35b0b3f1e17c22ab874a84d021",
    },
}

_INTERNAL = object()


class AuthorityError(ValueError):
    """A fixed description of a failed authority check. It never quotes input or a path."""


def _sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def _is(pattern, value):
    return type(value) is str and pattern.fullmatch(value) is not None


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def require_stage_timestamp(value, label):
    """Require the one UTC form of new records. Git ancestry, not this text, orders them."""
    if not _is(STAGE_TIMESTAMP, value):
        raise AuthorityError(f"{label}: expected UTC as YYYY-MM-DDTHH:MM:SS.ffffff+00:00")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise _refused(error, f"{label}: expected a valid UTC date and time") from None
    if parsed.isoformat(timespec="microseconds") != value:
        raise AuthorityError(f"{label}: expected a valid UTC date and time")


def _exact(record, keys, label):
    if type(record) is not dict or record.keys() != set(keys):
        raise AuthorityError(f"{label}: unexpected fields")
    return record


def _reference(value, role, label):
    """A reference names the one path assigned to its role and a SHA-256."""
    _exact(value, ("path", "sha256"), label)
    if value["path"] != REFERENCE_PATHS[role] or not _is(DIGEST, value["sha256"]):
        raise AuthorityError(f"{label}: expected the path assigned to this role and a SHA-256")
    return value


def _authorization_reference(value, stage, label):
    _exact(value, ("path", "commit", "sha256"), label)
    if (
        value["path"] != APPROVALS[STAGE_APPROVAL[stage]][0]
        or not _is(COMMIT, value["commit"])
        or not _is(DIGEST, value["sha256"])
    ):
        raise AuthorityError(f"{label}: unexpected authorization reference")
    return value


# Releases of this module: a failed release alone gives one of these fixed errors.


def _closing(message):
    return Releases(lambda: AuthorityError(message))


def _refused(error, message):
    """The fixed error for a failed read or open: its own, or that a release failed."""
    if isinstance(error, ReleaseFailed):
        return AuthorityError("A file or directory could not be closed")
    return AuthorityError(message)


# The interpreter's own archive entry on the import path.


def require_standard_zip(paths, stdlib):
    """Check the one archive entry that an import path may have. Return it, or None.

    ``paths`` is a default import path or an approved list, ``stdlib`` the directory
    of the standard library that is really in use. At most one entry may name an
    archive. It must be the first entry and exactly the interpreter's conventional
    one: ``python<major><minor>.zip`` beside the standard library directory, for the
    running interpreter. No file or link may exist there. This allows no new path.
    """
    if type(paths) not in (list, tuple) or not all(type(item) is str for item in paths):
        raise AuthorityError("Import paths: expected a list of paths")
    if not private_path(stdlib):
        raise AuthorityError("Import paths: the standard library path is not written canonically")
    name = f"python{sys.version_info[0]}{sys.version_info[1]}.zip"
    expected = os.path.dirname(stdlib) + "/" + name
    archives = [
        position
        for position, item in enumerate(paths)
        if any(part.lower().endswith(".zip") for part in item.split("/"))
    ]
    if not archives:
        return None
    if archives != [0] or paths[0] != expected or not private_path(expected):
        raise AuthorityError("Import paths: not the one standard archive entry in first place")
    # Only a confirmed absence counts, and only of the entry itself: its directory is
    # opened without following a link, and the name is looked up inside that descriptor.
    unchecked = "Import paths: the standard archive entry could not be checked"
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    with _closing(unchecked) as held:
        try:
            beside = held.acquire(os.open, os.path.dirname(expected), flags)
        except OSError:
            raise AuthorityError(unchecked) from None
        try:
            os.stat(name, dir_fd=beside, follow_symlinks=False)
        except FileNotFoundError:
            return expected
        except OSError:
            raise AuthorityError(unchecked) from None
        raise AuthorityError("Import paths: the standard archive entry exists")


# Repository admission. Nothing here runs Git.


def _kind(directory, name):
    """None when the name is absent, else "file", "directory" or "other". No link is followed."""
    try:
        mode = os.stat(name, dir_fd=directory, follow_symlinks=False).st_mode
    except FileNotFoundError:
        return None
    except OSError:
        return "other"
    return "file" if stat.S_ISREG(mode) else "directory" if stat.S_ISDIR(mode) else "other"


def _subdirectory(held, directory, name):
    """Open a real subdirectory into ``held``, or return None when the name does not exist."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        return held.acquire(os.open, name, flags, dir_fd=directory)
    except FileNotFoundError:
        return None
    except OSError:
        raise AuthorityError("Repository metadata is reached through a link") from None


def _admit(held, root, opened):
    """Check an opened checkout. Return directory identities and configuration bytes."""

    def enter(directory, name):
        child = _subdirectory(held, directory, name)
        if child is not None:
            opened.append(child)
        return child

    git = enter(root, ".git")
    if git is None:
        raise AuthorityError("The checkout has no ordinary .git directory")
    try:
        config, _ = read_regular(git, "config")
    except ValueError as error:
        raise _refused(error, "The repository configuration is not a regular file") from None
    if config != GIT_CONFIG:
        raise AuthorityError("The repository configuration differs from an ordinary clone")
    objects, refs, info = enter(git, "objects"), enter(git, "refs"), enter(git, "info")
    if objects is None or refs is None or _kind(git, "HEAD") != "file":
        raise AuthorityError("The repository has no real HEAD, object or reference directory")
    # The directories and files that lead to the fixed references are real where they exist.
    # A reference may be absent here when it is packed.
    enter(refs, "heads")
    for reference in (MAIN_REF, TAG_REF, LEGACY_TAG_REF):
        *parents, name = reference.split("/")
        directory = git
        for parent in parents:
            directory = None if directory is None else enter(directory, parent)
        if directory is not None and _kind(directory, name) not in (None, "file"):
            raise AuthorityError("Repository metadata is reached through a link")
    object_info, pack = enter(objects, "info"), enter(objects, "pack")
    refused = [
        *((git, name) for name in ("config.worktree", "shallow", "commondir", "gitdir")),
        (refs, "replace"),
        *((info, name) for name in ("grafts",) if info is not None),
        *(
            (object_info, name)
            for name in ("alternates", "http-alternates")
            if object_info is not None
        ),
    ]
    if any(_kind(directory, name) for directory, name in refused):
        raise AuthorityError("The repository uses a disallowed feature")
    try:
        packed = [] if pack is None else os.listdir(pack)
    except OSError:
        raise AuthorityError("The pack directory cannot be read") from None
    # Any direct entry of the pack directory with this ending, whatever its type.
    if any(name.endswith(".promisor") for name in packed):
        raise AuthorityError("The repository uses a disallowed feature")
    if _kind(git, "packed-refs"):
        try:
            packed, _ = read_regular(git, "packed-refs")
        except ValueError as error:
            raise _refused(error, "The packed references are not a regular file") from None
        if any(b" refs/replace/" in line for line in packed.split(b"\n")):
            raise AuthorityError("The repository uses a disallowed feature")
    identities = tuple((d.st_dev, d.st_ino) for d in (os.fstat(root), os.fstat(git)))
    return identities, config


def _admit_into(held, checkout):
    """Admit a checkout with every descriptor in ``held``.

    Return the checkout and .git descriptors, the other descriptors that were
    opened, the identities of the two directories and the configuration bytes.
    """
    try:
        root = held.acquire(open_directory, checkout)
    except ValueError as error:
        raise _refused(error, "The checkout is not a canonical real directory") from None
    opened = [root]
    identities, config = _admit(held, root, opened)
    return root, opened[1], opened[2:], identities, config


def admit_repository(checkout):
    """Check the clone's configuration bytes and reject repository features, before any Git.

    The checkout must be an ordinary clone of the public repository whose
    configuration was never edited. Alternates, grafts, shallow history, promisor
    packs, replacement refs and per-worktree configuration are refused. So is a
    redirection of the repository: commondir, gitdir, or a link at .git, HEAD, config,
    objects, refs, packed-refs or on the way to one of the three fixed references.
    Loose object directories are not inspected. Objects are checked by ID when read.
    Returns the identities of the checkout and .git directories and the configuration bytes.
    """
    with _closing("The checkout could not be closed") as held:
        _, _, _, identities, config = _admit_into(held, checkout)
        return identities, config


def read_checkout_file(checkout, relative):
    """Read a tracked file from the checkout by its fixed repository path, without links."""
    if not _is(REPOSITORY_PATH, relative) or {".", ".."} & set(relative.split("/")):
        raise AuthorityError("A repository path is not written canonically")
    parts = relative.split("/")
    with _closing("The checkout could not be closed") as held:
        try:
            directory = held.acquire(open_directory, checkout)
        except ValueError as error:
            raise _refused(error, "The checkout is not a canonical real directory") from None
        for part in parts[:-1]:
            directory = _subdirectory(held, directory, part)
            if directory is None:
                raise AuthorityError("A required repository file is missing")
        try:
            return read_regular(directory, parts[-1])[0]
        except ValueError as error:
            raise _refused(error, "A required repository file is missing") from None


def _require_git(sha256):
    try:
        actual = _sha256(read_private_file(GIT))
    except ValueError as error:
        raise _refused(error, "The pinned Git executable is not a regular file") from None
    if actual != sha256:
        raise AuthorityError("The installed Git differs from the pinned executable")


def verify_git_pin(expectation_raw):
    """Check the installed Git against the checkout's tagged expectation, before running it.

    The expectation is still untrusted here. Its bytes are matched to the tag and to
    the approved chain once history is read. Only the program file and its parent
    directories are opened without following a link.
    """
    try:
        record = read_canonical(expectation_raw)
    except ValueError as error:
        raise _refused(error, "The tagged expectation is not canonical JSON") from None
    pin = record.get("git") if type(record) is dict else None
    _exact(pin, ("executable", "sha256"), "Git pin")
    if pin["executable"] != GIT or not _is(DIGEST, pin["sha256"]):
        raise AuthorityError("Git pin: expected the fixed executable and its SHA-256")
    _require_git(pin["sha256"])
    return pin["sha256"]


# Strict Git reader.


def _guarded(method):
    """Refuse a reader that failed or finished, and fail it for good on any error.

    The first argument is the reader or the history that belongs to it. The first
    error is kept: the reader is failed and everything is released after it was
    caught, and an ordinary error of a release never replaces it. An interruption
    that arrives meanwhile is raised once all is released, with the first error as
    its cause, unless the first error is an interruption itself.
    """

    def guarded(owner, *arguments):
        reader = owner._reader()
        reader._require_open()
        try:
            return method(owner, *arguments)
        except BaseException as first:
            reader.fail(first)
            raise

    guarded.__name__, guarded.__doc__ = method.__name__, method.__doc__
    return guarded


class _Process:
    """One started Git process, served by a single loop on the calling thread.

    The loop reads output and diagnostics and writes pending input. It does not
    watch for the exit of the process. Without an error it reads both pipes to their
    end and then waits for the direct child, however long a healthy Git needs: a
    descendant that keeps a pipe open, or a Git that closes its pipes and stays, is
    waited for without limit. After an error nothing is waited for: see ``destroy``.
    Git runs in a session of its own, so its process group has the ID of the direct child.
    """

    def __init__(self, releases, name):
        """Everything that can fail is done here, before the process is started.

        The keeper owns this object from now on. The started process is then stored
        in ``process`` by a plain assignment, so that between the return of the start
        and its ownership no step of this module can raise. The steps that release it
        later, and their names, are made here too.
        """
        self.process, self.name = None, name
        self.output = bytearray()
        self._received = self._requested = self._diagnostics = 0
        self._pending = b""
        self._selector = None
        self._pipes = {}
        self._released = set()
        self._seen = {"owned": False, "ending": False}
        self._releases = releases
        self._reaping = (f"{name} process", self._reap)
        self._signals = (self._signal_group, self._signal_child)
        self._parts = tuple(
            (part, f"{name} {part}", lambda part=part: self._close(part))
            for part in ("selector", "stdin", "stdout", "stderr")
        )
        releases.hold(name, self.destroy)

    @property
    def confirmed(self):
        """Whether nothing is left to reap: never started, or seen to be reaped."""
        return self.process is None or self.process.returncode is not None

    def _prepare(self):
        if self._selector is not None:
            return
        self._selector = selectors.DefaultSelector()
        for name, stream in (("output", self.process.stdout), ("diagnostics", self.process.stderr)):
            os.set_blocking(stream.fileno(), False)
            self._selector.register(stream.fileno(), selectors.EVENT_READ, name)
            self._pipes[name] = stream.fileno()
        if self.process.stdin is not None:
            os.set_blocking(self.process.stdin.fileno(), False)

    def _read(self, name):
        try:
            chunk = os.read(self._pipes[name], 65536)
        except BlockingIOError:
            # Nothing to read at this moment. This is not the end of the pipe.
            return
        if not chunk:
            self._selector.unregister(self._pipes.pop(name))
            return
        if name == "output":
            self._received += len(chunk)
            self.output += chunk
        else:
            self._diagnostics += len(chunk)
        if self._received > STDOUT_LIMIT or self._diagnostics > STDERR_LIMIT:
            raise AuthorityError("A Git command exceeded its output limit")

    def _write(self):
        stream = self.process.stdin.fileno()
        try:
            self._pending = self._pending[os.write(stream, self._pending) :]
        except BlockingIOError:
            return
        if not self._pending:
            self._selector.unregister(stream)

    def pump(self, done, source=None):
        """Serve the pipes until ``done()`` holds or ``source``, or every pipe, is at its end."""
        try:
            self._prepare()
            while not done() and (source in self._pipes if source else self._pipes):
                if self._pending and self.process.stdin.fileno() not in self._selector.get_map():
                    self._selector.register(
                        self.process.stdin.fileno(), selectors.EVENT_WRITE, "input"
                    )
                for key, _ in self._selector.select():
                    if key.data == "input":
                        self._write()
                    elif key.data in self._pipes:
                        self._read(key.data)
                    # One event at a time: what it showed is acted on before the next one.
                    if done():
                        break
        except OSError:
            # A failed read, write or wait is a failure. It is never taken for the end.
            raise AuthorityError("A Git process could not be read") from None

    def send(self, data):
        self._pending += data

    def take(self, size):
        """Exactly ``size`` bytes of output."""
        self._requested += size
        if self._requested > STDOUT_LIMIT:
            raise AuthorityError("A Git command exceeded its output limit")
        self.pump(lambda: not self._pending and len(self.output) >= size, "output")
        if self._pending or len(self.output) < size:
            raise AuthorityError("A Git object is missing or truncated")
        data = bytes(self.output[:size])
        del self.output[:size]
        return data

    def line(self, limit):
        """One line of output of at most ``limit`` bytes, with its newline."""
        self.pump(
            lambda: not self._pending and (b"\n" in self.output or len(self.output) > limit),
            "output",
        )
        size = self.output.find(b"\n") + 1
        if not 0 < size <= limit:
            raise AuthorityError("A Git object is missing or truncated")
        return self.take(size)

    def end(self, silent=False):
        """Read both pipes to their end, then wait for the direct child and release all.

        With ``silent`` no further output may come at all: its first byte is an error
        at once, and nothing more is waited for or looked at. A status other than zero
        is the failure of the command. It is recorded the moment it is known, before
        anything else is released, so that whatever the release meets comes after it.
        """
        self.pump((lambda: bool(self.output)) if silent else (lambda: False))
        if silent and self.output:
            raise AuthorityError("A Git batch reader wrote output that was not asked for")
        failed = None
        waited = self._releases.step(self._reaping[0], self.process.wait)
        if waited and self.process.returncode:
            failed = AuthorityError("A Git command failed")
            self._releases.operation(failed)
        self.release()
        self._releases.settle(
            failed, failure=lambda: AuthorityError("A Git process could not be closed")
        )
        if failed is not None:
            raise failed
        self._releases.give(self.name)

    def close_input(self):
        stream = self.process.stdin
        try:
            if self._selector is not None and stream.fileno() in self._selector.get_map():
                self._selector.unregister(stream.fileno())
        except OSError:
            raise AuthorityError("A Git process could not be closed") from None
        self.release(("stdin",))
        self._releases.settle(failure=lambda: AuthorityError("A Git process could not be closed"))

    def _close(self, part):
        """Close one part of this side. All of it runs inside that part's own step.

        The pipe is looked up now, so that the object in place at this moment is closed.
        """
        if part in self._released:
            return
        self._released.add(part)
        if part == "selector":
            target, self._selector = self._selector, None
            self._pipes.clear()
        else:
            target = None if self.process is None else getattr(self.process, part)
        if target is not None:
            target.close()

    def release(self, only=None):
        """Have the keeper close the selector and each pipe of this side, each on its own."""
        for part, label, close in self._parts:
            if only is None or part in only:
                self._releases.step(label, close)

    def _owned(self):
        """Ask once, without reaping, whether the direct child is still ours.

        Return "running" or "ended". Anything else raises: the child is no longer
        known to be ours, and its ID must not be used for a signal or a wait.
        """
        flags = os.WEXITED | os.WNOWAIT | os.WNOHANG
        result = os.waitid(os.P_PID, self.process.pid, flags)
        if result is None:
            return "running"
        ended = (os.CLD_EXITED, os.CLD_KILLED, os.CLD_DUMPED)
        if getattr(result, "si_pid", None) != self.process.pid:
            raise ChildProcessError("another process answered")
        if getattr(result, "si_code", None) not in ended:
            raise ChildProcessError("not an exit")
        return "ended"

    def _signal_group(self):
        """Signal the group, right after one check that the direct child is still ours."""
        if self.process.returncode is not None:
            return
        self._seen["owned"] = False
        self._seen["ending"] = self._owned() == "ended"
        self._seen["owned"] = True
        os.killpg(self.process.pid, signal.SIGKILL)
        self._seen["ending"] = True

    def _signal_child(self):
        """When the group could not be signalled: the direct child, after the same check."""
        if self.process.returncode is not None or self._seen["ending"]:
            return
        if not self._seen["owned"]:
            return
        self._seen["owned"] = False
        self._seen["ending"] = self._owned() == "ended"
        self._seen["owned"] = True
        os.kill(self.process.pid, signal.SIGKILL)
        self._seen["ending"] = True

    def _reap(self):
        """Reap the direct child. Return whether that was seen to happen."""
        if self.process.returncode is None and self._seen["owned"]:
            if self._seen["ending"]:
                self.process.wait()
            else:
                self.process.poll()
        return self.process.returncode is not None

    def destroy(self):
        """Stop the process group, close this side and reap, each step on its own.

        A signal is sent only right after one check that the direct child is still
        unreaped, so that its ID cannot belong to anything else. When that check
        fails, nothing is signalled or waited for and the process stays, unconfirmed.
        The pipes are closed without waiting for anyone who holds them. The child is
        waited for only after a signal reached it or it had ended. Otherwise it is
        asked once without blocking. Every one of these steps was prepared before the
        process started and runs inside a boundary of its own: none is skipped because
        another failed, and the reaping is attempted whatever became of the pipes.
        """
        if self.process is None:
            return
        for send in self._signals:
            self._releases.attempt(send)
        self.release()
        self._releases.step(*self._reaping)


class _StrictGit:
    """Run the six local history commands and the one remote query in a fixed environment.

    Git starts only after the repository is admitted and the installed executable
    matches the pin in the checkout's expectation. The reader keeps the descriptors
    of the admitted checkout and its .git directory until it finishes or fails, and
    compares them with the fixed path, reopened, before every start and when it
    finishes. Git itself still reaches the repository by path. The search path of these Git
    processes is a constant. It is separate from the path a stage verifies after
    authorization, and neither stands in for the other.

    Internal: entries use ``read_authority``. The reader is open, finished or failed.
    Any error in it or in its history fails it for good, and neither a failed nor a
    finished reader starts Git or returns anything again.
    """

    def __init__(self, checkout, expectation_raw):
        if not private_path(checkout):
            raise AuthorityError("The checkout is not written canonically")
        if GIT != GIT_PATH.split(":")[0] + "/git":
            raise AuthorityError("The fixed search path does not resolve Git first")
        self._checkout = checkout
        self._command = self._batch = None
        self._unreaped, self._failure, self._held = [], None, None
        self._environment = {
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_NO_LAZY_FETCH": "1",
            "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_OPTIONAL_LOCKS": "0",
            "LC_ALL": "C",
            "PATH": GIT_PATH,
        }
        self._pin = None
        self._pin_attempted = False
        # Everything else this reader needs is built above: once a descriptor is held,
        # nothing is done outside the boundary that releases it again.
        # The one keeper of everything this reader has to release, for all its life.
        self._releases = _closing("The checkout could not be closed")
        try:
            root, git, others, self._identities, self._config = _admit_into(
                self._releases, checkout
            )
            self._held = (root, git)
            # Stop at the first close that fails: nothing more is opened after it.
            all(self._releases.release(descriptor) for descriptor in others)
            self._releases.settle()
            self._git_sha256 = verify_git_pin(expectation_raw)
            self._state = "open"
        except BaseException as first:
            self._held = None
            self._releases.abort(first)
            raise

    def _reader(self):
        return self

    def _require_open(self):
        if self._state == "finished":
            raise AuthorityError("This Git reader has finished")
        if self._state != "open":
            raise AuthorityError("This Git reader failed and cannot be used again")

    @property
    def _cleanup_notes(self):
        """What releasing met, in order. Private: it may hold paths and output."""
        return self._releases.notes

    @property
    def _unconfirmed(self):
        """What could not be confirmed as released. None of it is released again."""
        return self._releases.unconfirmed

    def _release(self):
        """Have the keeper close the two held descriptors, each once."""
        held, self._held = self._held, None
        for descriptor in held or ():
            self._releases.release(descriptor)

    def _recheck(self):
        """Compare the fixed path, reopened, with the held descriptors and what was admitted.

        Also require the default handling of the child signal: nothing else in this
        process may reap the Git processes that this reader starts.
        """
        if signal.getsignal(signal.SIGCHLD) is not signal.SIG_DFL:
            raise AuthorityError("Git is started only with the default child signal handling")
        with _closing("The checkout could not be closed") as again:
            _, _, _, identities, config = _admit_into(again, self._checkout)
        try:
            held = tuple((d.st_dev, d.st_ino) for d in map(os.fstat, self._held))
            held_config = read_regular(self._held[1], "config")[0]
        except (OSError, ValueError):
            raise AuthorityError("The checkout changed after it was admitted") from None
        if not (identities == held == self._identities and config == held_config == self._config):
            raise AuthorityError("The checkout changed after it was admitted")
        _require_git(self._git_sha256)

    @_guarded
    def _run(self, *arguments):
        self._recheck()
        command = self._command = _Process(self._releases, "command")
        # Owned from the moment the start returns: the keeper already holds ``command``.
        command.process = subprocess.Popen(
            [
                "/usr/bin/git",
                "--no-pager",
                "-C",
                self._checkout,
                "-c",
                "core.commitGraph=false",
                *arguments,
            ],
            env=self._environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        command.end()
        self._command = None
        return bytes(command.output)

    @_guarded
    def is_complete(self):
        if self._run("rev-parse", "--is-shallow-repository") != b"false\n":
            raise AuthorityError("The repository history is shallow")

    def _identifier(self, output):
        text = output.decode("ascii", errors="replace")
        if not text.endswith("\n") or not _is(COMMIT, text[:-1]):
            raise AuthorityError("A Git command returned an unexpected identifier")
        return text[:-1]

    @_guarded
    def reference(self, name):
        """Resolve one of the three fixed references to its object ID."""
        if name not in (MAIN_REF, TAG_REF, LEGACY_TAG_REF):
            raise AuthorityError("Only the fixed references may be resolved")
        return self._identifier(self._run("rev-parse", "--verify", name))

    @_guarded
    def head(self):
        return self._identifier(self._run("rev-parse", "HEAD"))

    @_guarded
    def status(self):
        """Porcelain status including untracked and ignored files. Empty means clean."""
        return self._run(
            "status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored=matching"
        )

    @_guarded
    def first_parent(self, pin):
        if not _is(COMMIT, pin):
            raise AuthorityError("Expected a pinned commit")
        chain = self._run("rev-list", "--first-parent", pin).decode("ascii", "replace").split("\n")
        if chain[-1] != "" or not chain[:-1] or not all(_is(COMMIT, item) for item in chain[:-1]):
            raise AuthorityError("The first-parent history is malformed")
        chain.pop()
        if chain[0] != pin or len(set(chain)) != len(chain):
            raise AuthorityError("The first-parent history is malformed")
        return chain

    @_guarded
    def pin_published_main(self):
        """Pin main once: the local remote-tracking ref must equal the remote branch now."""
        if self._pin_attempted:
            raise AuthorityError("Published main is pinned once per run")
        self._pin_attempted = True
        pin = self.reference(MAIN_REF)
        remote = self._run("ls-remote", "--exit-code", "origin", "refs/heads/main")
        if remote != f"{pin}\trefs/heads/main\n".encode():
            raise AuthorityError("Fetch origin. The cached main differs from published main.")
        self._pin = pin
        return pin

    @_guarded
    def history(self):
        """History of this reader's verified or caller-verified main pin."""
        return _History(self, _INTERNAL)

    @_guarded
    def object(self, identifier):
        """Read one object through the persistent batch reader and recompute its Git SHA-1.

        Nothing read here is trusted until ``finish`` has ended the batch reader cleanly.
        """
        if not _is(COMMIT, identifier):
            raise AuthorityError("Expected a 40-character lowercase object ID")
        if self._batch is None:
            self._recheck()
            self._batch = _Process(self._releases, "batch")
            # Owned from the moment the start returns: the keeper already holds the batch.
            self._batch.process = subprocess.Popen(
                [
                    "/usr/bin/git",
                    "--no-pager",
                    "-C",
                    self._checkout,
                    "-c",
                    "core.commitGraph=false",
                    "cat-file",
                    "--batch",
                ],
                env=self._environment,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        batch = self._batch
        batch.send(identifier.encode() + b"\n")
        header = batch.line(128)
        fields = header[:-1].split(b" ")
        if len(fields) != 3 or fields[0] != identifier.encode() or not fields[2].isdigit():
            raise AuthorityError("A Git object is missing or truncated")
        kind, size = fields[1], int(fields[2])
        if kind not in (b"commit", b"tree", b"blob", b"tag"):
            raise AuthorityError("A Git object has an unexpected type")
        payload = batch.take(size)
        if batch.take(1) != b"\n":
            raise AuthorityError("A Git object is missing or truncated")
        digest = hashlib.sha1(kind + b" " + fields[2] + b"\0" + payload, usedforsecurity=False)
        if digest.hexdigest() != identifier:
            raise AuthorityError("A Git object does not match its ID")
        return kind.decode(), payload

    @_guarded
    def finish(self):
        """End the batch reader and require a clean end. Only then is what was read trusted.

        Close its input, read its output to the end, wait for Git to exit by itself and
        require no further output, no exceeded limit and exit status zero. Then recheck
        the repository and the Git program. After this the reader reads nothing more
        and cannot be started again.
        """
        batch = self._batch
        if batch is not None:
            batch.close_input()
            batch.end(silent=True)
            self._batch = None
        self._recheck()
        self._release()
        self._releases.settle()
        self._state = "finished"

    def abandon(self, first=None):
        """Fail the reader for good, stop its processes and release what it holds.

        The state and the first error are recorded before anything else. Then the
        one keeper releases everything, each resource on its own. What a step raises
        is kept in ``_cleanup_notes`` and not raised. A process that could not be
        confirmed as reaped stays in ``_unreaped`` and is never signalled by its old
        ID, and what could not be confirmed as released is named in ``_unconfirmed``
        and is never released again. Safe to repeat, and safe after a clean finish,
        which it leaves finished.
        """
        if self._state == "open":
            self._state = "failed"
            # The first error: what a release met before this one was raised, or this one.
            self._failure = self._releases.operation(first)
        jobs = [job for job in (self._command, self._batch) if job is not None]
        self._command = self._batch = None
        self._held = None
        # The keeper holds each process and both directories. It stops the processes first.
        self._releases.release_all()
        self._unreaped.extend(job for job in jobs if not job.confirmed)

    def fail(self, first):
        """The one way to fail: record ``first``, release everything, then settle.

        The caller raises ``first`` again when this returns. An interruption that
        arrived while releasing is raised here instead, with ``first`` as its cause,
        unless ``first`` is an interruption itself.
        """
        self.abandon(first)
        self._releases.settle(first)

    @_guarded
    def adopt_main_pin(self, expected):
        """Pin the local main ref to the ID already verified remotely by the caller.

        This reader does not query the remote. The caller must have checked it first.
        """
        if self._pin_attempted:
            raise AuthorityError("Published main is pinned once per run")
        self._pin_attempted = True
        if not _is(COMMIT, expected) or self.reference(MAIN_REF) != expected:
            raise AuthorityError("The verified scoring main pin changed")
        self._pin = expected
        return expected


# History.


def _commit_links(payload):
    """Return the tree and parents named in a commit object's header."""
    header = payload.split(b"\n\n", 1)[0].split(b"\n")
    tree, parents = None, []
    for line in header:
        key, _, value = line.partition(b" ")
        text = value.decode("ascii", "replace")
        if key == b"tree":
            if tree is not None or not _is(COMMIT, text):
                raise AuthorityError("A commit object is malformed")
            tree = text
        elif key == b"parent":
            if not _is(COMMIT, text):
                raise AuthorityError("A commit object is malformed")
            parents.append(text)
    if tree is None:
        raise AuthorityError("A commit object is malformed")
    return tree, tuple(parents)


TREE_MODES = (b"100644", b"100755", b"120000", b"40000", b"160000")
TREE_NAMES_REFUSED = (b"", b".", b"..", b".git")


def _tree_entries(payload):
    """Entries of a tree object: one of five modes, a plain name, NUL and a 20-byte ID."""
    entries, position = {}, 0
    while position < len(payload):
        space = payload.find(b" ", position)
        if space < 0 or payload[position:space] not in TREE_MODES:
            raise AuthorityError("A tree object is malformed: mode")
        end = payload.find(b"\0", space + 1)
        if end < 0:
            raise AuthorityError("A tree object is malformed: unterminated name")
        name = payload[space + 1 : end]
        if name in TREE_NAMES_REFUSED or b"/" in name:
            raise AuthorityError("A tree object is malformed: name")
        if end + 21 > len(payload):
            raise AuthorityError("A tree object is malformed: incomplete object ID")
        if name in entries:
            raise AuthorityError("A tree object is malformed: repeated name")
        entries[name] = payload[position:space], payload[end + 1 : end + 21].hex()
        position = end + 21
    return entries


class _History:
    """All commits reachable from the verified main pin, with its first-parent chain.

    The main pin was checked against the remote by this reader or its caller.
    Internal, created only by the reader's ``history``. What it returns is trusted
    only after the reader finishes cleanly. It answers nothing once its reader
    failed or finished, also from memory.
    """

    def __init__(self, git, token):
        if token is not _INTERNAL or not isinstance(git, _StrictGit) or git._pin is None:
            raise AuthorityError("History needs a successful check of published main")
        git.is_complete()
        self._git = git
        self.pin = git._pin
        self.chain = git.first_parent(self.pin)
        self._commits = {}
        self._trees = {}
        pending = [self.pin]
        while pending:
            identifier = pending.pop()
            if identifier in self._commits:
                continue
            kind, payload = git.object(identifier)
            if kind != "commit":
                raise AuthorityError("A parent is not a commit")
            self._commits[identifier] = _commit_links(payload)
            pending.extend(self._commits[identifier][1])
        for position, identifier in enumerate(self.chain):
            parents = self._commits[identifier][1]
            following = self.chain[position + 1 : position + 2]
            if list(parents[:1]) != following:
                raise AuthorityError("The first-parent history does not match the commits")

    def _reader(self):
        return self._git

    @_guarded
    def reaches(self, descendant, ancestor):
        """Whether ancestor is reachable from descendant through any parents."""
        if descendant not in self._commits or ancestor not in self._commits:
            raise AuthorityError("A commit is absent from pinned main history")
        seen, pending = set(), [descendant]
        while pending:
            identifier = pending.pop()
            if identifier == ancestor:
                return True
            if identifier not in seen:
                seen.add(identifier)
                pending.extend(self._commits[identifier][1])
        return False

    @_guarded
    def require_before(self, earlier, later, label):
        """A strict ancestry edge: distinct commits, the earlier reachable from the later."""
        if earlier == later or not self.reaches(later, earlier):
            raise AuthorityError(f"{label}: required Git order does not hold")

    @_guarded
    def entry(self, commit, path):
        """Mode and blob of an exact path in a commit, or None when it is absent."""
        if commit not in self._commits:
            raise AuthorityError("A commit is absent from pinned main history")
        identifier, found = self._commits[commit][0], None
        parts = path.encode().split(b"/")
        for depth, part in enumerate(parts):
            if identifier not in self._trees:
                kind, payload = self._git.object(identifier)
                if kind != "tree":
                    raise AuthorityError("A tree entry does not name a tree")
                self._trees[identifier] = _tree_entries(payload)
            found = self._trees[identifier].get(part)
            if found is None:
                return None
            if depth + 1 < len(parts):
                if found[0] != b"40000":
                    return None
                identifier = found[1]
        return found

    @_guarded
    def blob(self, commit, path):
        """Bytes of a regular file at an exact path in a commit."""
        found = self.entry(commit, path)
        if found is None or found[0] not in REGULAR_MODES:
            raise AuthorityError("A required file is absent from the commit")
        kind, payload = self._git.object(found[1])
        if kind != "blob":
            raise AuthorityError("A tree entry does not name a file")
        return payload

    @_guarded
    def introduction(self, path):
        """The one first-parent main commit that added a path which never changed afterwards.

        Compare every main commit with its first parent only, at the exact path.
        Absent in the parent and a regular file in the commit is the addition, also
        when the file was moved there from another path. A later edit, removal,
        move away, type or mode change counts even when the final bytes match.
        """
        previous, added = None, None
        for commit in reversed(self.chain):
            current = self.entry(commit, path)
            if current != previous:
                if added is not None or previous is not None or current[0] not in REGULAR_MODES:
                    raise AuthorityError("A published record was not added exactly once")
                added = commit
            previous = current
        if added is None:
            raise AuthorityError("A published record is absent from main")
        return added

    def _tag_target(self, payload):
        """The commit that an annotated tag object names."""
        lines = payload.split(b"\n\n", 1)[0].split(b"\n")
        target = lines[0].partition(b" ")
        if target[0] != b"object" or lines[1:2] != [b"type commit"]:
            raise AuthorityError("The tag does not name a commit")
        return target[2].decode("ascii", "replace")

    @_guarded
    def legacy_tag(self):
        """The fixed v0.2 tag, read with this history's reader: (tag object, commit).

        The reference must resolve to the pinned annotated tag object, that object
        must name the pinned commit, and main must contain it. Read files of that
        commit with ``blob``. Like everything read here, the answer may be relied on
        only after the reader finished cleanly.
        """
        tag_object = self._git.reference(LEGACY_TAG_REF)
        kind, payload = self._git.object(tag_object)
        if tag_object != LEGACY_TAG["tag_object"] or kind != "tag":
            raise AuthorityError("The v0.2 tag is not the pinned annotated tag")
        revision = self._tag_target(payload)
        if revision != LEGACY_TAG["revision"]:
            raise AuthorityError("The v0.2 tag does not name the pinned commit")
        if revision not in self._commits:
            raise AuthorityError("The v0.2 commit is absent from pinned main history")
        return tag_object, revision

    @_guarded
    def tag(self):
        """Resolve v0.3-final-2 to its object and commit, which main must contain."""
        tag_object = self._git.reference(TAG_REF)
        kind, payload = self._git.object(tag_object)
        revision = require_active_tag_target(kind, payload)
        if revision not in self._commits:
            raise AuthorityError("The tagged commit is absent from pinned main history")
        return tag_object, revision


def require_active_tag_target(kind, payload):
    """Read the commit from the annotated tag object of the second attempt."""
    if kind != "tag":
        raise AuthorityError("The active ref must name an annotated tag")
    headers = payload.partition(b"\n\n")[0].split(b"\n")
    expected_name = TAG_REF.removeprefix("refs/tags/").encode("ascii")
    if [line for line in headers if line.startswith(b"tag ")] != [b"tag " + expected_name]:
        raise AuthorityError("The annotated tag must have exactly one active tag name")
    targets = [line[7:] for line in headers if line.startswith(b"object ")]
    types = [line[5:] for line in headers if line.startswith(b"type ")]
    if (
        len(targets) != 1
        or types != [b"commit"]
        or headers[:2] != [b"object " + targets[0], b"type commit"]
    ):
        raise AuthorityError("The tag does not name a commit")
    revision = targets[0].decode("ascii", "replace")
    if not _is(COMMIT, revision):
        raise AuthorityError("The tag does not name a commit")
    return revision


@_guarded
def authenticate_expectation(history, revision, path, raw, bound_sha256):
    """Require the checkout's expectation to equal the tag blob and the approved digest."""
    if history.blob(revision, path) != raw or _sha256(raw) != bound_sha256:
        raise AuthorityError("The tagged expectation differs from its approved bytes")


# Identity and the three authorizations.

IDENTITY_KEYS = ("revision", "tag_object", "build", "profiles", "registrations")


def checked_identity(identity):
    """Validate the exact common identity shape and types."""
    _exact(identity, IDENTITY_KEYS, "Identity")
    build = _exact(
        identity["build"], ("commit", "dirty", "result_class", "wheel_sha256"), "Identity build"
    )
    if (
        not _is(COMMIT, identity["revision"])
        or not _is(COMMIT, identity["tag_object"])
        or build["commit"] != identity["revision"]
        or build["dirty"] is not False
        or build["result_class"] != "formal"
        or not _is(DIGEST, build["wheel_sha256"])
    ):
        raise AuthorityError("Identity: expected the formal build of the tagged revision")
    if identity["profiles"] != PROFILES:
        raise AuthorityError("Identity: profiles differ from the approved pair")
    registrations = _exact(identity["registrations"], REGISTRATION_PATHS, "Identity registrations")
    for name, path in REGISTRATION_PATHS.items():
        record = _exact(registrations[name], ("commit", "path", "sha256"), "Registration")
        if (
            not _is(COMMIT, record["commit"])
            or record["path"] != path
            or not _is(DIGEST, record["sha256"])
        ):
            raise AuthorityError("Registration: expected a commit, the fixed path and a SHA-256")
    return identity


@_guarded
def verify_identity(history, identity, tag_object, revision):
    """Check an identity against the tag, the pinned registrations and the tagged profiles."""
    checked_identity(identity)
    if identity["revision"] != revision or identity["tag_object"] != tag_object:
        raise AuthorityError("Identity: differs from the published tag")
    if identity["registrations"] != REGISTRATIONS:
        raise AuthorityError("Identity: a registration is not the approved one")
    verify_tagged_pins(history, revision)


@_guarded
def verify_tagged_pins(history, revision):
    """Check the pinned registrations and profiles against history and the tagged tree.

    This is all of the identity that the tag alone decides. It reads no authorization.
    """
    for name, path in REGISTRATION_PATHS.items():
        record = REGISTRATIONS[name]
        if record is None:
            raise AuthorityError("Identity: a registration is not the approved one")
        added = history.introduction(path)
        if added != record["commit"]:
            raise AuthorityError("Identity: a registration was not added once at its pin")
        # Bound before the tag: the tagged commit is that addition or descends from it.
        if added != revision and not history.reaches(revision, added):
            raise AuthorityError("Identity: a registration was not merged before the tag")
        tagged = history.blob(revision, path)
        if tagged != history.blob(record["commit"], path) or _sha256(tagged) != record["sha256"]:
            raise AuthorityError("Identity: a tagged registration differs from its pin")
    for profile in PROFILES.values():
        if _sha256(history.blob(revision, profile["path"])) != profile["sha256"]:
            raise AuthorityError("Identity: a tagged profile differs from its approved bytes")


APPROVAL_KEYS = {
    "matrix": (
        "output_names",
        "historical_inputs_sha256",
        "fit_code_sha256",
        "comparison_code_sha256",
        "environment_expectation",
        "build_receipt",
        "deployment_sha256",
    ),
    "fit": (
        "output_names",
        "matrix_run",
        "matrix",
        "row_inventory",
        "stage1_receipt",
        "deployment_sha256",
    ),
    "prediction": (
        "outputs",
        "release_sha256",
        "score_approval_sha256",
        "fit_run",
        "fits",
        "stage2_receipt",
        "toolchain_expectation_sha256",
        "deployments",
    ),
}
APPROVAL_DIGESTS = {
    "matrix": ("historical_inputs_sha256", "deployment_sha256"),
    "fit": ("deployment_sha256",),
    "prediction": ("release_sha256", "score_approval_sha256", "toolchain_expectation_sha256"),
}
APPROVAL_REFERENCES = {
    "matrix": ("environment_expectation", "build_receipt"),
    "fit": ("matrix_run", "matrix", "row_inventory", "stage1_receipt"),
    "prediction": ("fit_run", "fits", "stage2_receipt"),
}


def index_name(stage):
    if stage not in STAGES:
        raise AuthorityError("Index: unknown stage")
    return f"v03-{stage}-run.json"


def output_names(stage):
    """The sorted fixed JSON names and completion index that a stage is authorized to write."""
    return sorted((index_name(stage), *STAGE_OUTPUTS[stage]))


def _code_map(value, role, label):
    """Repository paths as written, each with a SHA-256, including the roots of this map.

    The entry that uses a map still compares it with the reviewed closure and tag blobs.
    """
    if (
        type(value) is not dict
        or any(
            not _is(REPOSITORY_PATH, path)
            or {".", ".."} & set(path.split("/"))
            or not _is(DIGEST, digest)
            for path, digest in value.items()
        )
        or not set(CODE_ROOTS[role]) <= value.keys()
    ):
        raise AuthorityError(f"{label}: expected repository paths with SHA-256 and the fixed roots")


def _checked_approval(name, record):
    path, status = APPROVALS[name]
    _exact(record, ("status", "timestamp_utc", *IDENTITY_KEYS, *APPROVAL_KEYS[name]), path)
    if record["status"] != status:
        raise AuthorityError(f"{path}: unexpected status")
    require_stage_timestamp(record["timestamp_utc"], path)
    checked_identity({key: record[key] for key in IDENTITY_KEYS})
    if not all(_is(DIGEST, record[key]) for key in APPROVAL_DIGESTS[name]):
        raise AuthorityError(f"{path}: expected SHA-256 digests")
    for role in APPROVAL_REFERENCES[name]:
        _reference(record[role], role, path)
    if name == "matrix":
        for role in CODE_ROOTS:
            _code_map(record[role], role, path)
    if name == "prediction":
        _exact(record["outputs"], ("forecast", "geometry"), path)
        _exact(record["deployments"], ("forecast", "geometry"), path)
        named = record["outputs"]
        if any(named[stage] != output_names(stage) for stage in ("forecast", "geometry")):
            raise AuthorityError(f"{path}: outputs differ from the fixed stage names")
        if not all(_is(DIGEST, value) for value in record["deployments"].values()):
            raise AuthorityError(f"{path}: expected SHA-256 digests")
    elif record["output_names"] != output_names(name):
        raise AuthorityError(f"{path}: outputs differ from the fixed stage names")
    return record


@_guarded
def read_authorizations(history, tag_object, revision, through):
    """Read the published approvals up to one stage and check their order and identity.

    ``through`` is ``matrix``, ``fit`` or ``prediction``. Each record must be canonical,
    added exactly once on first-parent main in a commit after the tag, and never
    changed. None of the three may exist in the tagged tree. Additions follow the
    order matrix, fit, prediction, and every record
    carries the same identity. Returns ``{name: (record, AuthorizationRef)}``.
    """
    names = list(APPROVALS)
    if through not in names:
        raise AuthorityError("Unknown authorization")
    # One addition after the tag: the tagged tree holds none of the three, whatever its line.
    if any(history.entry(revision, path) is not None for path, _ in APPROVALS.values()):
        raise AuthorityError("An authorization is already present in the tagged tree")
    result, previous, identity = {}, None, None
    for name in names[: names.index(through) + 1]:
        path, _ = APPROVALS[name]
        added = history.introduction(path)
        raw = history.blob(history.pin, path)
        try:
            record = _checked_approval(name, read_canonical(raw))
        except AuthorityError:
            raise
        except ValueError as error:
            raise _refused(error, f"{path}: not canonical JSON") from None
        history.require_before(revision, added, path)
        if previous is not None:
            history.require_before(previous, added, path)
        current = {key: record[key] for key in IDENTITY_KEYS}
        if identity is None:
            verify_identity(history, current, tag_object, revision)
            identity = current
        elif current != identity:
            raise AuthorityError(f"{path}: identity differs from the earlier authorization")
        result[name] = record, {"path": path, "commit": added, "sha256": _sha256(raw)}
        previous = added
    return result


@_guarded
def verify_prediction_bindings(history, revision, record):
    """Match the prediction authorization to the published release, score approval and tool pins.

    Only bytes are compared here. The registered readers of those earlier records keep
    their own format and order checks.
    """
    score_approval = history.blob(history.pin, SCORE_APPROVAL)
    if (
        _sha256(history.blob(history.pin, RELEASE)) != record["release_sha256"]
        or _sha256(score_approval) != record["score_approval_sha256"]
        or history.blob(revision, SCORE_APPROVAL) != score_approval
        or _sha256(history.blob(revision, TOOLCHAIN_EXPECTATION))
        != record["toolchain_expectation_sha256"]
    ):
        raise AuthorityError(
            "Prediction authorization differs from the published release or tagged pins"
        )


def stage_deployment_sha256(stage, record):
    """The deployment digest that an authorization binds for one stage."""
    if stage not in STAGES:
        raise AuthorityError("Deployment: unknown stage or digest")
    if stage in ("forecast", "geometry"):
        return record["deployments"][stage]
    return record["deployment_sha256"]


def _own(value):
    """A separate copy of a verified value: its dicts, lists and tuples, all the way down."""
    if type(value) is dict:
        return {key: _own(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_own(item) for item in value)
    return value


class _Verified:
    """A read-only result that only this module creates, after its reader ended cleanly.

    It has no instance dictionary. No field can be set, replaced or deleted, and each
    reading of a field hands out a copy of its own, so that changing what was handed
    out changes neither the result nor a later reading. ``extra`` is the exception:
    it is whatever the caller's reader returned, handed back as it is.
    """

    __slots__ = ("_fields",)
    _created = "An authority result is created by reading the authority"
    _read_only = "An authority result is read-only"

    def __init__(self, token, **fields):
        if token is not _INTERNAL:
            raise AuthorityError(self._created)
        object.__setattr__(self, "_fields", fields)

    def __getattr__(self, name):
        fields = object.__getattribute__(self, "_fields")
        if name not in fields:
            raise AttributeError(name)
        return fields[name] if name == "extra" else _own(fields[name])

    def __setattr__(self, name, value):
        raise AttributeError(self._read_only)

    def __delattr__(self, name):
        raise AttributeError(self._read_only)


class Authority(_Verified):
    """What one stage may rely on after history was read and its reader ended cleanly."""

    __slots__ = ()


class TagAuthority(_Verified):
    """What is known from the published tag alone, before any authorization exists.

    It is not an ``Authority`` and carries no identity, authorization, record or deployment.
    Whatever needs an authorized stage requires ``type(value) is Authority``.
    """

    __slots__ = ()


class ScoringAuthority(_Verified):
    """Read-only prediction bindings rechecked on a main pin verified by the scorer.

    This result grants no stage authorization.
    """

    __slots__ = ()


def _read(checkout, path, verify, clean, reader, *, main_pin=None):
    """The one way history is read: start, pin, tag, ``verify``, observe, callback, end.

    ``verify(history, tag_object, revision, expectation)`` holds what differs between
    the callers. Its result is returned beside the fields that every result has.
    """
    expectation = read_checkout_file(checkout, path)
    git = _StrictGit(checkout, expectation)
    try:
        if main_pin is None:
            pin = git.pin_published_main()
        else:
            pin = git.adopt_main_pin(main_pin)
        history = git.history()
        tag_object, revision = history.tag()
        verified = verify(history, tag_object, revision, expectation)
        head, status = git.head(), git.status()
        if clean and (head != revision or status != b""):
            raise AuthorityError("The checkout is not the clean tagged revision")
        extra = None if reader is None else reader(history, tag_object, revision)
    except BaseException as first:
        git.fail(first)
        raise
    git.finish()
    return verified, {
        "pin": pin,
        "tag_object": tag_object,
        "revision": revision,
        "expectation": expectation,
        "head": head,
        "status": status,
        "extra": extra,
    }


def read_tag(checkout, reader=None):
    """Verify what the published tag alone decides, before any authorization exists.

    For the two commands that must run on the clean tagged build before the matrix
    is authorized. The same reader, pin, final check and callback rules as
    ``read_authority``, and every step it takes for matrix that needs no
    authorization: published main is pinned, the tag names a commit on it, both
    registrations were added once at their pins and before the tag, the tagged
    registrations and profiles have their approved bytes, the fit expectation in the
    checkout equals the tag blob and pins the installed Git, HEAD is the tagged
    commit and the status, with untracked and ignored files, is empty.

    No authorization, deployment or later record is read, and whether any exists is
    not looked at. The expectation is therefore not compared with an approved digest:
    that is done by ``read_authority`` once the matrix is authorized.

    The result has ``pin``, ``tag_object``, ``revision``, ``tag_identity``,
    ``expectation`` (bytes), ``head``, ``status`` and ``extra``. Its ``tag_identity``
    has the revision, the tag object, the profiles and the registrations. It is not
    an identity: that also has a ``build``, and the wheel does not exist yet.
    """

    def verify(history, tag_object, revision, expectation):
        verify_tagged_pins(history, revision)
        authenticate_expectation(
            history, revision, FIT_EXPECTATION, expectation, _sha256(expectation)
        )
        return {
            "revision": revision,
            "tag_object": tag_object,
            "profiles": {name: dict(profile) for name, profile in PROFILES.items()},
            "registrations": {name: dict(record) for name, record in REGISTRATIONS.items()},
        }

    tag_identity, fields = _read(checkout, FIT_EXPECTATION, verify, True, reader)
    return TagAuthority(_INTERNAL, tag_identity=tag_identity, **fields)


def read_authority(checkout, stage, reader=None):
    """Verify everything a producer needs from Git, and return it only after a clean end.

    Reads the stage's expectation from the checkout, admits the repository, checks
    the installed Git, pins published main once, validates history, the tag and the
    authorizations up to this stage, and matches the expectation to its tag blob and
    approved digest. For matrix and fit, HEAD must be the tagged commit and the
    status empty. Forecast and geometry get ``head`` and ``status`` as observations
    only: their entries still run their own registered code checks.

    ``stage`` may also be ``freeze``. It reads the three authorizations again through
    the prediction authorization and the Git pin of the toolchain expectation, with the
    same start, pin, history and final check. Its ``deployment_sha256`` is None: the
    forecast and geometry digests are in the verified prediction ``record``. Nothing
    else about freeze is checked here.

    ``reader(history, tag_object, revision)`` may read further blobs and paths. It
    must only read. Its return value is in ``extra``. The history answers nothing
    after this function returned or failed.

    The result has ``pin``, ``tag_object``, ``revision``, ``identity``,
    ``authorizations`` (name to record and reference), ``authorization`` (this
    stage's reference), ``record`` (this stage's record), ``deployment_sha256``,
    ``expectation`` (bytes), ``head``, ``status`` and ``extra``.
    """
    if type(stage) is not str or stage not in AUTHORITY_READERS:
        raise AuthorityError("Unknown stage")
    return _read_stage_authority(checkout, stage, reader)


def read_scoring_authority(checkout, main_pin, frozen_at, reader):
    """Return a ScoringAuthority after rechecking prediction authorization on main_pin.

    The caller verifies main_pin against the remote and supplies the freeze's adding
    commit as frozen_at. This checks only that frozen_at is in the pinned history
    and strictly follows the prediction authorization. It does not verify that
    frozen_at introduced the freeze record.
    """
    if not _is(COMMIT, main_pin) or not _is(COMMIT, frozen_at):
        raise AuthorityError("Scoring requires its verified main pin and freeze commit")
    return _read_stage_authority(checkout, "freeze", reader, main_pin=main_pin, frozen_at=frozen_at)


def _read_stage_authority(checkout, stage, reader, *, main_pin=None, frozen_at=None):
    name, path = AUTHORITY_READERS[stage]

    def verify(history, tag_object, revision, expectation):
        authorizations = read_authorizations(history, tag_object, revision, name)
        record = authorizations[name][0]
        if name == "prediction":
            verify_prediction_bindings(history, revision, record)
            bound = record["toolchain_expectation_sha256"]
        else:
            bound = authorizations["matrix"][0]["environment_expectation"]["sha256"]
        authenticate_expectation(history, revision, path, expectation, bound)
        if frozen_at is not None:
            prediction = authorizations["prediction"][1]
            history.require_before(prediction["commit"], frozen_at, prediction["path"])
        return authorizations

    authorizations, fields = _read(
        checkout, path, verify, name != "prediction", reader, main_pin=main_pin
    )
    record, reference = authorizations[name]
    authority_type = Authority if main_pin is None else ScoringAuthority
    return authority_type(
        _INTERNAL,
        identity={key: record[key] for key in IDENTITY_KEYS},
        authorizations=authorizations,
        authorization=reference,
        record=record,
        deployment_sha256=None if stage == "freeze" else stage_deployment_sha256(stage, record),
        **fields,
    )


# Private deployments and root identities.


def _directory_identity(value, label):
    _exact(value, ("path", "root_id_sha256"), label)
    if not private_path(value["path"]) or not _is(DIGEST, value["root_id_sha256"]):
        raise AuthorityError(f"{label}: expected a canonical path and a SHA-256")
    return value


def _inside(path, parent):
    return path == parent or path.startswith(parent + "/")


def load_deployment(path, stage, expected_sha256, checkout):
    """Read a private deployment after matching its digest to the published authorization.

    The file must have the fixed name of its stage. The stage-specific object
    (``runtime``, ``toolchain`` or ``environment``) is returned as written. Its owner
    validates it. No embedded path is used before the digest matches.
    """
    if stage not in STAGES or not _is(DIGEST, expected_sha256):
        raise AuthorityError("Deployment: unknown stage or digest")
    if not private_path(path) or path.rpartition("/")[2] != f"v03-{stage}-deployment.json":
        raise AuthorityError("Deployment: not the fixed file name at a canonical path")
    try:
        raw = read_private_file(path)
    except ValueError as error:
        raise _refused(error, "Deployment: not a regular file at a canonical path") from None
    if _sha256(raw) != expected_sha256:
        raise AuthorityError("Deployment: bytes differ from the authorized digest")
    try:
        record = read_canonical(raw)
    except ValueError as error:
        raise _refused(error, "Deployment: not canonical JSON") from None
    keys = ["stage", "nonce", "output_root", "checkout", "input_roots", STAGE_PRIVATE_KEY[stage]]
    if stage != "geometry":
        keys.append("private_evidence_root")
    _exact(record, keys, "Deployment")
    if record["stage"] != stage or not _is(NONCE, record["nonce"]):
        raise AuthorityError("Deployment: unexpected stage or nonce")
    if record["checkout"] != checkout or not private_path(checkout):
        raise AuthorityError("Deployment: checkout differs from the running code")
    roots = [_directory_identity(record["output_root"], "Deployment output root")["path"]]
    if stage != "geometry":
        evidence = _directory_identity(record["private_evidence_root"], "Deployment evidence root")
        roots.append(evidence["path"])
    inputs = record["input_roots"]
    if type(inputs) is not dict or inputs.keys() != INPUT_ROLES[stage]:
        raise AuthorityError("Deployment: unexpected input roots")
    for source in inputs.values():
        _exact(source, ("path",), "Deployment input root")
        if not private_path(source["path"]):
            raise AuthorityError("Deployment: an input root is not written canonically")
    # Outputs, evidence and the deployment itself stay outside the checkout and each other.
    if _inside(path, checkout) or any(_inside(root, checkout) for root in roots):
        raise AuthorityError("Deployment: private files and outputs must be outside the checkout")
    if any(_inside(checkout, root) for root in roots):
        raise AuthorityError("Deployment: the checkout must be outside the output roots")
    if len(roots) == 2 and (_inside(roots[0], roots[1]) or _inside(roots[1], roots[0])):
        raise AuthorityError("Deployment: the evidence root must be outside the public root")
    if _inside(path, roots[0]):
        raise AuthorityError("Deployment: the record must be outside the public root")
    # Every input root is apart from the outputs, the checkout and the other input roots,
    # in both directions. Compared as written, before any of them is opened.
    apart = [*roots, checkout]
    for source in inputs.values():
        if any(_inside(source["path"], other) or _inside(other, source["path"]) for other in apart):
            raise AuthorityError(
                "Deployment: an input root must be apart from the outputs, the checkout "
                "and the other input roots"
            )
        apart.append(source["path"])
    return record


def provision_root(path, purpose):
    """Create the identity file of a new output root exclusively. Return its SHA-256."""
    if purpose not in ROOT_PURPOSES:
        raise AuthorityError("Root identity: unexpected purpose")
    nonce = os.urandom(16).hex()
    with _closing("Root identity: the directory could not be closed") as held:
        try:
            directory = held.acquire(open_directory, path)
        except ValueError as error:
            raise _refused(error, "Root identity: not a canonical real directory") from None
        raw = canonical_json({"schema": ROOT_SCHEMA, "purpose": purpose, "nonce": nonce})
        create_exclusive(directory, ROOT_ID, raw)
    return _sha256(raw)


class Root:
    """An output root held open by descriptor, with its verified identity file and purpose."""

    def __init__(self, identity, purpose):
        _directory_identity(identity, "Root identity")
        if purpose not in ROOT_PURPOSES:
            raise AuthorityError("Root identity: unexpected purpose")
        self._identity = identity
        self.purpose = purpose
        self.descriptor = None
        with _closing("Root identity: the directory could not be closed") as held:
            try:
                descriptor = held.acquire(open_directory, identity["path"])
            except ValueError as error:
                raise _refused(error, "Root identity: not a canonical real directory") from None
            self._seen = self._observe(descriptor)
            self.descriptor = held.give(descriptor)

    def _observe(self, descriptor):
        details = os.fstat(descriptor)
        try:
            raw, file_identity = read_regular(descriptor, ROOT_ID)
            record = read_canonical(raw)
        except ValueError as error:
            raise _refused(error, "Root identity: missing or not canonical") from None
        if _sha256(raw) != self._identity["root_id_sha256"]:
            raise AuthorityError("Root identity: differs from the approved digest")
        _exact(record, ("schema", "purpose", "nonce"), "Root identity")
        if (
            record["schema"] != ROOT_SCHEMA
            or record["purpose"] != self.purpose
            or not _is(NONCE, record["nonce"])
        ):
            raise AuthorityError("Root identity: unexpected schema, purpose or nonce")
        return (details.st_dev, details.st_ino), file_identity

    def recheck(self):
        """Reopen the approved path and require the same directory and identity file."""
        with _closing("Root identity: the directory could not be closed") as held:
            try:
                again = held.acquire(open_directory, self._identity["path"])
            except ValueError as error:
                raise _refused(error, "Root identity: the directory was replaced") from None
            if self._observe(again) != self._seen or self._observe(self.descriptor) != self._seen:
                raise AuthorityError("Root identity: the directory was replaced")

    def close(self):
        """Close the root once. A failed close is not tried again."""
        if self.descriptor is not None:
            with _closing("Root identity: the directory could not be closed") as held:
                # The keeper owns it before this root lets go of it. Should the handing
                # over fail, the keeper has closed it there, and the root forgets it too.
                try:
                    held.descriptor(self.descriptor)
                finally:
                    self.descriptor = None


def open_root(identity, purpose):
    """Open a root whose identity file states the given purpose. The root keeps that purpose."""
    return Root(identity, purpose)


def _require_root(root, purpose):
    if not isinstance(root, Root) or root.purpose != purpose or root.descriptor is None:
        raise AuthorityError("This file belongs in a verified root of another purpose")
    return root


def write_private_evidence(root, stage, name, raw):
    """Write one private evidence file once. Only a verified private evidence root accepts it.

    The root comes from ``open_root``. ``stage`` is one of the four output stages, so
    freeze writes none. The entry of each stage fixes its exact file names.
    """
    _require_root(root, "private_evidence")
    if stage not in STAGES:
        raise AuthorityError("Private evidence: unknown stage")
    root.recheck()
    publish_exclusive(root.descriptor, name, raw)


# Attempt markers and completion indexes.


def marker_name(stage, authorization_sha256):
    if stage not in STAGES or not _is(DIGEST, authorization_sha256):
        raise AuthorityError("Marker: unknown stage or digest")
    return f".v03-{stage}-{authorization_sha256}.started.json"


def _checked_marker(raw, stage):
    """The one validation of marker bytes, used when creating, indexing and reading."""
    try:
        marker = read_canonical(raw)
    except ValueError as error:
        raise _refused(error, "Marker: not canonical JSON") from None
    keys = ["status", "stage", "timestamp_utc", "identity", "deployment_sha256", "authorization"]
    if stage == "geometry":
        keys.append("forecast_run")
    _exact(marker, keys, "Marker")
    if marker["status"] != "started" or marker["stage"] != stage:
        raise AuthorityError("Marker: unexpected status or stage")
    require_stage_timestamp(marker["timestamp_utc"], "Marker")
    checked_identity(marker["identity"])
    _authorization_reference(marker["authorization"], stage, "Marker authorization")
    if not _is(DIGEST, marker["deployment_sha256"]):
        raise AuthorityError("Marker: expected a deployment SHA-256")
    if stage == "geometry":
        _reference(marker["forecast_run"], "forecast_run", "Marker forecast index")
    return marker


def _require_same_authority(record, forecast):
    """Geometry and forecast belong to one prediction authorization and one identity.

    Their deployment digests differ and are not compared. The entry that holds the
    prediction authorization checks each against its own field.
    """
    if (
        record["authorization"] != forecast.index["authorization"]
        or record["identity"] != forecast.index["identity"]
    ):
        raise AuthorityError("Geometry and forecast differ in authorization or identity")


class Run(_Verified):
    """A complete stage read once: the index, its marker and the exact bytes of each output.

    Use ``outputs`` for the verified bytes. A later reopening of a file reads bytes
    that this object did not check. Read-only in the same way as an authority result.
    ``root`` is the open root itself.
    """

    __slots__ = ()
    _created = "A run is created by reading a complete stage"
    _read_only = "A verified run is read-only"


def reserve_marker(root, stage, identity, deployment_sha256, authorization, forecast=None):
    """Create the attempt marker before any real input is read.

    Refuse when any fixed output of this stage, its index or any marker of this stage
    already exists. Another stage's files do not block. Geometry passes the ``Run``
    that ``read_run`` returned for the forecast in this same root. Returns the marker ref.
    """
    _require_root(root, "public_output")
    if stage not in STAGES:
        raise AuthorityError("Marker: unknown stage or digest")
    record = {
        "status": "started",
        "stage": stage,
        "timestamp_utc": utc_now(),
        "identity": identity,
        "deployment_sha256": deployment_sha256,
        "authorization": authorization,
    }
    if (stage == "geometry") != (forecast is not None):
        raise AuthorityError("Marker: only geometry binds the forecast index")
    if stage == "geometry":
        verified = isinstance(forecast, Run) and forecast.stage == "forecast"
        if not verified or forecast.root is not root:
            raise AuthorityError("Marker: geometry needs the verified forecast run of this root")
        _require_same_authority(record, forecast)
        record["forecast_run"] = forecast.reference
    try:
        raw = canonical_json(record)
    except (TypeError, ValueError):
        raise AuthorityError("Marker: unexpected fields") from None
    _checked_marker(raw, stage)
    pattern = re.compile(rf"\.v03-{stage}-[0-9a-f]{{64}}\.started\.json")
    names = set(os.listdir(root.descriptor))
    if names & set(output_names(stage)) or any(pattern.fullmatch(name) for name in names):
        raise FileExistsError("This stage already has a marker or outputs")
    if stage == "forecast" and "ir" in names:
        raise FileExistsError("This stage already has a marker or outputs")
    name = marker_name(stage, authorization["sha256"])
    root.recheck()
    create_exclusive(root.descriptor, name, raw)
    return {"path": name, "sha256": _sha256(raw)}


def _read_outputs(directory, names):
    """Read each named file once. Return its bytes and its reference."""
    contents, references = {}, []
    for name in sorted(names):
        try:
            contents[name], _ = read_regular(directory, name)
        except ValueError as error:
            raise _refused(error, "Index: a stage output is missing") from None
        references.append({"path": name, "sha256": _sha256(contents[name])})
    return contents, references


def publish_index(root, stage, marker, expected):
    """Publish the completion index last, after every fixed output of the stage is synced.

    ``expected`` maps every fixed output name of the stage to the SHA-256 of the bytes
    that the entry checked and published. The marker and the outputs are read once
    here. The marker is validated in full, and every output must have its expected
    digest: a file that was replaced since the entry checked it is refused, and no
    index is written. The index repeats the marker's identity, authorization and
    deployment digest and lists the marker and the fixed outputs by name and the
    SHA-256 of that one reading. Returns the index ref.
    """
    _require_root(root, "public_output")
    if stage not in STAGES:
        raise AuthorityError("Index: unknown stage")
    if (
        type(expected) is not dict
        or set(expected) != set(STAGE_OUTPUTS[stage])
        or not all(_is(DIGEST, value) for value in expected.values())
    ):
        raise AuthorityError("Index: expected the SHA-256 of every fixed output of the stage")
    _exact(marker, ("path", "sha256"), "Index marker")
    if type(marker["path"]) is not str or not marker["path"].startswith(f".v03-{stage}-"):
        raise AuthorityError("Index: the attempt marker belongs to another attempt")
    contents, references = _read_outputs(root.descriptor, (marker["path"], *STAGE_OUTPUTS[stage]))
    started = _checked_marker(contents[marker["path"]], stage)
    if (
        marker["path"] != marker_name(stage, started["authorization"]["sha256"])
        or _sha256(contents[marker["path"]]) != marker["sha256"]
    ):
        raise AuthorityError("Index: the attempt marker belongs to another attempt")
    # What is listed is what was read here, and it is what the entry checked.
    read = {row["path"]: row["sha256"] for row in references if row["path"] != marker["path"]}
    if read != expected:
        raise AuthorityError("Index: a stage output differs from the bytes its entry published")
    if stage == "geometry":
        # The forecast index in this root now must be the one the geometry marker names,
        # under the same authorization and identity.
        forecast = read_run(root, "forecast", started["forecast_run"]["sha256"])
        _require_same_authority(started, forecast)
    record = {
        "status": "complete",
        "stage": stage,
        "timestamp_utc": utc_now(),
        "identity": started["identity"],
        "authorization": started["authorization"],
        "deployment_sha256": started["deployment_sha256"],
        "artifacts": references,
    }
    raw = canonical_json(record)
    root.recheck()
    publish_exclusive(root.descriptor, index_name(stage), raw)
    return {"path": index_name(stage), "sha256": _sha256(raw)}


INDEX_KEYS = (
    "status",
    "stage",
    "timestamp_utc",
    "identity",
    "authorization",
    "deployment_sha256",
    "artifacts",
)


def read_run(root, stage, expected_sha256=None):
    """Read a complete stage once: the index, its marker and every listed output.

    Each file is read a single time. The same bytes give the digest that the index
    lists and the content that is returned. Geometry's marker must name the forecast
    index that is in this root now. Without the index a run is incomplete and
    nothing in the root is a result. Returns a ``Run`` with ``stage``, ``index``,
    ``marker``, ``reference``, ``outputs`` (name to bytes) and ``root``.
    """
    _require_root(root, "public_output")
    return _read_indexed_run(root.descriptor, stage, expected_sha256, root)


def read_scoring_run(directory, stage, expected_sha256=None):
    """Read a digest-bound matrix or fit run from an open directory descriptor.

    The caller keeps the descriptor open for the read. The digest binds the copied
    evidence. This does not verify a root identity, and the returned Run.root is None.
    """
    try:
        is_directory = (
            type(directory) is int and directory >= 0 and stat.S_ISDIR(os.fstat(directory).st_mode)
        )
    except (OSError, OverflowError):
        is_directory = False
    if not is_directory:
        raise AuthorityError("Scoring index: expected an open directory descriptor")
    if stage not in ("matrix", "fit") or not _is(DIGEST, expected_sha256):
        raise AuthorityError("Scoring index: expected a bound matrix or fit run")
    return _read_indexed_run(directory, stage, expected_sha256, None)


def _read_indexed_run(directory, stage, expected_sha256, root):
    if stage not in STAGES:
        raise AuthorityError("Index: unknown stage")
    try:
        raw, _ = read_regular(directory, index_name(stage))
        index = read_canonical(raw)
    except ValueError as error:
        raise _refused(error, "Index: missing or not canonical") from None
    if expected_sha256 is not None and _sha256(raw) != expected_sha256:
        raise AuthorityError("Index: bytes differ from the bound digest")
    _exact(index, INDEX_KEYS, "Index")
    if index["status"] != "complete" or index["stage"] != stage:
        raise AuthorityError("Index: unexpected status or stage")
    require_stage_timestamp(index["timestamp_utc"], "Index")
    checked_identity(index["identity"])
    authorization = _authorization_reference(index["authorization"], stage, "Index")
    if not _is(DIGEST, index["deployment_sha256"]):
        raise AuthorityError("Index: unexpected authorization or deployment digest")
    name = marker_name(stage, authorization["sha256"])
    contents, references = _read_outputs(directory, (name, *STAGE_OUTPUTS[stage]))
    if index["artifacts"] != references:
        raise AuthorityError("Index: listed outputs differ from the files in the root")
    started = _checked_marker(contents.pop(name), stage)
    bound = ("identity", "deployment_sha256", "authorization")
    if any(started[key] != index[key] for key in bound):
        raise AuthorityError("Index: the attempt marker differs from the index")
    if stage == "geometry":
        # The forecast index in this root now must be the one the geometry marker names,
        # under the same authorization and identity.
        forecast = read_run(root, "forecast", started["forecast_run"]["sha256"])
        _require_same_authority(started, forecast)
    return Run(
        _INTERNAL,
        stage=stage,
        index=index,
        marker=started,
        reference={"path": index_name(stage), "sha256": _sha256(raw)},
        outputs=contents,
        root=root,
    )


def require_bound_run(run, authorization, deployment_sha256, identity):
    """Require a verified run to belong to one authorization, deployment and identity."""
    if (
        not isinstance(run, Run)
        or run.index["authorization"] != authorization
        or run.index["deployment_sha256"] != deployment_sha256
        or run.index["identity"] != identity
    ):
        raise AuthorityError("Index: bound to another authorization, deployment or identity")
