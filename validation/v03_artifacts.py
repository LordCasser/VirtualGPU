"""Keep v0.3 forecast inputs and the one-time publication separate."""

import json
import math
import os
import re
import stat
from contextlib import ExitStack, contextmanager
from pathlib import PurePosixPath
from tempfile import NamedTemporaryFile

from validation.holdout import sha256


@contextmanager
def open_archive(root, relative):
    """Open a canonical archive path under root without following symlinks."""
    if not isinstance(relative, str):
        raise ValueError("An archive needs a relative path")
    path = PurePosixPath(relative)
    if path.is_absolute() or not path.parts or ".." in path.parts or path.as_posix() != relative:
        raise ValueError(f"Noncanonical archive path: {relative!r}")

    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(root, directory_flags)
    try:
        for part in path.parts[:-1]:
            child = os.open(part, directory_flags, dir_fd=directory)
            os.close(directory)
            directory = child
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(path.name, flags, dir_fd=directory)
        with os.fdopen(fd, "rb") as stream:
            identity = os.fstat(stream.fileno())
            if not stat.S_ISREG(identity.st_mode):
                raise ValueError(f"Archive is not a regular file: {relative}")
            yield stream, (identity.st_dev, identity.st_ino)
    finally:
        os.close(directory)


def load_archives(root, references):
    """Verify each archive's bytes from the same file used to obtain its identity."""
    identities = set()
    paths = set()
    archives = {}
    with ExitStack() as opened:
        for role, reference in references.items():
            if not isinstance(reference, dict) or reference.keys() != {"path", "sha256"}:
                raise ValueError(f"{role}: expected an archive path and SHA-256")
            path = reference["path"]
            stream, identity = opened.enter_context(open_archive(root, path))
            if path in paths or identity in identities:
                raise ValueError("Multiple archive roles refer to the same path or file")
            paths.add(path)
            identities.add(identity)
            raw = stream.read()
            if sha256(raw) != reference["sha256"]:
                raise ValueError(f"{role}: archive SHA-256 mismatch")
            archives[role] = strict_json(raw)
    return archives


class _Rejected(ValueError):
    pass


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise _Rejected("Duplicate JSON field")
    return result


def _finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise _Rejected("Non-finite JSON number")
    return value


def _constant(_name):
    raise _Rejected("Non-finite JSON number")


def strict_json(raw):
    """Parse UTF-8 JSON bytes, rejecting duplicate fields and every number that is not finite.

    Number literals such as 1e999 overflow to infinity in the standard parser, which
    also detects UTF-16 and UTF-32 and decodes lone surrogate bytes when given bytes.
    Decode strictly first. A byte order mark is rejected. An escape such as \\ud800 is
    valid JSON text and is kept. The errors never quote the input. Callers check their
    own schema and bytes.
    """
    try:
        if type(raw) is not bytes:
            raise ValueError
        return json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=_unique,
            parse_float=_finite,
            parse_constant=_constant,
        )
    except _Rejected as error:
        raise ValueError(str(error)) from None
    except (ValueError, RecursionError):
        # Includes malformed text, invalid UTF-8 and integers over the interpreter's digit limit.
        raise ValueError("Invalid JSON") from None


def unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def require_hard_links(directory):
    """Probe the official output directory before any label parsing."""
    with NamedTemporaryFile(dir=directory, prefix=".v03-link-check-") as probe:
        alias = probe.name + ".link"
        os.link(probe.name, alias)
        os.unlink(alias)


def _record_bytes(record):
    return (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()


def reserve_attempt(marker, record):
    fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(_record_bytes(record))
        stream.flush()
        os.fsync(stream.fileno())
    sync_directory(marker.parent)


def publish_result(destination, record):
    """Publish durably without replacing an existing result or cleaning failed attempts."""
    with NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".partial", delete=False
    ) as stream:
        stream.write(_record_bytes(record))
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, destination)
        os.unlink(stream.name)
        os.fsync(stream.fileno())
    sync_directory(destination.parent)


# Canonical records, descriptor-relative reads and write-once publication for new v0.3 files.
# The functions above keep the byte layout of the records they already write.
PRIVATE_PATH = re.compile(r"(?:/[A-Za-z0-9._][A-Za-z0-9._+-]*)+")
NAME = re.compile(r"[A-Za-z0-9._][A-Za-z0-9._+-]*")


def file_name(value):
    """Whether a value is a file name as the readers of this module accept one.

    Text of ASCII letters, digits, dot, underscore, plus and hyphen that starts with
    none of plus and hyphen and is not a dot component. Nothing is looked up.
    """
    return type(value) is str and NAME.fullmatch(value) is not None and value not in (".", "..")


class PublicationInterrupted(RuntimeError):
    """A write did not finish. The target, a temporary file or neither may exist."""

    def __init__(self):
        super().__init__(
            "Publication was interrupted. Existing files are kept and nothing is retried."
        )


class Releases:
    """The one keeper of everything that must be released, and of what releasing meets.

    A resource is handed over the moment it is obtained, before anything else can
    fail. Each resource is released once and on its own: a release that fails never
    stops the ones after it, and it is never tried again, because after a failed
    close the same number may already name something else. Such a resource is kept
    in ``unconfirmed``.

    The keeper records the first ordinary error, the first interruption and every
    private note. ``settle`` turns that into the one exception to raise. Use it as a
    context manager for the resources of one call, or keep it for a longer life.
    """

    def __init__(self, failure=None):
        self.error = self.interruption = None
        self.notes, self.unconfirmed = [], []
        self._held, self._failure, self._order = [], failure, []

    def note(self, error):
        """Record what an operation or a release raised. The first of each kind is kept."""
        self.notes.append(error)
        self._order.append(error)
        if isinstance(error, Exception):
            self.error = self.error or error
        else:
            self.interruption = self.interruption or error

    def operation(self, first):
        """Place the error of the operation among what releasing met. Return the earliest."""
        if first is not None and not any(first is known for known in self._order):
            self._order.append(first)
        return self._order[0] if self._order else None

    def attempt(self, action):
        """Run one cleanup step and keep what it raises. Return whether it succeeded."""
        try:
            action()
        except BaseException as error:
            self.note(error)
            return False
        return True

    def step(self, label, action):
        """Release one resource inside its own boundary. Return whether that is confirmed.

        Whatever the action raises is kept, and the resource is named as unconfirmed.
        An action that returns False could not confirm its release without an error.
        """
        try:
            if action() is not False:
                return True
        except BaseException as error:
            self.note(error)
        self.unconfirmed.append(label)
        return False

    def hold(self, label, release):
        """Take over one resource, to be released by ``release()``. Return the label.

        If it cannot even be recorded, nobody else knows of it: it is released here,
        and the error of the recording is raised.
        """
        try:
            self._held.append([label, release])
        except BaseException:
            try:
                release()
            except BaseException:
                pass
            raise
        return label

    def descriptor(self, descriptor):
        """Take over a descriptor that is already open, on the same terms as ``hold``."""
        try:
            self._held.append([descriptor, None])
        except BaseException:
            try:
                os.close(descriptor)
            except BaseException:
                pass
            raise
        return descriptor

    def acquire(self, opener, *arguments, **options):
        """Open a descriptor into a place that was kept for it before it existed.

        The place is recorded first. The opened descriptor is then stored in it by a
        plain assignment, so that nothing can fail between its opening and its
        ownership. Use this wherever a descriptor is opened.
        """
        place = [None, None]
        self._held.append(place)
        try:
            place[0] = opener(*arguments, **options)
        except BaseException:
            self._held[:] = [entry for entry in self._held if entry is not place]
            raise
        return place[0]

    def holds(self, label):
        return label is not None and any(entry[0] == label for entry in self._held)

    def _let_go(self, entry):
        label, release = entry
        if release is None:
            return self.step(label, lambda: os.close(label))
        return self.step(label, release)

    def release(self, label):
        """Release one held resource now, once. Return whether that was confirmed."""
        for position, entry in enumerate(self._held):
            if label is not None and entry[0] == label:
                del self._held[position]
                return self._let_go(entry)
        return True

    def release_all(self):
        """Release everything still held, the latest first."""
        while self._held:
            entry = self._held.pop()
            if entry[0] is not None:
                self._let_go(entry)

    def give(self, label):
        """Hand a resource back to the caller, unless something has gone wrong meanwhile.

        After a failure the keeper holds on to it and releases it with the rest.
        """
        if self.error is None and self.interruption is None:
            self._held[:] = [entry for entry in self._held if entry[0] != label]
        return label

    def settle(self, first=None, failure=None):
        """Raise what the rules require once everything is released, or return.

        ``first`` is the error of the operation itself, which the caller raises again
        when this returns. When it is an interruption, it passes as it is. An
        interruption met while releasing is raised instead, with the ordinary error
        that came before it as its cause: the operation's, or else the first of a
        release. Without an error of the operation, an ordinary error of a release
        fails the operation with a fixed error, ``failure()`` or the keeper's own.
        """
        self.operation(first)
        if first is not None and not isinstance(first, Exception):
            return
        later = self.interruption
        if later is not None:
            # Its cause is the first ordinary error that came before it, if there is one.
            before = self._order[: [known is later for known in self._order].index(True)]
            ordinary = [known for known in before if isinstance(known, Exception)]
            raise later from (ordinary[0] if ordinary else None)
        if first is None and self.error is not None:
            raise (failure or self._failure)() from None

    def abort(self, first):
        """The operation failed with ``first``: release everything, then settle."""
        self.operation(first)
        self.release_all()
        self.settle(first)

    def __enter__(self):
        return self

    def __exit__(self, kind, first, traceback):
        self.operation(first)
        self.release_all()
        self.settle(first)
        return False


class ReleaseFailed(ValueError):
    """Nothing was wrong with what was asked, but something could not be released."""


def _closing(message):
    """Releases for one call of this module. A failed release alone gives this fixed error."""
    return Releases(lambda: ReleaseFailed(message))


def canonical_json(value):
    """Serialize a new v0.3 record: sorted keys, compact separators, ASCII, one final LF."""
    text = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return (text + "\n").encode("utf-8")


def read_canonical(raw):
    """Parse strictly, then require the bytes to be exactly the canonical serialization."""
    value = strict_json(raw)
    try:
        canonical = canonical_json(value)
    except (ValueError, RecursionError):
        raise ValueError("Invalid JSON") from None
    if canonical != raw:
        raise ValueError("JSON bytes are not canonical")
    return value


def private_path(value):
    """Whether text is a bound private path: absolute, normalized, unambiguous ASCII.

    Check the text as written. Each component holds letters, digits, dot, underscore,
    plus or hyphen, starts with none of plus and hyphen, and is not a dot component.
    """
    return (
        type(value) is str
        and PRIVATE_PATH.fullmatch(value) is not None
        and not {".", ".."} & set(value.split("/"))
        and os.path.normpath(value) == value
    )


def open_directory(path):
    """Open a private directory by walking each component without following a link.

    Each directory is handed to the keeper before the next one is opened and before
    its parent is closed, so that no failure on the way leaves one open.
    """
    if not private_path(path):
        raise ValueError("A private path is not written canonically")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with _closing("A private directory could not be closed") as held:
        try:
            descriptor = held.acquire(os.open, "/", flags)
            for part in path.split("/")[1:]:
                child = held.acquire(os.open, part, flags, dir_fd=descriptor)
                if not held.release(descriptor):
                    # Known now, so it is the error. Nothing deeper is opened after it.
                    raise ReleaseFailed("A private directory could not be closed")
                descriptor = child
        except OSError:
            raise ValueError("A private directory is missing or reached through a link") from None
        return held.give(descriptor)


def open_child(directory, name):
    """Open one subdirectory of an open directory without following a link."""
    if not file_name(name):
        raise ValueError("A directory name is not written canonically")
    try:
        return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
    except OSError:
        raise ValueError("A private directory is missing or reached through a link") from None


def read_regular(directory, name):
    """Read a regular file by name inside an open directory. Return bytes and file identity."""
    if not file_name(name):
        raise ValueError("A file name is not written canonically")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with _closing("A required file could not be closed") as held:
        try:
            descriptor = held.acquire(os.open, name, flags, dir_fd=directory)
        except OSError:
            raise ValueError("A required file is missing or is a link") from None
        try:
            details = os.fstat(descriptor)
            if not stat.S_ISREG(details.st_mode):
                raise ValueError("A required file is not a regular file")
            chunks = []
            while chunk := os.read(descriptor, 1 << 20):
                chunks.append(chunk)
        except OSError:
            raise ValueError("A required file could not be read") from None
        return b"".join(chunks), (details.st_dev, details.st_ino)


def read_private_file(path):
    """Read a regular file at a canonical private path through no-follow descriptors."""
    if not private_path(path):
        raise ValueError("A private path is not written canonically")
    parent, _, name = path.rpartition("/")
    if not parent:
        raise ValueError("A private file must be inside a directory")
    with _closing("A private directory could not be closed") as held:
        directory = held.acquire(open_directory, parent)
        return read_regular(directory, name)[0]


def _write_new(directory, name, raw):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with Releases(PublicationInterrupted) as held:
        descriptor = held.acquire(os.open, name, flags, 0o444, dir_fd=directory)
        view = memoryview(raw)
        while view:
            view = view[os.write(descriptor, view) :]
        os.fsync(descriptor)


def _require_absent(directory, name):
    if not file_name(name):
        raise ValueError("A file name is not written canonically")
    try:
        os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return
    except OSError:
        raise PublicationInterrupted() from None
    raise FileExistsError("The file already exists")


def create_exclusive(directory, name, raw):
    """Create a file that must not exist, such as an attempt marker, and sync it.

    An existing name raises FileExistsError before anything is written. A later
    failure raises PublicationInterrupted and leaves what was written.
    """
    _require_absent(directory, name)
    try:
        _write_new(directory, name, raw)
        os.fsync(directory)
    except FileExistsError:
        raise FileExistsError("The file already exists") from None
    except OSError:
        raise PublicationInterrupted() from None


def publish_exclusive(directory, name, raw):
    """Publish complete bytes under a name that must not exist, without replacement.

    Write and sync a temporary file, link it to the target, remove the temporary
    name and sync the directory. An existing target raises FileExistsError. Any
    other failure raises PublicationInterrupted: the target may already be linked,
    only the temporary file may remain, or neither. Nothing is removed or retried.
    """
    _require_absent(directory, name)
    temporary = f".{name}.{os.urandom(8).hex()}.partial"
    try:
        _write_new(directory, temporary, raw)
    except OSError:
        raise PublicationInterrupted() from None
    # Prepared before the link, so that nothing has to be built once its answer is known.
    exists, held = FileExistsError("The file already exists"), Releases(PublicationInterrupted)

    def remove():
        os.unlink(temporary, dir_fd=directory)

    try:
        os.link(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
    except FileExistsError:
        # The target appeared after the first check. That is the error, recorded before
        # anything else runs. This call wrote only its own temporary file, which the
        # keeper removes afterwards: what that meets does not replace the error, and an
        # interruption carries it.
        held.operation(exists)
        held.hold(temporary, remove)
        held.abort(exists)
        raise exists from None
    except OSError:
        raise PublicationInterrupted() from None
    try:
        os.unlink(temporary, dir_fd=directory)
        os.fsync(directory)
    except OSError:
        raise PublicationInterrupted() from None
