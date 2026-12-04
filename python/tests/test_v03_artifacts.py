"""Check frozen archive intake and score publication using temporary fixtures."""

import errno
import json
import os
import re

import pytest

from validation import v03_artifacts as artifacts
from validation.holdout import sha256


def reference(path, raw):
    return {"path": path, "sha256": sha256(raw)}


def test_distinct_archives_allow_identical_bytes(tmp_path):
    raw = b"{}"
    for name in ("first.json", "second.json"):
        (tmp_path / name).write_bytes(raw)
    assert artifacts.load_archives(
        tmp_path, {"official": reference("first.json", raw), "other": reference("second.json", raw)}
    ) == {"official": {}, "other": {}}


@pytest.mark.parametrize("alias", ("hardlink", "symlink", "directory-symlink", "lexical", "same"))
def test_archive_aliases_are_rejected(tmp_path, alias):
    raw = b"{}"
    original = tmp_path / "first.json"
    original.write_bytes(raw)
    path = "second.json"
    if alias == "hardlink":
        os.link(original, tmp_path / path)
    elif alias == "symlink":
        (tmp_path / path).symlink_to(original)
    elif alias == "directory-symlink":
        (tmp_path / "link").symlink_to(tmp_path, target_is_directory=True)
        path = "link/first.json"
    elif alias == "lexical":
        path = "./first.json"
    else:
        path = "first.json"
    with pytest.raises((ValueError, OSError)):
        artifacts.load_archives(
            tmp_path, {"official": reference("first.json", raw), "other": reference(path, raw)}
        )


def test_archive_identity_bytes_and_digest_use_the_same_open_file(tmp_path, monkeypatch):
    path = tmp_path / "archive.json"
    raw = b'{"value":1}'
    path.write_bytes(raw)
    fstat = os.fstat

    def replace_after_open(fd):
        path.unlink()
        path.write_bytes(b'{"value":2}')
        return fstat(fd)

    monkeypatch.setattr(artifacts.os, "fstat", replace_after_open)
    assert artifacts.load_archives(tmp_path, {"official": reference(path.name, raw)}) == {
        "official": {"value": 1}
    }


def test_attempt_marker_rejects_reentry(tmp_path):
    marker = tmp_path / "attempt.json"
    artifacts.reserve_attempt(marker, {"freeze": "fixture"})
    with pytest.raises(FileExistsError):
        artifacts.reserve_attempt(marker, {"freeze": "different"})
    assert json.loads(marker.read_bytes()) == {"freeze": "fixture"}


def test_hard_link_probe_rejects_unsupported_output(tmp_path, monkeypatch):
    def unsupported(*args):
        raise OSError(errno.EOPNOTSUPP, "hard links are unavailable")

    monkeypatch.setattr(artifacts.os, "link", unsupported)
    with pytest.raises(OSError) as failure:
        artifacts.require_hard_links(tmp_path)
    assert failure.value.errno == errno.EOPNOTSUPP
    assert not list(tmp_path.iterdir())


def test_publication_never_overwrites(tmp_path):
    result = tmp_path / "result.json"
    artifacts.publish_result(result, {"score": "first"})
    with pytest.raises(FileExistsError) as failure:
        artifacts.publish_result(result, {"score": "second"})
    assert failure.value.errno == errno.EEXIST
    assert json.loads(result.read_bytes()) == {"score": "first"}
    (partial,) = tmp_path.glob("*.partial")
    assert json.loads(partial.read_bytes()) == {"score": "second"}


@pytest.mark.parametrize("interrupt", ("before-link", "after-link", "directory-fsync"))
def test_publication_failure_preserves_evidence(tmp_path, monkeypatch, interrupt):
    result = tmp_path / "result.json"
    marker = tmp_path / "attempt.json"
    artifacts.reserve_attempt(marker, {"freeze": "fixture"})

    def interrupt_publication(*args):
        raise OSError(errno.EIO, "injected publication interruption")

    if interrupt == "before-link":
        monkeypatch.setattr(artifacts.os, "link", interrupt_publication)
    elif interrupt == "after-link":
        monkeypatch.setattr(artifacts.os, "unlink", interrupt_publication)
    else:
        monkeypatch.setattr(artifacts, "sync_directory", interrupt_publication)
    with pytest.raises(OSError, match="injected"):
        artifacts.publish_result(result, {"score": 1})
    assert marker.is_file()
    partials = list(tmp_path.glob("*.partial"))
    if interrupt == "before-link":
        assert not result.exists()
        assert len(partials) == 1
    elif interrupt == "after-link":
        assert len(partials) == 1 and partials[0].samefile(result)
        assert json.loads(result.read_bytes()) == {"score": 1}
    else:
        assert not partials
        assert json.loads(result.read_bytes()) == {"score": 1}
    with pytest.raises(FileExistsError):
        artifacts.reserve_attempt(marker, {"freeze": "fixture"})


@pytest.mark.parametrize(
    "raw",
    (
        b'{"a": {"b": [1, NaN]}}',
        b'{"a": [{"b": Infinity}]}',
        b'{"a": {"b": -Infinity}}',
        b'{"a": [0, {"b": 1e999}]}',
        b'{"a": {"b": [-1e999]}}',
        b'{"a": 1.0E+400}',
        b'{"a": {"b": 1, "b": 1}}',
        b'[{"a": 1, "a": 2}]',
        b'{"a": 1',
        b"",
        b'{"a": "\xff"}',
        b'{"a": ' + b"9" * 5000 + b"}",
        b"[" * 100000,
    ),
)
def test_strict_json_rejects_ambiguous_or_non_finite_input(tmp_path, raw):
    with pytest.raises(ValueError) as caught:
        artifacts.strict_json(raw)
    assert str(caught.value) in ("Duplicate JSON field", "Non-finite JSON number", "Invalid JSON")
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    (tmp_path / "archive.json").write_bytes(raw)
    with pytest.raises(ValueError) as loaded:
        artifacts.load_archives(tmp_path, {"official": reference("archive.json", raw)})
    assert str(tmp_path) not in str(loaded.value)


def test_strict_json_keeps_ordinary_values_exactly():
    import math
    import struct

    raw = (
        b'{"int": 9007199254740993, "negative": -7, "float": 0.1, "zero": -0.0, '
        b'"tiny": 5e-324, "large": 1.7976931348623157e308, "exponent": 1E2, '
        b'"text": "\\u00e9\\u4e2d", "raw": "\xc3\xa9", "nested": [true, null, {"k": []}]}'
    )
    value = artifacts.strict_json(raw)
    assert value == json.loads(raw)
    assert type(value["int"]) is int and value["int"] == 9007199254740993
    assert type(value["exponent"]) is float and type(value["negative"]) is int
    assert math.copysign(1.0, value["zero"]) == -1.0
    for key in ("float", "zero", "tiny", "large"):
        assert struct.pack("<d", value[key]) == struct.pack("<d", json.loads(raw)[key])
    assert value["tiny"] > 0 and value["text"] == "\u00e9\u4e2d" and value["raw"] == "\u00e9"
    escaped = artifacts.strict_json(
        b'{"lone": "\\ud800", "pair": "\\ud83d\\ude00", "mark": "\\ufeff"}'
    )
    assert escaped == {"lone": "\ud800", "pair": "\U0001f600", "mark": "\ufeff"}
    assert artifacts.strict_json("\U0001f600 \u00e9".join(('{"k": "', '"}')).encode()) == {
        "k": "\U0001f600 \u00e9"
    }


ENCODED = '{"key": "value", "n": 1.5}'


@pytest.mark.parametrize(
    "raw",
    (
        b"\xef\xbb\xbf" + ENCODED.encode(),
        ENCODED.encode("utf-16"),
        ENCODED.encode("utf-16-le"),
        ENCODED.encode("utf-16-be"),
        b"\xff\xfe" + ENCODED.encode("utf-16-le"),
        b"\xfe\xff" + ENCODED.encode("utf-16-be"),
        ENCODED.encode("utf-32"),
        ENCODED.encode("utf-32-le"),
        ENCODED.encode("utf-32-be"),
        b"\xff\xfe\x00\x00" + ENCODED.encode("utf-32-le"),
        b"\x00\x00\xfe\xff" + ENCODED.encode("utf-32-be"),
        b'{"a":"\xed\xa0\x80"}',
        b'{"a":"\xed\xb0\x80"}',
        b'{"a":"\xed\xa0\xbd\xed\xb8\x80"}',
        b'{"a":"\xc0\xaf"}',
        b'{"a":"\xe0\x80\xaf"}',
        b'{"a":"\xf0\x80\x80\xaf"}',
        b'{"a":"\xc1\xbf"}',
        b'{"a":"\xe2\x82"}',
        b'{"a":"\xf0\x9f\x98"}',
        b'{"a":"\xc3',
        b'{"a":"\x80"}',
        b'{"a":"\xf8\x88\x80\x80\x80"}',
        b'{"a":"\xf4\x90\x80\x80"}',
        b'{"a":"\xff"}',
    ),
)
def test_strict_json_requires_plain_strict_utf8(tmp_path, raw):
    with pytest.raises(ValueError) as caught:
        artifacts.strict_json(raw)
    assert str(caught.value) == "Invalid JSON"
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    (tmp_path / "archive.json").write_bytes(raw)
    with pytest.raises(ValueError) as loaded:
        artifacts.load_archives(tmp_path, {"official": reference("archive.json", raw)})
    assert str(loaded.value) == "Invalid JSON" and str(tmp_path) not in str(loaded.value)


@pytest.mark.parametrize(
    "value", (ENCODED, bytearray(ENCODED.encode()), memoryview(ENCODED.encode()), None, {}, 1)
)
def test_strict_json_accepts_only_bytes(value):
    with pytest.raises(ValueError, match="Invalid JSON"):
        artifacts.strict_json(value)


# Canonical records, descriptor reads and write-once publication for new files.


def test_canonical_json_is_sorted_compact_ascii_with_one_newline():
    value = {"b": [1, 2.5, -0.0, True, None], "a": {"z": "\u00e9", "y": 1e-7}, "c": 10**20}
    raw = artifacts.canonical_json(value)
    assert raw == (
        b'{"a":{"y":1e-07,"z":"\\u00e9"},"b":[1,2.5,-0.0,true,null],"c":100000000000000000000}\n'
    )
    assert artifacts.read_canonical(raw) == value
    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        artifacts.canonical_json({"a": float("nan")})


@pytest.mark.parametrize(
    "raw",
    (
        b'{"a":1}',
        b'{"a":1}\n\n',
        b'{"a": 1}\n',
        b'{"b":1,"a":2}\n',
        b'{\n  "a": 1\n}\n',
        b'{"a":1.0e0}\n',
        b'{"a":1.50}\n',
        b'{"a":"\xc3\xa9"}\n',
        b'{"a":"\\u00E9"}\n',
        b'{"a":1}\r\n',
        b" " + b'{"a":1}\n',
    ),
)
def test_valid_json_in_another_byte_form_is_not_canonical(raw):
    assert artifacts.strict_json(raw) is not None
    with pytest.raises(ValueError, match="not canonical"):
        artifacts.read_canonical(raw)


@pytest.mark.parametrize(
    "raw",
    (
        b'{"a":1,"a":1}\n',
        b'{"a":NaN}\n',
        b'{"a":1e999}\n',
        b"\xef\xbb\xbf{}\n",
        b"{}\n".decode().encode("utf-16"),
        b"",
    ),
)
def test_canonical_reader_keeps_the_strict_parser_rules(raw):
    with pytest.raises(ValueError, match="Invalid JSON|Duplicate|Non-finite"):
        artifacts.read_canonical(raw)


@pytest.mark.parametrize(
    "value",
    (
        "/a",
        "/a/b.c/d_e/f+g/h-i",
        "/.cache/x",
        "/0/1",
    ),
)
def test_private_path_accepts_registered_spelling(value):
    assert artifacts.private_path(value)


@pytest.mark.parametrize(
    "value",
    (
        "/",
        "",
        "a/b",
        "//a",
        "/a//b",
        "/a/./b",
        "/a/../b",
        "/a/b/",
        "/a/b/.",
        "/a b",
        "/a\tb",
        "/a\nb",
        "/a/\u00e9",
        "/a/+b",
        "/a/-b",
        "/-a",
        "/a,b",
        "/a:b",
        "/a'b",
        "/a\\b",
        b"/a",
        None,
    ),
)
def test_private_path_rejects_other_spellings(value):
    assert not artifacts.private_path(value)


def test_private_reads_never_follow_a_link(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (real / "record.json").write_bytes(b"{}\n")
    assert artifacts.read_private_file(str(real / "record.json")) == b"{}\n"
    descriptor = artifacts.open_directory(str(real))
    raw, identity = artifacts.read_regular(descriptor, "record.json")
    details = (real / "record.json").stat()
    assert raw == b"{}\n" and identity == (details.st_dev, details.st_ino)
    (tmp_path / "alias").symlink_to(real)
    (real / "link.json").symlink_to(real / "record.json")
    (real / "pipe").mkdir()
    written = "A private path is not written canonically"
    for path, message in (
        (str(tmp_path / "alias" / "record.json"), "A private directory is missing or reached"),
        (str(real / "link.json"), "A required file is missing or is a link"),
        (str(real / "absent.json"), "A required file is missing or is a link"),
        (str(real / "pipe"), "A required file is not a regular file"),
        (str(real) + "//record.json", written),
        ("record.json", written),
        ("/record.json", "A private file must be inside a directory"),
    ):
        with pytest.raises(ValueError, match=message) as caught:
            artifacts.read_private_file(path)
        assert str(tmp_path) not in str(caught.value)
    name_written = "A file name is not written canonically"
    for name, message in (
        ("link.json", "A required file is missing or is a link"),
        ("absent.json", "A required file is missing or is a link"),
        ("pipe", "A required file is not a regular file"),
        ("../real/record.json", name_written),
        ("a/b", name_written),
        ("", name_written),
    ):
        with pytest.raises(ValueError, match=message):
            artifacts.read_regular(descriptor, name)
    with pytest.raises(ValueError, match="A private directory is missing or reached through"):
        artifacts.open_directory(str(tmp_path / "alias"))
    assert (
        os.fstat(artifacts.open_child(descriptor, "pipe")).st_ino == (real / "pipe").stat().st_ino
    )
    os.close(descriptor)


def test_exclusive_marker_and_publication_never_replace(tmp_path):
    descriptor = artifacts.open_directory(str(tmp_path))
    artifacts.create_exclusive(descriptor, ".marker.json", b"first\n")
    artifacts.publish_exclusive(descriptor, "result.json", b"first\n")
    for write in (artifacts.create_exclusive, artifacts.publish_exclusive):
        for name in (".marker.json", "result.json"):
            with pytest.raises(FileExistsError):
                write(descriptor, name, b"second\n")
    (tmp_path / "dangling.json").symlink_to(tmp_path / "absent")
    for write in (artifacts.create_exclusive, artifacts.publish_exclusive):
        with pytest.raises(FileExistsError):
            write(descriptor, "dangling.json", b"second\n")
    assert sorted(os.listdir(tmp_path)) == [".marker.json", "dangling.json", "result.json"]
    assert (tmp_path / "result.json").read_bytes() == b"first\n"
    assert (tmp_path / "result.json").stat().st_mode & 0o777 == 0o444
    for name in ("a/b.json", "../b.json", "", "+b.json"):
        with pytest.raises(ValueError, match="A file name is not written canonically"):
            artifacts.publish_exclusive(descriptor, name, b"x")
    os.close(descriptor)


@pytest.mark.parametrize("step", ("write", "sync-file", "link", "unlink", "sync-directory"))
def test_interrupted_publication_keeps_what_exists_and_says_so(tmp_path, monkeypatch, step):
    descriptor = artifacts.open_directory(str(tmp_path))
    real = {name: getattr(os, name) for name in ("fsync", "link", "unlink", "open")}
    calls = {"fsync": 0}

    def fail(*args, **kwargs):
        raise OSError(errno.EIO, "injected failure at /private/location")

    def fsync(target):
        calls["fsync"] += 1
        if (step == "sync-file" and calls["fsync"] == 1) or (
            step == "sync-directory" and calls["fsync"] == 2
        ):
            fail()
        return real["fsync"](target)

    monkeypatch.setattr(os, "fsync", fsync)
    if step == "write":
        monkeypatch.setattr(os, "open", fail)
    if step in ("link", "unlink"):
        monkeypatch.setattr(os, step, fail)
    with pytest.raises(artifacts.PublicationInterrupted) as caught:
        artifacts.publish_exclusive(descriptor, "result.json", b"complete\n")
    monkeypatch.undo()
    assert "private" not in str(caught.value) and caught.value.__cause__ is None
    names = sorted(os.listdir(tmp_path))
    target = "result.json" in names
    temporary = [name for name in names if name.endswith(".partial")]
    assert (target, len(temporary)) == {
        "write": (False, 0),
        "sync-file": (False, 1),
        "link": (False, 1),
        "unlink": (True, 1),
        "sync-directory": (True, 0),
    }[step]
    if target:
        assert (tmp_path / "result.json").read_bytes() == b"complete\n"
    # Nothing is cleaned up and a second call never replaces what the first one left.
    if target:
        with pytest.raises(FileExistsError):
            artifacts.publish_exclusive(descriptor, "result.json", b"other\n")
        assert sorted(os.listdir(tmp_path)) == names
    os.close(descriptor)


def test_target_that_appears_during_publication_is_kept(tmp_path, monkeypatch):
    descriptor = artifacts.open_directory(str(tmp_path))
    real_link = os.link

    def racing_link(source, target, **kwargs):
        (tmp_path / "result.json").write_bytes(b"other writer\n")
        return real_link(source, target, **kwargs)

    monkeypatch.setattr(os, "link", racing_link)
    with pytest.raises(FileExistsError):
        artifacts.publish_exclusive(descriptor, "result.json", b"complete\n")
    monkeypatch.undo()
    assert os.listdir(tmp_path) == ["result.json"]
    assert (tmp_path / "result.json").read_bytes() == b"other writer\n"
    os.close(descriptor)


@pytest.mark.parametrize("step", ("write", "sync-file", "sync-directory"))
def test_interrupted_marker_is_reported_and_kept(tmp_path, monkeypatch, step):
    descriptor = artifacts.open_directory(str(tmp_path))
    real_fsync = os.fsync
    calls = {"fsync": 0}

    def fail(*args, **kwargs):
        raise OSError(errno.ENOSPC, "injected failure")

    def fsync(target):
        calls["fsync"] += 1
        if calls["fsync"] == {"sync-file": 1, "sync-directory": 2}.get(step):
            fail()
        return real_fsync(target)

    monkeypatch.setattr(os, "fsync", fsync)
    if step == "write":
        monkeypatch.setattr(os, "open", fail)
    with pytest.raises(artifacts.PublicationInterrupted):
        artifacts.create_exclusive(descriptor, ".marker.json", b"started\n")
    monkeypatch.undo()
    assert ((tmp_path / ".marker.json").exists()) == (step != "write")
    if step != "write":
        with pytest.raises(FileExistsError):
            artifacts.create_exclusive(descriptor, ".marker.json", b"started\n")
    os.close(descriptor)


def test_earlier_writers_keep_their_byte_layout(tmp_path):
    record = {"b": 1, "a": {"c": [1, 2]}}
    artifacts.publish_result(tmp_path / "legacy.json", record)
    artifacts.reserve_attempt(tmp_path / "legacy-marker.json", record)
    expected = (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()
    assert (tmp_path / "legacy.json").read_bytes() == expected
    assert (tmp_path / "legacy-marker.json").read_bytes() == expected
    assert expected != artifacts.canonical_json(record)


def test_failed_directory_and_file_opens_leave_no_open_descriptor(tmp_path):
    real = tmp_path / "real"
    (real / "inner").mkdir(parents=True)
    (real / "inner" / "file.json").write_bytes(b"{}\n")
    (tmp_path / "alias").symlink_to(real)
    (real / "linked").symlink_to(real / "inner")
    failing = (
        lambda: artifacts.open_directory(str(real / "absent" / "deeper" / "deepest")),
        lambda: artifacts.open_directory(str(tmp_path / "alias" / "inner")),
        lambda: artifacts.open_directory(str(real / "linked")),
        lambda: artifacts.open_directory(str(real / "inner" / "file.json")),
        lambda: artifacts.read_private_file(str(real / "absent" / "file.json")),
        lambda: artifacts.read_private_file(str(real / "inner" / "absent.json")),
        lambda: artifacts.read_private_file(str(real / "linked" / "file.json")),
        lambda: artifacts.read_private_file(str(real / "inner")),
    )
    directory = "A private directory is missing or reached through a link"
    messages = (
        directory,
        directory,
        directory,
        directory,
        directory,
        "A required file is missing or is a link",
        directory,
        "A required file is not a regular file",
    )
    before = len(os.listdir("/proc/self/fd"))
    for call, message in zip(failing, messages, strict=True):
        for _ in range(8):
            with pytest.raises(ValueError, match=message):
                call()
    assert len(os.listdir("/proc/self/fd")) == before
    descriptor = artifacts.open_directory(str(real / "inner"))
    assert len(os.listdir("/proc/self/fd")) == before + 1
    for name, message in (
        ("absent.json", "A required file is missing or is a link"),
        ("../inner/file.json", "A file name is not written canonically"),
        ("file.json/", "A file name is not written canonically"),
    ):
        with pytest.raises(ValueError, match=message):
            artifacts.read_regular(descriptor, name)
    assert artifacts.read_regular(descriptor, "file.json")[0] == b"{}\n"
    os.close(descriptor)
    assert len(os.listdir("/proc/self/fd")) == before


# The one keeper of releases.


def raising(error):
    def release():
        raise error

    return release


def keeper_with(log, *failures):
    """A keeper that holds a, b and c. Releasing the named ones fails with the given error."""
    keeper = artifacts.Releases(lambda: ValueError("fixed"))
    failing = dict(failures)
    for label in "abc":

        def release(label=label):
            log.append(label)
            if label in failing:
                raise failing[label]

        keeper.hold(label, release)
    return keeper


def test_keeper_releases_everything_once_latest_first_and_reports_only_a_failure():
    log = []
    with keeper_with(log) as keeper:
        assert keeper.holds("a") and not keeper.holds("z")
        assert keeper.release("b") and not keeper.holds("b")
        assert keeper.release("b") and log == ["b"]
    assert log == ["b", "c", "a"]
    assert (keeper.error, keeper.interruption, keeper.notes, keeper.unconfirmed) == (
        None,
        None,
        [],
        [],
    )
    keeper.release_all()
    assert log == ["b", "c", "a"]


def test_keeper_fails_a_clean_operation_when_a_release_fails_and_still_releases_the_rest():
    log, one, two = [], OSError(5, "one"), RuntimeError("two")
    with pytest.raises(ValueError, match="^fixed$") as caught:
        with keeper_with(log, ("c", one), ("a", two)) as keeper:
            pass
    assert log == ["c", "b", "a"] and caught.value.__cause__ is None
    assert keeper.error is one and keeper.notes == [one, two] and keeper.unconfirmed == ["c", "a"]
    # A failed release is not tried again.
    keeper.release_all()
    assert keeper.release("c") and log == ["c", "b", "a"]


def test_keeper_keeps_the_error_of_the_operation_over_those_of_its_releases():
    log, first, later = [], LookupError("first"), OSError(5, "later")
    with pytest.raises(LookupError) as caught:
        with keeper_with(log, ("b", later)) as keeper:
            raise first
    assert caught.value is first and first.__cause__ is None and log == ["c", "b", "a"]
    assert keeper.notes == [later] and keeper.unconfirmed == ["b"]


@pytest.mark.parametrize("kind", (KeyboardInterrupt, SystemExit))
def test_keeper_raises_an_interruption_of_a_release_with_the_earlier_error_as_its_cause(kind):
    interruption = kind("fixture")
    # After an error of the operation.
    log, first = [], LookupError("first")
    with pytest.raises(kind) as caught:
        with keeper_with(log, ("c", OSError(5, "x")), ("b", interruption)) as keeper:
            raise first
    assert caught.value is interruption and interruption.__cause__ is first
    assert log == ["c", "b", "a"] and keeper.unconfirmed == ["c", "b"]
    # Without one, after an ordinary error of an earlier release.
    log, earlier = [], OSError(5, "earlier")
    interruption = kind("fixture")
    with pytest.raises(kind) as caught:
        with keeper_with(log, ("c", earlier), ("a", interruption)) as keeper:
            pass
    assert caught.value is interruption and interruption.__cause__ is earlier
    assert log == ["c", "b", "a"] and keeper.error is earlier
    # An ordinary error that came only after the interruption is no cause of it.
    log, interruption = [], kind("fixture")
    with pytest.raises(kind) as caught:
        with keeper_with(log, ("c", interruption), ("a", OSError(5, "after"))) as keeper:
            pass
    assert caught.value is interruption and interruption.__cause__ is None
    assert log == ["c", "b", "a"] and len(keeper.notes) == 2


@pytest.mark.parametrize("kind", (KeyboardInterrupt, SystemExit))
def test_keeper_passes_an_interruption_of_the_operation_as_it_is(kind):
    log, first, later = [], kind("first"), KeyboardInterrupt("later")
    with pytest.raises(kind) as caught:
        with keeper_with(log, ("b", later), ("a", OSError(5, "x"))) as keeper:
            raise first
    assert caught.value is first and first.__cause__ is None and log == ["c", "b", "a"]
    assert keeper.interruption is later and len(keeper.notes) == 2


def test_keeper_hands_a_resource_back_only_while_nothing_has_gone_wrong():
    log = []
    with keeper_with(log) as keeper:
        assert keeper.give("b") == "b" and not keeper.holds("b")
    assert log == ["c", "a"]
    log = []
    with pytest.raises(ValueError, match="^fixed$"):
        with keeper_with(log, ("c", OSError(5, "x"))) as keeper:
            keeper.release("c")
            # Too late to hand it back: the keeper releases it with the rest.
            assert keeper.give("b") == "b" and keeper.holds("b")
    assert log == ["c", "b", "a"]


def test_keeper_step_names_what_it_could_not_confirm_and_an_attempt_does_not():
    keeper = artifacts.Releases(lambda: ValueError("fixed"))
    error = OSError(5, "x")
    assert keeper.attempt(lambda: None) and keeper.step("wait", lambda: None)
    assert not keeper.attempt(raising(error)) and keeper.unconfirmed == []
    assert not keeper.step("wait", raising(OSError(5, "y"))) and keeper.unconfirmed == ["wait"]
    assert keeper.error is error and len(keeper.notes) == 2
    with pytest.raises(ValueError, match="^fixed$"):
        keeper.settle()
    with pytest.raises(LookupError, match="^other$"):
        keeper.settle(failure=lambda: LookupError("other"))
    keeper.settle(LookupError("first"))


# Descriptors are handed to the keeper as they are opened, in every function of this module.


def open_descriptors():
    return sorted(os.listdir("/proc/self/fd"))


def failing_release(monkeypatch, position, error):
    """Make the given descriptor release close its descriptor and then fail."""
    real, closed = artifacts.Releases.step, []

    def step(keeper, label, action):
        if isinstance(label, int):
            os.fstat(label)
            closed.append(label)
            if len(closed) == position:
                return real(keeper, label, lambda: (action(), raising(error)()))
        return real(keeper, label, action)

    monkeypatch.setattr(artifacts.Releases, "step", step)
    return closed


def release_calls(tmp_path):
    real = tmp_path / "real"
    (real / "inner").mkdir(parents=True, exist_ok=True)
    (real / "inner" / "file.json").write_bytes(b"{}\n")
    return {
        # name: (the call, what it returns or None, the error of a failed release alone)
        "open_directory": (
            lambda: os.close(artifacts.open_directory(str(real / "inner"))),
            "A private directory could not be closed",
        ),
        "read_private_file": (
            lambda: artifacts.read_private_file(str(real / "inner" / "file.json")),
            "A (private directory|required file) could not be closed",
        ),
        "open_directory-refused": (
            lambda: artifacts.open_directory(str(real / "inner" / "absent" / "deeper")),
            None,
        ),
        "read_private_file-refused": (
            lambda: artifacts.read_private_file(str(real / "inner" / "absent.json")),
            None,
        ),
    }


@pytest.mark.parametrize(
    "name",
    ("open_directory", "read_private_file", "open_directory-refused", "read_private_file-refused"),
)
@pytest.mark.parametrize("error", (OSError(errno.EIO, "fixture"), KeyboardInterrupt("fixture")))
def test_no_descriptor_is_left_open_whichever_release_fails(tmp_path, monkeypatch, name, error):
    call, closing = release_calls(tmp_path)[name]
    before = open_descriptors()
    with monkeypatch.context() as patch:
        closed = failing_release(patch, 0, None)
        if closing is None:
            with pytest.raises(ValueError) as refusal:
                call()
            own = str(refusal.value)
        else:
            call()
    total = len(closed)
    assert total >= 3 and open_descriptors() == before
    for position in range(1, total + 1):
        with monkeypatch.context() as patch:
            closed = failing_release(patch, position, error)
            with pytest.raises((ValueError, KeyboardInterrupt)) as caught:
                call()
        # Whatever failed, every descriptor that was opened is closed again.
        assert open_descriptors() == before
        if isinstance(error, KeyboardInterrupt):
            assert caught.value is error
        elif closing is None and position == total:
            # Its own refusal stays when only the release after it fails.
            assert str(caught.value) == own and not isinstance(
                caught.value, artifacts.ReleaseFailed
            )
        else:
            assert closing is None or re.search(f"^{closing}$", str(caught.value))
            assert isinstance(caught.value, ValueError)


def test_child_directory_is_not_left_open_when_closing_its_parent_fails(tmp_path, monkeypatch):
    """The parent is released after its child was opened and handed to the keeper."""
    real = tmp_path / "real" / "inner"
    real.mkdir(parents=True)
    before, opened, real_open = open_descriptors(), [], os.open

    def record(path, flags, mode=0o777, *, dir_fd=None):
        opened.append(real_open(path, flags, mode, dir_fd=dir_fd))
        return opened[-1]

    walk = len(str(real).split("/")) - 1
    with monkeypatch.context() as patch:
        patch.setattr(artifacts.os, "open", record)
        closed = failing_release(patch, walk, OSError(errno.EIO, "fixture"))
        with pytest.raises(
            artifacts.ReleaseFailed, match="^A private directory could not be closed$"
        ):
            artifacts.open_directory(str(real))
    # The last parent failed to close. The directory itself had been opened by then.
    assert len(opened) == walk + 1 and closed[-1] == opened[-1] and len(closed) == walk + 1
    assert open_descriptors() == before


def test_read_error_stays_the_error_when_the_file_then_fails_to_close(tmp_path, monkeypatch):
    (tmp_path / "file.json").write_bytes(b"{}\n")
    directory = artifacts.open_directory(str(tmp_path))
    before, real = open_descriptors(), os.read
    with monkeypatch.context() as patch:
        patch.setattr(artifacts.os, "read", lambda *a: raising(OSError(errno.EIO, "read"))())
        closed = failing_release(patch, 1, OSError(errno.EBADF, "close"))
        with pytest.raises(ValueError, match="^A required file could not be read$") as caught:
            artifacts.read_regular(directory, "file.json")
    assert not isinstance(caught.value, artifacts.ReleaseFailed) and len(closed) == 1
    assert open_descriptors() == before and real is os.read
    os.close(directory)


@pytest.mark.parametrize("write", (artifacts.create_exclusive, artifacts.publish_exclusive))
def test_new_file_is_closed_and_reported_as_interrupted_when_its_close_fails(
    tmp_path, monkeypatch, write
):
    directory = artifacts.open_directory(str(tmp_path))
    before = open_descriptors()
    with monkeypatch.context() as patch:
        closed = failing_release(patch, 1, OSError(errno.EIO, "fixture"))
        with pytest.raises(artifacts.PublicationInterrupted):
            write(directory, "result.json", b"complete\n")
    assert len(closed) == 1 and open_descriptors() == before
    os.close(directory)


@pytest.mark.parametrize("deeper", ("exists", "missing", "interrupted"))
def test_nothing_deeper_is_opened_once_a_parent_failed_to_close(tmp_path, monkeypatch, deeper):
    """The failed close is known first, so it is the error whatever lies below."""
    real = tmp_path / "one" / "two"
    real.mkdir(parents=True)
    path = str(real / "three" / "four")
    if deeper == "exists":
        (real / "three" / "four").mkdir(parents=True)
    walk = len(str(real).split("/")) - 1
    before, opened, real_open, broken = open_descriptors(), [], os.open, OSError(errno.EIO, "x")

    def record(name, flags, mode=0o777, *, dir_fd=None):
        if deeper == "interrupted" and name == "three":
            raise KeyboardInterrupt("deeper")
        opened.append(name)
        return real_open(name, flags, mode, dir_fd=dir_fd)

    with monkeypatch.context() as patch:
        patch.setattr(artifacts.os, "open", record)
        # The close of "one", after "two" was opened.
        closed = failing_release(patch, walk, broken)
        with pytest.raises(
            artifacts.ReleaseFailed, match="^A private directory could not be closed$"
        ):
            artifacts.open_directory(path)
    # Opened up to "two" and no further: not "three", whether or not it is there.
    assert opened[-2:] == ["one", "two"] and len(opened) == walk + 1
    assert len(closed) == walk + 1 and open_descriptors() == before


# Recording a resource can fail too. It must not be left without an owner.


class Recording(list):
    """The keeper's own list, made to fail at one of its appends."""

    failing = None

    def append(self, entry):
        if Recording.failing is not None:
            Recording.failing[0] -= 1
            if Recording.failing[0] == 0:
                raise Recording.failing[1]
        return super().append(entry)


def failing_recording(monkeypatch, position, error):
    """Make the given recording of any keeper fail, counted from now on."""
    real = artifacts.Releases.__init__

    def setup(keeper, *arguments, **options):
        real(keeper, *arguments, **options)
        keeper._held = Recording(keeper._held)

    monkeypatch.setattr(artifacts.Releases, "__init__", setup)
    monkeypatch.setattr(Recording, "failing", [position, error])


@pytest.mark.parametrize("kind", (MemoryError, KeyboardInterrupt))
def test_keeper_reserves_the_place_before_it_opens_a_descriptor(tmp_path, monkeypatch, kind):
    error, opened, before = kind("fixture"), [], open_descriptors()
    keeper = artifacts.Releases(lambda: ValueError("fixed"))
    keeper._held = Recording()
    monkeypatch.setattr(Recording, "failing", [1, error])

    def opener(path, flags):
        opened.append(os.open(path, flags))
        return opened[-1]

    with pytest.raises(kind) as caught:
        keeper.acquire(opener, str(tmp_path), os.O_RDONLY)
    # The place could not be recorded, so nothing was opened at all.
    assert caught.value is error and opened == [] and open_descriptors() == before
    monkeypatch.setattr(Recording, "failing", None)
    descriptor = keeper.acquire(opener, str(tmp_path), os.O_RDONLY)
    assert keeper.holds(descriptor) and opened == [descriptor]
    # An opener that fails leaves no empty place behind.
    with pytest.raises(FileNotFoundError):
        keeper.acquire(opener, str(tmp_path / "absent"), os.O_RDONLY)
    assert len(keeper._held) == 1
    keeper.release_all()
    assert open_descriptors() == before and keeper.notes == []


@pytest.mark.parametrize("kind", (MemoryError, KeyboardInterrupt))
def test_resource_that_cannot_be_recorded_is_released_where_it_was_handed_over(
    tmp_path, monkeypatch, kind
):
    error, before = kind("fixture"), open_descriptors()
    keeper = artifacts.Releases(lambda: ValueError("fixed"))
    keeper._held = Recording()
    monkeypatch.setattr(Recording, "failing", [1, error])
    descriptor = os.open(str(tmp_path), os.O_RDONLY)
    with pytest.raises(kind) as caught:
        keeper.descriptor(descriptor)
    assert caught.value is error and open_descriptors() == before
    released = []
    monkeypatch.setattr(Recording, "failing", [1, error])
    with pytest.raises(kind) as caught:
        keeper.hold("resource", lambda: released.append("resource"))
    assert caught.value is error and released == ["resource"] and keeper._held == []
    # A second failure there is not followed any further: the first one is the error.
    monkeypatch.setattr(Recording, "failing", [1, error])
    with pytest.raises(kind) as caught:
        keeper.hold("resource", raising(OSError(errno.EIO, "second")))
    assert caught.value is error


def test_step_that_answers_false_is_unconfirmed_without_an_error():
    keeper = artifacts.Releases(lambda: ValueError("fixed"))
    assert keeper.step("zero", lambda: 0) and keeper.step("none", lambda: None)
    assert not keeper.step("reap", lambda: False)
    assert keeper.unconfirmed == ["reap"] and keeper.notes == [] and keeper.error is None
    keeper.settle()


@pytest.mark.parametrize("name", ("open_directory", "read_private_file"))
@pytest.mark.parametrize("kind", (MemoryError, KeyboardInterrupt))
def test_no_descriptor_is_left_open_whichever_recording_fails(tmp_path, monkeypatch, name, kind):
    call, _ = release_calls(tmp_path)[name]
    before = open_descriptors()
    with monkeypatch.context() as patch:
        failing_recording(patch, 0, None)
        call()
        total = -Recording.failing[0]
    assert total >= 3 and open_descriptors() == before
    for position in range(1, total + 1):
        error = kind("fixture")
        with monkeypatch.context() as patch:
            failing_recording(patch, position, error)
            with pytest.raises(kind) as caught:
                call()
        # Nothing is opened into a place that could not be recorded, and the rest is closed.
        assert caught.value is error and open_descriptors() == before


# A target that appears during publication is the first error.


def test_target_that_appears_is_recorded_before_its_cleanup_is_handed_over(tmp_path, monkeypatch):
    """The keeper exists before the link, and knows the error before it is given the cleanup."""
    events, real_init, real_hold = [], artifacts.Releases.__init__, artifacts.Releases.hold
    real_link = os.link

    def init(keeper, *arguments):
        events.append("keeper")
        real_init(keeper, *arguments)

    def link(source, target, **options):
        events.append("link")
        (tmp_path / "result.json").write_bytes(b"other writer\n")
        return real_link(source, target, **options)

    def hold(keeper, label, release):
        # The earliest thing this keeper knows of at this moment.
        events.append(keeper.operation(None))
        return real_hold(keeper, label, release)

    descriptor = artifacts.open_directory(str(tmp_path))
    with monkeypatch.context() as patch:
        patch.setattr(artifacts.os, "link", link)
        patch.setattr(artifacts.Releases, "hold", hold)
        events.clear()
        patch.setattr(artifacts.Releases, "__init__", init)
        with pytest.raises(FileExistsError) as caught:
            artifacts.publish_exclusive(descriptor, "result.json", b"complete\n")
    # No keeper is built after the link. The cleanup is handed to one that has the error.
    assert events[-2:] == ["link", caught.value] and "keeper" in events[:-2]
    assert str(caught.value) == "The file already exists" and caught.value.__cause__ is None
    assert os.listdir(tmp_path) == ["result.json"]
    os.close(descriptor)


def racing_publication(tmp_path, monkeypatch, cleanup):
    """Publish while another writer creates the target, and make removing the temporary fail."""
    descriptor = artifacts.open_directory(str(tmp_path))
    real_link, real_unlink, removed = os.link, os.unlink, []

    def racing_link(source, target, **options):
        (tmp_path / "result.json").write_bytes(b"other writer\n")
        return real_link(source, target, **options)

    def unlink(name, **options):
        removed.append(name)
        if cleanup is not None:
            raise cleanup
        return real_unlink(name, **options)

    monkeypatch.setattr(artifacts.os, "link", racing_link)
    monkeypatch.setattr(artifacts.os, "unlink", unlink)
    return descriptor, removed


@pytest.mark.parametrize(
    "cleanup", (None, OSError(errno.EIO, "x"), KeyboardInterrupt("x"), SystemExit("x"))
)
def test_target_that_appears_is_the_first_error_whatever_the_cleanup_meets(
    tmp_path, monkeypatch, cleanup
):
    with monkeypatch.context() as patch:
        descriptor, removed = racing_publication(tmp_path, patch, cleanup)
        kinds = (FileExistsError, KeyboardInterrupt, SystemExit)
        with pytest.raises(kinds) as caught:
            artifacts.publish_exclusive(descriptor, "result.json", b"complete\n")
    interrupted = isinstance(cleanup, (KeyboardInterrupt, SystemExit))
    first = caught.value.__cause__ if interrupted else caught.value
    assert caught.value is (cleanup if interrupted else first)
    assert type(first) is FileExistsError and str(first) == "The file already exists"
    # Removing the temporary name was tried once. The other writer's file was not touched.
    assert len(removed) == 1 and removed[0].endswith(".partial")
    assert (tmp_path / "result.json").read_bytes() == b"other writer\n"
    left = sorted(os.listdir(tmp_path))
    assert left == (["result.json"] if cleanup is None else sorted([removed[0], "result.json"]))
    os.close(descriptor)


# The one rule for a file name, also for callers that check a name before they read.

FILE_NAMES = {
    "result.json": True,
    ".v03-fit-0123.started.json": True,
    "_private": True,
    "a+b-c.d": True,
    "..hidden": True,
    "": False,
    ".": False,
    "..": False,
    "+leading": False,
    "-leading": False,
    "with space": False,
    "tab\t": False,
    "new\nline": False,
    "result.json\n": False,
    "nul\x00byte": False,
    "a/b": False,
    "/absolute": False,
    "back\\slash": False,
    "caf\u00e9": False,
    "\uff41": False,
    "colon:": False,
    "star*": False,
}


@pytest.mark.parametrize("name", sorted(FILE_NAMES))
def test_file_name_rule_is_the_one_the_readers_apply(tmp_path, name):
    accepted = FILE_NAMES[name]
    assert artifacts.file_name(name) is accepted
    descriptor = artifacts.open_directory(str(tmp_path))
    try:
        if accepted:
            (tmp_path / name).write_bytes(b"content\n")
            assert artifacts.read_regular(descriptor, name)[0] == b"content\n"
        else:
            # The reader refuses the same names, for the name alone.
            with pytest.raises(ValueError, match="A file name is not written canonically"):
                artifacts.read_regular(descriptor, name)
            with pytest.raises(ValueError, match="canonical"):
                artifacts.open_child(descriptor, name)
    finally:
        os.close(descriptor)


@pytest.mark.parametrize("value", (None, b"result.json", 1, ["result.json"], ("result.json",)))
def test_file_name_rule_accepts_text_only(value):
    assert artifacts.file_name(value) is False


@pytest.mark.parametrize("write", ("create_exclusive", "publish_exclusive"))
@pytest.mark.parametrize("name", (".", "..", "", "with space", "-leading", "a/b", None))
def test_writers_refuse_the_names_that_the_readers_refuse(tmp_path, monkeypatch, write, name):
    """One rule on both sides: a dot component is no more written than it is read."""
    assert artifacts.file_name(name) is False
    descriptor, looked_up, real = artifacts.open_directory(str(tmp_path)), [], os.stat

    def stat(path, **options):
        if options.get("dir_fd") == descriptor:
            looked_up.append(path)
        return real(path, **options)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(artifacts.os, "stat", stat)
            with pytest.raises(ValueError, match="^A file name is not written canonically$"):
                getattr(artifacts, write)(descriptor, name, b"content\n")
    finally:
        os.close(descriptor)
    # Refused for the name alone: it was not looked up, and nothing was written.
    assert looked_up == [] and os.listdir(tmp_path) == []
