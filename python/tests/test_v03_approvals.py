"""Exercise the shared authority layer with temporary repositories and a local file remote."""

import errno
import hashlib
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from validation import v03_approvals as approvals
from validation.v03_artifacts import canonical_json

GIT_ENVIRONMENT = {
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_SYSTEM": "/dev/null",
    "GIT_AUTHOR_NAME": "Fixture",
    "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
    "GIT_COMMITTER_NAME": "Fixture",
    "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
    "PATH": "/usr/bin:/bin",
}
STAMP = "2026-12-01T00:00:00.000000+00:00"
SHA = "3" * 64
PROFILE_PATHS = {"gb10": "profiles/gb10.json", "rtx4070": "profiles/rtx4070.json"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class Repository:
    """An upstream repository and an ordinary clone of it through a file URL."""

    def __init__(self, base):
        self.upstream = base / "upstream"
        self.clone = base / "clone"
        self.upstream.mkdir()
        self.git("init", "--quiet", "--template=", "-b", "main")
        self.git("config", "receive.denyCurrentBranch", "ignore")

    def git(self, *arguments, cwd=None):
        return subprocess.check_output(
            ["git", *arguments], cwd=cwd or self.upstream, env=GIT_ENVIRONMENT
        ).decode()

    def commit(self, message, files=None, remove=()):
        for name, raw in (files or {}).items():
            path = self.upstream / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        for name in remove:
            (self.upstream / name).unlink()
        self.git("add", "-A")
        self.git("commit", "--quiet", "--allow-empty", "-m", message)
        return self.git("rev-parse", "HEAD").strip()

    def make_clone(self):
        url = f"file://{self.upstream}"
        self.git("clone", "--quiet", "--template=", url, str(self.clone), cwd=self.upstream.parent)
        return approvals.GIT_CONFIG.replace(approvals.ORIGIN_URL.encode(), url.encode())

    def refresh(self):
        self.git("fetch", "--quiet", "origin", cwd=self.clone)


@pytest.fixture(autouse=True)
def nothing_left_behind(tmp_path):
    """Remove what a test wrote as soon as it is over. Set up first, so torn down last."""
    yield
    for path in tmp_path.rglob("*"):
        if path.is_dir() and not path.is_symlink():
            path.chmod(0o700)
    shutil.rmtree(tmp_path, ignore_errors=True)
    tmp_path.mkdir(exist_ok=True)


@pytest.fixture
def repository(tmp_path, monkeypatch):
    repo = Repository(tmp_path)
    repo.commit("Start", {"README.md": b"start\n"})
    return repo


@pytest.fixture
def cloned(repository, monkeypatch):
    repository.commit("Second", {"notes.txt": b"notes\n"})
    monkeypatch.setattr(approvals, "GIT_CONFIG", repository.make_clone())
    return repository


GIT_SHA = digest(Path("/usr/bin/git").read_bytes())
EXPECTATION = canonical_json({"git": {"executable": "/usr/bin/git", "sha256": GIT_SHA}})


TOOLCHAIN = canonical_json(
    {"git": {"executable": "/usr/bin/git", "sha256": GIT_SHA}, "tools": "fixture"}
)
REFERENCES = approvals.REFERENCE_PATHS


FAILED = "failed and cannot be used again"


def unusable(git, record=None):
    """A failed reader and its history refuse every further use, also from memory."""
    reads = [git.head, git.status, git.is_complete, git.history, git.finish]
    reads.append(lambda: git.reference(approvals.MAIN_REF))
    reads.append(lambda: git.object("1" * 40))
    reads.append(git.pin_published_main)
    if record is not None:
        reads.append(lambda: record.reaches(record.pin, record.pin))
        reads.append(lambda: record.entry(record.pin, "README.md"))
        reads.append(lambda: record.blob(record.pin, "README.md"))
        reads.append(lambda: record.introduction("README.md"))
        reads.append(record.tag)
        reads.append(lambda: approvals.read_authorizations(record, "1" * 40, "2" * 40, "matrix"))
    for read in reads:
        with pytest.raises(approvals.AuthorityError, match=FAILED):
            read()
    git.abandon()
    git.abandon()
    assert git._batch is None and git._state == "failed"
    return True


def strict(repository):
    return approvals._StrictGit(str(repository.clone), EXPECTATION)


def history(repository):
    git = strict(repository)
    git.pin_published_main()
    return git, git.history()


# Repository admission.


def test_ordinary_clone_is_admitted(cloned):
    approvals.admit_repository(str(cloned.clone))


def test_fixed_names_and_limits_are_written_out_here_and_not_taken_from_the_code():
    """Other tests build records from these constants. This is where their values are fixed."""
    assert approvals.STAGES == ("matrix", "fit", "forecast", "geometry")
    assert approvals.APPROVALS == {
        "matrix": ("validation/v03-approvals/attempt-2/matrix.json", "matrix_approved"),
        "fit": ("validation/v03-approvals/attempt-2/fit.json", "fit_approved"),
        "prediction": ("validation/v03-approvals/attempt-2/prediction.json", "prediction_approved"),
    }
    assert list(approvals.APPROVALS) == ["matrix", "fit", "prediction"]
    assert approvals.STAGE_APPROVAL == {
        "matrix": "matrix",
        "fit": "fit",
        "forecast": "prediction",
        "geometry": "prediction",
    }
    assert approvals.STAGE_OUTPUTS == {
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
    assert approvals.output_names("geometry") == [
        "v03-geometry-run.json",
        "v03-near-l2-geometry.json",
    ]
    assert approvals.output_names("fit") == [
        "v03-fit-bundle.json",
        "v03-fit-environment-receipt.json",
        "v03-fit-run.json",
    ]
    assert approvals.index_name("matrix") == "v03-matrix-run.json"
    assert approvals.index_name("forecast") == "v03-forecast-run.json"
    assert approvals.marker_name("matrix", "a" * 64) == ".v03-matrix-" + "a" * 64 + ".started.json"
    assert approvals.INPUT_ROLES == {
        "matrix": {"historical_inputs", "historical_ir", "build"},
        "fit": {"historical_inputs", "historical_ir", "build"},
        "forecast": {"aot"},
        "geometry": set(),
    }
    assert approvals.STAGE_PRIVATE_KEY == {
        "matrix": "runtime",
        "fit": "runtime",
        "forecast": "toolchain",
        "geometry": "environment",
    }
    assert approvals.ROOT_ID == ".v03-root-id.json" and approvals.ROOT_SCHEMA == "v03-root-id-v1"
    assert approvals.ROOT_PURPOSES == ("public_output", "private_evidence")
    assert approvals.REFERENCE_PATHS == {
        "environment_expectation": "validation/v03-fit-environment.json",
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
    assert approvals.CODE_ROOTS == {
        "fit_code_sha256": (
            "validation/v03_fit_environment.py",
            "validation/v03_fit_historical.py",
            "validation/v03_historical_fit.py",
        ),
        "comparison_code_sha256": ("validation/v03_check_fit.py", "validation/v03_fit_checker.py"),
    }
    fit, tools = "validation/v03-fit-environment.json", "validation/v03-prediction-toolchain.json"
    assert approvals.AUTHORITY_READERS == {
        "matrix": ("matrix", fit),
        "fit": ("fit", fit),
        "forecast": ("prediction", tools),
        "geometry": ("prediction", tools),
        "freeze": ("prediction", tools),
    }
    assert (approvals.FIT_EXPECTATION, approvals.TOOLCHAIN_EXPECTATION) == (fit, tools)
    assert approvals.RELEASE == "validation/v03-manifest-release.json"
    assert approvals.SCORE_APPROVAL == "validation/v03-score-approval-attempt-2.json"
    assert approvals.REGISTRATION_PATHS == {
        "scope": "validation/v03-training-profile-amendment.md",
        "execution": "validation/v03-training-execution-amendment.md",
    }
    assert approvals.MAIN_REF == "refs/remotes/origin/main"
    assert approvals.TAG_REF == "refs/tags/v0.3-final-2"
    assert approvals.LEGACY_TAG_REF == "refs/tags/v0.2-final"
    assert approvals.LEGACY_TAG == {
        "tag_object": "ea2ced7e13023f528b859e7ad8860f9373d773e8",
        "revision": "e70824b9c3ea5d6818a5bef306ee21c9e5d2d74a",
    }
    assert (approvals.STDOUT_LIMIT, approvals.STDERR_LIMIT) == (67108864, 65536)
    assert approvals.TREE_MODES == (b"100644", b"100755", b"120000", b"40000", b"160000")
    assert approvals.TREE_NAMES_REFUSED == (b"", b".", b"..", b".git")
    assert approvals.REGULAR_MODES == (b"100644", b"100755")
    # The three patterns, by what they accept and refuse.
    for pattern, good, bad in (
        (approvals.COMMIT, "0123456789abcdef" * 2 + "01234567", ("A" * 40, "a" * 39, "a" * 41)),
        (approvals.DIGEST, "0123456789abcdef" * 4, ("A" * 64, "a" * 63, "a" * 65, "g" * 64)),
        (approvals.NONCE, "0123456789abcdef" * 2, ("A" * 32, "a" * 31, "a" * 33)),
    ):
        assert pattern.fullmatch(good)
        assert not any(pattern.fullmatch(value) or pattern.fullmatch(value + "\n") for value in bad)
        assert not pattern.fullmatch(good + "\n")


def test_formal_configuration_bytes_are_fixed():
    assert approvals.ORIGIN_URL == "https://github.com/VirtualGPU/VirtualGPU.git"
    assert approvals.GIT == "/usr/bin/git"
    assert approvals.GIT_CONFIG == (
        b"[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n"
        b"\tlogallrefupdates = true\n"
        b'[remote "origin"]\n\turl = https://github.com/VirtualGPU/VirtualGPU.git\n'
        b"\tfetch = +refs/heads/*:refs/remotes/origin/*\n"
        b'[branch "main"]\n\tremote = origin\n\tmerge = refs/heads/main\n'
    )


@pytest.mark.parametrize(
    "change",
    (
        "extra-section",
        "extra-key",
        "worktree-extension",
        "precious-objects",
        "other-url",
        "crlf",
        "spaces-for-tab",
        "missing-final-newline",
        "extra-final-newline",
        "legacy-dotted-section",
        "include",
        "config-symlink",
    ),
)
def test_edited_configuration_is_refused(cloned, change):
    config = cloned.clone / ".git/config"
    raw = config.read_bytes()
    if change == "extra-section":
        raw += b"[user]\n\tname = Fixture\n"
    if change == "extra-key":
        raw = raw.replace(b"\tbare = false\n", b"\tbare = false\n\tfsmonitor = true\n")
    if change == "worktree-extension":
        raw += b"[extensions]\n\tworktreeConfig = true\n"
    if change == "precious-objects":
        raw += b"[extensions]\n\tpreciousObjects = true\n"
    if change == "other-url":
        raw = raw.replace(b"upstream", b"elsewhere")
    if change == "crlf":
        raw = raw.replace(b"\n", b"\r\n")
    if change == "spaces-for-tab":
        raw = raw.replace(b"\tbare", b"        bare")
    if change == "missing-final-newline":
        raw = raw[:-1]
    if change == "extra-final-newline":
        raw += b"\n"
    if change == "legacy-dotted-section":
        raw = raw.replace(b'[branch "main"]', b"[branch.main]")
    if change == "include":
        raw += b"[include]\n\tpath = other\n"
    if change == "config-symlink":
        copy = cloned.clone / ".git/config.real"
        copy.write_bytes(raw)
        config.unlink()
        config.symlink_to(copy)
    else:
        config.write_bytes(raw)
    with pytest.raises(approvals.AuthorityError, match="configuration"):
        approvals.admit_repository(str(cloned.clone))


@pytest.mark.parametrize(
    "feature",
    (
        "config.worktree",
        "shallow",
        "info/grafts",
        "objects/info/alternates",
        "objects/info/http-alternates",
        "objects/pack/pack-fixture.promisor",
        "refs/replace",
        "packed-replace",
        "git-file",
        "git-symlink",
        "refs-symlink",
    ),
)
def test_disallowed_repository_features_are_refused(cloned, feature):
    git = cloned.clone / ".git"
    if feature == "refs/replace":
        (git / "refs/replace").mkdir()
    elif feature == "packed-replace":
        with (git / "packed-refs").open("ab") as stream:
            stream.write(b"1" * 40 + b" refs/replace/" + b"2" * 40 + b"\n")
    elif feature == "git-file":
        moved = cloned.clone.parent / "moved.git"
        git.rename(moved)
        git.write_text(f"gitdir: {moved}\n")
    elif feature == "git-symlink":
        moved = cloned.clone.parent / "moved.git"
        git.rename(moved)
        git.symlink_to(moved)
    elif feature == "refs-symlink":
        moved = cloned.clone.parent / "refs"
        (git / "refs").rename(moved)
        (git / "refs").symlink_to(moved)
    else:
        path = git / feature
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture\n")
    linked = feature in ("git-file", "git-symlink", "refs-symlink")
    message = "metadata is reached through a link" if linked else "uses a disallowed feature"
    with pytest.raises(approvals.AuthorityError, match=message):
        approvals.admit_repository(str(cloned.clone))


@pytest.mark.parametrize(
    "feature",
    (
        "replace-empty-directory",
        "replace-file",
        "replace-link",
        "replace-dangling-link",
        "replace-reference",
        "packed-replace-entry",
        "packed-replace-entry-peeled",
        "promisor-file",
        "promisor-directory",
        "promisor-link",
        "promisor-dangling-link",
        "promisor-name-only",
        "pack-directory-unreadable",
    ),
)
def test_replace_and_promisor_are_refused_at_their_exact_locations(cloned, monkeypatch, feature):
    checkout, git = str(cloned.clone), cloned.clone / ".git"
    main = cloned.git("rev-parse", "HEAD").strip()
    approvals.admit_repository(checkout)
    message = "disallowed feature"
    if feature == "replace-empty-directory":
        (git / "refs/replace").mkdir()
    if feature == "replace-file":
        (git / "refs/replace").write_bytes(b"")
    if feature == "replace-link":
        (git / "refs/replace").symlink_to(git / "refs/heads")
    if feature == "replace-dangling-link":
        (git / "refs/replace").symlink_to(git / "absent")
    if feature == "replace-reference":
        cloned.git("replace", main, main + "~1", cwd=cloned.clone)
        assert (git / "refs/replace" / main).is_file()
    if feature.startswith("packed-replace-entry"):
        cloned.git("replace", main, main + "~1", cwd=cloned.clone)
        cloned.git("pack-refs", "--all", cwd=cloned.clone)
        shutil.rmtree(git / "refs/replace")
        assert f" refs/replace/{main}\n" in (git / "packed-refs").read_text()
        if feature.endswith("peeled"):
            with (git / "packed-refs").open("ab") as stream:
                stream.write(b"^" + main.encode() + b"\n")
    pack = git / "objects/pack"
    if feature == "promisor-file":
        (pack / "pack-fixture.promisor").write_bytes(b"")
    if feature == "promisor-directory":
        (pack / "pack-fixture.promisor").mkdir()
    if feature == "promisor-link":
        (pack / "pack-fixture.promisor").symlink_to(git / "HEAD")
    if feature == "promisor-dangling-link":
        (pack / "pack-fixture.promisor").symlink_to(git / "absent")
    if feature == "promisor-name-only":
        (pack / ".promisor").write_bytes(b"")
    if feature == "pack-directory-unreadable":
        real = os.listdir

        def unreadable(target):
            if isinstance(target, int) and os.path.samefile(f"/proc/self/fd/{target}", pack):
                raise PermissionError("fixture")
            return real(target)

        monkeypatch.setattr(approvals.os, "listdir", unreadable)
        message = "pack directory cannot be read"
    with pytest.raises(approvals.AuthorityError, match=message):
        approvals.admit_repository(checkout)
    with pytest.raises(approvals.AuthorityError, match=message):
        strict(cloned)


def test_repository_without_a_pack_directory_or_with_other_pack_names_is_admitted(cloned):
    checkout, git = str(cloned.clone), cloned.clone / ".git"
    (git / "objects/pack/promisor").write_bytes(b"")
    (git / "objects/pack/pack-fixture.promisor.keep").write_bytes(b"")
    (git / "objects/promisor.promisor").write_bytes(b"")
    approvals.admit_repository(checkout)
    for name in ("promisor", "pack-fixture.promisor.keep"):
        (git / "objects/pack" / name).unlink()
    _unpack(cloned)
    for moved in (cloned.clone.parent).glob("*.pack"):
        moved.unlink()
    assert not any((git / "objects/pack").iterdir())
    (git / "objects/pack").rmdir()
    approvals.admit_repository(checkout)
    reader = strict(cloned)
    main = reader.pin_published_main()
    record = reader.history()
    assert record.blob(main, "notes.txt") == b"notes\n"
    reader.finish()


def test_checkout_path_must_be_canonical_and_real(cloned, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(cloned.clone)
    for path in (str(alias), str(cloned.clone) + "/", str(cloned.clone) + "/./", "relative"):
        with pytest.raises(approvals.AuthorityError, match="not a canonical real directory"):
            approvals.admit_repository(path)


# Git pin.


def test_git_pin_checks_the_installed_executable_before_it_runs():
    actual = digest(Path("/usr/bin/git").read_bytes())
    expectation = {"git": {"executable": "/usr/bin/git", "sha256": actual}, "other": [1]}
    assert approvals.verify_git_pin(canonical_json(expectation)) == actual
    for change, message in (
        ({"git": {"executable": "/usr/bin/git", "sha256": SHA}}, "differs from the pinned"),
        ({"git": {"executable": "/usr/local/bin/git", "sha256": actual}}, "fixed executable"),
        (
            {"git": {"executable": "/usr/bin/git", "sha256": actual, "version": "2"}},
            "Git pin: unexpected fields",
        ),
        ({"git": None}, "Git pin: unexpected fields"),
        ({}, "Git pin: unexpected fields"),
    ):
        with pytest.raises(approvals.AuthorityError, match=message):
            approvals.verify_git_pin(canonical_json(change))
    with pytest.raises(approvals.AuthorityError, match="canonical"):
        approvals.verify_git_pin(json.dumps(expectation, indent=2).encode())


# Strict commands.


def test_strict_reader_uses_a_fixed_environment_and_fixed_references(cloned, monkeypatch):
    monkeypatch.setenv("GIT_DIR", "/nonexistent")
    monkeypatch.setenv("GIT_SSH_COMMAND", "false")
    monkeypatch.setenv("https_proxy", "http://proxy.invalid")
    git = strict(cloned)
    git.is_complete()
    main = git.reference(approvals.MAIN_REF)
    assert main == git.head() == cloned.git("rev-parse", "HEAD").strip()
    assert git.status() == b""
    (cloned.clone / "untracked.txt").write_bytes(b"")
    assert git.status() == b"?? untracked.txt\0"
    assert git.first_parent(main)[0] == main
    kind, payload = git.object(main)
    assert kind == "commit" and payload.startswith(b"tree ")
    git.finish()
    for read in (git.head, git.status, lambda: git.object(main), git.finish, git.history):
        with pytest.raises(approvals.AuthorityError, match="finished"):
            read()
    git.abandon()
    assert git._state == "finished"

    for name in ("HEAD", "refs/heads/main", "refs/tags/other", "main", "--help"):
        git = strict(cloned)
        with pytest.raises(approvals.AuthorityError, match="fixed references"):
            git.reference(name)
        assert unusable(git)
    git = strict(cloned)
    with pytest.raises(approvals.AuthorityError, match="Git command failed"):
        git.reference(approvals.TAG_REF)
    assert unusable(git)
    for identifier in ("HEAD", main.upper(), main[:12], main + "\n" + main, "0" * 40):
        git = strict(cloned)
        git.object(main)
        with pytest.raises(approvals.AuthorityError, match="object"):
            git.object(identifier)
        assert unusable(git)


def test_strict_reader_starts_git_only_from_the_fixed_program_and_search_path(cloned, monkeypatch):
    assert approvals.GIT == "/usr/bin/git" and approvals.GIT_PATH == "/usr/bin:/bin"
    monkeypatch.setenv("PATH", "/nonexistent")
    launched = []
    real = approvals.subprocess.Popen

    def record(arguments, **options):
        launched.append((arguments[0], options["env"]["PATH"], sorted(options)))
        return real(arguments, **options)

    monkeypatch.setattr(approvals.subprocess, "Popen", record)
    git = strict(cloned)
    main = git.reference(approvals.MAIN_REF)
    git.object(main)
    git.pin_published_main()
    git.finish()
    assert len(launched) == 4
    for program, path, options in launched:
        assert (program, path) == ("/usr/bin/git", "/usr/bin:/bin")
        assert options == ["env", "start_new_session", "stderr", "stdin", "stdout"]


@pytest.mark.parametrize(
    "change", ("checkout-trailing-slash", "checkout-relative", "wrong-pin", "no-pin", "search-path")
)
def test_no_git_process_starts_before_checkout_and_pin_are_checked(cloned, monkeypatch, change):
    checkout, expectation = str(cloned.clone), EXPECTATION
    message = {
        "checkout-trailing-slash": "checkout is not written canonically",
        "checkout-relative": "checkout is not written canonically",
        "wrong-pin": "differs from the pinned executable",
        "no-pin": "Git pin: unexpected fields",
        "search-path": "does not resolve Git first",
    }[change]
    if change == "checkout-trailing-slash":
        checkout += "/"
    if change == "checkout-relative":
        checkout = "relative"
    if change == "wrong-pin":
        expectation = canonical_json({"git": {"executable": "/usr/bin/git", "sha256": SHA}})
    if change == "no-pin":
        expectation = canonical_json({})
    if change == "search-path":
        monkeypatch.setattr(approvals, "GIT_PATH", "/bin:/usr/bin")
    launched = []
    monkeypatch.setattr(approvals.subprocess, "Popen", lambda *a, **k: launched.append(a))
    with pytest.raises(approvals.AuthorityError, match=message):
        approvals._StrictGit(checkout, expectation)
    assert launched == []
    with pytest.raises(TypeError):
        approvals._StrictGit(str(cloned.clone), EXPECTATION, "/usr/bin")


def test_output_limits_stop_a_command(cloned, monkeypatch):
    git = strict(cloned)
    main = git.reference(approvals.MAIN_REF)
    monkeypatch.setattr(approvals, "STDOUT_LIMIT", 8)
    with pytest.raises(approvals.AuthorityError, match="output limit"):
        git.first_parent(main)
    assert unusable(git)
    monkeypatch.setattr(approvals, "STDOUT_LIMIT", 600)
    git = strict(cloned)
    with pytest.raises(approvals.AuthorityError, match="output limit"):
        for _ in range(8):
            git.object(main)
    assert unusable(git)


def test_shallow_history_is_refused(repository, monkeypatch, tmp_path):
    repository.commit("Second", {"a.txt": b"a\n"})
    repository.commit("Third", {"b.txt": b"b\n"})
    url = f"file://{repository.upstream}"
    repository.git("clone", "--quiet", "--depth", "1", url, str(repository.clone), cwd=tmp_path)
    monkeypatch.setattr(approvals, "GIT_CONFIG", (repository.clone / ".git/config").read_bytes())
    with pytest.raises(approvals.AuthorityError, match="disallowed feature"):
        approvals.admit_repository(str(repository.clone))
    with pytest.raises(approvals.AuthorityError, match="disallowed feature"):
        strict(repository)


def test_history_asks_git_itself_whether_the_repository_is_complete(cloned, monkeypatch):
    git = strict(cloned)
    git.pin_published_main()
    real = git._run

    def shallow(*arguments):
        if arguments == ("rev-parse", "--is-shallow-repository"):
            return b"true\n"
        return real(*arguments)

    monkeypatch.setattr(git, "_run", shallow)
    with pytest.raises(approvals.AuthorityError, match="shallow"):
        git.history()
    git.abandon()


def test_no_git_command_runs_before_the_repository_is_admitted(cloned, monkeypatch):
    with (cloned.clone / ".git/config").open("ab") as stream:
        stream.write(b"[alias]\n\tstatus = !false\n")
    launched = []
    monkeypatch.setattr(approvals.subprocess, "Popen", lambda *a, **k: launched.append(a))
    with pytest.raises(approvals.AuthorityError, match="configuration"):
        strict(cloned)
    assert launched == []


def test_checkout_files_are_read_by_fixed_path_without_links(cloned):
    checkout = str(cloned.clone)
    (cloned.clone / "validation").mkdir()
    (cloned.clone / "validation/expectation.json").write_bytes(b"{}\n")
    assert approvals.read_checkout_file(checkout, "validation/expectation.json") == b"{}\n"
    assert approvals.read_checkout_file(checkout, "notes.txt") == b"notes\n"
    (cloned.clone / "linked").symlink_to(cloned.clone / "validation")
    (cloned.clone / "validation/link.json").symlink_to(cloned.clone / "notes.txt")
    missing, written = "required repository file is missing", "not written canonically"
    for relative, message in (
        ("linked/expectation.json", "metadata is reached through a link"),
        ("validation/link.json", missing),
        ("validation/absent.json", missing),
        ("absent/expectation.json", missing),
        ("validation", missing),
        ("../clone/notes.txt", written),
        ("/etc/hostname", written),
        ("validation//expectation.json", written),
        ("", written),
        (None, written),
    ):
        with pytest.raises(approvals.AuthorityError, match=message):
            approvals.read_checkout_file(checkout, relative)


# Published main.


def test_published_main_matches_the_registered_check(cloned, monkeypatch):
    from validation import v03_plan

    monkeypatch.setattr(v03_plan, "REPO_ROOT", cloned.clone)
    for name, value in GIT_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    pin = strict(cloned).pin_published_main()
    assert pin == v03_plan.published_main() == cloned.git("rev-parse", "HEAD").strip()

    cloned.commit("Upstream moved", {"moved.txt": b"moved\n"})
    with pytest.raises(ValueError, match="Fetch origin") as legacy:
        v03_plan.published_main()
    with pytest.raises(approvals.AuthorityError, match="Fetch origin") as current:
        strict(cloned).pin_published_main()
    assert str(legacy.value) == str(current.value)

    cloned.refresh()
    moved = cloned.git("rev-parse", "HEAD").strip()
    assert strict(cloned).pin_published_main() == v03_plan.published_main() == moved


def test_main_is_pinned_once_and_the_remote_must_exist(cloned):
    git = strict(cloned)
    git.pin_published_main()
    with pytest.raises(approvals.AuthorityError, match="once"):
        git.pin_published_main()
    cloned.git("branch", "-m", "main", "renamed")
    with pytest.raises(approvals.AuthorityError, match="A Git command failed"):
        strict(cloned).pin_published_main()


def test_adopted_main_pin_cannot_be_pinned_again(cloned, monkeypatch):
    git = strict(cloned)
    pin = cloned.git("rev-parse", "HEAD").strip()
    run = git._run

    def local_only(*arguments):
        assert arguments[0] != "ls-remote"
        return run(*arguments)

    monkeypatch.setattr(git, "_run", local_only)
    assert git.adopt_main_pin(pin) == git.history().pin == pin
    with pytest.raises(approvals.AuthorityError, match="pinned once"):
        git.pin_published_main()
    with pytest.raises(approvals.AuthorityError, match="failed and cannot be used again"):
        git.history()


@pytest.mark.parametrize("expected", ("0" * 40, "bad pin"))
def test_adopt_main_pin_refusal_invalidates_the_reader(cloned, expected):
    git = strict(cloned)
    with pytest.raises(approvals.AuthorityError, match="verified scoring main pin changed"):
        git.adopt_main_pin(expected)
    with pytest.raises(approvals.AuthorityError, match="failed and cannot be used again"):
        git.head()


def replace_checkout(repository):
    """Put a copy with new directories at the admitted checkout path."""
    moved = repository.clone.parent / "moved-checkout"
    repository.clone.rename(moved)
    shutil.copytree(moved, repository.clone, symlinks=True)


def append_alias(repository):
    with (repository.clone / ".git/config").open("ab") as stream:
        stream.write(b"[alias]\n\tstatus = !false\n")


def add_alternates(repository):
    (repository.clone / ".git/objects/info").mkdir(exist_ok=True)
    (repository.clone / ".git/objects/info/alternates").write_bytes(b"/nonexistent\n")


CHECKOUT_CHANGES = {
    "checkout-replaced": (replace_checkout, "changed after it was admitted"),
    "configuration-edited": (append_alias, "configuration differs"),
    "feature-added": (add_alternates, "disallowed feature"),
}


@pytest.mark.parametrize("change", CHECKOUT_CHANGES)
@pytest.mark.parametrize("moment", ("before-command", "before-batch", "at-finish"))
def test_checkout_changed_after_admission_stops_git_and_the_final_check(
    cloned, monkeypatch, change, moment
):
    alter, message = CHECKOUT_CHANGES[change]
    git = strict(cloned)
    main = git.pin_published_main()
    if moment == "at-finish":
        git.history()
    launched = []
    real = approvals.subprocess.Popen

    def record(arguments, **options):
        launched.append(arguments)
        return real(arguments, **options)

    monkeypatch.setattr(approvals.subprocess, "Popen", record)
    alter(cloned)
    reads = {
        "before-command": (git.head,),
        "before-batch": (lambda: git.object(main),),
        "at-finish": (git.finish,),
    }[moment]
    with pytest.raises(approvals.AuthorityError, match=message):
        reads[0]()
    assert unusable(git) and launched == []


@pytest.mark.parametrize("read", ("head", "pin_published_main", "finish"))
def test_replaced_git_program_after_its_check_stops_git(cloned, monkeypatch, read):
    git = strict(cloned)
    launched = []
    monkeypatch.setattr(approvals.subprocess, "Popen", lambda *a, **k: launched.append(a))
    monkeypatch.setattr(approvals, "read_private_file", lambda path: b"another program")
    with pytest.raises(approvals.AuthorityError, match="differs from the pinned executable"):
        getattr(git, read)()
    assert unusable(git) and launched == []


def test_history_exists_only_for_the_main_pin_matched_to_the_remote(cloned):
    git = strict(cloned)
    local = git.reference(approvals.MAIN_REF)
    for token in (local, object(), None):
        with pytest.raises(approvals.AuthorityError, match="successful check of published main"):
            approvals._History(git, token)
    with pytest.raises(TypeError):
        approvals._History(git)
    with pytest.raises(approvals.AuthorityError, match="successful check of published main"):
        git.history()
    assert unusable(git)

    cloned.commit("Upstream moved", {"moved.txt": b"moved\n"})
    git = strict(cloned)
    with pytest.raises(approvals.AuthorityError, match="Fetch origin"):
        git.pin_published_main()
    assert git._pin is None and unusable(git)
    for token in (local, approvals._INTERNAL):
        with pytest.raises(approvals.AuthorityError, match="successful check|" + FAILED):
            approvals._History(git, token)

    cloned.refresh()
    git = strict(cloned)
    pin = git.pin_published_main()
    record = git.history()
    assert record.pin == pin != local and record.chain[1] == local
    with pytest.raises(approvals.AuthorityError, match="once"):
        git.pin_published_main()
    assert unusable(git, record)

    git = strict(cloned)
    git.pin_published_main()
    record = git.history()
    git.finish()
    for read in (
        lambda: record.reaches(pin, local),
        lambda: record.blob(pin, "README.md"),
        record.tag,
    ):
        with pytest.raises(approvals.AuthorityError, match="finished"):
            read()


# History.


def test_path_added_once_is_found_through_merges_and_squashes(repository, monkeypatch):
    path = "validation/v03-approvals/attempt-2/prediction.json"
    repository.git("checkout", "--quiet", "-b", "side")
    repository.commit("Draft on a branch", {path: b"draft\n"})
    side = repository.commit("Final on a branch", {path: b"final\n"})
    repository.git("checkout", "--quiet", "main")
    repository.commit("Main continues", {"main.txt": b"main\n"})
    repository.git("merge", "--quiet", "--no-ff", "-m", "Merge approval", "side")
    merge = repository.git("rev-parse", "HEAD").strip()
    repository.commit("After", {"after.txt": b"after\n"})
    monkeypatch.setattr(approvals, "GIT_CONFIG", repository.make_clone())
    git, record = history(repository)
    assert record.introduction(path) == merge != side
    assert record.blob(record.pin, path) == b"final\n"
    assert record.reaches(merge, side) and not record.reaches(side, merge)
    assert record.entry(side, "validation/v03-approvals")[0] == b"40000"
    git.finish()


@pytest.mark.parametrize(
    "change",
    (
        "edited",
        "edited-and-reverted",
        "mode-only",
        "removed",
        "removed-and-restored",
        "renamed-away",
        "renamed-into-place",
        "became-directory",
        "symlink",
        "never-added",
        "in-root-commit",
        "executable-file",
        "gitlink",
        "renamed-in-then-away",
        "renamed-in-away-and-back",
        "renamed-in-then-added-again",
    ),
)
def test_path_that_was_not_added_exactly_once_is_refused(tmp_path, monkeypatch, change):
    path = "validation/v03-approvals/attempt-2/prediction.json"
    repo = Repository(tmp_path)
    if change == "in-root-commit":
        repo.commit("Root", {path: b"record\n"})
        repo.commit("Later", {"later.txt": b"later\n"})
    else:
        repo.commit("Start", {"README.md": b"start\n"})
    if change.startswith("renamed-in"):
        repo.commit("Elsewhere", {"elsewhere.json": b"record\n"})
        (repo.upstream / path).parent.mkdir(parents=True)
        repo.git("mv", "elsewhere.json", path)
        placed = repo.commit("Move into place")
        if change != "renamed-into-place":
            repo.git("mv", path, "elsewhere.json")
            repo.commit("Move away")
        if change == "renamed-in-away-and-back":
            repo.git("mv", "elsewhere.json", path)
            repo.commit("Move back")
        if change == "renamed-in-then-added-again":
            repo.commit("Add again", {path: b"record\n"})
    elif change == "executable-file":
        (repo.upstream / path).parent.mkdir(parents=True)
        (repo.upstream / path).write_bytes(b"record\n")
        (repo.upstream / path).chmod(0o755)
        placed = repo.commit("Add executable")
        repo.commit("Later", {"later.txt": b"later\n"})
    elif change == "gitlink":
        target = repo.git("rev-parse", "HEAD").strip()
        repo.git("update-index", "--add", "--cacheinfo", f"160000,{target},{path}")
        repo.git("commit", "--quiet", "-m", "Gitlink")
    elif change == "symlink":
        (repo.upstream / path).parent.mkdir(parents=True)
        (repo.upstream / path).symlink_to("../../README.md")
        repo.commit("Link")
    elif change not in ("never-added", "in-root-commit", "executable-file", "gitlink"):
        repo.commit("Add", {path: b"record\n"})
    if change == "edited":
        repo.commit("Edit", {path: b"record\n\n"})
    if change == "edited-and-reverted":
        repo.commit("Edit", {path: b"other\n"})
        repo.commit("Revert", {path: b"record\n"})
    if change == "mode-only":
        (repo.upstream / path).chmod(0o755)
        repo.commit("Mode")
    if change == "removed":
        repo.commit("Remove", remove=[path])
    if change == "removed-and-restored":
        repo.commit("Remove", remove=[path])
        repo.commit("Restore", {path: b"record\n"})
    if change == "renamed-away":
        repo.git("mv", path, "moved.json")
        repo.commit("Move away")
    if change == "became-directory":
        repo.commit("Remove", remove=[path])
        repo.commit("Directory", {path + "/inner.json": b"record\n"})
    monkeypatch.setattr(approvals, "GIT_CONFIG", repo.make_clone())
    git, record = history(repo)
    if change in ("renamed-into-place", "executable-file"):
        # The exact path appears once, as a regular file of either mode. An earlier life
        # under another name is not this path, and removing that other name changes nothing.
        assert record.introduction(path) == placed
        assert record.entry(placed, path)[0] in (b"100644", b"100755")
        assert record.entry(record.pin, "elsewhere.json") is None
    elif change == "in-root-commit":
        root = record.chain[-1]
        assert record.introduction(path) == root
        with pytest.raises(approvals.AuthorityError, match="Git order"):
            record.require_before(root, root, "fixture")
        assert unusable(git, record)
        return
    else:
        with pytest.raises(approvals.AuthorityError, match="added exactly once|absent from main"):
            record.introduction(path)
        assert unusable(git, record)
        return
    git.finish()


def test_tag_on_a_merged_side_line_is_an_ancestor_but_not_on_the_first_parent_chain(
    tmp_path, monkeypatch
):
    """A to M to F on main, with the tag T as the second parent of M."""
    repo = Repository(tmp_path)
    first = repo.commit("A", {"a.txt": b"a\n"})
    repo.git("checkout", "--quiet", "-b", "release")
    tagged = repo.commit("T", {"t.txt": b"t\n"})
    repo.git("tag", "-a", "v0.3-final-2", "-m", "tag")
    repo.git("checkout", "--quiet", "main")
    repo.commit("Main work", {"b.txt": b"b\n"})
    repo.git("merge", "--quiet", "--no-ff", "-m", "M", "release")
    merge = repo.git("rev-parse", "HEAD").strip()
    final = repo.commit("F", {"f.txt": b"f\n"})
    monkeypatch.setattr(approvals, "GIT_CONFIG", repo.make_clone())
    git, record = history(repo)
    tag_object, revision = record.tag()
    assert revision == tagged and tag_object != tagged
    assert tagged not in record.chain and first in record.chain
    record.require_before(revision, final, "fixture")
    record.require_before(revision, merge, "fixture")
    git.finish()
    for pair in ((revision, revision), (final, revision), (revision, first)):
        git, record = history(repo)
        with pytest.raises(approvals.AuthorityError, match="Git order"):
            record.require_before(*pair, "fixture")
        assert unusable(git, record)


def _loose(repo, identifier):
    return repo.clone / ".git/objects" / identifier[:2] / identifier[2:]


def _unpack(repo):
    """Turn the clone's packs into loose objects so that one object can be damaged."""
    packs = list((repo.clone / ".git/objects/pack").glob("*.pack"))
    for pack in packs:
        moved = repo.clone.parent / pack.name
        pack.rename(moved)
        pack.with_suffix(".idx").unlink()
        for extra in (".rev", ".bitmap"):
            pack.with_suffix(extra).unlink(missing_ok=True)
        with moved.open("rb") as stream:
            subprocess.run(
                ["git", "unpack-objects", "-q"],
                cwd=repo.clone,
                env=GIT_ENVIRONMENT,
                stdin=stream,
                check=True,
            )


@pytest.mark.parametrize("target", ("second-parent", "first-parent", "tree", "tag-commit"))
@pytest.mark.parametrize("damage", ("missing", "replaced"))
def test_missing_or_replaced_objects_anywhere_in_history_are_refused(
    tmp_path, monkeypatch, target, damage
):
    repo = Repository(tmp_path)
    first = repo.commit("A", {"a.txt": b"a\n"})
    repo.git("checkout", "--quiet", "-b", "side")
    side = repo.commit("Side", {"validation/side.txt": b"side\n"})
    repo.git("tag", "-a", "v0.3-final-2", "-m", "tag")
    repo.git("checkout", "--quiet", "main")
    repo.commit("Main", {"validation/main.txt": b"main\n"})
    repo.git("merge", "--quiet", "--no-ff", "-m", "M", "side")
    repo.commit("F", {"f.txt": b"f\n"})
    monkeypatch.setattr(approvals, "GIT_CONFIG", repo.make_clone())
    _unpack(repo)
    tree = repo.git("rev-parse", f"{side}:validation").strip()
    identifier = {"second-parent": side, "first-parent": first, "tree": tree, "tag-commit": side}[
        target
    ]
    path = _loose(repo, identifier)
    path.chmod(0o644)
    if damage == "missing":
        path.unlink()
    else:
        path.write_bytes(_loose(repo, first if identifier != first else side).read_bytes())
    git = strict(repo)
    with pytest.raises(approvals.AuthorityError, match="Git (object|command)|not a commit"):
        git.pin_published_main()
        record = git.history()
        record.tag()
        record.entry(side, "validation/side.txt")
        record.blob(side, "validation/side.txt")
    git.abandon()


def tree_on_main(repository, payload):
    """Put a commit whose tree object has exactly these bytes on main, in both repositories.

    Git will not transfer a malformed tree, so the two loose objects are written in
    the upstream and in the clone, and only the references are moved.
    """
    made = []
    for directory in (repository.upstream, repository.clone):
        made.append(
            subprocess.run(
                ["git", "hash-object", "-t", "tree", "--literally", "-w", "--stdin"],
                cwd=directory,
                env=GIT_ENVIRONMENT,
                input=payload,
                capture_output=True,
                check=True,
            )
            .stdout.decode()
            .strip()
        )
    assert made[0] == made[1]
    parent = repository.git("rev-parse", "refs/heads/main").strip()
    commit = repository.git("commit-tree", made[0], "-p", parent, "-m", "Tree").strip()
    source = repository.upstream / ".git/objects" / commit[:2] / commit[2:]
    target = repository.clone / ".git/objects" / commit[:2] / commit[2:]
    target.parent.mkdir(exist_ok=True)
    shutil.copy(source, target)
    repository.git("update-ref", "refs/heads/main", commit)
    repository.git("update-ref", approvals.MAIN_REF, commit, cwd=repository.clone)
    return made[0], commit


def listed_by_git(repository, tree):
    """Mode, name and object ID of every entry as Git itself lists the tree."""
    listing = subprocess.run(
        ["git", "ls-tree", "-z", tree],
        cwd=repository.clone,
        env=GIT_ENVIRONMENT,
        capture_output=True,
    )
    if listing.returncode:
        return None
    rows = [row.split(b"\t", 1) for row in listing.stdout.split(b"\0") if row]
    return {name: (int(meta.split()[0], 8), meta.split()[2].decode()) for meta, name in rows}


IDENTIFIER = bytes(range(1, 21))


def entry(mode, name, identifier=IDENTIFIER):
    return mode + b" " + name + b"\0" + identifier


TREES = {
    # name: (bytes of the tree object, the one error, or None when the tree is accepted)
    "last-identifier-complete": (entry(b"100644", b"a.txt"), None),
    "every-mode": (
        entry(b"100644", b"a.txt")
        + entry(b"100755", b"b.sh")
        + entry(b"120000", b"c-link")
        + entry(b"40000", b"dir", IDENTIFIER[::-1])
        + entry(b"160000", b"module"),
        None,
    ),
    "names-that-only-resemble-refused-ones": (
        entry(b"100644", b"a.txt") + entry(b"100644", b"...") + entry(b"100644", b".gitignore"),
        None,
    ),
    "names-that-are-not-utf-8": (
        entry(b"100644", b"a.txt") + entry(b"100644", b"\xff\xfe.txt") + entry(b"40000", b"\xc3"),
        None,
    ),
    "last-identifier-19-bytes": (
        entry(b"100644", b"a.txt", IDENTIFIER[:19]),
        "incomplete object ID",
    ),
    "last-identifier-missing": (entry(b"100644", b"a.txt", b""), "incomplete object ID"),
    "second-identifier-19-bytes": (
        entry(b"100644", b"a.txt") + entry(b"100644", b"b.txt", IDENTIFIER[:19]),
        "incomplete object ID",
    ),
    "earlier-identifier-19-bytes": (
        # The next entry is then read from its second byte on, as mode 00644.
        entry(b"100644", b"a.txt", IDENTIFIER[:19]) + entry(b"100644", b"b.txt"),
        "mode",
    ),
    "name-not-terminated": (b"100644 a.txt" + b"x" * 30, "unterminated name"),
    "name-empty": (entry(b"100644", b""), "name"),
    "name-dot": (entry(b"40000", b"."), "name"),
    "name-dot-dot": (entry(b"40000", b".."), "name"),
    "name-dot-git": (entry(b"40000", b".git"), "name"),
    "name-with-separator": (entry(b"100644", b"a/b.txt"), "name"),
    "name-repeated": (entry(b"100644", b"a") + entry(b"100644", b"a"), "repeated name"),
    "name-repeated-with-another-mode": (
        entry(b"100644", b"a") + entry(b"40000", b"a"),
        "repeated name",
    ),
    "mode-with-leading-zero": (entry(b"040000", b"dir"), "mode"),
    "mode-group-writable": (entry(b"100664", b"a.txt"), "mode"),
    "mode-other-octal": (entry(b"100600", b"a.txt"), "mode"),
    "mode-not-octal": (entry(b"10x644", b"a.txt"), "mode"),
    "mode-empty": (entry(b"", b"a.txt"), "mode"),
    "no-mode-separator": (b"100644", "mode"),
}
# The exact entries expected of each accepted tree, written out and not computed from the code.
ACCEPTED = {
    "last-identifier-complete": {b"a.txt": (b"100644", IDENTIFIER.hex())},
    "every-mode": {
        b"a.txt": (b"100644", IDENTIFIER.hex()),
        b"b.sh": (b"100755", IDENTIFIER.hex()),
        b"c-link": (b"120000", IDENTIFIER.hex()),
        b"dir": (b"40000", IDENTIFIER[::-1].hex()),
        b"module": (b"160000", IDENTIFIER.hex()),
    },
    "names-that-are-not-utf-8": {
        b"a.txt": (b"100644", IDENTIFIER.hex()),
        b"\xff\xfe.txt": (b"100644", IDENTIFIER.hex()),
        b"\xc3": (b"40000", IDENTIFIER.hex()),
    },
    "names-that-only-resemble-refused-ones": {
        b"a.txt": (b"100644", IDENTIFIER.hex()),
        b"...": (b"100644", IDENTIFIER.hex()),
        b".gitignore": (b"100644", IDENTIFIER.hex()),
    },
}


@pytest.mark.parametrize("name", TREES)
def test_tree_entries_have_a_listed_mode_a_plain_name_and_a_whole_object_id(cloned, name):
    payload, error = TREES[name]
    tree, commit = tree_on_main(cloned, payload)
    git, record = history(cloned)
    assert record.pin == commit and git.object(tree) == ("tree", payload)
    if error is None:
        assert approvals._tree_entries(payload) == ACCEPTED[name]
        assert record.entry(commit, "a.txt") == (b"100644", IDENTIFIER.hex())
        assert record.entry(commit, "absent.txt") is None
        # Git lists the same names and object IDs for this object.
        listed = listed_by_git(cloned, tree)
        assert {key: value for key, (_, value) in listed.items()} == {
            key: value for key, (_, value) in ACCEPTED[name].items()
        }
        git.finish()
        return
    with pytest.raises(approvals.AuthorityError, match=f"A tree object is malformed: {error}$"):
        record.entry(commit, "a.txt")
    assert unusable(git, record)


def test_first_parent_chain_must_match_the_commit_objects(cloned, monkeypatch):
    git = strict(cloned)
    chain = git.first_parent(git.pin_published_main())
    monkeypatch.setattr(git, "first_parent", lambda pin: [chain[0]])
    with pytest.raises(approvals.AuthorityError, match="first-parent history"):
        git.history()
    git.abandon()
    git = strict(cloned)
    git.pin_published_main()
    monkeypatch.setattr(git, "first_parent", lambda pin: chain + [chain[-1]])
    with pytest.raises(approvals.AuthorityError, match="first-parent history"):
        git.history()
    git.abandon()


# Timestamps.


FORM = "expected UTC as YYYY-MM-DDTHH:MM:SS.ffffff+00:00"
DATE = "expected a valid UTC date and time"
# Each refused time with the one error it must give. Written out, not derived from the code.
REFUSED_TIMES = (
    ("2026-12-01T00:00:00.000000Z", FORM),
    ("2026-12-01T00:00:00+00:00", FORM),
    ("2026-12-01T00:00:00.000+00:00", FORM),
    ("2026-12-01 00:00:00.000000+00:00", FORM),
    ("2026-12-01T08:00:00.000000+08:00", FORM),
    ("2026-12-01T00:00:00.000000-00:00", FORM),
    ("20261201T000000.000000+0000", FORM),
    ("20261201X000000Z", FORM),
    ("2026-13-01T00:00:00.000000+00:00", DATE),
    ("2026-12-01T24:00:00.000000+00:00", DATE),
    ("2026-12-31T23:59:60.000000+00:00", DATE),
    ("2026-02-30T00:00:00.000000+00:00", DATE),
    (" 2026-12-01T00:00:00.000000+00:00", FORM),
    (1764547200, FORM),
    (None, FORM),
)


TIME_IDS = [str(written) for written, _ in REFUSED_TIMES]


@pytest.mark.parametrize(("written", "reason"), REFUSED_TIMES, ids=TIME_IDS)
def test_stage_timestamp_requires_the_exact_utc_form(written, reason):
    with pytest.raises(approvals.AuthorityError, match="^fixture: " + re.escape(reason) + "$"):
        approvals.require_stage_timestamp(written, "fixture")


def test_stage_timestamp_is_a_format_check_only():
    for written in (STAMP, "2026-12-01T12:34:56.000001+00:00", "1999-01-01T00:00:00.000000+00:00"):
        approvals.require_stage_timestamp(written, "fixture")
    approvals.require_stage_timestamp(approvals.utc_now(), "fixture")


# Authorizations.


class Chain:
    """A repository with registrations, profiles, a tag and the three published approvals."""

    def __init__(self, base, monkeypatch, *, tag_name="v0.3-final-2"):
        self.repo = repo = Repository(base)
        self.monkeypatch = monkeypatch
        repo.commit("Start", {"README.md": b"start\n"})
        files = {name: f"profile {name}\n".encode() for name in PROFILE_PATHS.values()}
        repo.commit("Profiles", files)
        self.registrations = {}
        for name, path in approvals.REGISTRATION_PATHS.items():
            raw = f"registration {name}\n".encode()
            commit = repo.commit(f"Register {name}", {path: raw})
            self.registrations[name] = {"commit": commit, "path": path, "sha256": digest(raw)}
        self.profiles = {
            name: {"path": path, "sha256": digest(files[path])}
            for name, path in PROFILE_PATHS.items()
        }
        monkeypatch.setattr(approvals, "REGISTRATIONS", self.registrations)
        monkeypatch.setattr(approvals, "PROFILES", self.profiles)
        self.bound = {
            "release.txt": b"release\n",
            approvals.FIT_EXPECTATION: EXPECTATION,
            approvals.TOOLCHAIN_EXPECTATION: TOOLCHAIN,
            approvals.RELEASE: b"release record\n",
            approvals.SCORE_APPROVAL: b"score approval\n",
        }
        self.revision = repo.commit("Release", self.bound)
        repo.git("tag", "-a", tag_name, "-m", "tag")
        self.tag_object = repo.git("rev-parse", f"refs/tags/{tag_name}").strip()
        self.identity = {
            "revision": self.revision,
            "tag_object": self.tag_object,
            "build": {
                "commit": self.revision,
                "dirty": False,
                "result_class": "formal",
                "wheel_sha256": SHA,
            },
            "profiles": self.profiles,
            "registrations": self.registrations,
        }
        self.commits = {}

    def record(self, name):
        reference = {role: {"path": path, "sha256": SHA} for role, path in REFERENCES.items()}
        reference["environment_expectation"]["sha256"] = digest(EXPECTATION)
        common = {"status": approvals.APPROVALS[name][1], "timestamp_utc": STAMP, **self.identity}
        if name == "matrix":
            return {
                **common,
                "output_names": approvals.output_names("matrix"),
                "historical_inputs_sha256": SHA,
                "fit_code_sha256": {
                    path: SHA for path in (*approvals.CODE_ROOTS["fit_code_sha256"], "a/b.py")
                },
                "comparison_code_sha256": dict.fromkeys(
                    approvals.CODE_ROOTS["comparison_code_sha256"], SHA
                ),
                "environment_expectation": reference["environment_expectation"],
                "build_receipt": reference["build_receipt"],
                "deployment_sha256": SHA,
            }
        if name == "fit":
            return {
                **common,
                "output_names": approvals.output_names("fit"),
                "matrix_run": reference["matrix_run"],
                "matrix": reference["matrix"],
                "row_inventory": reference["row_inventory"],
                "stage1_receipt": reference["stage1_receipt"],
                "deployment_sha256": SHA,
            }
        return {
            **common,
            "outputs": {stage: approvals.output_names(stage) for stage in ("forecast", "geometry")},
            "release_sha256": digest(self.bound[approvals.RELEASE]),
            "score_approval_sha256": digest(self.bound[approvals.SCORE_APPROVAL]),
            "fit_run": reference["fit_run"],
            "fits": reference["fits"],
            "stage2_receipt": reference["stage2_receipt"],
            "toolchain_expectation_sha256": digest(TOOLCHAIN),
            "deployments": {"forecast": SHA, "geometry": "4" * 64},
        }

    def publish(self, name, record=None, raw=None):
        raw = canonical_json(record or self.record(name)) if raw is None else raw
        path = approvals.APPROVALS[name][0]
        self.commits[name] = self.repo.commit(f"Approve {name}", {path: raw})
        return raw

    def checkout(self):
        if not self.repo.clone.exists():
            self.monkeypatch.setattr(approvals, "GIT_CONFIG", self.repo.make_clone())
        else:
            self.repo.refresh()
        return str(self.repo.clone)

    def at_tag(self):
        """The clone with the tagged commit checked out, as matrix and fit require."""
        checkout = self.checkout()
        self.repo.git("checkout", "--quiet", "v0.3-final-2", cwd=self.repo.clone)
        return checkout

    def open(self):
        self.checkout()
        git = strict(self.repo)
        git.pin_published_main()
        record = git.history()
        tag_object, revision = record.tag()
        return git, record, tag_object, revision

    def read(self, through="prediction"):
        git, record, tag_object, revision = self.open()
        try:
            result = approvals.read_authorizations(record, tag_object, revision, through)
        except BaseException:
            git.abandon()
            raise
        git.finish()
        return result


@pytest.fixture
def chain(tmp_path, monkeypatch):
    return Chain(tmp_path, monkeypatch)


def test_three_authorizations_are_read_in_order_with_one_identity(chain):
    raws = {name: chain.publish(name) for name in ("matrix", "fit", "prediction")}
    result = chain.read()
    assert list(result) == ["matrix", "fit", "prediction"]
    for name, (record, reference) in result.items():
        assert record == chain.record(name)
        assert reference == {
            "path": approvals.APPROVALS[name][0],
            "commit": chain.commits[name],
            "sha256": digest(raws[name]),
        }
    assert list(chain.read("matrix")) == ["matrix"]
    assert approvals.stage_deployment_sha256("geometry", result["prediction"][0]) == "4" * 64
    assert approvals.stage_deployment_sha256("fit", result["fit"][0]) == SHA


def test_replacement_tag_keeps_retired_approvals_without_activating_them(tmp_path, monkeypatch):
    chain = Chain(tmp_path, monkeypatch, tag_name="v0.3-final")
    old_matrix = "validation/v03-approvals/matrix.json"
    old_score = "validation/v03-score-approval.json"
    previous = canonical_json(chain.record("matrix"))
    first_tag = chain.tag_object
    chain.revision = chain.repo.commit(
        "Retain the first attempt in the replacement tree",
        {old_matrix: previous, old_score: b"first score approval\n"},
    )
    chain.repo.git("tag", "-a", "v0.3-final-2", "-m", "second attempt tag")
    chain.tag_object = chain.repo.git("rev-parse", "refs/tags/v0.3-final-2").strip()
    assert first_tag != chain.tag_object
    assert chain.repo.git("rev-parse", "refs/tags/v0.3-final").strip() == first_tag
    chain.identity.update(revision=chain.revision, tag_object=chain.tag_object)
    chain.identity["build"]["commit"] = chain.revision
    assert chain.repo.git("show", f"{chain.revision}:{old_matrix}") == previous.decode()
    assert chain.repo.git("show", f"{chain.revision}:{old_score}") == "first score approval\n"
    with pytest.raises(approvals.AuthorityError, match="published record is absent"):
        chain.read("matrix")
    chain.publish("matrix")
    chain.publish("fit")
    chain.publish("prediction")
    result = chain.read()
    assert result["matrix"][0]["tag_object"] == chain.tag_object
    assert result["matrix"][1]["path"] == "validation/v03-approvals/attempt-2/matrix.json"


def test_producer_refuses_a_checkout_with_only_the_first_attempt_tag(tmp_path, monkeypatch):
    chain = Chain(tmp_path, monkeypatch, tag_name="v0.3-final")
    checkout = chain.checkout()
    assert (
        chain.repo.git("rev-parse", "refs/tags/v0.3-final", cwd=checkout).strip()
        == chain.tag_object
    )
    with pytest.raises(approvals.AuthorityError, match="Git command failed"):
        approvals.read_tag(checkout)


@pytest.mark.parametrize(
    "target,reason",
    (
        ("tag_object", "exactly one active tag name"),
        ("revision", "must name an annotated tag"),
    ),
)
def test_producer_refuses_an_active_ref_with_a_retired_or_lightweight_object(
    tmp_path, monkeypatch, target, reason
):
    chain = Chain(tmp_path, monkeypatch, tag_name="v0.3-final")
    chain.repo.git("update-ref", "refs/tags/v0.3-final-2", getattr(chain, target))
    with pytest.raises(approvals.AuthorityError, match=reason):
        approvals.read_tag(chain.checkout())
    assert chain.repo.git("rev-parse", "refs/tags/v0.3-final").strip() == chain.tag_object


@pytest.mark.parametrize(
    "header",
    (
        b"",
        b"tag v0.3-final-2\ntag v0.3-final-2\n",
        b"tag v0.3-final\ntag v0.3-final-2\n",
        b"tag v0.3-final-2\r\n",
    ),
)
def test_active_tag_object_requires_one_exact_header(header):
    commit = b"a" * 40
    prefix = b"object " + commit + b"\ntype commit\n"
    body = b"\nFixture message\ntag v0.3-final-2\n"
    with pytest.raises(approvals.AuthorityError, match="exactly one active tag name"):
        approvals.require_active_tag_target("tag", prefix + header + body)
    assert approvals.require_active_tag_target(
        "tag", prefix + b"tag v0.3-final-2\n" + body
    ) == commit.decode("ascii")


def test_active_tag_object_preserves_commit_header_order():
    payload = b"type commit\nobject " + b"a" * 40 + b"\ntag v0.3-final-2\n\nFixture\n"
    with pytest.raises(approvals.AuthorityError, match="does not name a commit"):
        approvals.require_active_tag_target("tag", payload)


@pytest.mark.parametrize(
    "order",
    (
        ("fit", "matrix", "prediction"),
        ("matrix", "prediction", "fit"),
        ("prediction", "matrix", "fit"),
        ("matrix", "fit"),
        ("fit", "prediction"),
        ("matrix+fit", "prediction"),
        ("matrix", "fit+prediction"),
    ),
)
def test_authorizations_out_of_order_or_missing_are_refused(chain, order):
    for step in order:
        names = step.split("+")
        if len(names) == 1:
            chain.publish(names[0])
        else:
            files = {
                approvals.APPROVALS[name][0]: canonical_json(chain.record(name)) for name in names
            }
            chain.repo.commit("Approve together", files)
    with pytest.raises(approvals.AuthorityError, match="Git order|absent from main"):
        chain.read()


def test_authorization_before_or_at_the_tag_is_refused(tmp_path, monkeypatch):
    early = Chain(tmp_path, monkeypatch)
    path = approvals.APPROVALS["matrix"][0]
    # Move the tag forward to the commit that adds the approval.
    early.publish("matrix")
    early.repo.git("tag", "-d", "v0.3-final-2")
    early.repo.git("tag", "-a", "v0.3-final-2", "-m", "tag")
    git, record, tag_object, revision = early.open()
    assert revision == record.introduction(path)
    with pytest.raises(approvals.AuthorityError, match="already present in the tagged tree"):
        approvals.read_authorizations(record, tag_object, revision, "matrix")
    assert unusable(git, record)


def test_authorization_on_a_line_that_does_not_contain_the_tag_is_refused(tmp_path, monkeypatch):
    chain = Chain(tmp_path, monkeypatch)
    chain.repo.git("checkout", "--quiet", "-b", "release")
    chain.repo.commit("Later release", {"later.txt": b"later\n"})
    chain.repo.git("tag", "-d", "v0.3-final-2")
    chain.repo.git("tag", "-a", "v0.3-final-2", "-m", "tag")
    chain.repo.git("checkout", "--quiet", "main")
    chain.publish("matrix")
    chain.repo.git("merge", "--quiet", "--no-ff", "-m", "Merge release", "release")
    git, record, tag_object, revision = chain.open()
    assert record.reaches(record.pin, revision)
    with pytest.raises(approvals.AuthorityError, match="Git order"):
        approvals.read_authorizations(record, tag_object, revision, "matrix")
    assert unusable(git, record)


@pytest.mark.parametrize(
    "change",
    (
        "revision",
        "tag-object",
        "build-commit",
        "build-dirty",
        "build-dirty-zero",
        "build-class",
        "build-wheel",
        "build-extra",
        "build-three-fields",
        "profile-digest",
        "profile-path",
        "profile-missing",
        "registration-commit",
        "registration-digest",
        "registration-path",
        "registration-missing",
        "wrapped-identity",
    ),
)
def test_identity_that_differs_from_the_tag_and_pins_is_refused(chain, change):
    record = json.loads(json.dumps(chain.record("matrix")))
    build, profiles, registrations = record["build"], record["profiles"], record["registrations"]
    if change == "revision":
        record["revision"] = build["commit"] = chain.registrations["scope"]["commit"]
    if change == "tag-object":
        record["tag_object"] = chain.revision
    if change == "build-commit":
        build["commit"] = chain.registrations["scope"]["commit"]
    if change == "build-dirty":
        build["dirty"] = True
    if change == "build-dirty-zero":
        build["dirty"] = 0
    if change == "build-class":
        build["result_class"] = "diagnostic"
    if change == "build-wheel":
        build["wheel_sha256"] = "unknown"
    if change == "build-extra":
        build["path"] = "/private/build"
    if change == "build-three-fields":
        del build["wheel_sha256"]
    if change == "profile-digest":
        profiles["gb10"]["sha256"] = SHA
    if change == "profile-path":
        profiles["gb10"]["path"] = "profiles/other.json"
    if change == "profile-missing":
        del profiles["rtx4070"]
    if change == "registration-commit":
        registrations["scope"]["commit"] = chain.revision
    if change == "registration-digest":
        registrations["execution"]["sha256"] = SHA
    if change == "registration-path":
        registrations["scope"]["path"] = "validation/other.md"
    if change == "registration-missing":
        del registrations["execution"]
    if change == "wrapped-identity":
        record = {
            key: value for key, value in record.items() if key not in approvals.IDENTITY_KEYS
        } | {"identity": chain.identity}
    chain.publish("matrix", record)
    with pytest.raises(approvals.AuthorityError, match="Identity|Registration|unexpected fields"):
        chain.read("matrix")


def test_identity_conflict_between_authorizations_is_refused(chain):
    chain.publish("matrix")
    fit = chain.record("fit")
    fit["build"] = {**fit["build"], "wheel_sha256": "5" * 64}
    chain.publish("fit", fit)
    assert list(chain.read("matrix")) == ["matrix"]
    with pytest.raises(approvals.AuthorityError, match="identity differs"):
        chain.read("fit")


def test_pending_execution_registration_refuses_every_identity(chain, monkeypatch):
    chain.publish("matrix")
    assert chain.read("matrix")
    monkeypatch.setattr(approvals, "REGISTRATIONS", {**chain.registrations, "execution": None})
    with pytest.raises(approvals.AuthorityError, match="not the approved one"):
        chain.read("matrix")


def test_formal_pins_name_both_registrations_and_the_files_in_this_checkout():
    """Written out here, not taken from the code: the two additions on main and their bytes."""
    assert approvals.REGISTRATIONS == {
        "scope": {
            "commit": "df3bb765aa50a23d767a5d4ea985d182c584ddd7",
            "path": "validation/v03-training-profile-amendment.md",
            "sha256": "c28b92dafabcf34da8fd551a2f33c0ca7ca21c06752ac6c5a2ea689f9a29b9e3",
        },
        "execution": {
            "commit": "111a0fec8a5b0bc2185ff8cb4e3851ac57720b7e",
            "path": "validation/v03-training-execution-amendment.md",
            "sha256": "a5ddec0c5c37c0a98e7f26c376b776310265755005bd9410021bd07aec0b65ce",
        },
    }
    assert approvals.PROFILES["rtx4070"]["sha256"].startswith("507149c3")
    checkout = Path(__file__).resolve().parents[2]
    for record in (*approvals.REGISTRATIONS.values(), *approvals.PROFILES.values()):
        assert digest((checkout / record["path"]).read_bytes()) == record["sha256"]
    approvals.checked_identity({**IDENTITY, "registrations": approvals.REGISTRATIONS})


def real_history(tmp_path, monkeypatch):
    """A strict reader over the history of the repository that holds this file.

    The history of HEAD is copied into a local upstream and cloned through a file URL,
    so nothing outside this machine is asked. Skipped where that history is not
    complete, as in a shallow checkout.
    """
    source = Path(__file__).resolve().parents[2]

    def git(*arguments, cwd):
        return subprocess.check_output(["git", *arguments], cwd=cwd, env=GIT_ENVIRONMENT).decode()

    try:
        shallow = git("rev-parse", "--is-shallow-repository", cwd=source).strip()
        head = git("rev-parse", "HEAD", cwd=source).strip()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("This file is not inside a Git checkout")
    if shallow != "false":
        pytest.skip("The surrounding checkout has a shallow history")
    upstream, clone = tmp_path / "upstream", tmp_path / "clone"
    upstream.mkdir()
    git("init", "--quiet", "--template=", "--bare", "-b", "main", cwd=upstream)
    git("fetch", "--quiet", "--no-tags", str(source), "HEAD:refs/heads/main", cwd=upstream)
    url = f"file://{upstream}"
    git("clone", "--quiet", "--template=", url, str(clone), cwd=tmp_path)
    config = approvals.GIT_CONFIG.replace(approvals.ORIGIN_URL.encode(), url.encode())
    monkeypatch.setattr(approvals, "GIT_CONFIG", config)
    reader = approvals._StrictGit(str(clone), EXPECTATION)
    assert reader.pin_published_main() == head
    return reader, reader.history()


def test_both_registrations_pass_the_identity_check_on_the_real_history(tmp_path, monkeypatch):
    """The pins as they are in the module, against the commits that are really on main."""
    git, record = real_history(tmp_path, monkeypatch)
    pins = approvals.REGISTRATIONS
    # Written out here: a complete history of this repository holds both additions.
    added = {
        "validation/v03-training-profile-amendment.md": (
            "df3bb765aa50a23d767a5d4ea985d182c584ddd7",
            "c28b92dafabcf34da8fd551a2f33c0ca7ca21c06752ac6c5a2ea689f9a29b9e3",
        ),
        "validation/v03-training-execution-amendment.md": (
            "111a0fec8a5b0bc2185ff8cb4e3851ac57720b7e",
            "a5ddec0c5c37c0a98e7f26c376b776310265755005bd9410021bd07aec0b65ce",
        ),
    }
    for path, (commit, sha) in added.items():
        assert commit in record._commits and record.introduction(path) == commit
        assert digest(record.blob(commit, path)) == sha
    assert {pin["path"]: (pin["commit"], pin["sha256"]) for pin in pins.values()} == added
    for pin in pins.values():
        # Added once on first-parent main, at the pinned commit, with the pinned bytes.
        assert record.introduction(pin["path"]) == pin["commit"]
        assert digest(record.blob(pin["commit"], pin["path"])) == pin["sha256"]
        assert record.reaches(record.pin, pin["commit"])
    # What read_tag checks of the identity, with the head of this history as the tagged commit.
    approvals.verify_tagged_pins(record, record.pin)
    identity = {
        "revision": record.pin,
        "tag_object": record.pin,
        "build": {**IDENTITY["build"], "commit": record.pin},
        "profiles": approvals.PROFILES,
        "registrations": pins,
    }
    approvals.verify_identity(record, identity, record.pin, record.pin)
    # A tag on the commit before the execution registration is refused.
    before = record._commits[pins["execution"]["commit"]][1][0]
    with pytest.raises(approvals.AuthorityError, match=BEFORE_TAG_TEXT):
        approvals.verify_tagged_pins(record, before)
    assert unusable(git, record)


BEFORE_TAG_TEXT = "^Identity: a registration was not merged before the tag$"


@pytest.mark.parametrize("change", ("registration-edited", "registration-in-tag", "profile-in-tag"))
def test_tagged_registration_and_profile_bytes_must_match_their_pins(tmp_path, monkeypatch, change):
    chain = Chain(tmp_path, monkeypatch)
    path = approvals.REGISTRATION_PATHS["scope"]
    if change == "registration-edited":
        chain.repo.commit("Edit", {path: b"edited\n"})
        chain.repo.commit("Restore", {path: b"registration scope\n"})
    elif change == "registration-in-tag":
        monkeypatch.setitem(
            chain.registrations, "scope", {**chain.registrations["scope"], "sha256": SHA}
        )
        chain.identity["registrations"] = chain.registrations
    else:
        monkeypatch.setitem(chain.profiles, "gb10", {**chain.profiles["gb10"], "sha256": SHA})
    chain.publish("matrix")
    with pytest.raises(
        approvals.AuthorityError, match="Identity: a (registration|tagged)|added exactly once"
    ):
        chain.read("matrix")


@pytest.mark.parametrize(
    ("name", "change"),
    (
        ("matrix", "status"),
        ("matrix", "missing-key"),
        ("matrix", "extra-key"),
        ("matrix", "timestamp"),
        ("matrix", "output-names"),
        ("matrix", "unsorted-output-names"),
        ("matrix", "empty-code-map"),
        ("matrix", "code-map-digest"),
        ("matrix", "reference-extra"),
        ("matrix", "reference-other-path"),
        ("matrix", "reference-absolute-path"),
        ("matrix", "code-map-without-a-root"),
        ("matrix", "code-map-absolute-key"),
        ("matrix", "code-map-parent-key"),
        ("matrix", "code-map-doubled-separator"),
        ("matrix", "code-map-swapped"),
        ("fit", "references-swapped"),
        ("fit", "reference-in-subdirectory"),
        ("prediction", "reference-of-another-role"),
        ("matrix", "deployment-digest"),
        ("fit", "reference-digest"),
        ("fit", "status"),
        ("prediction", "outputs-geometry"),
        ("prediction", "outputs-extra-stage"),
        ("prediction", "deployments-missing"),
        ("prediction", "deployments-digest"),
        ("prediction", "attempt"),
        ("prediction", "not-canonical"),
        ("prediction", "duplicate-key"),
        ("prediction", "byte-order-mark"),
    ),
)
def test_authorization_with_an_inexact_shape_is_refused(chain, name, change):
    names = ["matrix", "fit", "prediction"]
    for earlier in names[: names.index(name)]:
        chain.publish(earlier)
    record, raw = chain.record(name), None
    if change == "status":
        record["status"] = "prediction_approved" if name != "prediction" else "fit_approved"
    if change == "missing-key":
        del record["build_receipt"]
    if change == "extra-key":
        record["note"] = "unregistered"
    if change == "timestamp":
        record["timestamp_utc"] = "2026-12-01T00:00:00Z"
    if change == "output-names":
        record["output_names"] = record["output_names"][:-1]
    if change == "unsorted-output-names":
        record["output_names"] = record["output_names"][::-1]
    if change == "empty-code-map":
        record["fit_code_sha256"] = {}
    if change == "code-map-digest":
        record["comparison_code_sha256"]["validation/v03_check_fit.py"] = "abc"
    if change == "reference-extra":
        record["build_receipt"] = {**record["build_receipt"], "note": "x"}
    if change == "deployment-digest":
        record["deployment_sha256"] = "/private/deployment.json"
    if change == "reference-other-path":
        record["environment_expectation"]["path"] = approvals.TOOLCHAIN_EXPECTATION
    if change == "reference-absolute-path":
        record["build_receipt"]["path"] = "/private/v03-fit-build-receipt.json"
    if change == "code-map-without-a-root":
        del record["fit_code_sha256"]["validation/v03_fit_historical.py"]
    if change == "code-map-absolute-key":
        record["fit_code_sha256"]["/validation/extra.py"] = SHA
    if change == "code-map-parent-key":
        record["comparison_code_sha256"]["validation/../validation/extra.py"] = SHA
    if change == "code-map-doubled-separator":
        record["comparison_code_sha256"]["validation//extra.py"] = SHA
    if change == "code-map-swapped":
        record["fit_code_sha256"], record["comparison_code_sha256"] = (
            record["comparison_code_sha256"],
            record["fit_code_sha256"],
        )
    if change == "references-swapped":
        record["matrix"], record["row_inventory"] = record["row_inventory"], record["matrix"]
    if change == "reference-in-subdirectory":
        record["matrix_run"]["path"] = "runs/v03-matrix-run.json"
    if change == "reference-of-another-role":
        record["fit_run"]["path"] = "v03-matrix-run.json"
    if change == "reference-digest":
        record["matrix"] = {**record["matrix"], "sha256": "abc"}
    if change == "outputs-geometry":
        record["outputs"]["geometry"] = ["v03-near-l2-geometry.json"]
    if change == "outputs-extra-stage":
        record["outputs"]["freeze"] = []
    if change == "deployments-missing":
        del record["deployments"]["geometry"]
    if change == "deployments-digest":
        record["deployments"]["forecast"] = "A" * 64
    if change == "attempt":
        record["attempt"] = 1
    if change == "not-canonical":
        raw = json.dumps(record, indent=2).encode()
    if change == "duplicate-key":
        raw = canonical_json(record)[:-2] + b',"status":"prediction_approved"}\n'
    if change == "byte-order-mark":
        raw = b"\xef\xbb\xbf" + canonical_json(record)
    chain.publish(name, record, raw)
    with pytest.raises(approvals.AuthorityError, match="validation/v03-approvals/"):
        chain.read(name)


def test_expectation_must_equal_the_tag_blob_and_the_approved_digest(tmp_path, monkeypatch):
    chain = Chain(tmp_path, monkeypatch)
    git, record, _, revision = chain.open()
    path = "release.txt"
    approvals.authenticate_expectation(record, revision, path, b"release\n", digest(b"release\n"))
    git.finish()
    for name, raw, bound in (
        (path, b"other\n", digest(b"other\n")),
        (path, b"release\n", SHA),
        ("absent.txt", b"", digest(b"")),
    ):
        git, record, _, revision = chain.open()
        with pytest.raises(approvals.AuthorityError, match="approved bytes|absent from the commit"):
            approvals.authenticate_expectation(record, revision, name, raw, bound)
        assert unusable(git, record)


def test_prediction_authorization_binds_published_release_approval_and_tool_pins(
    tmp_path, monkeypatch
):
    chain = Chain(tmp_path, monkeypatch)
    release, approval, pins = b"release\n", b"approval\n", b"pins\n"
    # The score approval and the tool pins are part of the tag. The release precedes it.
    chain.repo.git("tag", "-d", "v0.3-final-2")
    chain.repo.commit(
        "Bind",
        {
            approvals.RELEASE: release,
            approvals.SCORE_APPROVAL: approval,
            approvals.TOOLCHAIN_EXPECTATION: pins,
        },
    )
    chain.repo.git("tag", "-a", "v0.3-final-2", "-m", "tag")
    git, record, _, revision = chain.open()
    bound = {
        "release_sha256": digest(release),
        "score_approval_sha256": digest(approval),
        "toolchain_expectation_sha256": digest(pins),
    }
    approvals.verify_prediction_bindings(record, revision, bound)
    git.finish()
    for key in bound:
        git, record, _, revision = chain.open()
        with pytest.raises(approvals.AuthorityError, match="published release or tagged pins"):
            approvals.verify_prediction_bindings(record, revision, {**bound, key: SHA})
        assert unusable(git, record)
    chain.repo.commit("Edit approval after the tag", {approvals.SCORE_APPROVAL: b"edited\n"})
    git, record, _, revision = chain.open()
    with pytest.raises(approvals.AuthorityError, match="published release or tagged pins"):
        approvals.verify_prediction_bindings(
            record, revision, {**bound, "score_approval_sha256": digest(b"edited\n")}
        )
    assert unusable(git, record)


# The batch reader's end and the single authority entry.

BATCH = """
import subprocess, sys
mode, arguments = sys.argv[1], sys.argv[2:]
child = subprocess.Popen(arguments, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
output = sys.stdout.buffer
while line := sys.stdin.buffer.readline():
    child.stdin.write(line)
    child.stdin.flush()
    header = child.stdout.readline()
    output.write(header)
    fields = header.split()
    if len(fields) == 3:
        output.write(child.stdout.read(int(fields[2]) + 1))
    output.flush()
child.stdin.close()
child.wait()
if mode == "diagnostics":
    sys.stderr.buffer.write(b"x" * (64 * 1024 + 1))
if mode == "quiet-diagnostics":
    sys.stderr.buffer.write(b"x" * (64 * 1024))
if mode == "more-output":
    output.write(b"x")
sys.exit(9 if mode == "status" else 0)
"""


def faulty_batch(monkeypatch, mode):
    """Answer every object like Git, then end the batch reader in the given way."""
    real = approvals.subprocess.Popen
    started = []

    def launch(arguments, **options):
        if arguments[-2:] == ["cat-file", "--batch"]:
            started.append(mode)
            arguments = [sys.executable, "-I", "-S", "-B", "-c", BATCH, mode, *arguments]
        return real(arguments, **options)

    monkeypatch.setattr(approvals.subprocess, "Popen", launch)
    return started


@pytest.mark.parametrize(
    ("mode", "message"),
    (
        ("diagnostics", "output limit"),
        ("more-output", "wrote output that was not asked for"),
        ("status", "Git command failed"),
    ),
)
def test_batch_reader_that_ends_badly_after_its_last_object_is_refused(
    chain, monkeypatch, mode, message
):
    for name in ("matrix", "fit", "prediction"):
        chain.publish(name)
    checkout = chain.checkout()
    assert approvals.read_authority(checkout, "forecast").pin == chain.commits["prediction"]

    started = faulty_batch(monkeypatch, mode)
    git, record, tag_object, revision = chain.open()
    # Every object was returned and verified. Only the end of the process is wrong.
    assert approvals.read_authorizations(record, tag_object, revision, "prediction")
    with pytest.raises(approvals.AuthorityError, match=message):
        git.finish()
    assert unusable(git, record)
    read = []
    with pytest.raises(approvals.AuthorityError, match=message):
        approvals.read_authority(checkout, "forecast", lambda *a: read.append(a))
    assert len(read) == 1 and started == [mode, mode]


def test_batch_reader_within_its_limits_ends_cleanly(chain, monkeypatch):
    for name in ("matrix", "fit", "prediction"):
        chain.publish(name)
    started = faulty_batch(monkeypatch, "quiet-diagnostics")
    assert approvals.read_authority(chain.checkout(), "geometry").revision == chain.revision
    assert started == ["quiet-diagnostics"]


@pytest.mark.parametrize("stage", approvals.STAGES)
def test_authority_is_returned_complete_after_the_reader_ended(chain, monkeypatch, stage):
    raws = {name: chain.publish(name) for name in ("matrix", "fit", "prediction")}
    checkout = chain.at_tag()
    name = approvals.STAGE_APPROVAL[stage]
    events = []
    real = approvals._StrictGit.finish

    def finish(git):
        events.append("finish")
        return real(git)

    def reader(history, tag_object, revision):
        events.append("reader")
        assert (tag_object, revision) == (chain.tag_object, chain.revision)
        return history.blob(revision, "release.txt")

    monkeypatch.setattr(approvals._StrictGit, "finish", finish)
    result = approvals.read_authority(checkout, stage, reader)
    assert events == ["reader", "finish"]
    assert result.pin == chain.commits["prediction"] and result.head == chain.revision
    assert (result.tag_object, result.revision) == (chain.tag_object, chain.revision)
    assert result.identity == chain.identity and result.status == b""
    assert result.record == chain.record(name) == result.authorizations[name][0]
    assert result.authorization == {
        "path": approvals.APPROVALS[name][0],
        "commit": chain.commits[name],
        "sha256": digest(raws[name]),
    }
    assert result.deployment_sha256 == ("4" * 64 if stage == "geometry" else SHA)
    assert result.expectation == (TOOLCHAIN if name == "prediction" else EXPECTATION)
    assert result.extra == b"release\n"
    assert approvals.read_authority(checkout, stage).extra is None
    with pytest.raises(AttributeError):
        result.pin = "0" * 40
    with pytest.raises(approvals.AuthorityError, match="reading the authority"):
        approvals.Authority(object(), pin=result.pin)
    with pytest.raises(TypeError):
        approvals.Authority(pin=result.pin)


@pytest.mark.parametrize(
    "change",
    (
        "unknown-stage",
        "main-not-fetched",
        "expectation-edited",
        "expectation-not-bound",
        "expectation-missing",
        "reader-fails",
        "reader-replaces-checkout",
    ),
)
def test_authority_is_not_returned_when_any_check_fails(chain, monkeypatch, change):
    for name in ("matrix", "fit"):
        chain.publish(name)
    if change == "expectation-not-bound":
        record = chain.record("prediction")
        record["toolchain_expectation_sha256"] = SHA
        chain.publish("prediction", record)
    else:
        chain.publish("prediction")
    checkout = chain.checkout()
    expectation = chain.repo.clone / approvals.TOOLCHAIN_EXPECTATION
    stage, reader, error, message = "forecast", None, approvals.AuthorityError, "."
    if change == "unknown-stage":
        stage, message = "prediction", "Unknown stage"
    if change == "main-not-fetched":
        chain.repo.commit("Upstream moved", {"moved.txt": b"moved\n"})
        message = "Fetch origin"
    if change == "expectation-edited":
        expectation.write_bytes(EXPECTATION)
        message = "approved bytes"
    if change == "expectation-not-bound":
        message = "published release or tagged pins"
    if change == "expectation-missing":
        expectation.unlink()
        message = "repository file is missing"
    if change == "reader-fails":
        reader, error, message = (lambda *a: 1 // 0), ZeroDivisionError, "division"
    if change == "reader-replaces-checkout":
        reader, message = (lambda *a: replace_checkout(chain.repo)), "changed after it was admitted"
    readers = []
    real = approvals._StrictGit.__init__
    monkeypatch.setattr(
        approvals._StrictGit, "__init__", lambda git, *a: (readers.append(git), real(git, *a))[1]
    )
    with pytest.raises(error, match=message):
        approvals.read_authority(checkout, stage, reader)
    assert len(readers) == (change not in ("unknown-stage", "expectation-missing"))
    for git in readers:
        assert unusable(git)


@pytest.mark.parametrize("stage", ("matrix", "fit"))
@pytest.mark.parametrize("state", ("main-checked-out", "untracked-file", "ignored-file", "edited"))
def test_matrix_and_fit_need_the_clean_tagged_checkout(chain, stage, state):
    for name in ("matrix", "fit", "prediction"):
        chain.publish(name)
    checkout = chain.at_tag()
    assert approvals.read_authority(checkout, stage).head == chain.revision
    if state == "main-checked-out":
        chain.repo.git("checkout", "--quiet", "main", cwd=chain.repo.clone)
    if state == "untracked-file":
        (chain.repo.clone / "untracked.txt").write_bytes(b"")
    if state == "ignored-file":
        (chain.repo.clone / ".git/info").mkdir(exist_ok=True)
        (chain.repo.clone / ".git/info/exclude").write_bytes(b"ignored.txt\n")
        (chain.repo.clone / "ignored.txt").write_bytes(b"")
    if state == "edited":
        (chain.repo.clone / "README.md").write_bytes(b"edited\n")
    called = []
    with pytest.raises(approvals.AuthorityError, match="not the clean tagged revision"):
        approvals.read_authority(checkout, stage, lambda *a: called.append(a))
    assert called == []
    # Forecast and geometry only receive the observations. Their entries judge them.
    seen = approvals.read_authority(checkout, "forecast")
    assert (seen.head != chain.revision) == (state == "main-checked-out")
    assert (seen.status == b"") == (state == "main-checked-out")


# The tag alone, before any authorization exists.

TAG_FIELDS = (
    "tag_identity",
    "pin",
    "tag_object",
    "revision",
    "expectation",
    "head",
    "status",
    "extra",
)
NOT_OF_A_TAG = ("identity", "authorizations", "authorization", "record", "deployment_sha256")


@pytest.mark.parametrize("published", ("nothing", "matrix", "all", "unreadable"))
def test_tag_is_read_whether_or_not_anything_was_authorized(chain, monkeypatch, published):
    """No authorization is read: none, some, all or a broken one make no difference."""
    last = chain.revision
    if published == "unreadable":
        last = chain.repo.commit("Broken", {approvals.APPROVALS["matrix"][0]: b"not JSON"})
    for name in {"matrix": ("matrix",), "all": ("matrix", "fit", "prediction")}.get(published, ()):
        chain.publish(name)
        last = chain.commits[name]
    checkout, events, real = chain.at_tag(), [], approvals._StrictGit.finish

    def finish(git):
        events.append("finish")
        return real(git)

    def reader(history, tag_object, revision):
        events.append("reader")
        assert (tag_object, revision) == (chain.tag_object, chain.revision)
        return history.blob(revision, "release.txt")

    monkeypatch.setattr(approvals._StrictGit, "finish", finish)
    result = approvals.read_tag(checkout, reader)
    assert events == ["reader", "finish"]
    assert sorted(result._fields) == sorted(TAG_FIELDS)
    assert result.pin == last and result.head == chain.revision and result.status == b""
    assert (result.tag_object, result.revision) == (chain.tag_object, chain.revision)
    # What the tag decides of the identity. There is no build yet, so it is not one.
    assert result.tag_identity == {
        "revision": chain.revision,
        "tag_object": chain.tag_object,
        "profiles": chain.profiles,
        "registrations": chain.registrations,
    }
    assert result.expectation == EXPECTATION and result.extra == b"release\n"
    assert approvals.read_tag(checkout).extra is None
    # The pins of the module are not handed out themselves.
    handed = result.tag_identity
    handed["profiles"]["gb10"]["sha256"] = handed["registrations"]["scope"]["sha256"] = SHA
    assert approvals.PROFILES["gb10"]["sha256"] != SHA
    assert approvals.REGISTRATIONS["scope"]["sha256"] != SHA


def test_tag_result_is_read_only_and_is_not_an_authority(chain):
    for name in ("matrix", "fit", "prediction"):
        chain.publish(name)
    checkout = chain.at_tag()
    tag, authority = approvals.read_tag(checkout), approvals.read_authority(checkout, "matrix")
    assert type(tag) is approvals.TagAuthority and type(authority) is approvals.Authority
    # Neither kind passes for the other, by type or by class.
    assert not isinstance(tag, approvals.Authority)
    assert not isinstance(authority, approvals.TagAuthority)
    assert not issubclass(approvals.TagAuthority, approvals.Authority)
    assert not issubclass(approvals.Authority, approvals.TagAuthority)
    for name in NOT_OF_A_TAG:
        with pytest.raises(AttributeError):
            getattr(tag, name)
    assert "build" not in tag.tag_identity and "build" in authority.identity
    with pytest.raises(approvals.AuthorityError, match="Identity"):
        approvals.checked_identity(tag.tag_identity)
    with pytest.raises(AttributeError):
        tag.pin = "0" * 40
    with pytest.raises(AttributeError):
        tag.record = authority.record
    with pytest.raises(approvals.AuthorityError, match="reading the authority"):
        approvals.TagAuthority(object(), pin=tag.pin)
    with pytest.raises(TypeError):
        approvals.TagAuthority(pin=tag.pin)


@pytest.mark.parametrize(
    "change",
    (
        "main-not-fetched",
        "expectation-edited",
        "expectation-missing",
        "tag-not-on-main",
        "registration-pending",
        "registration-edited",
        "registration-in-tag",
        "profile-in-tag",
        "main-checked-out",
        "untracked-file",
        "ignored-file",
        "edited",
        "reader-fails",
        "reader-replaces-checkout",
    ),
)
def test_tag_is_not_returned_when_any_check_fails(tmp_path, monkeypatch, change):
    """The tag-level cases of the matrix authority, with no authorization published."""
    chain = Chain(tmp_path, monkeypatch)
    repo, clone = chain.repo, chain.repo.clone
    scope = approvals.REGISTRATION_PATHS["scope"]
    reader, error, message, called = None, approvals.AuthorityError, ".", []
    if change == "registration-edited":
        repo.commit("Edit", {scope: b"edited\n"})
        repo.commit("Restore", {scope: b"registration scope\n"})
        message = "added exactly once"
    if change == "tag-not-on-main":
        repo.git("tag", "-d", "v0.3-final-2")
        repo.git("checkout", "--quiet", "-b", "side")
        repo.commit("Side", {"side.txt": b"side\n"})
        repo.git("tag", "-a", "v0.3-final-2", "-m", "tag")
        repo.git("checkout", "--quiet", "main")
        message = "absent from pinned main history"
    if change == "main-checked-out":
        repo.commit("After the tag", {"after.txt": b"after\n"})
    checkout = chain.at_tag()
    assert change in ("registration-edited", "tag-not-on-main") or approvals.read_tag(checkout)
    if change == "main-not-fetched":
        repo.commit("Upstream moved", {"moved.txt": b"moved\n"})
        message = "Fetch origin"
    if change == "expectation-edited":
        (clone / approvals.FIT_EXPECTATION).write_bytes(TOOLCHAIN)
        message = "approved bytes"
    if change == "expectation-missing":
        (clone / approvals.FIT_EXPECTATION).unlink()
        message = "repository file is missing"
    if change == "registration-pending":
        monkeypatch.setattr(approvals, "REGISTRATIONS", {**chain.registrations, "execution": None})
        message = "not the approved one"
    if change == "registration-in-tag":
        monkeypatch.setitem(
            chain.registrations, "scope", {**chain.registrations["scope"], "sha256": SHA}
        )
        message = "a tagged registration differs from its pin"
    if change == "profile-in-tag":
        monkeypatch.setitem(chain.profiles, "gb10", {**chain.profiles["gb10"], "sha256": SHA})
        message = "a tagged profile differs"
    if change == "main-checked-out":
        repo.git("checkout", "--quiet", "main", cwd=clone)
    if change == "untracked-file":
        (clone / "untracked.txt").write_bytes(b"")
    if change == "ignored-file":
        (clone / ".git/info").mkdir(exist_ok=True)
        (clone / ".git/info/exclude").write_bytes(b"ignored.txt\n")
        (clone / "ignored.txt").write_bytes(b"")
    if change == "edited":
        (clone / "README.md").write_bytes(b"edited\n")
    if change in ("main-checked-out", "untracked-file", "ignored-file", "edited"):
        reader, message = (lambda *a: called.append(a)), "not the clean tagged revision"
    if change == "reader-fails":
        reader, error, message = (lambda *a: 1 // 0), ZeroDivisionError, "division"
    if change == "reader-replaces-checkout":
        reader, message = (lambda *a: replace_checkout(repo)), "changed after it was admitted"
    readers = []
    real = approvals._StrictGit.__init__
    monkeypatch.setattr(
        approvals._StrictGit, "__init__", lambda git, *a: (readers.append(git), real(git, *a))[1]
    )
    with pytest.raises(error, match=message):
        approvals.read_tag(checkout, reader)
    assert called == [] and len(readers) == (change != "expectation-missing")
    for git in readers:
        assert unusable(git)


def nested(value):
    """Every dict and list inside a value, itself included."""
    if type(value) in (dict, list, tuple):
        inner = value.values() if type(value) is dict else value
        return [value] * (type(value) is not tuple) + [x for item in inner for x in nested(item)]
    return []


def unchangeable(result, again, other):
    """Try every way to change a verified result. Return how many handed out parts were emptied."""
    names = sorted(result._fields)
    assert names == sorted(again._fields)
    before = {name: json.dumps(repr(getattr(result, name))) for name in names}
    for name in names:
        with pytest.raises(AttributeError, match="read-only"):
            setattr(result, name, None)
        with pytest.raises(AttributeError, match="read-only"):
            delattr(result, name)
    with pytest.raises(AttributeError, match="read-only"):
        result.other = 1
    with pytest.raises(AttributeError, match="read-only"):
        del result.other
    # There is no instance dictionary to write into, and the class cannot be exchanged.
    with pytest.raises(TypeError):
        vars(result)
    assert not hasattr(result, "__dict__")
    for name, value in (("__dict__", {}), ("__class__", other), ("_fields", {})):
        with pytest.raises(AttributeError, match="read-only"):
            setattr(result, name, value)
    with pytest.raises(AttributeError, match="read-only"):
        del result._fields
    # Whatever a field hands out is a copy of its own, all the way down.
    changed = 0
    for name in names:
        if name == "extra":
            continue
        handed = getattr(result, name)
        for part in nested(handed):
            part.clear()
            changed += 1
        assert json.dumps(repr(getattr(result, name))) == before[name]
        assert getattr(result, name) == getattr(again, name)
    return changed


@pytest.mark.parametrize("kind", ("tag", "matrix", "geometry", "freeze"))
def test_verified_result_cannot_be_changed_in_any_way(chain, kind):
    """Not by assignment, deletion, its instance dictionary, its class or what it handed out."""
    for name in ("matrix", "fit", "prediction"):
        chain.publish(name)
    checkout = chain.at_tag()
    extra = {"kept": ["by the caller"]}

    def read():
        if kind == "tag":
            return approvals.read_tag(checkout, lambda *a: extra)
        return approvals.read_authority(checkout, kind, lambda *a: extra)

    result, again = read(), read()
    assert {"pin", "extra"} < set(result._fields)
    changed = unchangeable(result, again, approvals.Authority)
    assert changed >= (5 if kind == "tag" else 20)
    assert (result.revision, result.pin) == (chain.revision, chain.commits["prediction"])
    # What the caller's own reader returned is handed back as it is.
    assert result.extra is extra


def test_history_given_to_a_tag_reader_answers_nothing_afterwards(chain):
    kept = []
    approvals.read_tag(chain.at_tag(), lambda history, *rest: kept.append(history))
    record = kept.pop()
    for read in (
        lambda: record.blob(record.pin, "README.md"),
        lambda: record.introduction("README.md"),
        record.tag,
        record._git.head,
        record._git.finish,
    ):
        with pytest.raises(approvals.AuthorityError, match="finished"):
            read()


@pytest.mark.parametrize("kind", (KeyboardInterrupt, SystemExit))
def test_tag_read_settles_a_failure_the_one_way(chain, monkeypatch, kind):
    """The callback fails, then closing its reader is interrupted."""
    checkout, first, later, seen = chain.at_tag(), ValueError("callback"), kind("fixture"), {}
    with monkeypatch.context() as patch:

        def reader(history, tag_object, revision):
            seen["git"] = git = history._git
            fail_closing(patch, git, git._batch, CLOSE_POSITIONS[0], later)
            raise first

        with pytest.raises(kind) as caught:
            approvals.read_tag(checkout, reader)
    git = seen["git"]
    assert caught.value is later and later.__cause__ is first and git._failure is first
    assert git._cleanup_notes == [later] and git._state == "failed" and unusable(git)


def test_history_given_to_the_reader_answers_nothing_afterwards(chain):
    for name in ("matrix", "fit", "prediction"):
        chain.publish(name)
    checkout, kept = chain.checkout(), []

    def keep(history, tag_object, revision):
        kept.append(history)
        return history.reaches(history.pin, revision)

    assert approvals.read_authority(checkout, "forecast", keep).extra is True
    record = kept.pop()
    for read in (
        lambda: record.reaches(record.pin, record.pin),
        lambda: record.blob(record.pin, "README.md"),
        lambda: record.entry(record.pin, "README.md"),
        lambda: record.introduction("README.md"),
        record.tag,
        record._git.head,
        record._git.finish,
    ):
        with pytest.raises(approvals.AuthorityError, match="finished"):
            read()

    def fail(history, tag_object, revision):
        kept.append(history)
        raise KeyError("reader")

    with pytest.raises(KeyError):
        approvals.read_authority(checkout, "forecast", fail)
    assert unusable(kept[0]._git, kept[0])
    assert not hasattr(approvals, "StrictGit") and not hasattr(approvals, "History")


RESPONSES = """
import subprocess, sys
mode, arguments = sys.argv[1], sys.argv[2:]
child = subprocess.Popen(arguments, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
output, count = sys.stdout.buffer, 0
while line := sys.stdin.buffer.readline():
    child.stdin.write(line)
    child.stdin.flush()
    header = child.stdout.readline()
    fields = header.split()
    body = child.stdout.read(int(fields[2]) + 1) if len(fields) == 3 else b""
    count += 1
    if count == 3 and mode == "exits":
        sys.exit(9)
    if count == 3 and mode == "other-id":
        header = b"1" * 40 + header[40:]
    if count == 3 and mode == "missing":
        header, body = line.strip() + b" missing\\n", b""
    if count == 3 and mode == "other-bytes":
        body = bytes([body[0] ^ 1]) + body[1:]
    if count == 3 and mode == "short":
        body = body[:-2]
    output.write(header + body)
    output.flush()
    if count == 3 and mode == "short":
        sys.exit(0)
"""


@pytest.mark.parametrize("mode", ("exits", "other-id", "missing", "other-bytes", "short"))
def test_reader_whose_batch_answers_wrongly_once_is_failed_for_good(cloned, monkeypatch, mode):
    real = approvals.subprocess.Popen

    def launch(arguments, **options):
        if arguments[-2:] == ["cat-file", "--batch"]:
            arguments = [sys.executable, "-I", "-S", "-B", "-c", RESPONSES, mode, *arguments]
        return real(arguments, **options)

    monkeypatch.setattr(approvals.subprocess, "Popen", launch)
    git = strict(cloned)
    main = git.pin_published_main()
    assert git.object(main)[0] == git.object(main)[0] == "commit"
    with pytest.raises(approvals.AuthorityError, match="Git object"):
        git.object(main)
    assert unusable(git)

    git = strict(cloned)
    git.pin_published_main()
    record = git.history()
    with pytest.raises(approvals.AuthorityError, match="Git object|does not name"):
        record.blob(record.pin, "README.md")
    assert unusable(git, record)


# Repository redirection, with real Git.


def link_away(repository, path):
    """Move a part of .git out of the repository and leave a link to it in its place."""
    target = repository.clone / ".git" / path
    kept = repository.clone.parent / ("kept-" + path.replace("/", "-"))
    target.rename(kept)
    target.symlink_to(kept)


REDIRECTIONS = {
    "HEAD": "no real HEAD",
    "objects": "reached through a link",
    "refs": "reached through a link",
    "info": "reached through a link",
    "objects/info": "reached through a link",
    "objects/pack": "reached through a link",
    "packed-refs": "packed references are not a regular file",
    "refs/heads": "reached through a link",
    "refs/remotes": "reached through a link",
    "refs/tags": "reached through a link",
    "refs/remotes/origin": "reached through a link",
    "refs/remotes/origin/main": "reached through a link",
    "refs/tags/v0.3-final-2": "reached through a link",
    "refs/tags/v0.2-final": "reached through a link",
}


def loose_references(repository):
    """Write the three fixed references as loose files and make the optional directories."""
    main = repository.git("rev-parse", "refs/remotes/origin/main", cwd=repository.clone).strip()
    for reference in (approvals.MAIN_REF, approvals.TAG_REF, approvals.LEGACY_TAG_REF):
        loose = repository.clone / ".git" / reference
        loose.parent.mkdir(parents=True, exist_ok=True)
        loose.write_text(main + "\n")
    (repository.clone / ".git/objects/info").mkdir(exist_ok=True)
    (repository.clone / ".git/info").mkdir(exist_ok=True)


@pytest.mark.parametrize("path", REDIRECTIONS)
def test_repository_parts_reached_through_a_link_are_refused(cloned, monkeypatch, path):
    loose_references(cloned)
    if path == "packed-refs":
        cloned.git("pack-refs", "--all", cwd=cloned.clone)
    checkout = str(cloned.clone)
    approvals.admit_repository(checkout)
    git = strict(cloned)
    link_away(cloned, path)
    # Git itself still reads through most of these links.
    launched = []
    monkeypatch.setattr(approvals.subprocess, "Popen", lambda *a, **k: launched.append(a))
    with pytest.raises(approvals.AuthorityError, match=REDIRECTIONS[path]):
        approvals.admit_repository(checkout)
    with pytest.raises(approvals.AuthorityError, match=REDIRECTIONS[path]):
        strict(cloned)
    with pytest.raises(approvals.AuthorityError, match=REDIRECTIONS[path]):
        git.head()
    assert unusable(git) and launched == []


@pytest.mark.parametrize("name", ("commondir", "gitdir"))
@pytest.mark.parametrize("form", ("file", "link", "dangling-link"))
def test_common_directory_redirection_is_refused_with_unchanged_configuration(
    tmp_path, monkeypatch, name, form
):
    repo = Repository(tmp_path)
    repo.commit("Start", {"README.md": b"start\n"})
    monkeypatch.setattr(approvals, "GIT_CONFIG", repo.make_clone())
    other = tmp_path / "other"
    repo.git("clone", "--quiet", f"file://{repo.upstream}", str(other), cwd=tmp_path)
    repo.git("commit", "--quiet", "--allow-empty", "-m", "Elsewhere", cwd=other)
    elsewhere = repo.git("rev-parse", "HEAD", cwd=other).strip()
    config = (repo.clone / ".git/config").read_bytes()
    redirect = repo.clone / ".git" / name
    if form == "file":
        redirect.write_text(f"{other}/.git\n")
    elif form == "link":
        (tmp_path / "pointer").write_text(f"{other}/.git\n")
        redirect.symlink_to(tmp_path / "pointer")
    else:
        redirect.symlink_to(tmp_path / "absent")
    if (name, form) == ("commondir", "file"):
        # Real Git now reads the other repository although the configuration bytes are the same.
        (repo.clone / ".git/HEAD").write_text("ref: refs/heads/main\n")
        assert repo.git("rev-parse", "HEAD", cwd=repo.clone).strip() == elsewhere
    assert (repo.clone / ".git/config").read_bytes() == config
    with pytest.raises(approvals.AuthorityError, match="disallowed feature"):
        approvals.admit_repository(str(repo.clone))
    with pytest.raises(approvals.AuthorityError, match="disallowed feature"):
        strict(repo)


@pytest.mark.parametrize(
    "state", ("fresh-clone", "tag-checked-out", "fetched", "packed-references", "gc")
)
def test_ordinary_clone_states_are_admitted_and_read(chain, state):
    for name in ("matrix", "fit"):
        chain.publish(name)
    checkout = chain.checkout()
    clone = chain.repo.clone
    chain.publish("prediction")
    if state == "fresh-clone":
        shutil.rmtree(clone)
        checkout = chain.checkout()
    if state == "tag-checked-out":
        chain.at_tag()
    if state == "fetched":
        chain.checkout()
    if state == "packed-references":
        chain.checkout()
        chain.repo.git("pack-refs", "--all", cwd=clone)
        assert not (clone / ".git/refs/remotes/origin/main").exists()
        assert not (clone / ".git/refs/tags/v0.3-final-2").exists()
    if state == "gc":
        chain.checkout()
        chain.repo.git("gc", "--quiet", cwd=clone)
    chain.checkout()
    assert (clone / ".git/config").read_bytes() == approvals.GIT_CONFIG
    result = approvals.read_authority(checkout, "forecast")
    assert result.pin == chain.commits["prediction"] and result.revision == chain.revision
    if state == "tag-checked-out":
        assert approvals.read_authority(checkout, "fit").head == chain.revision


@pytest.mark.parametrize("present", ("matrix", "fit", "prediction"))
@pytest.mark.parametrize("line", ("side-line-merged-later", "first-parent"))
def test_no_authorization_may_exist_in_the_tagged_tree(tmp_path, monkeypatch, present, line):
    """The tag holds an approval path, and main first gains that path after the tag."""
    chain = Chain(tmp_path, monkeypatch)
    repo, path = chain.repo, approvals.APPROVALS[present][0]
    repo.git("tag", "-d", "v0.3-final-2")
    if line == "side-line-merged-later":
        repo.git("checkout", "--quiet", "-b", "release")
    chain.revision = repo.commit("Release that already holds the path", {path: b"early\n"})
    repo.git("tag", "-a", "v0.3-final-2", "-m", "tag")
    chain.tag_object = repo.git("rev-parse", "refs/tags/v0.3-final-2").strip()
    chain.identity.update(revision=chain.revision, tag_object=chain.tag_object)
    chain.identity["build"]["commit"] = chain.revision
    if line == "side-line-merged-later":
        if present == "matrix":
            repo.commit("Final text", {path: canonical_json(chain.record("matrix"))})
        else:
            repo.commit("Remove", remove=[path])
        repo.git("checkout", "--quiet", "main")
        repo.commit("Main work", {"main.txt": b"main\n"})
        repo.git("merge", "--quiet", "--no-ff", "-m", "Merge release", "release")
    else:
        repo.commit("Remove", remove=[path])
    if not (line == "side-line-merged-later" and present == "matrix"):
        chain.publish("matrix")
    git, record, tag_object, revision = chain.open()
    assert record.entry(revision, path) is not None
    if line == "side-line-merged-later" and present == "matrix":
        # Without the tree check this passes: one first-parent addition, after the tag.
        added = record.introduction(path)
        record.require_before(revision, added, "fixture")
    with pytest.raises(approvals.AuthorityError, match="already present in the tagged tree"):
        approvals.read_authorizations(record, tag_object, revision, "matrix")
    assert unusable(git, record)


# The cases of the earlier single-record reader, through the whole authority read.

PUBLISHED = {
    # change: (fixed error of read_authority, error of the JSON reader that it reports as that)
    "wrong-status": ("prediction.json: unexpected status", None),
    "duplicate-field": ("prediction.json: not canonical JSON", "Duplicate JSON field"),
    "overflowing-number": ("prediction.json: not canonical JSON", "Non-finite JSON number"),
    "byte-order-mark": ("prediction.json: not canonical JSON", "Invalid JSON"),
    "utf-16": ("prediction.json: not canonical JSON", "Invalid JSON"),
    "surrogate-bytes": ("prediction.json: not canonical JSON", "Invalid JSON"),
    "indented": ("prediction.json: not canonical JSON", "JSON bytes are not canonical"),
    "local-time": ("prediction.json: expected UTC as YYYY-MM-DDTHH:MM:SS.ffffff", None),
    "unpublished": ("A published record is absent from main", None),
    "added-at-tag": ("An authorization is already present in the tagged tree", None),
    "added-before-tag": ("An authorization is already present in the tagged tree", None),
    "edited": ("A published record was not added exactly once", None),
    "removed-and-restored": ("A published record was not added exactly once", None),
}


def spy_on_json(monkeypatch):
    """Record what the JSON reader says about each published authorization it is given."""
    seen, real = [], approvals.read_canonical

    def read(raw):
        try:
            return real(raw)
        except ValueError as error:
            seen.append(str(error))
            raise

    monkeypatch.setattr(approvals, "read_canonical", read)
    return seen


def prediction_in_tag(chain, raw, at_tag):
    """Move the tag so that its tree already holds the prediction authorization path."""
    repo, path = chain.repo, approvals.APPROVALS["prediction"][0]
    repo.git("tag", "-d", "v0.3-final-2")
    if at_tag:
        chain.revision = repo.commit("Tag that adds the record", {path: raw})
    else:
        repo.commit("Approve early", {path: raw})
        chain.revision = repo.commit("Tag", {"tagged.txt": b"tagged\n"})
    repo.git("tag", "-a", "v0.3-final-2", "-m", "tag")
    chain.tag_object = repo.git("rev-parse", "refs/tags/v0.3-final-2").strip()
    chain.identity.update(revision=chain.revision, tag_object=chain.tag_object)
    chain.identity["build"]["commit"] = chain.revision


@pytest.mark.parametrize("stage", ("forecast", "freeze"))
@pytest.mark.parametrize("change", PUBLISHED)
def test_published_authorization_is_refused_by_the_authority_read(
    tmp_path, monkeypatch, change, stage
):
    chain = Chain(tmp_path, monkeypatch)
    path = approvals.APPROVALS["prediction"][0]
    message, parser = PUBLISHED[change]
    raw = canonical_json(chain.record("prediction"))
    if change.startswith("added-"):
        prediction_in_tag(chain, raw, change == "added-at-tag")
        raw = canonical_json(chain.record("prediction"))
    record = chain.record("prediction")
    if change == "wrong-status":
        record["status"] = "fit_approved"
    if change == "local-time":
        record["timestamp_utc"] = "2026-12-01T00:00:00.000000+08:00"
    raw = canonical_json(record)
    if change == "duplicate-field":
        raw = raw[:-2] + b',"status":"prediction_approved"}\n'
    if change == "overflowing-number":
        raw = raw[:-2] + b',"extra":[-1e999]}\n'
    if change == "byte-order-mark":
        raw = b"\xef\xbb\xbf" + raw
    if change == "utf-16":
        raw = raw.decode().encode("utf-16")
    if change == "surrogate-bytes":
        raw = raw[:-2] + b',"extra":"\xed\xa0\x80"}\n'
    if change == "indented":
        raw = json.dumps(record, indent=2).encode()
    chain.publish("matrix")
    chain.publish("fit")
    if change == "edited":
        chain.publish("prediction")
        chain.repo.commit("Edit", {path: canonical_json({**record, "timestamp_utc": STAMP[:-7]})})
    elif change == "removed-and-restored":
        chain.publish("prediction")
        chain.repo.commit("Remove", remove=[path])
        chain.repo.commit("Restore", {path: raw})
    elif change not in ("unpublished", "added-at-tag", "added-before-tag"):
        chain.publish("prediction", raw=raw)
    checkout, seen = chain.checkout(), spy_on_json(monkeypatch)
    called = []
    with pytest.raises(approvals.AuthorityError, match=re.escape(message)):
        approvals.read_authority(checkout, stage, lambda *a: called.append(a))
    assert called == []
    assert seen == ([] if parser is None else [parser])


@pytest.mark.parametrize(("written", "reason"), REFUSED_TIMES, ids=TIME_IDS)
@pytest.mark.parametrize("name", ("matrix", "fit", "prediction"))
def test_published_authorization_time_is_checked_by_the_authority_read(
    chain, name, written, reason
):
    names = ["matrix", "fit", "prediction"]
    for earlier in names[: names.index(name)]:
        chain.publish(earlier)
    record = chain.record(name)
    record["timestamp_utc"] = written
    chain.publish(name, record)
    stage = "forecast" if name == "prediction" else name
    path = f"validation/v03-approvals/attempt-2/{name}.json"
    with pytest.raises(approvals.AuthorityError, match="^" + re.escape(f"{path}: {reason}") + "$"):
        approvals.read_authority(chain.at_tag(), stage)


@pytest.mark.parametrize("history", ("added-after", "merged-after", "renamed-into-place"))
@pytest.mark.parametrize("written", (STAMP, "1999-01-01T00:00:00.000000+00:00"))
def test_published_authorization_is_accepted_by_the_authority_read(chain, history, written):
    """Git ancestry orders the records. The written time is a format check only."""
    repo, path = chain.repo, approvals.APPROVALS["prediction"][0]
    chain.publish("matrix")
    chain.publish("fit")
    record = {**chain.record("prediction"), "timestamp_utc": written}
    raw = canonical_json(record)
    if history == "added-after":
        chain.publish("prediction", record)
        added = chain.commits["prediction"]
    if history == "merged-after":
        repo.git("checkout", "--quiet", "-b", "side")
        side = repo.commit("Approve", {path: raw})
        repo.git("checkout", "--quiet", "main")
        repo.commit("Continue main", {"main.txt": b"main\n"})
        repo.git("merge", "--quiet", "--no-ff", "-m", "Merge approval", "side")
        added = repo.git("rev-parse", "HEAD").strip()
        assert added != side
    if history == "renamed-into-place":
        # Accepted since the path-only rule: absent in the first parent, a regular file here.
        repo.commit("Add elsewhere", {"elsewhere.json": raw})
        repo.git("mv", "elsewhere.json", path)
        added = repo.commit("Move into place")
    for stage in ("forecast", "geometry", "freeze"):
        result = approvals.read_authority(chain.checkout(), stage)
        assert result.record == record and result.record["timestamp_utc"] == written
        assert result.authorization == {"path": path, "commit": added, "sha256": digest(raw)}


# The v0.2 tag, read through the same reader and final check.


def legacy_chain(tmp_path, monkeypatch, change=None):
    """The three authorizations and, before them all, a v0.2 release with its annotated tag."""
    chain = Chain(tmp_path, monkeypatch)
    repo = chain.repo
    old = repo.git("rev-list", "--max-parents=0", "HEAD").strip()
    target = old
    if change == "unreachable-commit":
        repo.git("checkout", "--quiet", "--orphan", "elsewhere")
        target = repo.commit("Another history", {"other.txt": b"other\n"})
        repo.git("checkout", "--quiet", "main")
    if change == "lightweight-tag":
        repo.git("tag", "v0.2-final", target)
    elif change != "reference-missing":
        repo.git("tag", "-a", "v0.2-final", "-m", "v0.2", target)
    pinned = {"tag_object": "0" * 40, "revision": target}
    if change != "reference-missing":
        pinned["tag_object"] = repo.git("rev-parse", "refs/tags/v0.2-final").strip()
    if change == "tree-tag":
        tree = repo.git("rev-parse", f"{old}^{{tree}}").strip()
        repo.git("tag", "-f", "-a", "v0.2-final", "-m", "tree", tree)
        pinned = {"tag_object": repo.git("rev-parse", "refs/tags/v0.2-final").strip()}
        pinned["revision"] = tree
    if change == "another-tag-object":
        repo.git("tag", "-f", "-a", "v0.2-final", "-m", "made again", target)
    if change == "another-commit":
        pinned["revision"] = chain.revision
    if change == "moved-to-another-commit":
        repo.git("tag", "-f", "-a", "v0.2-final", "-m", "moved", chain.revision)
        pinned["tag_object"] = repo.git("rev-parse", "refs/tags/v0.2-final").strip()
    monkeypatch.setattr(approvals, "LEGACY_TAG", pinned)
    for name in ("matrix", "fit", "prediction"):
        chain.publish(name)
    return chain, old


def test_legacy_tag_is_read_through_the_same_reader_and_final_check(tmp_path, monkeypatch):
    chain, old = legacy_chain(tmp_path, monkeypatch)
    events, started = [], faulty_batch(monkeypatch, "quiet-diagnostics")
    real = approvals._StrictGit.finish
    monkeypatch.setattr(
        approvals._StrictGit, "finish", lambda git: (events.append("finish"), real(git))[1]
    )

    def reader(history, tag_object, revision):
        events.append("reader")
        legacy = history.legacy_tag()
        assert not hasattr(history, "git") and legacy == history.legacy_tag()
        return legacy, history.blob(legacy[1], "README.md"), history.reaches(revision, legacy[1])

    result = approvals.read_authority(chain.checkout(), "forecast", reader)
    assert events == ["reader", "finish"] and started == ["quiet-diagnostics"]
    tag_object = chain.repo.git("rev-parse", "refs/tags/v0.2-final").strip()
    assert result.extra == ((tag_object, old), b"start\n", True) and tag_object != old
    assert chain.repo.git("cat-file", "-t", tag_object).strip() == "tag"


LEGACY_REFUSED = {
    "reference-missing": "A Git command failed",
    "lightweight-tag": "The v0.2 tag is not the pinned annotated tag",
    "another-tag-object": "The v0.2 tag is not the pinned annotated tag",
    "tree-tag": "The tag does not name a commit",
    "another-commit": "The v0.2 tag does not name the pinned commit",
    "moved-to-another-commit": "The v0.2 tag does not name the pinned commit",
    "unreachable-commit": "The v0.2 commit is absent from pinned main history",
}


@pytest.mark.parametrize("change", LEGACY_REFUSED)
def test_legacy_tag_that_is_not_the_pinned_one_is_refused(tmp_path, monkeypatch, change):
    chain, old = legacy_chain(tmp_path, monkeypatch, change)
    kept = []

    def reader(history, tag_object, revision):
        kept.append(history)
        return history.legacy_tag()

    message = "^" + re.escape(LEGACY_REFUSED[change]) + "$"
    with pytest.raises(approvals.AuthorityError, match=message):
        approvals.read_authority(chain.checkout(), "forecast", reader)
    assert unusable(kept[0]._git, kept[0])
    with pytest.raises(approvals.AuthorityError, match=FAILED):
        kept[0].legacy_tag()
    # The refusal itself fails the reader, also without the function that wraps it.
    git, record, _, _ = chain.open()
    with pytest.raises(approvals.AuthorityError, match=message):
        record.legacy_tag()
    assert git._state == "failed" and unusable(git, record)


def test_legacy_tag_answers_nothing_after_the_reader_ended(tmp_path, monkeypatch):
    chain, _ = legacy_chain(tmp_path, monkeypatch)
    kept = []
    approvals.read_authority(chain.checkout(), "forecast", lambda history, *a: kept.append(history))
    with pytest.raises(approvals.AuthorityError, match="finished"):
        kept[0].legacy_tag()


# Freeze reads the authorizations again. It has no stage of its own.


def test_freeze_reads_the_three_authorizations_through_the_same_final_check(chain, monkeypatch):
    raws = {name: chain.publish(name) for name in ("matrix", "fit", "prediction")}
    checkout = chain.checkout()
    events = []
    real = approvals._StrictGit.finish
    monkeypatch.setattr(
        approvals._StrictGit, "finish", lambda git: (events.append("finish"), real(git))[1]
    )

    def reader(history, tag_object, revision):
        events.append("reader")
        return history.blob(revision, "release.txt")

    result = approvals.read_authority(checkout, "freeze", reader)
    assert events == ["reader", "finish"] and result.extra == b"release\n"
    assert result.deployment_sha256 is None
    assert result.record == chain.record("prediction")
    assert result.record["deployments"] == {"forecast": SHA, "geometry": "4" * 64}
    assert list(result.authorizations) == ["matrix", "fit", "prediction"]
    assert result.authorization == {
        "path": approvals.APPROVALS["prediction"][0],
        "commit": chain.commits["prediction"],
        "sha256": digest(raws["prediction"]),
    }
    assert result.expectation == TOOLCHAIN and result.identity == chain.identity
    assert (result.tag_object, result.revision) == (chain.tag_object, chain.revision)
    # HEAD and status are observations. The freeze entry applies its own registered rule.
    assert result.pin == result.head == chain.commits["prediction"] and result.status == b""
    forecast = approvals.read_authority(checkout, "forecast")
    for field in ("pin", "tag_object", "revision", "identity", "authorizations", "expectation"):
        assert getattr(result, field) == getattr(forecast, field)
    assert "freeze" not in approvals.STAGES and "freeze" not in approvals.STAGE_OUTPUTS
    assert "freeze" not in approvals.STAGE_APPROVAL and "freeze" not in approvals.INPUT_ROLES
    assert list(approvals.AUTHORITY_READERS) == [*approvals.STAGES, "freeze"]


@pytest.mark.parametrize(
    "change",
    (
        "prediction-authorization-missing",
        "expectation-edited",
        "expectation-of-the-fit-stages",
        "git-pin-wrong",
        "expectation-not-bound",
        "main-not-fetched",
        "batch-ends-badly",
        "checkout-replaced-by-reader",
        "reader-fails",
    ),
)
def test_freeze_authority_is_not_returned_when_any_check_fails(chain, monkeypatch, change):
    for name in ("matrix", "fit"):
        chain.publish(name)
    record = chain.record("prediction")
    if change == "expectation-not-bound":
        record["toolchain_expectation_sha256"] = digest(EXPECTATION)
    if change != "prediction-authorization-missing":
        chain.publish("prediction", record)
    checkout = chain.checkout()
    expectation = chain.repo.clone / approvals.TOOLCHAIN_EXPECTATION
    reader, error, message = None, approvals.AuthorityError, "."
    if change == "prediction-authorization-missing":
        message = "absent from main"
    if change == "expectation-edited":
        expectation.write_bytes(TOOLCHAIN.replace(b"fixture", b"another"))
        message = "approved bytes"
    if change == "expectation-of-the-fit-stages":
        expectation.write_bytes(EXPECTATION)
        message = "approved bytes"
    if change == "git-pin-wrong":
        wrong = {"git": {"executable": "/usr/bin/git", "sha256": SHA}, "tools": "fixture"}
        expectation.write_bytes(canonical_json(wrong))
        message = "differs from the pinned executable"
    if change == "expectation-not-bound":
        message = "published release or tagged pins"
    if change == "main-not-fetched":
        chain.repo.commit("Upstream moved", {"moved.txt": b"moved\n"})
        message = "Fetch origin"
    if change == "batch-ends-badly":
        faulty_batch(monkeypatch, "status")
        message = "Git command failed"
    if change == "checkout-replaced-by-reader":
        reader, message = (lambda *a: replace_checkout(chain.repo)), "changed after it was admitted"
    if change == "reader-fails":
        reader, error, message = (lambda *a: 1 // 0), ZeroDivisionError, "division"
    readers = []
    real = approvals._StrictGit.__init__
    monkeypatch.setattr(
        approvals._StrictGit, "__init__", lambda git, *a: (readers.append(git), real(git, *a))[1]
    )
    with pytest.raises(error, match=message):
        approvals.read_authority(checkout, "freeze", reader)
    assert len(readers) == 1
    if change != "git-pin-wrong":
        assert unusable(readers[0])


def test_freeze_with_an_authorization_inside_the_tag_is_refused(tmp_path, monkeypatch):
    chain = Chain(tmp_path, monkeypatch)
    path = approvals.APPROVALS["prediction"][0]
    chain.repo.git("tag", "-d", "v0.3-final-2")
    chain.revision = chain.repo.commit("Release that holds the path", {path: b"early\n"})
    chain.repo.git("tag", "-a", "v0.3-final-2", "-m", "tag")
    chain.repo.commit("Remove", remove=[path])
    with pytest.raises(approvals.AuthorityError, match="already present in the tagged tree"):
        approvals.read_authority(chain.checkout(), "freeze")


def test_freeze_has_no_marker_index_evidence_or_deployment(deployed, public_root):
    write, checkout, identities, base = deployed
    root, directory = public_root
    private = approvals.open_root(identities["evidence"], "private_evidence")
    path, sha, record = write("forecast")
    named = base / "private" / "v03-freeze-deployment.json"
    raw = canonical_json({**record, "stage": "freeze"})
    named.write_bytes(raw)
    before = sorted(os.listdir(directory)), sorted(os.listdir(identities["evidence"]["path"]))
    reference = {"path": f".v03-freeze-{SHA}.started.json", "sha256": SHA}
    prediction = authorization("forecast")
    refused = (
        lambda: approvals.load_deployment(str(named), "freeze", digest(raw), checkout),
        lambda: approvals.load_deployment(path, "freeze", sha, checkout),
        lambda: approvals.stage_deployment_sha256("freeze", {"deployments": {"freeze": SHA}}),
        lambda: approvals.reserve_marker(root, "freeze", IDENTITY, SHA, prediction),
        lambda: approvals.publish_index(root, "freeze", reference, sums(root, "freeze")),
        lambda: approvals.read_run(root, "freeze"),
        lambda: approvals.write_private_evidence(private, "freeze", "v03-freeze.json", b"{}\n"),
        lambda: approvals.write_private_evidence(private, None, "v03-freeze.json", b"{}\n"),
        lambda: approvals.marker_name("freeze", SHA),
        lambda: approvals.index_name("freeze"),
        lambda: approvals.output_names("freeze"),
    )
    for call in refused:
        with pytest.raises(approvals.AuthorityError, match="unknown stage"):
            call()
    assert before == (
        sorted(os.listdir(directory)),
        sorted(os.listdir(identities["evidence"]["path"])),
    )
    # The deployments freeze may load are the two that the prediction record binds.
    assert approvals.load_deployment(path, "forecast", sha, checkout) == record
    for unknown in ("prediction", "Freeze", "freeze ", "", None, ["freeze"]):
        with pytest.raises(approvals.AuthorityError, match="Unknown stage"):
            approvals.read_authority(checkout, unknown)
    private.close()


# The process loop: one thread, the whole process group, the first error.


CHILD = """
import os, signal, sys
mode, alive, lifeline = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
out, err = sys.stdout.buffer, sys.stderr.buffer
answer = b"1" * 40 + b"\\n"


def hold():
    # Stay until killed, or until the test process is gone and its end of this pipe with it.
    os.read(lifeline, 1)
    os._exit(0)


def descendant(keep_output, leave=False):
    # Holds the liveness pipe, and the output unless told otherwise, until it is killed.
    ready, started = os.pipe()
    if os.fork() == 0:
        os.close(ready)
        if leave:
            # A session of its own: no longer in the process group of the command.
            os.setsid()
            os.write(alive, b"%d\\n" % os.getpid())
        if not keep_output:
            os.close(1)
            os.close(2)
        os.close(started)
        hold()
    # Go on only when the descendant has done all of that: its end of this pipe is closed.
    os.close(started)
    os.read(ready, 1)
    os.close(ready)


if mode == "descendant-and-diagnostics":
    descendant(True)
    err.write(b"x" * (64 * 1024 + 1))
    err.flush()
    hold()
if mode == "descendant-and-output":
    descendant(True)
    out.write(b"x" * (2 * 64 * 1024 * 1024 // 2 + 70000))
    out.flush()
    hold()
if mode == "departed-descendant-and-diagnostics":
    descendant(True, leave=True)
    err.write(b"x" * (64 * 1024 + 1))
    err.flush()
    hold()
if mode == "descendant-without-output":
    descendant(False)
    out.write(answer)
if mode == "end-of-output-before-exit":
    out.write(answer)
    out.flush()
    os.close(1)
    os.close(2)
    sum(range(2_000_000))
if mode == "exit-with-output-waiting":
    out.write(answer * 1500)
    err.write(b"d" * 60000)
if mode == "both-streams":
    for _ in range(64):
        out.write(answer * 400)
        out.flush()
        err.write(b"d" * 1000)
        err.flush()
if mode == "status":
    out.write(answer)
    out.flush()
    os._exit(7)
if mode == "killed":
    out.write(answer)
    out.flush()
    os.kill(os.getpid(), signal.SIGKILL)
if mode == "silent":
    pass
if mode == "batch-exits-unread":
    os._exit(0)
if mode == "batch-floods":
    out.write(b"x" * 300000)
    out.flush()
    hold()
if mode.startswith("batch-answers"):
    content = b"fixture\\n"
    while line := sys.stdin.buffer.readline():
        out.write(line.strip() + b" blob %d\\n" % len(content) + content + b"\\n")
        if mode == "batch-answers-with-more":
            out.write(b"x")
        out.flush()
    if mode == "batch-answers-then-descendant":
        descendant(True)
    if mode == "batch-answers-then-output":
        out.write(b"x")
        out.flush()
        hold()
    if mode == "batch-answers-then-output-and-departed-descendant":
        descendant(True, leave=True)
        out.write(b"x")
        out.flush()
        hold()
    if mode == "batch-answers-then-diagnostics-descendant":
        descendant(True)
        err.write(b"x" * (64 * 1024 + 1))
        err.flush()
        hold()
"""


WATCH = 30


class Children:
    """Replace one Git command with a controlled child and prove what became of its group."""

    def __init__(self, monkeypatch, mode, command=("rev-parse", "HEAD")):
        self.reader, self.writer = os.pipe()
        # Only this process holds the other end: every controlled process ends when it goes.
        self.lifeline, self.keeper = os.pipe()
        self.started = []
        # A call that does not come back is let go after a fixed time, so that the test
        # fails on what it then finds instead of waiting for ever.
        self.expired = False
        self.watch = threading.Timer(WATCH, self.expire)
        self.watch.daemon = True
        self.watch.start()
        real = approvals.subprocess.Popen

        def launch(arguments, **options):
            if tuple(arguments[-len(command) :]) != command:
                return real(arguments, **options)
            numbers = [str(self.writer), str(self.lifeline)]
            arguments = [sys.executable, "-I", "-S", "-B", "-c", CHILD, mode, *numbers]
            passed = (self.writer, self.lifeline)
            self.started.append(real(arguments, pass_fds=passed, **options))
            return self.started[-1]

        monkeypatch.setattr(approvals.subprocess, "Popen", launch)

    def expire(self):
        """Let every controlled process go: by its lifeline, and its group by the handle."""
        self.expired = True
        os.close(self.keeper)
        self.keeper = None
        for process in self.started:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def departed(self):
        """ID of the descendant that left the group, checked against its command line."""
        ready, _, _ = select.select([self.reader], [], [], 60)
        assert ready
        pid = int(os.read(self.reader, 32))
        assert b"Holds the liveness pipe" in Path(f"/proc/{pid}/cmdline").read_bytes()
        return pid

    def group_is_gone(self):
        """Whether every process that held the liveness pipe has ended. Bounded when not."""
        if self.writer is not None:
            os.close(self.writer)
            self.writer = None
        ready, _, _ = select.select([self.reader], [], [], 60)
        return bool(ready) and os.read(self.reader, 1) == b""

    def close(self):
        self.watch.cancel()
        self.watch.join()
        for process in self.started:
            # A process group ID is not given to a new process while the group has members,
            # so this reaches only what this command started, also after the child was reaped.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if process.returncode is None:
                process.wait()
        for descriptor in (self.reader, self.writer, self.lifeline, self.keeper):
            if descriptor is not None:
                os.close(descriptor)
        self.reader = self.writer = self.lifeline = self.keeper = None


@pytest.fixture
def children(monkeypatch):
    made = []

    def make(mode, command=("rev-parse", "HEAD")):
        made.append(Children(monkeypatch, mode, command))
        return made[-1]

    yield make
    for group in made:
        group.close()
    assert not any(group.expired for group in made), "a call had to be let go by the test"


@pytest.mark.parametrize(
    ("mode", "message"),
    (
        ("descendant-and-diagnostics", "exceeded its output limit"),
        ("status", "A Git command failed"),
        ("killed", "A Git command failed"),
        ("silent", "unexpected identifier"),
    ),
)
def test_failed_command_stops_its_whole_group_and_never_waits_for_a_pipe(
    cloned, children, mode, message
):
    git = strict(cloned)
    group = children(mode)
    before = descriptors()
    with pytest.raises(approvals.AuthorityError, match=message):
        git.head()
    # The direct child is reaped and nothing that held its pipes is left.
    assert group.started[0].returncode is not None
    assert group.group_is_gone()
    assert git._command is None and git._unreaped == [] and git._cleanup_notes == []
    assert unusable(git)
    assert descriptors() == before - 2 - 1


@pytest.mark.parametrize(
    "mode",
    (
        "descendant-without-output",
        "end-of-output-before-exit",
        "exit-with-output-waiting",
        "both-streams",
    ),
)
def test_healthy_command_ends_in_any_order_of_exit_and_end_of_output(cloned, children, mode):
    git = strict(cloned)
    before = descriptors()
    for _ in range(12):
        group = children(mode)
        if mode in ("exit-with-output-waiting", "both-streams"):
            expected = (b"1" * 40 + b"\n") * (1500 if mode == "exit-with-output-waiting" else 25600)
            assert git._run("rev-parse", "HEAD") == expected
        else:
            assert git.head() == "1" * 40
        assert group.started[0].returncode == 0 and git._command is None
        if mode == "descendant-without-output":
            # The descendant gave up the pipes, so it is no part of this command. End it here.
            assert not select.select([group.reader], [], [], 0)[0]
            os.killpg(group.started[0].pid, signal.SIGKILL)
        assert group.group_is_gone()
        group.close()
    assert descriptors() == before
    git.finish()


def test_descendant_that_left_the_group_is_not_waited_for_and_is_not_ours_to_stop(cloned, children):
    git = strict(cloned)
    group = children("departed-descendant-and-diagnostics")
    with pytest.raises(approvals.AuthorityError, match="exceeded its output limit"):
        git.head()
    # The call came back although the descendant still holds both pipes of the command.
    assert group.started[0].returncode == -signal.SIGKILL and unusable(git)
    pid = group.departed()
    assert not select.select([group.reader], [], [], 0)[0]
    os.kill(pid, signal.SIGKILL)
    assert group.group_is_gone()


def test_output_over_the_limit_stops_a_command_that_others_keep_open(cloned, children, monkeypatch):
    git = strict(cloned)
    monkeypatch.setattr(approvals, "STDOUT_LIMIT", 64 * 1024 * 1024)
    group = children("descendant-and-output")
    with pytest.raises(approvals.AuthorityError, match="exceeded its output limit"):
        git.head()
    assert group.group_is_gone() and unusable(git)


BATCH_COMMAND = ("cat-file", "--batch")
FIXTURE_BLOB = hashlib.sha1(b"blob 8\0fixture\n", usedforsecurity=False).hexdigest()


@pytest.mark.parametrize(
    ("mode", "moment", "message"),
    (
        ("batch-exits-unread", "object", "missing or truncated|could not be read"),
        ("batch-floods", "object", "missing or truncated"),
        ("batch-answers-then-diagnostics-descendant", "finish", "exceeded its output limit"),
    ),
)
def test_failed_batch_reader_stops_its_whole_group_and_never_waits_for_a_pipe(
    cloned, children, mode, moment, message
):
    git = strict(cloned)
    group = children(mode, BATCH_COMMAND)
    if moment == "object":
        with pytest.raises(approvals.AuthorityError, match=message):
            git.object(FIXTURE_BLOB)
    else:
        for _ in range(3):
            assert git.object(FIXTURE_BLOB) == ("blob", b"fixture\n")
        with pytest.raises(approvals.AuthorityError, match=message):
            git.finish()
    assert group.started[0].returncode is not None and group.group_is_gone()
    assert git._batch is None and git._unreaped == [] and git._cleanup_notes == []
    assert unusable(git)


UNASKED = "^A Git batch reader wrote output that was not asked for$"


@pytest.mark.parametrize(
    "mode",
    (
        "batch-answers-then-output",
        "batch-answers-then-output-and-departed-descendant",
        "batch-answers-with-more",
    ),
)
def test_first_byte_that_a_batch_reader_was_not_asked_for_fails_at_once(cloned, children, mode):
    """After the input is closed nothing may come. The reader does not wait for the end."""
    git = strict(cloned)
    group = children(mode, BATCH_COMMAND)
    assert git.object(FIXTURE_BLOB) == ("blob", b"fixture\n")
    process = group.started[0]
    with pytest.raises(approvals.AuthorityError, match=UNASKED):
        git.finish()
    # The call came back while the output was still open: the child was holding it, and in
    # one case a descendant outside the process group still is.
    assert process.returncode == -signal.SIGKILL and unusable(git)
    if "departed" in mode:
        pid = group.departed()
        assert not select.select([group.reader], [], [], 0)[0]
        os.kill(pid, signal.SIGKILL)
    assert group.group_is_gone()


def test_controlled_batch_reader_that_ends_cleanly_is_accepted(cloned, children):
    for _ in range(12):
        git = strict(cloned)
        group = children("batch-answers", BATCH_COMMAND)
        for _ in range(5):
            assert git.object(FIXTURE_BLOB) == ("blob", b"fixture\n")
        git.finish()
        assert group.started[0].returncode == 0 and group.group_is_gone()
        group.close()


def fast_history(repository, commits, blob_size):
    """Add many commits and one large file to the upstream quickly, with real Git."""
    stream = [b"blob\nmark :1\ndata %d\n" % blob_size + b"\x5a" * blob_size + b"\n"]
    stream.append(b"reset refs/heads/main\n")
    parent = repository.git("rev-parse", "HEAD").strip().encode()
    for number in range(commits):
        stream.append(
            b"commit refs/heads/main\n"
            b"committer Fixture <fixture@example.invalid> %d +0000\n"
            % (1700000000 + number)
            + b"data 6\nfast\n\n"
            + (b"from %s\n" % parent if number == 0 else b"")
            + b"M 100644 :1 large.bin\n"
            + b"M 100644 inline counter.txt\ndata %d\n%d\n" % (len(str(number)), number)
        )
    subprocess.run(
        ["git", "fast-import", "--quiet", "--force"],
        cwd=repository.upstream,
        env=GIT_ENVIRONMENT,
        input=b"".join(stream),
        check=True,
    )
    repository.git("reset", "--quiet", "--hard", "refs/heads/main")


def test_real_git_with_large_output_is_read_completely_every_time(repository, monkeypatch):
    # Just over what must be shown: output of more than two pipes, a file of several reads.
    commits, size = 3300, 256 * 1024
    fast_history(repository, commits, size)
    monkeypatch.setattr(approvals, "GIT_CONFIG", repository.make_clone())
    expected = repository.git("rev-list", "--first-parent", "main").encode()
    assert len(expected) == 41 * (commits + 1) > 2 * 65536
    before = descriptors()
    for _ in range(6):
        git = strict(repository)
        pin = git.pin_published_main()
        for _ in range(3):
            assert "\n".join(git.first_parent(pin)).encode() + b"\n" == expected
        record = git.history()
        assert len(record.chain) == len(record._commits) == commits + 1
        for _ in range(3):
            assert record.blob(pin, "large.bin") == b"\x5a" * size
        assert record.blob(pin, "counter.txt") == str(commits - 1).encode()
        git.finish()
    assert descriptors() == before


LARGE = """
import hashlib, os, sys
before = list(sys.path)
sys.path.append(sys.argv[1])
from validation import v03_approvals as approvals
checkout, expectation = sys.argv[2], open(sys.argv[3], "rb").read()
approvals.GIT_CONFIG = open(checkout + "/.git/config", "rb").read()
seen = hashlib.sha256()
for _ in range(4):
    git = approvals._StrictGit(checkout, expectation)
    pin = git.pin_published_main()
    for _ in range(2):
        seen.update("".join(git.first_parent(pin)).encode())
    record = git.history()
    for _ in range(2):
        seen.update(record.blob(pin, "large.bin"))
    seen.update(str(len(record.chain)).encode())
    git.finish()
print(sys.version_info[:2], hasattr(os, "pidfd_open"), seen.hexdigest())
"""


@pytest.mark.parametrize(
    "interpreter", (sys.executable, "/usr/bin/python3"), ids=("project", "system")
)
def test_real_git_is_read_by_a_standard_library_program_in_each_interpreter(
    repository, tmp_path, interpreter
):
    """The project's interpreter and the system's, which differ in what os offers."""
    if not Path(interpreter).exists():
        pytest.skip("This interpreter is not installed")
    commits, size = 3300, 256 * 1024
    fast_history(repository, commits, size)
    repository.make_clone()
    chain = repository.git("rev-list", "--first-parent", "main").replace("\n", "").encode()
    expected = hashlib.sha256()
    for _ in range(4):
        expected.update(chain * 2 + b"\x5a" * size * 2 + str(commits + 1).encode())
    entry, pins = tmp_path / "large.py", tmp_path / "expectation.json"
    entry.write_text(LARGE)
    pins.write_bytes(EXPECTATION)
    root = str(Path(approvals.__file__).resolve().parents[1])
    arguments = [interpreter, "-I", "-S", "-B", str(entry), root, str(repository.clone), str(pins)]
    output = subprocess.check_output(arguments, env={"PATH": "/usr/bin"}).decode().split(") ")
    assert output[1].split()[1] == expected.hexdigest()


# A read failure must end the call. Checked from outside, so that a call that never ends
# fails this test within a fixed time instead of holding the whole run.

WRITER = """
import os, select, sys
lifeline = int(sys.argv[1])
os.set_blocking(2, False)
# Write diagnostics for as long as anyone lets it, and leave when the test lets go.
while not select.select([lifeline], [2], [])[0]:
    try:
        os.write(2, b"d" * 4096)
    except BlockingIOError:
        pass
    except OSError:
        break
"""
WORKER = """
import os, sys, types
root, checkout, pins, change = sys.argv[1:5]
ready, result, lifeline = (int(value) for value in sys.argv[5:8])
sys.path.append(root)
path = root + "/validation/v03_approvals.py"
source = open(path).read()
CHANGES = {
    "read-error-taken-for-the-end": (
        "        except BlockingIOError:\\n"
        "            # Nothing to read at this moment. This is not the end of the pipe.\\n"
        "            return\\n"
        "        if not chunk:",
        "        except OSError:\\n            chunk = b''\\n        if not chunk:",
    ),
    "loop-errors-ignored": (
        "            raise AuthorityError(\\"A Git process could not be read\\") from None\\n",
        "            pass\\n",
    ),
}
if change != "unchanged":
    old, new = CHANGES[change]
    assert source.count(old) == 1, change
    source = source.replace(old, new)
approvals = types.ModuleType("validation.v03_approvals")
approvals.__file__ = path
sys.modules["validation.v03_approvals"] = approvals
exec(compile(source, path, "exec"), approvals.__dict__)
approvals.GIT_CONFIG = open(checkout + "/.git/config", "rb").read()
git = approvals._StrictGit(checkout, open(pins, "rb").read())
start, started, read, told = approvals.subprocess.Popen, [], os.read, []


def launch(arguments, **options):
    if tuple(arguments[-2:]) != ("rev-parse", "HEAD"):
        return start(arguments, **options)
    writer = [sys.executable, "-I", "-S", "-B", "-c", sys.argv[8], str(lifeline)]
    started.append(start(writer, pass_fds=(lifeline,), **options))
    return started[-1]


def failing(descriptor, size):
    if started and not started[0].stderr.closed and descriptor == started[0].stderr.fileno():
        if not told:
            # The handshake: the failure under test is happening now.
            told.append(os.write(ready, b"1"))
        raise OSError(5, "fixture")
    return read(descriptor, size)


approvals.subprocess.Popen = launch
os.read = failing
try:
    git.head()
    outcome = "returned"
except approvals.AuthorityError as error:
    outcome = "refused: " + str(error)
os.write(result, outcome.encode())
"""
LIMIT = 6


def watched_read_failure(tmp_path, repository, change):
    """Run one read failure in a process of its own. Return its outcome, or None in time."""
    entry, pins = tmp_path / "worker.py", tmp_path / "expectation.json"
    entry.write_text(WORKER)
    pins.write_bytes(EXPECTATION)
    root = str(Path(approvals.__file__).resolve().parents[1])
    ready, told = os.pipe()
    result, answer = os.pipe()
    lifeline, keeper = os.pipe()
    numbers = [str(told), str(answer), str(lifeline)]
    arguments = [sys.executable, "-I", "-S", "-B", str(entry), root, str(repository.clone)]
    arguments += [str(pins), change, *numbers, WRITER]
    worker = subprocess.Popen(
        arguments, pass_fds=(told, answer, lifeline), env={"PATH": "/usr/bin"}
    )
    for descriptor in (told, answer, lifeline):
        os.close(descriptor)
    try:
        # First the handshake, then a short and fixed time for the outcome.
        assert select.select([ready], [], [], 60)[0] and os.read(ready, 1) == b"1"
        if not select.select([result], [], [], LIMIT)[0]:
            return None
        return os.read(result, 4096).decode()
    finally:
        # The writer and anything else of the worker ends with this pipe. Then the worker,
        # by the handle that started it.
        os.close(keeper)
        try:
            worker.wait(60)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()
        os.close(ready)
        os.close(result)


@pytest.mark.parametrize(
    ("change", "outcome"),
    (
        ("unchanged", "refused: A Git process could not be read"),
        # The two changes that would let a failed read pass: the call then never ends,
        # and this same check reports that within its fixed time.
        ("read-error-taken-for-the-end", None),
        ("loop-errors-ignored", None),
    ),
)
def test_read_failure_ends_the_call_and_the_check_itself_is_bounded(
    cloned, tmp_path, change, outcome
):
    before = descriptors()
    assert watched_read_failure(tmp_path, cloned, change) == outcome
    assert descriptors() == before


def failing_read(monkeypatch, group, stream, after=0):
    """Make reads of one pipe of the controlled child fail once ``after`` reads succeeded."""
    real, count = os.read, [0]

    def read(descriptor, size):
        for process in group.started:
            target = getattr(process, stream)
            if not target.closed and descriptor == target.fileno():
                count[0] += 1
                if count[0] > after:
                    raise OSError(errno.EIO, "fixture")
        return real(descriptor, size)

    monkeypatch.setattr(approvals.os, "read", read)
    return count


@pytest.mark.parametrize("stream", ("stdout", "stderr"))
def test_read_error_is_a_failure_and_never_the_end_of_output(cloned, children, monkeypatch, stream):
    git = strict(cloned)
    group = children("both-streams")
    with monkeypatch.context() as patch:
        count = failing_read(patch, group, stream, after=2)
        with pytest.raises(approvals.AuthorityError, match="A Git process could not be read"):
            git.head()
    assert count[0] == 3 and group.started[0].returncode is not None
    assert group.group_is_gone() and unusable(git)


@pytest.mark.parametrize(
    ("stream", "moment"),
    # Git writes no diagnostics while it answers, so that pipe is first read at the end.
    (("stdout", "object"), ("stdout", "finish"), ("stderr", "finish")),
)
def test_batch_read_error_is_a_failure_at_any_moment(cloned, monkeypatch, stream, moment):
    git = strict(cloned)
    main = git.pin_published_main()
    assert git.object(main)[0] == "commit"
    process = git._batch.process
    real = os.read

    def read(descriptor, size):
        target = getattr(process, stream)
        if not target.closed and descriptor == target.fileno():
            raise OSError(errno.EIO, "fixture")
        return real(descriptor, size)

    monkeypatch.setattr(approvals.os, "read", read)
    with pytest.raises(approvals.AuthorityError, match="A Git process could not be read"):
        git.finish() if moment == "finish" else git.object(main)
    assert process.returncode is not None and unusable(git)


class Signals:
    """Stand in for the two signal calls: record every call, and send only when told to."""

    def __init__(self, monkeypatch, group=None, child=None):
        self.calls, self.real = [], (os.killpg, os.kill)
        self.answers = {"killpg": group, "kill": child}
        monkeypatch.setattr(approvals.os, "killpg", lambda *a: self.call("killpg", 0, a))
        monkeypatch.setattr(approvals.os, "kill", lambda *a: self.call("kill", 1, a))

    def call(self, name, position, arguments):
        self.calls.append((name, *arguments))
        answer = self.answers[name]
        if answer is None:
            return self.real[position](*arguments)
        raise answer


def failing_batch(cloned):
    """A reader with a live batch process, and a call on it that fails on the object ID."""
    git = strict(cloned)
    main = git.pin_published_main()
    git.object(main)
    return git, git._batch, lambda: git.object("0" * 40)


FIRST = "A Git object is missing or truncated"


def stop_for_the_test(job):
    """End a process that the reader was made unable to end, with its own handle."""
    if job.process.returncode is None:
        job.process.kill()
        job.process.wait()
    job.release()


class FailingClose:
    """A pipe whose close releases it and then reports an error, as a real close can."""

    def __init__(self, stream, error):
        self.stream, self.error, self.attempts = stream, error, 0

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def close(self):
        self.attempts += 1
        self.stream.close()
        raise self.error


def fail_closing(patch, git, job, position, error):
    """Make one close position of a reader with a live batch process fail. Return a counter."""
    if position in ("stdin", "stdout", "stderr"):
        proxy = FailingClose(getattr(job.process, position), error)
        patch.setattr(job.process, position, proxy)
        return lambda: proxy.attempts
    attempts = []
    if position == "selector":
        real = job._selector.close
        patch.setattr(job._selector, "close", lambda: (attempts.append(1), real(), throw(error)))
        return lambda: len(attempts)
    target = git._held[0 if position == "checkout-descriptor" else 1]
    real_close = os.close

    def close(descriptor):
        real_close(descriptor)
        if descriptor == target:
            attempts.append(1)
            raise error

    patch.setattr(approvals.os, "close", close)
    return lambda: len(attempts)


def throw(error):
    raise error


def everything_released(git, job, held):
    """Every pipe was closed, the child was reaped and both held descriptors are gone."""
    streams = (job.process.stdin, job.process.stdout, job.process.stderr)
    assert all(getattr(stream, "stream", stream).closed for stream in streams)
    assert job._selector is None and job.process.returncode is not None
    for descriptor in held:
        with pytest.raises(OSError, match="Bad file descriptor"):
            os.fstat(descriptor)
    return git._held is None and git._command is None and git._batch is None


CLOSE_POSITIONS = (
    "selector",
    "stdin",
    "stdout",
    "stderr",
    "checkout-descriptor",
    "git-descriptor",
)


@pytest.mark.parametrize(
    "failing",
    ("group-signal", "both-signals", "ownership-check", "wait", *CLOSE_POSITIONS, "several"),
)
def test_cleanup_errors_never_replace_the_first_error_or_drop_the_process(
    cloned, children, monkeypatch, failing
):
    git, job, fail = failing_batch(cloned)
    first = FIRST
    if failing == "both-signals":
        # No signal will arrive here, so the child must not end by itself when its input
        # is closed: a controlled one that stays until the test lets it go.
        git.abandon()
        git = strict(cloned)
        children("batch-answers-then-output", BATCH_COMMAND)
        assert git.object(FIXTURE_BLOB) == ("blob", b"fixture\n")
        job, fail = git._batch, lambda: git.object("HEAD")
        first = "Expected a 40-character lowercase object ID"
    pid, held = job.process.pid, tuple(git._held)
    refused = PermissionError(errno.EPERM, "fixture")
    broken = OSError(errno.EIO, "fixture")
    counters = []
    with monkeypatch.context() as patch:
        signals = Signals(
            patch,
            group=refused if failing in ("group-signal", "both-signals", "several") else None,
            child=refused if failing == "both-signals" else None,
        )
        if failing == "ownership-check":
            patch.setattr(approvals.os, "waitid", lambda *a: throw(OSError(22, "x")))
        if failing == "wait":
            patch.setattr(job.process, "wait", lambda: throw(OSError(5, "x")))
        for position in CLOSE_POSITIONS if failing == "several" else (failing,):
            if position in CLOSE_POSITIONS and position != "git-descriptor" or failing == position:
                if position in CLOSE_POSITIONS:
                    counters.append(fail_closing(patch, git, job, position, broken))
        with pytest.raises(approvals.AuthorityError, match="^" + first + "$") as caught:
            fail()
    error = caught.value
    assert error is git._failure and error.__cause__ is None and git._state == "failed"
    # The traceback of the first error still ends where it was raised.
    assert caught.traceback[-1].name in ("line", "take", "object")
    kinds = [type(note) for note in git._cleanup_notes]
    # Each failing close was attempted exactly once, and never again later.
    assert [count() for count in counters] == [1] * len(counters)
    if failing == "group-signal":
        # The group could not be signalled. Ownership was checked again before the child was.
        assert signals.calls == [("killpg", pid, signal.SIGKILL), ("kill", pid, signal.SIGKILL)]
        assert kinds == [PermissionError] and git._unreaped == []
        assert job.process.returncode == -signal.SIGKILL
    if failing == "both-signals":
        # No signal arrived, so the child is asked once without blocking and is kept.
        assert [call[0] for call in signals.calls] == ["killpg", "kill"]
        assert kinds == [PermissionError, PermissionError]
        assert git._unreaped == [job] and not job.confirmed
        assert git._unconfirmed == ["batch process"]
    if failing == "ownership-check":
        # Not known to be ours any more: no signal and no wait by its old ID.
        assert signals.calls == [] and kinds == [OSError]
        assert git._unreaped == [job] and job.process.returncode is None
        assert git._unconfirmed == ["batch process"]
    if failing == "wait":
        assert signals.calls == [("killpg", pid, signal.SIGKILL)] and kinds == [OSError]
        assert git._unreaped == [job] and not job.confirmed
    if failing in CLOSE_POSITIONS:
        # One failed close. Every other resource was still released and the child reaped.
        assert kinds == [OSError] and git._unreaped == [] and job.confirmed
        assert everything_released(git, job, held)
        # What could not be confirmed as closed is named, and is not closed a second time.
        named = {"checkout-descriptor": [held[0]], "git-descriptor": [held[1]]}
        assert git._unconfirmed == named.get(failing, [f"batch {failing}"])
    if failing == "several":
        assert kinds == [PermissionError] + [OSError] * 5 and job.confirmed
        assert everything_released(git, job, held)
        named = ["batch selector", "batch stdin", "batch stdout", "batch stderr", held[0]]
        assert git._unconfirmed == named
    assert git._held is None
    before = list(git._cleanup_notes)
    with pytest.raises(approvals.AuthorityError, match=FAILED):
        git.head()
    git.abandon()
    assert git._cleanup_notes == before and git._failure is error
    assert [count() for count in counters] == [1] * len(counters)
    stop_for_the_test(job)


@pytest.mark.parametrize("state", ("running", "ended-unreaped", "reaped-by-other-code"))
def test_signal_is_sent_only_to_a_child_that_is_known_to_be_unreaped(
    cloned, children, monkeypatch, state
):
    git = strict(cloned)
    group = children("batch-answers", BATCH_COMMAND)
    assert git.object(FIXTURE_BLOB) == ("blob", b"fixture\n")
    job, process = git._batch, group.started[0]
    pid = process.pid
    if state != "running":
        process.stdin.close()
        # Blocks until the child has ended, and leaves it unreaped.
        assert os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT).si_pid == pid
    if state == "reaped-by-other-code":
        assert os.waitpid(pid, 0)[0] == pid
    assert process.returncode is None
    with monkeypatch.context() as patch:
        signals = Signals(patch)
        with pytest.raises(approvals.AuthorityError, match="Expected a 40-character"):
            git.object("HEAD")
    if state == "reaped-by-other-code":
        # Its ID may belong to anything now. Nothing was signalled and nothing waited for.
        assert signals.calls == [] and git._unreaped == [job] and process.returncode is None
        assert [type(note) for note in git._cleanup_notes] == [ChildProcessError]
        job.release()
    else:
        assert signals.calls == [("killpg", pid, signal.SIGKILL)]
        assert git._unreaped == [] and git._cleanup_notes == []
        assert process.returncode == (-signal.SIGKILL if state == "running" else 0)
    assert unusable(git)


class Answer:
    """What waitid may answer, with only the fields that are given."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


OWNERSHIP = {
    # name: (answer for the child with the given ID, whether it may be signalled)
    "running": (lambda pid: None, True),
    "exited": (lambda pid: Answer(si_pid=pid, si_code=os.CLD_EXITED), True),
    "killed": (lambda pid: Answer(si_pid=pid, si_code=os.CLD_KILLED), True),
    "dumped": (lambda pid: Answer(si_pid=pid, si_code=os.CLD_DUMPED), True),
    "stopped": (lambda pid: Answer(si_pid=pid, si_code=os.CLD_STOPPED), False),
    "continued": (lambda pid: Answer(si_pid=pid, si_code=os.CLD_CONTINUED), False),
    "trapped": (lambda pid: Answer(si_pid=pid, si_code=os.CLD_TRAPPED), False),
    "unknown-code": (lambda pid: Answer(si_pid=pid, si_code=99), False),
    "another-process": (lambda pid: Answer(si_pid=pid + 1, si_code=os.CLD_EXITED), False),
    "no-process": (lambda pid: Answer(si_pid=0, si_code=os.CLD_EXITED), False),
    "no-code": (lambda pid: Answer(si_pid=pid), False),
    "no-process-field": (lambda pid: Answer(si_code=os.CLD_EXITED), False),
    "no-fields": (lambda pid: Answer(), False),
    "another-type": (lambda pid: (pid, os.CLD_EXITED), False),
    "no-child": (lambda pid: throw(ChildProcessError(errno.ECHILD, "fixture")), False),
    "error": (lambda pid: throw(OSError(errno.EINVAL, "fixture")), False),
}
# The three codes that mean an ended child, written out.
assert (os.CLD_EXITED, os.CLD_KILLED, os.CLD_DUMPED) == (1, 2, 3)


@pytest.mark.parametrize("name", OWNERSHIP)
def test_only_an_exact_answer_about_the_child_allows_a_signal(cloned, monkeypatch, name):
    answer, allowed = OWNERSHIP[name]
    git, job, fail = failing_batch(cloned)
    pid, asked = job.process.pid, []

    def waitid(kind, target, flags):
        asked.append((kind, target, flags))
        return answer(target)

    with monkeypatch.context() as patch:
        # Both signal calls are refused, so that the fallback is reached and asks again.
        signals = Signals(patch, group=PermissionError(1, "x"), child=PermissionError(1, "x"))
        patch.setattr(approvals.os, "waitid", waitid)
        patch.setattr(job.process, "wait", lambda: None)
        with pytest.raises(approvals.AuthorityError, match="^" + FIRST + "$"):
            fail()
    flags = os.WEXITED | os.WNOWAIT | os.WNOHANG
    if allowed:
        # Asked right before each of the two signals, about this child and without reaping.
        assert asked == [(os.P_PID, pid, flags)] * (2 if name == "running" else 1)
        expected = [("killpg", pid, signal.SIGKILL)]
        if name == "running":
            expected.append(("kill", pid, signal.SIGKILL))
        assert signals.calls == expected
    else:
        # Asked once. Nothing was signalled and the child is kept as unconfirmed.
        assert asked == [(os.P_PID, pid, flags)] and signals.calls == []
        assert git._unreaped == [job] and not job.confirmed
        assert type(git._cleanup_notes[0]) in (ChildProcessError, OSError, TypeError)
    assert git._state == "failed" and git._held is None
    stop_for_the_test(job)


def test_reaped_process_is_never_signalled_again(cloned, monkeypatch):
    git = strict(cloned)
    main = git.pin_published_main()
    git.object(main)
    git.finish()
    signals = Signals(monkeypatch)
    for _ in range(3):
        git.abandon()
    with pytest.raises(approvals.AuthorityError, match="finished"):
        git.head()
    assert signals.calls == [] and git._state == "finished"


@pytest.mark.parametrize("kind", (KeyboardInterrupt, SystemExit))
@pytest.mark.parametrize("step", ("group-signal", "wait", *CLOSE_POSITIONS))
@pytest.mark.parametrize("entry", ("reader", "authority"))
def test_interruption_during_cleanup_is_raised_with_the_first_error_as_its_cause(
    chain, monkeypatch, kind, step, entry
):
    """Through the reader itself and through the public entry, whose callback fails first."""
    for name in ("matrix", "fit", "prediction"):
        chain.publish(name)
    checkout, interruption, seen = chain.checkout(), kind("fixture"), {}
    first = approvals.AuthorityError(FIRST) if entry == "reader" else ValueError("callback")

    def arrange(patch, git):
        job = git._batch
        seen.update(git=git, job=job, pid=job.process.pid, held=tuple(git._held))
        seen["signals"] = Signals(patch, group=interruption if step == "group-signal" else None)
        if step == "wait":
            real = job.process.wait
            patch.setattr(job.process, "wait", lambda: (real(), throw(interruption)))
        if step in CLOSE_POSITIONS:
            seen["count"] = fail_closing(patch, git, job, step, interruption)

    with monkeypatch.context() as patch:
        if entry == "reader":
            git, job, fail = failing_batch(chain.repo)
            arrange(patch, git)
            with pytest.raises(kind) as caught:
                fail()
            assert str(caught.value.__cause__) == FIRST
        else:

            def reader(history, tag_object, revision):
                arrange(patch, history._git)
                raise first

            with pytest.raises(kind) as caught:
                approvals.read_authority(checkout, "forecast", reader)
            assert caught.value.__cause__ is first
    git, job = seen["git"], seen["job"]
    assert caught.value is interruption
    assert caught.value.__cause__ is git._failure and git._failure.__traceback__ is not None
    assert git._cleanup_notes == [interruption] and git._state == "failed"
    # The rest of the cleanup still ran: the child is ended and reaped, everything is closed.
    expected = [("killpg", seen["pid"], signal.SIGKILL)]
    if step == "group-signal":
        expected.append(("kill", seen["pid"], signal.SIGKILL))
    assert seen["signals"].calls == expected
    assert job.process.returncode == -signal.SIGKILL and git._unreaped == []
    assert everything_released(git, job, seen["held"])
    assert seen.get("count", lambda: 1)() == 1
    assert unusable(git)


@pytest.mark.parametrize(
    "cleanup", ("clean", "ordinary-error", "interruption", "two-interruptions")
)
@pytest.mark.parametrize("first", (ValueError("callback"), KeyboardInterrupt("callback")))
def test_callback_failure_is_the_first_error_of_the_public_entry(
    chain, monkeypatch, first, cleanup
):
    for name in ("matrix", "fit", "prediction"):
        chain.publish(name)
    checkout, seen = chain.checkout(), {}
    one, two = SystemExit("one"), KeyboardInterrupt("two")

    def reader(history, tag_object, revision):
        git = history._git
        seen.update(git=git, job=git._batch, held=tuple(git._held))
        if cleanup == "ordinary-error":
            fail_closing(patch, git, git._batch, "stdout", OSError(errno.EIO, "fixture"))
        if cleanup in ("interruption", "two-interruptions"):
            fail_closing(patch, git, git._batch, "stdin", one)
        if cleanup == "two-interruptions":
            fail_closing(patch, git, git._batch, "git-descriptor", two)
        raise first

    with monkeypatch.context() as patch:
        with pytest.raises(BaseException) as caught:
            approvals.read_authority(checkout, "freeze", reader)
    git = seen["git"]
    assert git._failure is first and git._state == "failed"
    if cleanup in ("clean", "ordinary-error") or isinstance(first, KeyboardInterrupt):
        # The first error itself, also when it is an interruption and another one followed.
        assert caught.value is first and first.__cause__ is None
    else:
        assert caught.value is one and one.__cause__ is first
    notes = {"clean": [], "ordinary-error": [OSError], "interruption": [SystemExit]}
    notes["two-interruptions"] = [SystemExit, KeyboardInterrupt]
    assert [type(note) for note in git._cleanup_notes] == notes[cleanup]
    assert everything_released(git, seen["job"], seen["held"]) and unusable(git)


def test_several_interruptions_during_cleanup_raise_the_first_of_them(cloned, monkeypatch):
    git, job, fail = failing_batch(cloned)
    one, two = KeyboardInterrupt("one"), SystemExit("two")
    with monkeypatch.context() as patch:
        Signals(patch, group=one)
        fail_closing(patch, git, job, "stderr", two)
        with pytest.raises(KeyboardInterrupt) as caught:
            fail()
    assert caught.value is one and str(caught.value.__cause__) == FIRST
    assert git._cleanup_notes == [one, two] and job.process.returncode == -signal.SIGKILL
    assert unusable(git)


@pytest.mark.parametrize("kind", (KeyboardInterrupt, SystemExit))
@pytest.mark.parametrize("cleanup", ("clean", "ordinary-error", "another-interruption"))
def test_first_error_that_is_an_interruption_is_raised_as_it_is(
    cloned, children, monkeypatch, kind, cleanup
):
    git = strict(cloned)
    group = children("descendant-and-diagnostics")
    first, real = kind("first"), os.read

    def interrupted(descriptor, size):
        if group.started and descriptor == group.started[0].stderr.fileno():
            raise first
        return real(descriptor, size)

    with monkeypatch.context() as patch:
        patch.setattr(approvals.os, "read", interrupted)
        if cleanup != "clean":
            later = OSError(5, "x") if cleanup == "ordinary-error" else KeyboardInterrupt("later")
            patch.setattr(approvals.os, "killpg", lambda *a: (_ for _ in ()).throw(later))
        with pytest.raises(kind) as caught:
            git.head()
    assert caught.value is first and first.__cause__ is None and git._failure is first
    assert group.started[0].returncode == -signal.SIGKILL
    if cleanup == "clean":
        assert group.group_is_gone()
    else:
        # The group signal was made to fail, so the descendant is left for the test to end.
        assert not select.select([group.reader], [], [], 0)[0]
        group.close()
    assert unusable(git)


@pytest.mark.parametrize("kind", (KeyboardInterrupt, SystemExit))
@pytest.mark.parametrize("started", (False, True))
def test_interruption_before_the_start_returns_leaves_no_process_reference(
    cloned, monkeypatch, kind, started
):
    """A stated limit: such a child cannot be stopped by the reader. The test ends it."""
    git, before = strict(cloned), descriptors()
    real, made, release = approvals.subprocess.Popen, [], os.pipe()

    def interrupted(arguments, **options):
        if started:
            # A real child that waits for the end of the test's own pipe.
            waiting = [sys.executable, "-I", "-S", "-B", "-c", "import os; os.read(0, 1)"]
            made.append(real(waiting, stdin=release[0], start_new_session=True))
        made.append(arguments)
        raise kind("fixture")

    with monkeypatch.context() as patch:
        patch.setattr(approvals.subprocess, "Popen", interrupted)
        with pytest.raises(kind, match="fixture") as caught:
            git.head()
    assert caught.value.__cause__ is None and git._failure is caught.value
    # One attempt, no retry. The reader holds nothing of that child and released the rest.
    assert len(made) == (2 if started else 1)
    assert git._command is None and git._unreaped == [] and git._held is None
    # The reader has no process to stop, and stopping nothing met no error.
    assert git._cleanup_notes == [] and git._unconfirmed == []
    assert unusable(git)
    if started:
        assert made[0].returncode is None
        os.close(release[1])
        assert made[0].wait() == 0
        os.close(release[0])
    else:
        os.close(release[0])
        os.close(release[1])
    assert descriptors() == before - 2


@pytest.mark.parametrize("handling", ("handler", "ignored"))
def test_git_starts_only_with_the_default_child_signal_handling(cloned, monkeypatch, handling):
    git = strict(cloned)
    launched = []
    monkeypatch.setattr(approvals.subprocess, "Popen", lambda *a, **k: launched.append(a))
    installed = signal.SIG_IGN if handling == "ignored" else (lambda number, frame: None)
    signal.signal(signal.SIGCHLD, installed)
    try:
        with pytest.raises(approvals.AuthorityError, match="default child signal handling"):
            git.head()
        # Nothing was started, and the handling was neither changed nor restored for the caller.
        assert launched == [] and signal.getsignal(signal.SIGCHLD) is installed
    finally:
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    assert unusable(git)


@pytest.mark.parametrize("call", ("select", "write", "register"))
def test_selector_and_write_errors_are_failures(cloned, children, monkeypatch, call):
    git = strict(cloned)
    group = children("batch-answers", BATCH_COMMAND)
    assert git.object(FIXTURE_BLOB) == ("blob", b"fixture\n")
    job = git._batch
    broken = OSError(errno.EIO, "fixture")
    with monkeypatch.context() as patch:
        if call == "select":
            patch.setattr(job._selector, "select", lambda: (_ for _ in ()).throw(broken))
        if call == "register":
            patch.setattr(job._selector, "register", lambda *a: (_ for _ in ()).throw(broken))
        if call == "write":
            patch.setattr(approvals.os, "write", lambda *a: (_ for _ in ()).throw(broken))
        with pytest.raises(approvals.AuthorityError, match="A Git process could not be read"):
            git.object(FIXTURE_BLOB)
    assert group.started[0].returncode == -signal.SIGKILL and group.group_is_gone()
    assert unusable(git)


def test_pipe_with_nothing_to_read_yet_is_not_taken_for_its_end(cloned, monkeypatch):
    git = strict(cloned)
    main = git.pin_published_main()
    real, blocked = os.read, []

    def not_yet(descriptor, size):
        # Every first attempt on a pipe reports that nothing is there at this moment.
        jobs = [job for job in (git._command, git._batch) if job is not None]
        pipe = any(descriptor in job._pipes.values() for job in jobs)
        if pipe and len(blocked) < 6 and descriptor not in blocked[-1:]:
            blocked.append(descriptor)
            raise BlockingIOError(errno.EAGAIN, "fixture")
        return real(descriptor, size)

    monkeypatch.setattr(approvals.os, "read", not_yet)
    assert git.head() == main and git.object(main)[0] == "commit"
    git.finish()
    assert len(blocked) == 6


@pytest.mark.parametrize("position", ("wait", *CLOSE_POSITIONS))
@pytest.mark.parametrize("error", (OSError(errno.EIO, "fixture"), KeyboardInterrupt("fixture")))
def test_cleanup_that_fails_without_an_earlier_error_fails_the_operation(
    cloned, monkeypatch, position, error
):
    """The clean end of a batch reader: one close or the wait fails, the rest still happens."""
    git = strict(cloned)
    main = git.pin_published_main()
    git.object(main)
    job, held = git._batch, tuple(git._held)
    with monkeypatch.context() as patch:
        if position == "wait":
            real = job.process.wait
            patch.setattr(job.process, "wait", lambda: (real(), throw(error)))
            count = None
        else:
            count = fail_closing(patch, git, job, position, error)
        if position == "stdin":
            # Closing the input is the step that asks Git to end. Its failure is that step's.
            expected = "A Git process could not be closed"
        elif position.endswith("-descriptor"):
            expected = "The checkout could not be closed"
        else:
            expected = "A Git process could not be closed"
        if isinstance(error, KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt) as caught:
                git.finish()
            assert caught.value is error
        else:
            with pytest.raises(approvals.AuthorityError, match="^" + expected + "$"):
                git.finish()
    assert git._state == "failed" and count is None or count() == 1
    assert everything_released(git, job, held) and unusable(git)


@pytest.mark.parametrize("kind", (KeyboardInterrupt, SystemExit))
@pytest.mark.parametrize("later", ("selector", "stdin", "stdout", "stderr", "git-descriptor"))
def test_interruption_at_a_clean_end_carries_the_ordinary_error_that_came_before(
    cloned, monkeypatch, kind, later
):
    """A clean end: the wait fails first, then a release is interrupted. Nothing is lost."""
    git = strict(cloned)
    main = git.pin_published_main()
    git.object(main)
    job, held = git._batch, tuple(git._held)
    earlier, interruption = RuntimeError("wait"), kind("fixture")
    with monkeypatch.context() as patch:
        real = job.process.wait
        patch.setattr(job.process, "wait", lambda: (real(), throw(earlier)))
        count = fail_closing(patch, git, job, later, interruption)
        if later == "stdin":
            # The input is closed before the wait, so here the interruption comes first.
            with pytest.raises(kind) as caught:
                git.finish()
            assert caught.value is interruption and interruption.__cause__ is None
        else:
            with pytest.raises(kind) as caught:
                git.finish()
            assert caught.value is interruption and interruption.__cause__ is earlier
    if later != "stdin":
        assert git._cleanup_notes[:2] == [earlier, interruption]
        assert git._unconfirmed[0] == "batch process"
        # The reader failed because of the wait, although the interruption is what is raised.
        assert git._failure is earlier
    else:
        assert git._failure is interruption
    assert count() == 1 and git._state == "failed"
    assert everything_released(git, job, held) and unusable(git)


@pytest.mark.parametrize("position", ("wait", "selector", "stdin", "stdout", "stderr"))
def test_clean_end_names_every_resource_that_it_could_not_confirm(cloned, monkeypatch, position):
    git = strict(cloned)
    main = git.pin_published_main()
    git.object(main)
    job, held = git._batch, tuple(git._held)
    broken = OSError(errno.EIO, "fixture")
    with monkeypatch.context() as patch:
        if position == "wait":
            real = job.process.wait
            patch.setattr(job.process, "wait", lambda: (real(), throw(broken)))
        else:
            fail_closing(patch, git, job, position, broken)
        with pytest.raises(approvals.AuthorityError, match="^A Git process could not be closed$"):
            git.finish()
    named = "batch process" if position == "wait" else f"batch {position}"
    assert git._unconfirmed == [named] and git._cleanup_notes == [broken]
    assert everything_released(git, job, held) and unusable(git)


class Batch:
    """Stand in for the selector of a batch reader: report the given pipes together, in order."""

    def __init__(self, job, order):
        self.job, self.order, self.real = job, order, job._selector

    def __getattr__(self, name):
        return getattr(self.real, name)

    def select(self):
        ready = self.real.select()
        keys = {key.data: key for key, _ in ready}
        if not {"output", "diagnostics"} <= set(self.real.get_map() and self.job._pipes):
            return ready
        both = {key.data: key for key in self.real.get_map().values()}
        return [(both[name], 1) for name in self.order if name in both] or list(keys.items())


@pytest.mark.parametrize(
    ("order", "message"),
    (
        (("output", "diagnostics"), "^A Git batch reader wrote output that was not asked for$"),
        (("diagnostics", "output"), "^A Git process could not be read$"),
    ),
)
def test_only_the_first_handled_event_of_a_batch_decides_the_error(
    cloned, children, monkeypatch, order, message
):
    """Output that was not asked for and a failing diagnostics pipe are ready together."""
    git = strict(cloned)
    group = children("batch-answers-then-output", BATCH_COMMAND)
    assert git.object(FIXTURE_BLOB) == ("blob", b"fixture\n")
    job, process = git._batch, group.started[0]
    real, reads = os.read, []

    def read(descriptor, size):
        if descriptor == process.stderr.fileno():
            reads.append("diagnostics")
            raise OSError(errno.EIO, "fixture")
        if descriptor == process.stdout.fileno():
            reads.append("output")
        return real(descriptor, size)

    with monkeypatch.context() as patch:
        # Close the input first, wait until the unasked byte is there, then report both pipes.
        real_close = job.close_input

        def close_input():
            real_close()
            assert select.select([process.stdout], [], [], 60)[0]
            job._selector = Batch(job, order)
            patch.setattr(approvals.os, "read", read)

        patch.setattr(job, "close_input", close_input)
        with pytest.raises(approvals.AuthorityError, match=message):
            git.finish()
    # Whatever was ready with it, nothing after the first failure was handled.
    assert reads == [order[0]]
    assert process.returncode == -signal.SIGKILL and group.group_is_gone() and unusable(git)


# The started process is owned before anything after its start can fail.

AFTER_START = {
    # name: (what is made to fail, at which of its calls)
    "selector": ("selector", 1),
    "first-pipe-mode": ("set_blocking", 1),
    "first-pipe-registration": ("register", 1),
    "second-pipe-mode": ("set_blocking", 2),
    "second-pipe-registration": ("register", 2),
    "first-wait-for-events": ("select", 1),
    "first-read": ("read", 1),
}
BATCH_ONLY = {
    "input-mode": ("set_blocking", 3),
    "input-registration": ("register", 3),
    "first-write": ("write", 1),
}


def fail_after_start(patch, step, error, started):
    """Let the start return, then make one step after it raise. Record the real processes."""
    target, position = step
    real_start, count = approvals.subprocess.Popen, [0]

    def start(arguments, **options):
        started.append(real_start(arguments, **options))
        return started[-1]

    def nth(real):
        def call(*arguments, **options):
            count[0] += 1
            if started and count[0] == position:
                raise error
            return real(*arguments, **options)

        return call

    patch.setattr(approvals.subprocess, "Popen", start)
    real_selector = approvals.selectors.DefaultSelector
    if target == "selector":
        patch.setattr(approvals.selectors, "DefaultSelector", nth(real_selector))
    if target in ("register", "select"):

        class Selector(real_selector):
            pass

        setattr(Selector, target, nth(getattr(real_selector, target)))
        patch.setattr(approvals.selectors, "DefaultSelector", Selector)
    if target == "set_blocking":
        patch.setattr(approvals.os, "set_blocking", nth(os.set_blocking))
    if target in ("read", "write"):
        real = getattr(os, target)

        def pipe(descriptor, *rest):
            streams = [x for p in started for x in (p.stdin, p.stdout, p.stderr) if x]
            if any(not x.closed and x.fileno() == descriptor for x in streams):
                raise error
            return real(descriptor, *rest)

        patch.setattr(approvals.os, target, pipe)


def started_process_is_stopped(git, started, error, caught):
    """The one process was started, reaped and closed, and the first error is the one raised."""
    assert len(started) == 1 and caught.value is error and git._failure is error
    process = started[0]
    assert process.returncode is not None
    assert all(
        stream.closed for stream in (process.stdin, process.stdout, process.stderr) if stream
    )
    assert git._unreaped == [] and git._unconfirmed == [] and git._cleanup_notes == []
    return git._command is None and git._batch is None and git._held is None


@pytest.mark.parametrize("name", AFTER_START)
@pytest.mark.parametrize("kind", (MemoryError, RuntimeError, KeyboardInterrupt))
def test_command_that_fails_right_after_its_start_is_still_stopped(cloned, monkeypatch, name, kind):
    git, before, started, error = strict(cloned), descriptors(), [], kind("fixture")
    with monkeypatch.context() as patch:
        fail_after_start(patch, AFTER_START[name], error, started)
        with pytest.raises(kind) as caught:
            git.head()
    assert started_process_is_stopped(git, started, error, caught)
    assert descriptors() == before - 2 and unusable(git)


@pytest.mark.parametrize("name", (*AFTER_START, *BATCH_ONLY))
@pytest.mark.parametrize("kind", (MemoryError, RuntimeError, KeyboardInterrupt))
def test_batch_reader_that_fails_right_after_its_start_is_still_stopped(
    cloned, monkeypatch, name, kind
):
    git = strict(cloned)
    main = git.pin_published_main()
    before, started, error = descriptors(), [], kind("fixture")
    with monkeypatch.context() as patch:
        fail_after_start(patch, {**AFTER_START, **BATCH_ONLY}[name], error, started)
        with pytest.raises(kind) as caught:
            git.object(main)
    assert started_process_is_stopped(git, started, error, caught)
    assert descriptors() == before - 2 and unusable(git)


@pytest.mark.parametrize("call", ("head", "object"))
def test_failure_before_the_start_starts_nothing(cloned, monkeypatch, call):
    git = strict(cloned)
    main = git.pin_published_main()
    started, error = [], MemoryError("fixture")
    with monkeypatch.context() as patch:
        patch.setattr(approvals.subprocess, "Popen", lambda *a, **k: started.append(a))
        patch.setattr(approvals, "bytearray", lambda: throw(error), raising=False)
        with pytest.raises(MemoryError) as caught:
            git.head() if call == "head" else git.object(main)
    assert caught.value is error and started == [] and unusable(git)
    # Nothing was started, so nothing was signalled, waited for or closed in its name.
    assert git._cleanup_notes == [] and git._unconfirmed == [] and git._unreaped == []


def failing_step(patch, label, error):
    """Make one named release of the keeper do its work and then fail."""
    real, seen = approvals.Releases.step, []

    def step(keeper, name, action):
        if name == label and not seen:
            # The first time this part is released. A later step for it has nothing to do.
            seen.append(name)
            return real(keeper, name, lambda: (action(), throw(error)))
        return real(keeper, name, action)

    patch.setattr(approvals.Releases, "step", step)
    return seen


@pytest.mark.parametrize("mode", ("status", "killed"))
@pytest.mark.parametrize("part", ("selector", "stdout", "stderr"))
@pytest.mark.parametrize(
    "error", (OSError(errno.EIO, "x"), KeyboardInterrupt("x"), SystemExit("x"))
)
def test_failed_command_is_the_first_error_before_anything_is_released(
    cloned, children, monkeypatch, mode, part, error
):
    """The status is known first. What closing meets afterwards comes after it."""
    git = strict(cloned)
    group = children(mode)
    with monkeypatch.context() as patch:
        seen = failing_step(patch, f"command {part}", error)
        with pytest.raises((approvals.AuthorityError, KeyboardInterrupt, SystemExit)) as caught:
            git.head()
    first = caught.value if isinstance(error, OSError) else caught.value.__cause__
    assert caught.value is (first if isinstance(error, OSError) else error)
    assert type(first) is approvals.AuthorityError and str(first) == "A Git command failed"
    assert git._failure is first and git._cleanup_notes == [error]
    assert seen == [f"command {part}"] and git._unconfirmed == [f"command {part}"]
    assert group.started[0].returncode == (7 if mode == "status" else -signal.SIGKILL)
    assert group.group_is_gone() and unusable(git)


@pytest.mark.parametrize("part", ("selector", "stdout", "stderr"))
@pytest.mark.parametrize("error", (OSError(errno.EIO, "x"), KeyboardInterrupt("x")))
def test_failed_batch_reader_is_the_first_error_before_anything_is_released(
    chain, monkeypatch, part, error
):
    for name in ("matrix", "fit", "prediction"):
        chain.publish(name)
    faulty_batch(monkeypatch, "status")
    git, record, tag_object, revision = chain.open()
    with monkeypatch.context() as patch:
        seen = failing_step(patch, f"batch {part}", error)
        with pytest.raises((approvals.AuthorityError, KeyboardInterrupt)) as caught:
            git.finish()
    first = caught.value if isinstance(error, OSError) else caught.value.__cause__
    assert str(first) == "A Git command failed" and git._failure is first
    assert seen == [f"batch {part}"] and git._cleanup_notes == [error]
    assert unusable(git, record)


class Recording(list):
    """The keeper's own list, made to fail at one of its appends."""

    failing = None

    def append(self, entry):
        if Recording.failing is not None:
            Recording.failing[0] -= 1
            if Recording.failing[0] == 0:
                raise Recording.failing[1]
        return super().append(entry)


def failing_recording(patch, position, error):
    """Make the given recording of any keeper fail, counted from now on."""
    real = approvals.Releases.__init__

    def setup(keeper, *arguments, **options):
        real(keeper, *arguments, **options)
        keeper._held = Recording(keeper._held)

    patch.setattr(approvals.Releases, "__init__", setup)
    patch.setattr(Recording, "failing", [position, error])


def recordings_of(monkeypatch, call, refusal=None):
    with monkeypatch.context() as patch:
        failing_recording(patch, 0, None)
        if refusal is None:
            call()
        else:
            with pytest.raises(approvals.AuthorityError, match=refusal):
                call()
        return -Recording.failing[0]


@pytest.mark.parametrize("kind", (MemoryError, KeyboardInterrupt))
@pytest.mark.parametrize(
    "site",
    ("admission", "reader", "checkout-file", "root", "root-recheck", "new-root", "archive-entry"),
)
def test_descriptor_is_never_left_without_an_owner_when_its_recording_fails(
    cloned, deployed, monkeypatch, tmp_path, site, kind
):
    """Every place of this module that opens a descriptor, at every recording it makes."""
    _, _, identities, _ = deployed
    checkout = str(cloned.clone)
    (cloned.clone / "validation").mkdir()
    (cloned.clone / "validation/file.json").write_bytes(b"{}\n")
    stdlib = tmp_path / "lib" / "python3.12"
    stdlib.mkdir(parents=True)
    archive = str(tmp_path / "lib" / "python312.zip")
    root = approvals.open_root(identities["public"], "public_output")
    made = []

    def new_root():
        made.append(tmp_path / f"new-root-{len(made)}")
        made[-1].mkdir()
        approvals.provision_root(str(made[-1]), "public_output")

    calls = {
        "admission": lambda: approvals.admit_repository(checkout),
        "reader": lambda: strict(cloned).abandon(),
        "checkout-file": lambda: approvals.read_checkout_file(checkout, "validation/file.json"),
        "root": lambda: approvals.open_root(identities["public"], "public_output").close(),
        "root-recheck": root.recheck,
        "new-root": new_root,
        "archive-entry": lambda: approvals.require_standard_zip(
            [archive, str(stdlib)], str(stdlib)
        ),
    }
    call, before = calls[site], descriptors()
    total = recordings_of(monkeypatch, call)
    assert total >= 1 and descriptors() == before
    for position in range(1, total + 1):
        error = kind("fixture")
        with monkeypatch.context() as patch:
            failing_recording(patch, position, error)
            with pytest.raises(kind) as caught:
                call()
        assert caught.value is error and descriptors() == before
    root.close()


@pytest.mark.parametrize("kind", (MemoryError, KeyboardInterrupt))
def test_root_is_closed_and_forgotten_when_handing_it_over_fails(deployed, monkeypatch, kind):
    _, _, identities, _ = deployed
    before = descriptors()
    root = approvals.open_root(identities["public"], "public_output")
    number, error = root.descriptor, kind("fixture")
    assert descriptors() == before + 1
    with monkeypatch.context() as patch:
        failing_recording(patch, 1, error)
        with pytest.raises(kind) as caught:
            root.close()
    # Closed where the handing over failed, and the root no longer names the number.
    assert caught.value is error and root.descriptor is None and descriptors() == before
    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(number)
    root.close()
    assert descriptors() == before


@pytest.mark.parametrize("name", ("_environment", "_pin", "_pin_attempted", "_state"))
def test_reader_builds_all_it_needs_before_it_holds_a_descriptor(cloned, name):
    """What a new reader sets besides its descriptors: failing there leaves nothing open."""
    order, error = [], RuntimeError("fixture")

    class Reader(approvals._StrictGit):
        failing = None

        def __setattr__(self, attribute, value):
            order.append(attribute)
            if attribute == Reader.failing:
                raise error
            super().__setattr__(attribute, value)

    before = descriptors()
    Reader(str(cloned.clone), EXPECTATION).abandon()
    # The environment and the pin state are in place before the keeper is even made.
    built, keeper = ("_environment", "_pin", "_pin_attempted"), order.index("_releases")
    assert all(order.index(attribute) < keeper for attribute in built)
    # After that, only what is taken into the keeper and checked inside its boundary.
    assert order[keeper + 1 :][:4] == ["_identities", "_config", "_held", "_git_sha256"]
    assert order[keeper + 5] == "_state" and descriptors() == before
    Reader.failing = name
    with pytest.raises(RuntimeError) as caught:
        Reader(str(cloned.clone), EXPECTATION)
    assert caught.value is error and descriptors() == before


class Failing(set):
    """The set of released parts of one process, made to fail when one part is added."""

    def __init__(self, part, error):
        super().__init__()
        self.part, self.error = part, error

    def add(self, item):
        if item == self.part:
            raise self.error
        return super().add(item)


# A command has no input pipe.
PROCESS_ITEMS = [
    (start, item)
    for start in ("command", "batch")
    for item in ("selector", "stdin", "stdout", "stderr", "process")
    if (start, item) != ("command", "stdin")
]


@pytest.mark.parametrize(("start", "item"), PROCESS_ITEMS)
@pytest.mark.parametrize("kind", (MemoryError, KeyboardInterrupt))
def test_every_item_of_a_started_process_is_released_on_its_own(
    cloned, monkeypatch, start, item, kind
):
    """A failure in the bookkeeping of one item, before its close, skips none of the others."""
    git = strict(cloned)
    main = git.pin_published_main()
    first, later, started, jobs = RuntimeError("setup"), kind("bookkeeping"), [], []
    real_init = approvals._Process.__init__

    def init(job, *arguments):
        real_init(job, *arguments)
        jobs.append(job)
        if item == "process":
            job._reaping = (job._reaping[0], lambda: throw(later))
        else:
            job._released = Failing(item, later)

    with monkeypatch.context() as patch:
        patch.setattr(approvals._Process, "__init__", init)
        # The first wait for events fails, so every item exists when the cleanup begins.
        fail_after_start(patch, AFTER_START["first-wait-for-events"], first, started)
        with pytest.raises((RuntimeError, KeyboardInterrupt)) as caught:
            git.head() if start == "command" else git.object(main)
    job, process = jobs[-1], started[-1]
    if kind is KeyboardInterrupt:
        assert caught.value is later and later.__cause__ is first
    else:
        assert caught.value is first
    assert git._failure is first and git._cleanup_notes == [later]
    assert git._unconfirmed == [f"{start} {item}"]
    streams = {"stdin": process.stdin, "stdout": process.stdout, "stderr": process.stderr}
    for name, stream in streams.items():
        if stream is not None:
            # Every pipe but the one whose own step failed was closed.
            assert stream.closed is (name != item)
            stream.close()
    if item == "process":
        # Reaping was not seen: the process is kept and named, not counted as done.
        assert git._unreaped == [job] and not job.confirmed
        assert process.wait() is not None
    else:
        assert git._unreaped == [] and job.confirmed and process.returncode is not None
    if item == "selector":
        job._selector.close()
    assert unusable(git)


def failing_cleanup_close(patch, position, error):
    """Make the given descriptor release of the keeper close it and then fail."""
    real, closed = approvals.Releases.step, []

    def step(keeper, label, action):
        if isinstance(label, int):
            # Still open at this moment: nothing is closed that was closed before.
            os.fstat(label)
            closed.append(label)
            if len(closed) == position:
                return real(keeper, label, lambda: (action(), throw(error)))
        return real(keeper, label, action)

    patch.setattr(approvals.Releases, "step", step)
    return closed


CLOSE_FAILED = "^(The checkout|A file or directory) could not be closed$"


def closes_of(monkeypatch, call, error=None):
    """Descriptors that one call hands back to the keeper, in the order it closes them."""
    with monkeypatch.context() as patch:
        closed = failing_cleanup_close(patch, 0, None)
        if error is None:
            call()
        else:
            with pytest.raises(approvals.AuthorityError, match=error):
                call()
    return len(closed)


def test_admission_closes_every_descriptor_when_one_close_fails(cloned, monkeypatch):
    checkout, before = str(cloned.clone), descriptors()
    broken = OSError(errno.EIO, "fixture")
    total = closes_of(monkeypatch, lambda: approvals.admit_repository(checkout))
    walk = len(checkout.split("/")) - 1
    assert total >= walk + 8
    # Every close of a clean admission: the walk to the checkout, each directory inside
    # .git, and at the end the checkout and .git themselves.
    for position in range(1, total + 1):
        with monkeypatch.context() as patch:
            closed = failing_cleanup_close(patch, position, broken)
            with pytest.raises(approvals.AuthorityError, match=CLOSE_FAILED):
                approvals.admit_repository(checkout)
        # Each descriptor was closed once, and none was left open by the failed close.
        assert len(closed) >= position and descriptors() == before
    # A refused checkout keeps its own error although a close fails on the way out.
    (cloned.clone / ".git/shallow").write_bytes(b"")
    feature = "uses a disallowed feature$"
    refused = closes_of(monkeypatch, lambda: approvals.admit_repository(checkout), feature)
    # The last three closes are made after the refusal: what was open inside .git, then
    # .git and the checkout.
    for position in range(refused - 2, refused + 1):
        with monkeypatch.context() as patch:
            closed = failing_cleanup_close(patch, position, broken)
            with pytest.raises(approvals.AuthorityError, match=feature):
                approvals.admit_repository(checkout)
        assert len(closed) == refused and descriptors() == before
    (cloned.clone / ".git/shallow").unlink()
    # The same in the constructor, whose first error is the Git pin: all it holds is closed.
    wrong = canonical_json({"git": {"executable": "/usr/bin/git", "sha256": SHA}})
    pin = "^The installed Git differs from the pinned executable$"
    last = closes_of(monkeypatch, lambda: approvals._StrictGit(checkout, wrong), pin)
    for position, error in ((last - 1, broken), (last, broken), (last - 1, KeyboardInterrupt("x"))):
        with monkeypatch.context() as patch:
            closed = failing_cleanup_close(patch, position, error)
            with pytest.raises((approvals.AuthorityError, KeyboardInterrupt)) as caught:
                approvals._StrictGit(checkout, wrong)
        assert len(closed) == last and descriptors() == before
        first = caught.value if error is broken else caught.value.__cause__
        assert caught.value is (error if error is not broken else first)
        assert str(first) == "The installed Git differs from the pinned executable"


def test_reader_holds_the_checkout_and_git_directories_until_it_ends(cloned, monkeypatch):
    checkout, before = cloned.clone, descriptors()

    def held(git):
        return [os.path.realpath(f"/proc/self/fd/{descriptor}") for descriptor in git._held]

    git = strict(cloned)
    assert descriptors() == before + 2 and held(git) == [str(checkout), str(checkout / ".git")]
    first = tuple(git._held)
    main = git.pin_published_main()
    git.history().blob(main, "notes.txt")
    # The batch reader adds its three pipes and the selector.
    batch = 4
    assert tuple(git._held) == first and descriptors() == before + 2 + batch
    git.finish()
    assert git._held is None and descriptors() == before
    git.abandon()
    assert descriptors() == before

    closed = []
    real = os.close
    with monkeypatch.context() as patch:
        patch.setattr(approvals.os, "close", lambda fd: (closed.append(fd), real(fd))[1])
        failing = strict(cloned)
        pair = tuple(failing._held)
        closed.clear()
        with pytest.raises(approvals.AuthorityError, match="Only the fixed references"):
            failing.reference("HEAD")
        for _ in range(3):
            failing.abandon()
    assert failing._held is None and [closed.count(fd) for fd in pair] == [1, 1]
    assert descriptors() == before

    wrong = canonical_json({"git": {"executable": "/usr/bin/git", "sha256": SHA}})
    for _ in range(4):
        with pytest.raises(approvals.AuthorityError, match="differs from the pinned executable"):
            approvals._StrictGit(str(checkout), wrong)
    (checkout / ".git/shallow").write_bytes(b"")
    for _ in range(4):
        with pytest.raises(approvals.AuthorityError, match="disallowed feature"):
            strict(cloned)
    assert descriptors() == before


def test_recheck_compares_the_held_directories_and_not_only_recorded_numbers(cloned, monkeypatch):
    git = strict(cloned)
    real = os.fstat
    other = os.stat("/")

    def moved(descriptor):
        return other if descriptor == git._held[1] else real(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(approvals.os, "fstat", moved)
        with pytest.raises(approvals.AuthorityError, match="changed after it was admitted"):
            git.head()
    assert unusable(git)

    git = strict(cloned)
    real_read = approvals.read_regular

    def other_config(directory, name):
        raw, identity = real_read(directory, name)
        return (raw + b"\n" if directory == git._held[1] else raw), identity

    with monkeypatch.context() as patch:
        patch.setattr(approvals, "read_regular", other_config)
        with pytest.raises(approvals.AuthorityError, match="changed after it was admitted"):
            git.head()
    assert unusable(git)


# Registrations are bound before the tag.

BEFORE_TAG = "^Identity: a registration was not merged before the tag$"


@pytest.mark.parametrize("name", ("scope", "execution"))
@pytest.mark.parametrize("history_kind", ("after-the-tag", "tag-on-a-line-without-it", "copied"))
def test_registration_added_on_main_after_or_beside_the_tag_is_refused(
    tmp_path, monkeypatch, name, history_kind
):
    chain = Chain(tmp_path, monkeypatch)
    repo, path = chain.repo, approvals.REGISTRATION_PATHS[name]
    raw = f"registration {name}\n".encode()
    # Take the registration out of history again and build the three shapes without it.
    start = repo.git("rev-list", "--max-parents=0", "HEAD").strip()
    repo.git("tag", "-d", "v0.3-final-2")
    repo.git("reset", "--quiet", "--hard", start)
    repo.commit(
        "Profiles", {path_: f"profile {path_}\n".encode() for path_ in PROFILE_PATHS.values()}
    )
    other = next(key for key in approvals.REGISTRATION_PATHS if key != name)
    other_path = approvals.REGISTRATION_PATHS[other]
    pins = {other: None, name: None}
    commit = repo.commit(f"Register {other}", {other_path: f"registration {other}\n".encode()})
    pins[other] = {
        "commit": commit,
        "path": other_path,
        "sha256": digest(f"registration {other}\n".encode()),
    }
    if history_kind == "after-the-tag":
        chain.revision = repo.commit("Release", chain.bound)
        repo.git("tag", "-a", "v0.3-final-2", "-m", "tag")
        added = repo.commit(f"Register {name} late", {path: raw})
    elif history_kind == "tag-on-a-line-without-it":
        repo.git("checkout", "--quiet", "-b", "release")
        chain.revision = repo.commit("Release", chain.bound)
        repo.git("tag", "-a", "v0.3-final-2", "-m", "tag")
        repo.git("checkout", "--quiet", "main")
        added = repo.commit(f"Register {name}", {path: raw})
        repo.git("merge", "--quiet", "--no-ff", "-m", "Merge release", "release")
    else:
        # The tagged line carries the same bytes at the path, added there on its own.
        repo.git("checkout", "--quiet", "-b", "release")
        chain.revision = repo.commit("Release with a copy", {**chain.bound, path: raw})
        repo.git("tag", "-a", "v0.3-final-2", "-m", "tag")
        repo.git("checkout", "--quiet", "main")
        added = repo.commit(f"Register {name}", {path: raw})
        repo.git("merge", "--quiet", "--no-ff", "-m", "Merge release", "release")
    pins[name] = {"commit": added, "path": path, "sha256": digest(raw)}
    chain.registrations = pins
    monkeypatch.setattr(approvals, "REGISTRATIONS", pins)
    chain.tag_object = repo.git("rev-parse", "refs/tags/v0.3-final-2").strip()
    chain.identity.update(revision=chain.revision, tag_object=chain.tag_object, registrations=pins)
    chain.identity["build"]["commit"] = chain.revision
    chain.publish("matrix")
    git, record, tag_object, revision = chain.open()
    assert record.introduction(path) == added and not record.reaches(revision, added)
    if history_kind == "copied":
        # The earlier checks alone accept this: the tag holds the pinned bytes at the path.
        assert record.blob(revision, path) == record.blob(added, path) == raw
    with pytest.raises(approvals.AuthorityError, match=BEFORE_TAG):
        approvals.read_authorizations(record, tag_object, revision, "matrix")
    assert unusable(git, record)
    with pytest.raises(approvals.AuthorityError, match=BEFORE_TAG):
        approvals.read_tag(chain.at_tag())


def test_registration_added_in_the_tagged_commit_itself_is_bound_before_the_tag(
    tmp_path, monkeypatch
):
    chain = Chain(tmp_path, monkeypatch)
    repo, path = chain.repo, approvals.REGISTRATION_PATHS["execution"]
    # Move the tag back onto the commit that adds the execution registration.
    added = chain.registrations["execution"]["commit"]
    repo.git("tag", "-d", "v0.3-final-2")
    repo.git("reset", "--quiet", "--hard", added)
    chain.revision = repo.commit("Bound files", chain.bound)
    repo.git("reset", "--quiet", "--soft", added + "~1")
    chain.revision = repo.commit("Register and release", None)
    repo.git("tag", "-a", "v0.3-final-2", "-m", "tag")
    pins = {**chain.registrations, "execution": {**chain.registrations["execution"]}}
    pins["execution"]["commit"] = chain.revision
    chain.registrations = pins
    monkeypatch.setattr(approvals, "REGISTRATIONS", pins)
    chain.tag_object = repo.git("rev-parse", "refs/tags/v0.3-final-2").strip()
    chain.identity.update(revision=chain.revision, tag_object=chain.tag_object, registrations=pins)
    chain.identity["build"]["commit"] = chain.revision
    chain.publish("matrix")
    git, record, tag_object, revision = chain.open()
    assert record.introduction(path) == revision
    assert list(approvals.read_authorizations(record, tag_object, revision, "matrix")) == ["matrix"]
    git.finish()
    assert approvals.read_tag(chain.at_tag()).tag_identity["registrations"] == pins


# The interpreter's archive entry on the import path.

DEFAULT_PATH = """
import os, sys
sys.path.append(sys.argv[1])
default, stdlib = sys.path[:-1], os.path.dirname(os.__file__)
from validation import v03_approvals as approvals
print(repr((default, stdlib, approvals.require_standard_zip(default, stdlib))))
"""


@pytest.mark.parametrize(
    "interpreter", (sys.executable, "/usr/bin/python3"), ids=("project", "system")
)
def test_default_path_of_each_interpreter_starts_with_its_one_archive_entry(tmp_path, interpreter):
    if not Path(interpreter).exists():
        pytest.skip("This interpreter is not installed")
    entry = tmp_path / "entry.py"
    entry.write_text(DEFAULT_PATH)
    root = str(Path(approvals.__file__).resolve().parents[1])
    output = subprocess.check_output([interpreter, "-I", "-S", "-B", str(entry), root])
    default, stdlib, archive = eval(output)
    # Written out: the archive comes first, beside the standard library, then the library.
    assert default[0] == archive == str(Path(stdlib).parent / "python312.zip")
    assert default[1] == stdlib and default[2] == stdlib + "/lib-dynload" and len(default) == 3
    assert not Path(archive).exists()


def test_archive_entry_must_be_the_first_one_and_exactly_the_interpreters(tmp_path):
    base = tmp_path / "prefix"
    stdlib = base / "lib" / "python3.12"
    stdlib.mkdir(parents=True)
    library, dynamic = str(stdlib), str(stdlib / "lib-dynload")
    archive = str(base / "lib" / "python312.zip")
    assert sys.version_info[:2] == (3, 12)
    check = approvals.require_standard_zip
    assert check([archive, library, dynamic], library) == archive
    assert check((archive, library, dynamic, str(tmp_path / "checkout")), library) == archive
    assert check([library, dynamic], library) is None
    assert check([], library) is None
    place = "^Import paths: not the one standard archive entry in first place$"
    for paths in (
        [library, archive, dynamic],
        [library, dynamic, archive],
        [archive, archive, library],
        [archive, library, str(base / "lib" / "other.zip")],
        [str(base / "lib" / "python311.zip"), library],
        [str(base / "lib" / "python3.12.zip"), library],
        [str(base / "lib" / "Python312.zip"), library],
        [str(base / "lib" / "python312.ZIP"), library],
        [str(base / "python312.zip"), library],
        [str(stdlib / "python312.zip"), library],
        [archive + "/inside", library],
        [str(base / "lib" / "other.zip" / "python312.zip"), library],
        [archive + "/", library],
        [str(base / "lib") + "//python312.zip", library],
        [str(base / "lib" / ".." / "lib" / "python312.zip"), library],
        ["python312.zip", library],
        [library, str(tmp_path / "wheel.zip" / "package")],
    ):
        with pytest.raises(approvals.AuthorityError, match=place):
            check(paths, library)
    shape = "^Import paths: expected a list of paths$"
    for paths in (archive, {archive: 1}, [archive, None], [Path(archive), library], None):
        with pytest.raises(approvals.AuthorityError, match=shape):
            check(paths, library)
    written = "^Import paths: the standard library path is not written canonically$"
    for wrong in (library + "/", "lib/python3.12", str(stdlib / ".." / "python3.12"), None):
        with pytest.raises(approvals.AuthorityError, match=written):
            check([archive, library], wrong)
    # Nothing may be there: a file, a directory, a link or a link to nowhere.
    exists = "^Import paths: the standard archive entry exists$"
    present = Path(archive)
    for make in (
        lambda: present.write_bytes(b""),
        lambda: present.mkdir(),
        lambda: present.symlink_to(stdlib),
        lambda: present.symlink_to(base / "absent"),
    ):
        make()
        with pytest.raises(approvals.AuthorityError, match=exists):
            check([archive, library], library)
        present.rmdir() if present.is_dir() and not present.is_symlink() else present.unlink()
    assert check([archive, library], library) == archive


UNCHECKED = "^Import paths: the standard archive entry could not be checked$"
LOOKUP_ERRORS = (errno.EACCES, errno.ENOTDIR, errno.EIO, errno.ELOOP, errno.ENAMETOOLONG)


def archive_layout(tmp_path):
    stdlib = tmp_path / "lib" / "python3.12"
    stdlib.mkdir(parents=True)
    return str(stdlib), tmp_path / "lib" / "python312.zip"


@pytest.mark.parametrize("target", ("entry", "directory"))
@pytest.mark.parametrize("error", (*LOOKUP_ERRORS, errno.ENOENT))
def test_archive_entry_counts_as_absent_only_when_that_is_confirmed(
    tmp_path, monkeypatch, target, error
):
    library, archive = archive_layout(tmp_path)
    before, real_open, real_stat, asked = descriptors(), os.open, os.stat, []

    def opening(path, flags, mode=0o777, *, dir_fd=None):
        asked.append(("open", path, flags, dir_fd))
        if target == "directory":
            raise OSError(error, os.strerror(error))
        return real_open(path, flags, mode, dir_fd=dir_fd)

    def looking(path, *, dir_fd=None, follow_symlinks=True):
        asked.append(("stat", path, os.path.realpath(f"/proc/self/fd/{dir_fd}"), follow_symlinks))
        raise OSError(error, os.strerror(error))

    with monkeypatch.context() as patch:
        patch.setattr(approvals.os, "open", opening)
        patch.setattr(approvals.os, "stat", looking)
        if (target, error) == ("entry", errno.ENOENT):
            # The one answer that means it is not there: of the entry, inside its directory.
            assert approvals.require_standard_zip([str(archive), library], library) == str(archive)
        else:
            with pytest.raises(approvals.AuthorityError, match=UNCHECKED):
                approvals.require_standard_zip([str(archive), library], library)
    # The directory is opened as a directory and without following a link. The name is
    # then looked up inside that descriptor, again without following a link.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    expected = [("open", str(tmp_path / "lib"), flags, None)]
    if target == "entry":
        expected.append(("stat", "python312.zip", str(tmp_path / "lib"), False))
    assert asked == expected and descriptors() == before and real_stat is os.stat


def test_archive_entry_is_looked_up_inside_its_real_directory(tmp_path, monkeypatch):
    library, archive = archive_layout(tmp_path)
    before = descriptors()
    check = approvals.require_standard_zip
    # It exists, although nothing may read it.
    archive.write_bytes(b"PK")
    archive.chmod(0)
    with pytest.raises(approvals.AuthorityError, match="the standard archive entry exists$"):
        check([str(archive), library], library)
    # The directory is moved away after it was opened. The entry is still found in it.
    real, moved = os.stat, tmp_path / "moved"

    def move_then_look(path, *, dir_fd=None, follow_symlinks=True):
        (tmp_path / "lib").rename(moved)
        return real(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    with monkeypatch.context() as patch:
        patch.setattr(approvals.os, "stat", move_then_look)
        with pytest.raises(approvals.AuthorityError, match="the standard archive entry exists$"):
            check([str(archive), library], library)
    moved.rename(tmp_path / "lib")
    archive.unlink()
    assert check([str(archive), library], library) == str(archive)
    # A directory that is reached through a link is not the directory that was named.
    real_lib = tmp_path / "real-lib"
    (tmp_path / "lib").rename(real_lib)
    (tmp_path / "lib").symlink_to(real_lib)
    with pytest.raises(approvals.AuthorityError, match=UNCHECKED):
        check([str(archive), library], library)
    # A link to nowhere in its place: the entry is not found, but not because it is absent.
    (tmp_path / "lib").unlink()
    (tmp_path / "lib").symlink_to(tmp_path / "nowhere")
    with pytest.raises(approvals.AuthorityError, match=UNCHECKED):
        check([str(archive), library], library)
    # Nothing in its place, or a file.
    (tmp_path / "lib").unlink()
    with pytest.raises(approvals.AuthorityError, match=UNCHECKED):
        check([str(archive), library], library)
    (tmp_path / "lib").write_bytes(b"")
    with pytest.raises(approvals.AuthorityError, match=UNCHECKED):
        check([str(archive), library], library)
    assert descriptors() == before


@pytest.mark.parametrize("error", (OSError(errno.EIO, "fixture"), KeyboardInterrupt("fixture")))
def test_archive_check_closes_its_directory_and_reports_a_failed_close(
    tmp_path, monkeypatch, error
):
    library, archive = archive_layout(tmp_path)
    before = descriptors()
    with monkeypatch.context() as patch:
        closed = failing_cleanup_close(patch, 1, error)
        with pytest.raises((approvals.AuthorityError, KeyboardInterrupt)) as caught:
            approvals.require_standard_zip([str(archive), library], library)
    assert len(closed) == 1 and descriptors() == before
    assert caught.value is error or re.search(UNCHECKED, str(caught.value))
    # When the entry exists, that stays the error and is the cause of an interruption.
    archive.write_bytes(b"PK")
    with monkeypatch.context() as patch:
        failing_cleanup_close(patch, 1, error)
        with pytest.raises((approvals.AuthorityError, KeyboardInterrupt)) as caught:
            approvals.require_standard_zip([str(archive), library], library)
    first = caught.value.__cause__ if isinstance(error, KeyboardInterrupt) else caught.value
    assert str(first) == "Import paths: the standard archive entry exists"
    assert descriptors() == before


@pytest.mark.parametrize("failing", (OSError(errno.EIO, "fixture"), KeyboardInterrupt("fixture")))
def test_single_descriptor_helpers_close_once_and_keep_their_own_error(
    cloned, deployed, monkeypatch, tmp_path, failing
):
    _, _, identities, _ = deployed
    checkout, before = str(cloned.clone), descriptors()
    (cloned.clone / "validation").mkdir()
    (cloned.clone / "validation/file.json").write_bytes(b"{}\n")
    new_root = tmp_path / "new-root"
    new_root.mkdir()
    root = approvals.open_root(identities["public"], "public_output")
    calls = (
        # (a call that fails by itself and its error, a call that works, its close error)
        (
            lambda: approvals.read_checkout_file(checkout, "validation/absent.json"),
            "^A required repository file is missing$",
            lambda: approvals.read_checkout_file(checkout, "validation/file.json"),
            "^The checkout could not be closed$",
        ),
        (
            lambda: approvals.provision_root(identities["public"]["path"], "public_output"),
            FileExistsError,
            lambda: approvals.provision_root(str(new_root), "public_output"),
            "^Root identity: the directory could not be closed$",
        ),
        (
            lambda: approvals.open_root(identities["public"], "private_evidence"),
            "^Root identity: unexpected schema, purpose or nonce$",
            None,
            None,
        ),
        (None, None, root.recheck, "^Root identity: the directory could not be closed$"),
    )
    interrupted = isinstance(failing, KeyboardInterrupt)
    for refused, own, accepted, closing in calls:
        if refused is not None:
            kind = own if own is FileExistsError else approvals.AuthorityError
            with monkeypatch.context() as patch:
                closed = failing_cleanup_close(patch, 0, None)
                with pytest.raises(kind):
                    refused()
            last = len(closed)
            with monkeypatch.context() as patch:
                closed = failing_cleanup_close(patch, last, failing)
                with pytest.raises((kind, KeyboardInterrupt)) as caught:
                    refused()
            # Its own error stays, and is the cause of an interruption met while closing.
            first = caught.value.__cause__ if interrupted else caught.value
            assert caught.value is (failing if interrupted else first) and type(first) is kind
            assert own is FileExistsError or re.search(own, str(first))
            assert len(closed) == last
        if accepted is not None:
            if "Root identity" in closing and accepted != root.recheck:
                # A root is provisioned only once, so its closes are counted by hand: one
                # for each step of the walk, the new file, and at last the directory.
                position = len(str(new_root).split("/")) - 1 + 2
            else:
                with monkeypatch.context() as patch:
                    closed = failing_cleanup_close(patch, 0, None)
                    accepted()
                position = len(closed)
            with monkeypatch.context() as patch:
                closed = failing_cleanup_close(patch, position, failing)
                with pytest.raises((approvals.AuthorityError, KeyboardInterrupt)) as caught:
                    accepted()
            if interrupted:
                assert caught.value is failing
            else:
                assert re.search(closing, str(caught.value))
            assert len(closed) >= position
    assert descriptors() == before + 1
    with monkeypatch.context() as patch:
        closed = failing_cleanup_close(patch, 1, failing)
        expected = KeyboardInterrupt if isinstance(failing, KeyboardInterrupt) else None
        with pytest.raises(
            expected or approvals.AuthorityError, match="could not be closed|fixture"
        ):
            root.close()
        # Not tried again: the number may belong to something else by now.
        root.close()
    assert len(closed) == 1 and root.descriptor is None and descriptors() == before


# Deployments and roots.


@pytest.fixture
def deployed(tmp_path):
    checkout = tmp_path / "checkout"
    public = tmp_path / "public"
    evidence = tmp_path / "evidence"
    private = tmp_path / "private"
    for directory in (checkout, public, evidence, private):
        directory.mkdir()
    identities = {
        "public": {
            "path": str(public),
            "root_id_sha256": approvals.provision_root(str(public), "public_output"),
        },
        "evidence": {
            "path": str(evidence),
            "root_id_sha256": approvals.provision_root(str(evidence), "private_evidence"),
        },
    }

    def write(stage="forecast", **changes):
        record = {
            "stage": stage,
            "nonce": "ab" * 16,
            "output_root": identities["public"],
            "checkout": str(checkout),
            "input_roots": {
                role: {"path": str(tmp_path / role)} for role in approvals.INPUT_ROLES[stage]
            },
            approvals.STAGE_PRIVATE_KEY[stage]: {"opaque": True},
        }
        if stage != "geometry":
            record["private_evidence_root"] = identities["evidence"]
        record.update(changes)
        for key in [key for key, value in record.items() if value is None]:
            del record[key]
        path = private / f"v03-{stage}-deployment.json"
        path.unlink(missing_ok=True)
        path.write_bytes(raw := canonical_json(record))
        return str(path), digest(raw), record

    return write, str(checkout), identities, tmp_path


@pytest.mark.parametrize("stage", approvals.STAGES)
def test_deployment_is_read_only_after_its_digest_matches(deployed, stage):
    write, checkout, _, _ = deployed
    path, sha, record = write(stage)
    assert approvals.load_deployment(path, stage, sha, checkout) == record
    with pytest.raises(approvals.AuthorityError, match="authorized digest"):
        approvals.load_deployment(path, stage, SHA, checkout)


@pytest.mark.parametrize(
    "change",
    (
        "stage",
        "nonce-short",
        "nonce-uppercase",
        "extra-key",
        "missing-private-key",
        "evidence-missing",
        "checkout-other",
        "input-role-extra",
        "input-role-missing",
        "input-path-relative",
        "input-extra-field",
        "output-root-noncanonical",
        "output-root-in-checkout",
        "evidence-in-public-root",
        "public-root-in-evidence",
        "git-binding",
        "not-canonical",
    ),
)
def test_deployment_with_an_inexact_shape_is_refused(deployed, change):
    write, checkout, identities, base = deployed
    changes = {}
    if change == "stage":
        changes["stage"] = "geometry"
    if change == "nonce-short":
        changes["nonce"] = "ab"
    if change == "nonce-uppercase":
        changes["nonce"] = "AB" * 16
    if change == "extra-key":
        changes["note"] = "unregistered"
    if change == "missing-private-key":
        changes["toolchain"] = None
    if change == "evidence-missing":
        changes["private_evidence_root"] = None
    if change == "checkout-other":
        changes["checkout"] = str(base / "other")
    if change == "input-role-extra":
        changes["input_roots"] = {"aot": {"path": "/a"}, "labels": {"path": "/b"}}
    if change == "input-role-missing":
        changes["input_roots"] = {}
    if change == "input-path-relative":
        changes["input_roots"] = {"aot": {"path": "aot"}}
    if change == "input-extra-field":
        changes["input_roots"] = {"aot": {"path": "/a", "sha256": SHA}}
    if change == "output-root-noncanonical":
        changes["output_root"] = {
            **identities["public"],
            "path": identities["public"]["path"] + "/",
        }
    if change == "output-root-in-checkout":
        changes["output_root"] = {**identities["public"], "path": checkout + "/out"}
    if change == "evidence-in-public-root":
        changes["private_evidence_root"] = {
            **identities["evidence"],
            "path": identities["public"]["path"] + "/evidence",
        }
    if change == "public-root-in-evidence":
        changes["output_root"] = {
            **identities["public"],
            "path": identities["evidence"]["path"] + "/public",
        }
    if change == "git-binding":
        changes["git"] = {"executable": "/usr/bin/git", "sha256": SHA, "checkout": checkout}
    path, sha, record = write(**changes)
    if change == "not-canonical":
        Path(path).write_bytes(raw := json.dumps(record).encode())
        sha = digest(raw)
    with pytest.raises(approvals.AuthorityError, match="Deployment"):
        approvals.load_deployment(path, "forecast", sha, checkout)


def test_deployment_file_must_be_private_canonical_and_outside_the_roots(deployed):
    write, checkout, identities, base = deployed
    path, sha, record = write()
    raw = Path(path).read_bytes()
    name = Path(path).name
    for target in (Path(checkout) / name, Path(identities["public"]["path"]) / name):
        target.write_bytes(raw)
        with pytest.raises(approvals.AuthorityError, match="outside"):
            approvals.load_deployment(str(target), "forecast", sha, checkout)
    linked = base / "linked"
    linked.mkdir()
    link = linked / name
    link.symlink_to(path)
    for spelling in (str(link), path + "/", path.replace("/private/", "/private//"), name):
        with pytest.raises(approvals.AuthorityError, match="canonical path"):
            approvals.load_deployment(spelling, "forecast", sha, checkout)
    alias = base / "alias"
    alias.symlink_to(base / "private")
    with pytest.raises(approvals.AuthorityError, match="canonical path"):
        approvals.load_deployment(str(alias / Path(path).name), "forecast", sha, checkout)


# The public root and the evidence root stay apart from the checkout, in both directions.

ROOT_INSIDE_CHECKOUT = "^Deployment: private files and outputs must be outside the checkout$"
CHECKOUT_INSIDE_ROOT = "^Deployment: the checkout must be outside the output roots$"
OUTPUT_ROOT_CASES = [
    (stage, root, relation)
    for stage, roots in (
        ("matrix", ("public", "evidence")),
        ("forecast", ("public", "evidence")),
        ("geometry", ("public",)),
    )
    for root in roots
    for relation in ("equal", "inside", "contains", "beside")
]


@pytest.mark.parametrize(("stage", "root", "relation"), OUTPUT_ROOT_CASES)
def test_output_roots_must_be_apart_from_the_checkout(deployed, monkeypatch, stage, root, relation):
    """Decided from the record as written. A root that contains the checkout is refused too."""
    write, _, identities, base = deployed
    # The checkout has a parent of its own, which then contains nothing else.
    checkout = base / "apart" / "checkout" / "root"
    place = {
        "equal": checkout,
        "inside": checkout / "deeper",
        "contains": checkout.parent,
        "beside": checkout.parent / "root-2",
    }[relation]
    changed = {**identities[root], "path": str(place)}
    key = "output_root" if root == "public" else "private_evidence_root"
    path, sha, record = write(stage, checkout=str(checkout), **{key: changed})
    opened = []
    monkeypatch.setattr(approvals, "open_directory", opened.append)

    def load():
        return approvals.load_deployment(path, stage, sha, str(checkout))

    if relation == "beside":
        assert load() == record
    else:
        message = CHECKOUT_INSIDE_ROOT if relation == "contains" else ROOT_INSIDE_CHECKOUT
        with pytest.raises(approvals.AuthorityError, match=message):
            load()
    assert opened == []


# Input roots stay apart from the outputs, the checkout and each other.

APART = (
    "^Deployment: an input root must be apart from the outputs, the checkout "
    "and the other input roots$"
)
INPUT_ROOT_CASES = [
    (stage, role, other, relation)
    for stage, roles in (
        ("matrix", sorted(approvals.INPUT_ROLES["matrix"])),
        ("fit", ["historical_ir"]),
        ("forecast", ["aot"]),
    )
    for role in roles
    for other in ("public", "evidence", "checkout", "input")
    for relation in ("equal", "inside", "contains", "beside")
    if (stage, other) != ("forecast", "input")
]


@pytest.mark.parametrize(("stage", "role", "other", "relation"), INPUT_ROOT_CASES)
def test_input_root_must_be_apart_from_every_other_root(
    deployed, monkeypatch, stage, role, other, relation
):
    """Each input root against each other root, in both directions, before anything is opened."""
    write, _, _, base = deployed
    # Every root has a parent of its own, so that a parent contains exactly one of them.
    places = {name: base / "apart" / name / "root" for name in ("public", "evidence", "checkout")}
    for place in places.values():
        place.mkdir(parents=True)
    identities = {
        name: {
            "path": str(places[name]),
            "root_id_sha256": approvals.provision_root(str(places[name]), purpose),
        }
        for name, purpose in (("public", "public_output"), ("evidence", "private_evidence"))
    }
    inputs = {name: base / "apart" / name / "root" for name in approvals.INPUT_ROLES[stage]}
    target = places[other] if other != "input" else next(inputs[n] for n in inputs if n != role)
    inputs[role] = {
        "equal": target,
        "inside": target / "deeper",
        "contains": target.parent,
        "beside": target.parent / (target.name + "-2"),
    }[relation]
    path, sha, record = write(
        stage,
        output_root=identities["public"],
        private_evidence_root=identities["evidence"],
        checkout=str(places["checkout"]),
        input_roots={name: {"path": str(place)} for name, place in inputs.items()},
    )
    # Nothing of this module opens a directory while the record is judged.
    opened = []
    monkeypatch.setattr(approvals, "open_directory", opened.append)

    def load():
        return approvals.load_deployment(path, stage, sha, str(places["checkout"]))

    if relation == "beside":
        # A name that only begins with the other one is a different directory.
        assert load() == record
    else:
        with pytest.raises(approvals.AuthorityError, match=APART):
            load()
    assert opened == []


@pytest.mark.parametrize(
    "name",
    (
        "unassigned.json",
        "v03-fit-deployment.json",
        "v03-forecast-deployment.json.copy",
        "V03-forecast-deployment.json",
    ),
)
def test_deployment_is_read_only_from_the_file_name_of_its_stage(deployed, monkeypatch, name):
    write, checkout, _, base = deployed
    path, sha, record = write()
    assert approvals.load_deployment(path, "forecast", sha, checkout) == record
    other = base / "private" / name
    other.write_bytes(Path(path).read_bytes())
    opened = []
    monkeypatch.setattr(approvals, "read_private_file", lambda path: opened.append(path))
    with pytest.raises(approvals.AuthorityError, match="fixed file name"):
        approvals.load_deployment(str(other), "forecast", sha, checkout)
    assert opened == []


def test_root_identity_survives_reopening_and_detects_replacement(deployed):
    _, _, identities, base = deployed
    root = approvals.open_root(identities["public"], "public_output")
    root.recheck()
    root.close()
    again = approvals.open_root(identities["public"], "public_output")
    again.recheck()
    with pytest.raises(approvals.AuthorityError, match="purpose"):
        approvals.open_root(identities["public"], "private_evidence")
    with pytest.raises(approvals.AuthorityError, match="approved digest"):
        approvals.open_root({**identities["public"], "root_id_sha256": SHA}, "public_output")
    with pytest.raises(FileExistsError):
        approvals.provision_root(identities["public"]["path"], "public_output")

    public = Path(identities["public"]["path"])
    moved = base / "moved"
    public.rename(moved)
    public.mkdir()
    (public / approvals.ROOT_ID).write_bytes((moved / approvals.ROOT_ID).read_bytes())
    with pytest.raises(approvals.AuthorityError, match="replaced"):
        again.recheck()
    again.close()
    # A copy placed back under the approved path cannot be told apart by a new process.
    approvals.open_root(identities["public"], "public_output").close()


@pytest.mark.parametrize(
    "change", ("missing", "symlink", "indented", "extra-key", "schema", "nonce")
)
def test_root_identity_file_must_be_exact(tmp_path, change):
    root = tmp_path / "root"
    root.mkdir()
    record = {"schema": "v03-root-id-v1", "purpose": "public_output", "nonce": "ab" * 16}
    if change == "extra-key":
        record["path"] = str(root)
    if change == "schema":
        record["schema"] = "v03-root-id-v2"
    if change == "nonce":
        record["nonce"] = "ab" * 8
    raw = json.dumps(record, indent=2).encode() if change == "indented" else canonical_json(record)
    identity = {"path": str(root), "root_id_sha256": digest(raw)}
    if change == "symlink":
        (tmp_path / "id.json").write_bytes(raw)
        (root / approvals.ROOT_ID).symlink_to(tmp_path / "id.json")
    elif change != "missing":
        (root / approvals.ROOT_ID).write_bytes(raw)
    message = {
        "missing": "missing or not canonical",
        "symlink": "missing or not canonical",
        "indented": "missing or not canonical",
        "extra-key": "Root identity: unexpected fields",
        "schema": "unexpected schema, purpose or nonce",
        "nonce": "unexpected schema, purpose or nonce",
    }[change]
    with pytest.raises(approvals.AuthorityError, match=message):
        approvals.open_root(identity, "public_output")


# Markers and indexes.


IDENTITY = {
    "revision": "1" * 40,
    "tag_object": "2" * 40,
    "build": {"commit": "1" * 40, "dirty": False, "result_class": "formal", "wheel_sha256": SHA},
    "profiles": approvals.PROFILES,
    "registrations": {
        name: {"commit": "6" * 40, "path": path, "sha256": SHA}
        for name, path in approvals.REGISTRATION_PATHS.items()
    },
}


def authorization(stage, sha=SHA):
    path = approvals.APPROVALS[approvals.STAGE_APPROVAL[stage]][0]
    return {"path": path, "commit": "7" * 40, "sha256": sha}


@pytest.fixture
def public_root(deployed):
    _, _, identities, _ = deployed
    root = approvals.open_root(identities["public"], "public_output")
    yield root, Path(identities["public"]["path"])
    root.close()


def sums(root, stage):
    """The digest of every fixed output as it is in the root now. A missing one has a fixed digest."""
    directory = Path(root._identity["path"])
    return {
        name: digest((directory / name).read_bytes()) if (directory / name).is_file() else SHA
        for name in approvals.STAGE_OUTPUTS.get(stage, ())
    }


def write_outputs(directory, stage):
    expected = {}
    for name in approvals.STAGE_OUTPUTS[stage]:
        raw = canonical_json({"fixture": name})
        (directory / name).write_bytes(raw)
        expected[name] = digest(raw)
    return expected


def test_complete_stage_has_a_marker_outputs_and_a_final_index(public_root):
    root, directory = public_root
    marker = approvals.reserve_marker(
        root, "forecast", IDENTITY, "4" * 64, authorization("forecast")
    )
    raw = (directory / marker["path"]).read_bytes()
    assert marker == {"path": f".v03-forecast-{SHA}.started.json", "sha256": digest(raw)}
    assert raw == canonical_json(json.loads(raw)) and json.loads(raw)["status"] == "started"
    with pytest.raises(approvals.AuthorityError, match="missing"):
        approvals.read_run(root, "forecast")
    with pytest.raises(approvals.AuthorityError, match="stage output is missing"):
        approvals.publish_index(root, "forecast", marker, sums(root, "forecast"))
    write_outputs(directory, "forecast")
    reference = approvals.publish_index(root, "forecast", marker, sums(root, "forecast"))
    run = approvals.read_run(root, "forecast", reference["sha256"])
    index = run.index
    assert run.reference == reference and run.marker == json.loads(raw)
    assert run.stage == "forecast" and run.root is root
    assert run.outputs == {
        name: canonical_json({"fixture": name}) for name in approvals.STAGE_OUTPUTS["forecast"]
    }
    with pytest.raises(AttributeError):
        run.index = {}
    with pytest.raises(approvals.AuthorityError, match="reading a complete stage"):
        approvals.Run(object(), stage="forecast", index=index, root=root)
    # Read-only in every way, like an authority result. The root is the open root itself.
    again = approvals.read_run(root, "forecast", reference["sha256"])
    assert sorted(run._fields) == ["index", "marker", "outputs", "reference", "root", "stage"]
    assert unchangeable(run, again, approvals.Authority) >= 6
    assert run.root is root and not isinstance(run, approvals.Authority | approvals.TagAuthority)
    with pytest.raises(TypeError):
        approvals.Run(stage="forecast", index=index, root=root)
    assert [row["path"] for row in index["artifacts"]] == sorted(
        (marker["path"], *approvals.STAGE_OUTPUTS["forecast"])
    )
    assert "v03-forecast-run.json" not in {row["path"] for row in index["artifacts"]}
    approvals.require_bound_run(run, authorization("forecast"), "4" * 64, IDENTITY)
    with pytest.raises(approvals.AuthorityError, match="bound to another"):
        approvals.require_bound_run(index, authorization("forecast"), "4" * 64, IDENTITY)
    for other in (
        (authorization("forecast", "5" * 64), "4" * 64, IDENTITY),
        (authorization("forecast"), SHA, IDENTITY),
        (authorization("forecast"), "4" * 64, {**IDENTITY, "tag_object": "8" * 40}),
    ):
        with pytest.raises(approvals.AuthorityError, match="bound to another"):
            approvals.require_bound_run(run, *other)
    with pytest.raises(FileExistsError):
        approvals.publish_index(root, "forecast", marker, sums(root, "forecast"))
    with pytest.raises(approvals.AuthorityError, match="bound digest"):
        approvals.read_run(root, "forecast", SHA)


@pytest.mark.parametrize(
    "existing",
    (
        "same-marker",
        "marker-of-another-authorization",
        "marker-symlink",
        "output",
        "index",
        "ir-directory",
        "ir-file",
    ),
)
def test_a_stage_with_an_earlier_marker_or_output_cannot_start(public_root, existing):
    root, directory = public_root
    name = {
        "same-marker": f".v03-forecast-{SHA}.started.json",
        "marker-of-another-authorization": f".v03-forecast-{'9' * 64}.started.json",
        "marker-symlink": f".v03-forecast-{'9' * 64}.started.json",
        "output": "v03-sensitivity.json",
        "index": "v03-forecast-run.json",
        "ir-directory": "ir",
        "ir-file": "ir",
    }[existing]
    if existing == "ir-directory":
        (directory / name).mkdir()
    elif existing == "marker-symlink":
        (directory / name).symlink_to(directory / "absent")
    else:
        (directory / name).write_bytes(b"{}\n")
    before = sorted(os.listdir(directory))
    with pytest.raises(FileExistsError):
        approvals.reserve_marker(root, "forecast", IDENTITY, "4" * 64, authorization("forecast"))
    assert sorted(os.listdir(directory)) == before


@pytest.mark.parametrize("retained", ("marker", "output", "completed-run"))
def test_second_matrix_attempt_refuses_first_attempt_artifacts(public_root, monkeypatch, retained):
    root, directory = public_root
    with monkeypatch.context() as retired:
        old_path = "validation/v03-approvals/matrix.json"
        retired.setitem(approvals.APPROVALS, "matrix", (old_path, "matrix_approved"))
        marker = approvals.reserve_marker(
            root, "matrix", IDENTITY, "4" * 64, authorization("matrix", "9" * 64)
        )
        if retained != "marker":
            expected = write_outputs(directory, "matrix")
        if retained == "completed-run":
            index = approvals.publish_index(root, "matrix", marker, expected)
            assert approvals.read_run(root, "matrix", index["sha256"]).reference == index
    if retained == "output":
        (directory / marker["path"]).unlink()
    before = {path.name: path.read_bytes() for path in directory.iterdir()}
    with pytest.raises(FileExistsError, match="already has a marker or outputs"):
        approvals.reserve_marker(root, "matrix", IDENTITY, "4" * 64, authorization("matrix"))
    if retained == "completed-run":
        with pytest.raises(approvals.AuthorityError, match="unexpected authorization reference"):
            approvals.read_run(root, "matrix", index["sha256"])
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == before


def test_another_stage_does_not_block_and_geometry_binds_the_forecast_index(public_root):
    root, directory = public_root
    forecast = approvals.reserve_marker(
        root, "forecast", IDENTITY, "4" * 64, authorization("forecast")
    )
    write_outputs(directory, "forecast")
    reference = approvals.publish_index(root, "forecast", forecast, sums(root, "forecast"))
    run = approvals.read_run(root, "forecast")
    with pytest.raises(approvals.AuthorityError, match="only geometry"):
        approvals.reserve_marker(root, "geometry", IDENTITY, "5" * 64, authorization("geometry"))
    with pytest.raises(approvals.AuthorityError, match="only geometry"):
        approvals.reserve_marker(
            root, "matrix", IDENTITY, "5" * 64, authorization("matrix"), forecast=run
        )
    geometry = approvals.reserve_marker(
        root, "geometry", IDENTITY, "5" * 64, authorization("geometry"), forecast=run
    )
    write_outputs(directory, "geometry")
    approvals.publish_index(root, "geometry", geometry, sums(root, "geometry"))
    read = approvals.read_run(root, "geometry")
    assert read.marker["forecast_run"] == reference and "forecast_run" not in read.index
    assert approvals.read_run(root, "forecast", reference["sha256"]).reference == reference
    matrix = approvals.reserve_marker(root, "matrix", IDENTITY, "5" * 64, authorization("matrix"))
    assert matrix["path"].startswith(".v03-matrix-")


# The index lists only the bytes that the entry checked and published.

NOT_EVERY_OUTPUT = "^Index: expected the SHA-256 of every fixed output of the stage$"
NOT_PUBLISHED = "^Index: a stage output differs from the bytes its entry published$"


def started_stage(root, directory, stage):
    """Reserve the marker of a stage and write its outputs. Geometry gets its forecast first."""
    forecast = None
    if stage == "geometry":
        marker = approvals.reserve_marker(
            root, "forecast", IDENTITY, "4" * 64, authorization("forecast")
        )
        write_outputs(directory, "forecast")
        approvals.publish_index(root, "forecast", marker, sums(root, "forecast"))
        forecast = approvals.read_run(root, "forecast")
    marker = approvals.reserve_marker(
        root, stage, IDENTITY, "4" * 64, authorization(stage), forecast=forecast
    )
    write_outputs(directory, stage)
    return marker


@pytest.mark.parametrize("stage", approvals.STAGES)
@pytest.mark.parametrize("which", ("first", "last"))
@pytest.mark.parametrize("change", ("replaced", "removed", "other-digest"))
def test_output_replaced_after_its_entry_checked_it_is_not_indexed(
    public_root, monkeypatch, stage, which, change
):
    root, directory = public_root
    marker = started_stage(root, directory, stage)
    names = sorted(approvals.STAGE_OUTPUTS[stage])
    name = names[0 if which == "first" else -1]
    expected, before = sums(root, stage), sorted(os.listdir(directory))
    if change == "replaced":
        (directory / name).write_bytes(b"replaced after the entry checked it\n")
    if change == "removed":
        (directory / name).unlink()
    if change == "other-digest":
        expected[name] = SHA
    message = "stage output is missing" if change == "removed" else NOT_PUBLISHED
    with pytest.raises(approvals.AuthorityError, match=message):
        approvals.publish_index(root, stage, marker, expected)
    index = directory / approvals.index_name(stage)
    assert not index.exists()
    gone = {name} if change == "removed" else set()
    assert sorted(os.listdir(directory)) == sorted(set(before) - gone)
    with pytest.raises(approvals.AuthorityError, match="Index: missing"):
        approvals.read_run(root, stage)
    # With the bytes that were checked in place again, each file is read once and listed.
    write_outputs(directory, stage)
    expected, reads, real = sums(root, stage), [], approvals.read_regular
    monkeypatch.setattr(
        approvals, "read_regular", lambda fd, path: (reads.append(path), real(fd, path))[1]
    )
    reference = approvals.publish_index(root, stage, marker, expected)
    forecast = ["v03-forecast-run.json", *approvals.STAGE_OUTPUTS["forecast"]]
    forecast.append(approvals.marker_name("forecast", SHA))
    # Besides the identity of the root, which is checked again around the publication.
    assert sorted(path for path in reads if path != approvals.ROOT_ID) == sorted(
        [marker["path"], *names, *(forecast if stage == "geometry" else ())]
    )
    listed = json.loads(index.read_bytes())["artifacts"]
    assert {row["path"]: row["sha256"] for row in listed} == {
        **expected,
        marker["path"]: marker["sha256"],
    }
    assert approvals.read_run(root, stage, reference["sha256"]).reference == reference


@pytest.mark.parametrize("stage", approvals.STAGES)
@pytest.mark.parametrize(
    "change",
    (
        "none",
        "pairs",
        "one-missing",
        "one-more",
        "marker-listed",
        "upper-case",
        "short",
        "bytes",
        "not-text",
        "mapping-of-another-type",
    ),
)
def test_index_needs_the_digest_of_every_fixed_output_and_nothing_else(
    public_root, monkeypatch, stage, change
):
    root, directory = public_root
    marker = started_stage(root, directory, stage)
    expected = sums(root, stage)
    name = sorted(expected)[0]
    if change == "none":
        expected = None
    if change == "pairs":
        expected = sorted(expected.items())
    if change == "one-missing":
        del expected[name]
    if change == "one-more":
        expected["v03-other.json"] = SHA
    if change == "marker-listed":
        expected[marker["path"]] = marker["sha256"]
    if change == "upper-case":
        expected[name] = expected[name].upper()
    if change == "short":
        expected[name] = expected[name][:63]
    if change == "bytes":
        expected[name] = expected[name].encode()
    if change == "not-text":
        expected[name] = None
    if change == "mapping-of-another-type":
        expected = type("Mapping", (dict,), {})(expected)
    before = sorted(os.listdir(directory))
    with monkeypatch.context() as patch:
        # Refused before anything in the root is read.
        patch.setattr(approvals, "read_regular", lambda *a: pytest.fail("a file is read"))
        with pytest.raises(approvals.AuthorityError, match=NOT_EVERY_OUTPUT):
            approvals.publish_index(root, stage, marker, expected)
    assert sorted(os.listdir(directory)) == before
    with pytest.raises(TypeError):
        approvals.publish_index(root, stage, marker)
    approvals.publish_index(root, stage, marker, sums(root, stage))


@pytest.mark.parametrize(
    "change",
    (
        "output-changed",
        "output-removed",
        "output-symlink",
        "marker-changed",
        "marker-removed",
        "index-indented",
        "index-extra-key",
        "index-stage",
        "index-lists-itself",
        "index-identity",
    ),
)
def test_index_that_no_longer_matches_the_root_is_refused(public_root, change):
    root, directory = public_root
    marker = approvals.reserve_marker(root, "fit", IDENTITY, "4" * 64, authorization("fit"))
    write_outputs(directory, "fit")
    approvals.publish_index(root, "fit", marker, sums(root, "fit"))
    index_path = directory / "v03-fit-run.json"
    index = json.loads(index_path.read_bytes())
    output = directory / "v03-fit-bundle.json"
    if change == "output-changed":
        output.write_bytes(b"{}\n")
    if change == "output-removed":
        output.unlink()
    if change == "output-symlink":
        copy = directory.parent / "copy.json"
        copy.write_bytes(output.read_bytes())
        output.unlink()
        output.symlink_to(copy)
    if change == "marker-changed":
        (directory / marker["path"]).chmod(0o644)
        (directory / marker["path"]).write_bytes(b"{}\n")
    if change == "marker-removed":
        (directory / marker["path"]).unlink()
    if change.startswith("index-"):
        index_path.chmod(0o644)
        if change == "index-extra-key":
            index["note"] = "unregistered"
        if change == "index-stage":
            index["stage"] = "matrix"
        if change == "index-lists-itself":
            index["artifacts"].append({"path": "v03-fit-run.json", "sha256": SHA})
        if change == "index-identity":
            index["identity"] = {**IDENTITY, "tag_object": "8" * 40}
        raw = (
            json.dumps(index, indent=2).encode()
            if change == "index-indented"
            else canonical_json(index)
        )
        index_path.write_bytes(raw)
    with pytest.raises(approvals.AuthorityError, match="Index|Identity"):
        approvals.read_run(root, "fit")


def test_markers_and_indexes_exist_only_in_a_public_root_and_evidence_only_in_a_private_one(
    deployed, public_root
):
    _, _, identities, _ = deployed
    root, directory = public_root
    evidence = Path(identities["evidence"]["path"])
    private = approvals.open_root(identities["evidence"], "private_evidence")
    assert (root.purpose, private.purpose) == ("public_output", "private_evidence")
    marker = approvals.reserve_marker(root, "fit", IDENTITY, "4" * 64, authorization("fit"))
    write_outputs(directory, "fit")
    approvals.publish_index(root, "fit", marker, sums(root, "fit"))
    for name in os.listdir(directory):
        if name != approvals.ROOT_ID:
            shutil.copy(directory / name, evidence / name)
    before = sorted(os.listdir(evidence))
    closed = approvals.open_root(identities["public"], "public_output")
    closed.close()
    for other in (private, closed, root.descriptor, str(directory), None):
        with pytest.raises(approvals.AuthorityError, match="root of another purpose"):
            approvals.reserve_marker(other, "matrix", IDENTITY, SHA, authorization("matrix"))
        with pytest.raises(approvals.AuthorityError, match="root of another purpose"):
            approvals.publish_index(other, "fit", marker, sums(root, "fit"))
        with pytest.raises(approvals.AuthorityError, match="root of another purpose"):
            approvals.read_run(other, "fit")
    assert sorted(os.listdir(evidence)) == before

    for other in (root, closed, private.descriptor, None):
        with pytest.raises(approvals.AuthorityError, match="root of another purpose"):
            approvals.write_private_evidence(other, "fit", "v03-fit-stage2-receipt.json", b"{}\n")
    assert not (directory / "v03-fit-stage2-receipt.json").exists()
    approvals.write_private_evidence(private, "fit", "v03-fit-stage2-receipt.json", b"{}\n")
    assert (evidence / "v03-fit-stage2-receipt.json").read_bytes() == b"{}\n"
    with pytest.raises(FileExistsError):
        approvals.write_private_evidence(private, "fit", "v03-fit-stage2-receipt.json", b"{}\n")
    private.close()


def test_every_file_of_a_run_is_read_once_and_the_same_bytes_are_checked_and_returned(
    public_root, monkeypatch
):
    root, directory = public_root
    marker = approvals.reserve_marker(root, "fit", IDENTITY, "4" * 64, authorization("fit"))
    write_outputs(directory, "fit")
    real = approvals.read_regular
    reads = []

    def changing(descriptor, name):
        """Give the true bytes on the first read of a name and other bytes on every later one."""
        raw, identity = real(descriptor, name)
        reads.append(name)
        if name != approvals.ROOT_ID and reads.count(name) > 1:
            raw = raw.replace(b"started", b"STARTED").replace(b"fixture", b"altered")
        return raw, identity

    monkeypatch.setattr(approvals, "read_regular", changing)
    names = sorted((marker["path"], *approvals.STAGE_OUTPUTS["fit"]))
    reference = approvals.publish_index(root, "fit", marker, sums(root, "fit"))
    assert sorted(name for name in reads if name != approvals.ROOT_ID) == names
    reads.clear()
    run = approvals.read_run(root, "fit", reference["sha256"])
    assert sorted(name for name in reads if name != approvals.ROOT_ID) == sorted(
        (*names, "v03-fit-run.json")
    )
    listed = {row["path"]: row["sha256"] for row in run.index["artifacts"]}
    assert listed == {
        marker["path"]: digest(canonical_json(run.marker)),
        **{name: digest(raw) for name, raw in run.outputs.items()},
    }
    assert listed[marker["path"]] == marker["sha256"] and run.marker["status"] == "started"
    assert sorted(run.outputs) == sorted(approvals.STAGE_OUTPUTS["fit"])


@pytest.mark.parametrize(
    "change",
    (
        "status",
        "stage",
        "timestamp",
        "identity",
        "authorization-of-another-stage",
        "authorization-commit",
        "deployment-digest",
        "extra-key",
        "forecast-run-on-fit",
        "not-canonical",
    ),
)
def test_an_invalid_marker_is_never_indexed_or_accepted(public_root, change):
    root, directory = public_root
    record = {
        "status": "started",
        "stage": "fit",
        "timestamp_utc": STAMP,
        "identity": IDENTITY,
        "deployment_sha256": "4" * 64,
        "authorization": authorization("fit"),
    }
    valid = canonical_json(record)
    if change == "status":
        record["status"] = "wrong"
    if change == "stage":
        record["stage"] = "matrix"
    if change == "timestamp":
        record["timestamp_utc"] = "2026-12-01T00:00:00Z"
    if change == "identity":
        record["identity"] = {**IDENTITY, "build": {**IDENTITY["build"], "dirty": True}}
    if change == "authorization-of-another-stage":
        record["authorization"] = authorization("matrix")
    if change == "authorization-commit":
        record["authorization"] = {**authorization("fit"), "commit": "main"}
    if change == "deployment-digest":
        record["deployment_sha256"] = "/private/v03-fit-deployment.json"
    if change == "extra-key":
        record["note"] = "unregistered"
    if change == "forecast-run-on-fit":
        record["forecast_run"] = {"path": "v03-forecast-run.json", "sha256": SHA}
    raw = (
        json.dumps(record, indent=2).encode()
        if change == "not-canonical"
        else canonical_json(record)
    )
    name = approvals.marker_name("fit", SHA)
    write_outputs(directory, "fit")
    (directory / name).write_bytes(raw)
    with pytest.raises(approvals.AuthorityError, match="Marker|Identity"):
        approvals.publish_index(
            root, "fit", {"path": name, "sha256": digest(raw)}, sums(root, "fit")
        )
    assert not (directory / "v03-fit-run.json").exists()

    # An index that an earlier program wrote for such a marker is refused as well.
    (directory / name).write_bytes(valid)
    approvals.publish_index(root, "fit", {"path": name, "sha256": digest(valid)}, sums(root, "fit"))
    index_path = directory / "v03-fit-run.json"
    index = json.loads(index_path.read_bytes())
    next(row for row in index["artifacts"] if row["path"] == name)["sha256"] = digest(raw)
    index_path.chmod(0o644)
    index_path.write_bytes(canonical_json(index))
    (directory / name).write_bytes(raw)
    with pytest.raises(approvals.AuthorityError, match="Marker|Identity"):
        approvals.read_run(root, "fit")


def test_index_marker_reference_must_name_this_attempt(public_root):
    root, directory = public_root
    marker = approvals.reserve_marker(root, "fit", IDENTITY, "4" * 64, authorization("fit"))
    write_outputs(directory, "fit")
    other = approvals.marker_name("fit", "9" * 64)
    (directory / other).write_bytes((directory / marker["path"]).read_bytes())
    for reference in (
        {**marker, "sha256": SHA},
        {**marker, "path": other},
        {**marker, "path": "v03-fit-bundle.json"},
        {**marker, "path": "/etc/hostname"},
        {**marker, "path": None},
        {**marker, "commit": "7" * 40},
        marker["path"],
    ):
        with pytest.raises(approvals.AuthorityError, match="Index"):
            approvals.publish_index(root, "fit", reference, sums(root, "fit"))
    assert not (directory / "v03-fit-run.json").exists()
    with pytest.raises(approvals.AuthorityError, match="unknown stage"):
        approvals.publish_index(root, "freeze", marker, sums(root, "freeze"))
    with pytest.raises(approvals.AuthorityError, match="unknown stage"):
        approvals.read_run(root, "freeze")


def test_geometry_is_bound_to_the_verified_forecast_run_of_its_root(deployed, public_root):
    _, _, _, base = deployed
    root, directory = public_root
    forecast = approvals.reserve_marker(
        root, "forecast", IDENTITY, "4" * 64, authorization("forecast")
    )
    write_outputs(directory, "forecast")
    reference = approvals.publish_index(root, "forecast", forecast, sums(root, "forecast"))
    run = approvals.read_run(root, "forecast")

    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    identity = {
        "path": str(elsewhere),
        "root_id_sha256": approvals.provision_root(str(elsewhere), "public_output"),
    }
    for name in os.listdir(directory):
        if name != approvals.ROOT_ID:
            shutil.copy(directory / name, elsewhere / name)
    other = approvals.open_root(identity, "public_output")
    foreign = approvals.read_run(other, "forecast")
    assert foreign.reference == reference and foreign.root is not root
    before = sorted(os.listdir(directory))
    for unverified in (
        reference,
        {"path": "/private/v03-forecast-run.json", "sha256": SHA},
        run.index,
        foreign,
        approvals.read_run(root, "forecast").marker,
    ):
        with pytest.raises(approvals.AuthorityError, match="verified forecast run of this root"):
            approvals.reserve_marker(
                root, "geometry", IDENTITY, "5" * 64, authorization("geometry"), forecast=unverified
            )
    assert sorted(os.listdir(directory)) == before
    other.close()

    geometry = approvals.reserve_marker(
        root, "geometry", IDENTITY, "5" * 64, authorization("geometry"), forecast=run
    )
    write_outputs(directory, "geometry")
    # The forecast index is replaced by another complete one before geometry is indexed.
    index_path = directory / "v03-forecast-run.json"
    original = index_path.read_bytes()
    replaced = canonical_json({**json.loads(original), "timestamp_utc": STAMP})
    index_path.chmod(0o644)
    index_path.write_bytes(replaced)
    assert approvals.read_run(root, "forecast").reference["sha256"] == digest(replaced)
    with pytest.raises(approvals.AuthorityError, match="bound digest"):
        approvals.publish_index(root, "geometry", geometry, sums(root, "geometry"))
    assert not (directory / "v03-geometry-run.json").exists()
    index_path.write_bytes(original)
    approvals.publish_index(root, "geometry", geometry, sums(root, "geometry"))
    assert approvals.read_run(root, "geometry").marker["forecast_run"] == reference
    index_path.write_bytes(replaced)
    with pytest.raises(approvals.AuthorityError, match="bound digest"):
        approvals.read_run(root, "geometry")

    # A marker that names another path for the forecast index is not a geometry marker.
    marker_path = directory / geometry["path"]
    started = json.loads(marker_path.read_bytes())
    started["forecast_run"] = {"path": "/private/v03-forecast-run.json", "sha256": digest(replaced)}
    marker_path.chmod(0o644)
    marker_path.write_bytes(canonical_json(started))
    with pytest.raises(approvals.AuthorityError, match="Index|Marker"):
        approvals.read_run(root, "geometry")


@pytest.mark.parametrize("differs", ("commit", "authorization-digest", "identity"))
@pytest.mark.parametrize("step", ("reserve", "publish", "read"))
def test_geometry_and_forecast_share_one_authorization_and_identity(public_root, differs, step):
    root, directory = public_root
    forecast = approvals.reserve_marker(
        root, "forecast", IDENTITY, "4" * 64, authorization("forecast")
    )
    write_outputs(directory, "forecast")
    approvals.publish_index(root, "forecast", forecast, sums(root, "forecast"))
    run = approvals.read_run(root, "forecast")
    identity, reference = IDENTITY, authorization("geometry")
    assert reference == authorization("forecast")
    if differs == "commit":
        reference = {**reference, "commit": "8" * 40}
    if differs == "authorization-digest":
        reference = authorization("geometry", "9" * 64)
    if differs == "identity":
        identity = {**IDENTITY, "build": {**IDENTITY["build"], "wheel_sha256": "9" * 64}}
    message = "Geometry and forecast differ in authorization or identity"
    before = sorted(os.listdir(directory))
    if step == "reserve":
        with pytest.raises(approvals.AuthorityError, match=message):
            approvals.reserve_marker(root, "geometry", identity, "5" * 64, reference, forecast=run)
        assert sorted(os.listdir(directory)) == before
        # The two deployment digests differ and that is accepted.
        approvals.reserve_marker(
            root, "geometry", IDENTITY, "5" * 64, authorization("geometry"), forecast=run
        )
        return
    # Bytes written by hand in the registered form, without the function that creates a marker.
    started = {
        "status": "started",
        "stage": "geometry",
        "timestamp_utc": STAMP,
        "identity": identity,
        "deployment_sha256": "5" * 64,
        "authorization": reference,
        "forecast_run": run.reference,
    }
    raw = canonical_json(started)
    name = approvals.marker_name("geometry", reference["sha256"])
    (directory / name).write_bytes(raw)
    write_outputs(directory, "geometry")
    marker = {"path": name, "sha256": digest(raw)}
    if step == "publish":
        with pytest.raises(approvals.AuthorityError, match=message):
            approvals.publish_index(root, "geometry", marker, sums(root, "geometry"))
        assert not (directory / "v03-geometry-run.json").exists()
        return
    listed = sorted((name, *approvals.STAGE_OUTPUTS["geometry"]))
    index = {
        "status": "complete",
        "stage": "geometry",
        "timestamp_utc": STAMP,
        "identity": identity,
        "authorization": reference,
        "deployment_sha256": "5" * 64,
        "artifacts": [
            {"path": path, "sha256": digest((directory / path).read_bytes())} for path in listed
        ],
    }
    (directory / "v03-geometry-run.json").write_bytes(canonical_json(index))
    with pytest.raises(approvals.AuthorityError, match=message):
        approvals.read_run(root, "geometry")


def descriptors():
    return len(os.listdir("/proc/self/fd"))


def test_failed_checks_leave_no_open_descriptor(cloned, deployed, tmp_path):
    _, _, identities, _ = deployed
    checkout = str(cloned.clone)
    link = tmp_path / "link"
    link.symlink_to(cloned.clone)
    (cloned.clone / "linked").symlink_to(cloned.clone / ".git")
    failing = (
        lambda: approvals.admit_repository(checkout + "/absent/deeper"),
        lambda: approvals.admit_repository(str(link)),
        lambda: approvals.read_checkout_file(checkout, "absent/deeper/file.json"),
        lambda: approvals.read_checkout_file(checkout, "linked/config"),
        lambda: approvals.read_checkout_file(checkout, ".git/absent"),
        lambda: approvals.open_root(
            {**identities["public"], "root_id_sha256": SHA}, "public_output"
        ),
        lambda: approvals.open_root(identities["public"], "private_evidence"),
        lambda: approvals.open_root(
            {**identities["public"], "path": identities["public"]["path"] + "/absent"},
            "public_output",
        ),
        lambda: approvals.provision_root(str(tmp_path / "absent" / "root"), "public_output"),
        lambda: approvals.load_deployment(
            str(tmp_path / "absent" / "v03-fit-deployment.json"), "fit", SHA, checkout
        ),
    )
    messages = (
        "checkout is not a canonical real directory",
        "checkout is not a canonical real directory",
        "required repository file is missing",
        "metadata is reached through a link",
        "required repository file is missing",
        "differs from the approved digest",
        "unexpected schema, purpose or nonce",
        "Root identity: not a canonical real directory",
        "Root identity: not a canonical real directory",
        "Deployment: not a regular file at a canonical path",
    )
    before = descriptors()
    for call, message in zip(failing, messages, strict=True):
        for _ in range(8):
            with pytest.raises(approvals.AuthorityError, match=message):
                call()
    assert descriptors() == before
    (cloned.clone / ".git/shallow").write_bytes(b"")
    for _ in range(8):
        with pytest.raises(approvals.AuthorityError, match="disallowed feature"):
            approvals.admit_repository(checkout)
    assert descriptors() == before


def test_marker_arguments_are_checked_before_anything_is_written(public_root):
    root, directory = public_root
    before = sorted(os.listdir(directory))
    reference = "Marker authorization: unexpected authorization reference"
    for message, *arguments in (
        ("Marker: unknown stage", "freeze", IDENTITY, SHA, authorization("forecast")),
        (
            "Identity: expected the formal build",
            "forecast",
            {**IDENTITY, "build": {**IDENTITY["build"], "dirty": 0}},
            SHA,
            authorization("forecast"),
        ),
        (
            "Marker: expected a deployment SHA-256",
            "forecast",
            IDENTITY,
            "/private/deployment",
            authorization("forecast"),
        ),
        (reference, "forecast", IDENTITY, SHA, authorization("fit")),
        (reference, "forecast", IDENTITY, SHA, {**authorization("forecast"), "commit": "main"}),
    ):
        with pytest.raises(approvals.AuthorityError, match=message):
            approvals.reserve_marker(root, *arguments)
    assert sorted(os.listdir(directory)) == before


# The pre-authorization import boundary, in a real interpreter.

TRACE = """
import datetime, hashlib, json, os, re, stat, subprocess, sys, threading
before = list(sys.path)
sys.path.append(sys.argv[1])
assert sys.path == before + [sys.argv[1]]
from validation import v03_approvals as approvals
approvals.GIT_CONFIG = open(sys.argv[2] + "/.git/config", "rb").read()
approvals.REGISTRATIONS = eval(sys.argv[3])
approvals.PROFILES = eval(sys.argv[4])
checkout = sys.argv[2]
for stage in approvals.STAGES:
    result = approvals.read_authority(checkout, stage)
    assert result.authorization["path"] == approvals.APPROVALS[approvals.STAGE_APPROVAL[stage]][0]
allowed = {"validation", "validation.holdout", "validation.v03_approvals",
           "validation.v03_artifacts", "__main__"}
loaded = sorted(name for name in sys.modules
                if name.split(".")[0] not in sys.stdlib_module_names and name not in allowed)
print(repr(loaded))
"""


@pytest.mark.parametrize(
    "interpreter", (sys.executable, "/usr/bin/python3"), ids=("project", "system")
)
def test_authorization_is_verified_with_only_the_standard_library_loaded(chain, interpreter):
    """In a real interpreter of its own: the project's and the system's."""
    if not Path(interpreter).exists():
        pytest.skip("This interpreter is not installed")
    for name in ("matrix", "fit", "prediction"):
        chain.publish(name)
    chain.at_tag()
    root = str(Path(approvals.__file__).resolve().parents[1])
    entry = chain.repo.upstream.parent / "entry.py"
    entry.write_text(TRACE)
    output = subprocess.check_output(
        [
            interpreter,
            "-I",
            "-S",
            "-B",
            str(entry),
            root,
            str(chain.repo.clone),
            repr(chain.registrations),
            repr(chain.profiles),
        ],
        env={"PATH": "/usr/bin"},
    )
    assert output == b"[]\n"


SHADOWED = ("datetime", "hashlib", "json", "re", "stat", "subprocess", "threading")
STARTUP = """
import sys
{standard}
root = sys.argv[1]
{place}
from validation import v03_approvals, v03_artifacts
names = sys.argv[2].split(",")
assert sys.path.count(root) == 1 and all(name in sys.modules for name in names)
inside = [name for name in names if (sys.modules[name].__file__ or "").startswith(root + "/")]
print(sys.path.index(root) == len(sys.path) - 1, inside)
"""


@pytest.mark.parametrize(
    ("standard", "place", "safe"),
    (
        ("import " + ", ".join(SHADOWED), "sys.path.append(root)", True),
        ("", "sys.path.append(root)", True),
        ("import " + ", ".join(SHADOWED), "sys.path.insert(0, root)", True),
        ("", "sys.path.insert(0, root)", False),
    ),
    ids=("imports-then-append", "append-only", "imports-then-front", "front-only"),
)
def test_checkout_file_named_like_a_standard_module_loads_only_when_checkout_is_first(
    tmp_path, standard, place, safe
):
    """A real -I -S -B file entry. This layer has no formal entry: it states the rule only."""
    root = tmp_path / "checkout"
    (root / "validation").mkdir(parents=True)
    source = Path(approvals.__file__).resolve().parent
    for name in ("holdout.py", "v03_artifacts.py", "v03_approvals.py"):
        shutil.copy(source / name, root / "validation" / name)
    for name in SHADOWED:
        (root / f"{name}.py").write_text(
            "raise SystemExit('a checkout file replaced a standard module')\n"
        )
    entry = tmp_path / "entry.py"
    entry.write_text(STARTUP.format(standard=standard, place=place))
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(entry), str(root), ",".join(SHADOWED)],
        env={"PATH": "/usr/bin"},
        capture_output=True,
        text=True,
    )
    if safe:
        last = place == "sys.path.append(root)"
        assert (result.returncode, result.stdout) == (0, f"{last} []\n"), result.stderr
    else:
        assert result.returncode != 0
        assert "a checkout file replaced a standard module" in result.stderr


def test_authority_module_source_imports_no_plan_or_third_party_module():
    import ast

    tree = ast.parse(Path(approvals.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module)
    assert imported == {
        "hashlib",
        "os",
        "re",
        "selectors",
        "signal",
        "stat",
        "subprocess",
        "sys",
        "datetime",
        "validation.v03_artifacts",
    }


@pytest.mark.parametrize(
    "change",
    (
        "ok",
        "wrong-pin",
        "same-commit",
        "earlier-freeze",
        "absent-freeze",
        "malformed-pin",
        "malformed-freeze",
    ),
)
def test_scoring_authority_reuses_the_verified_main_and_requires_pre_freeze_approval(
    chain, monkeypatch, change
):
    for name in ("matrix", "fit", "prediction"):
        chain.publish(name)
    pin = chain.repo.commit("Freeze", {"freeze.json": b"fixture\n"})
    checkout = chain.at_tag()
    monkeypatch.setattr(
        approvals._StrictGit,
        "pin_published_main",
        lambda *_: pytest.fail("scoring re-queried published main"),
    )
    frozen_at = pin
    if change == "same-commit":
        frozen_at = chain.commits["prediction"]
    elif change == "earlier-freeze":
        frozen_at = chain.commits["fit"]
    elif change == "wrong-pin":
        pin = chain.commits["prediction"]
    elif change == "absent-freeze":
        frozen_at = "0" * 40
    elif change == "malformed-pin":
        pin = "main"
    elif change == "malformed-freeze":
        frozen_at = ""
    elif change != "ok":
        pytest.fail(f"Unknown case: {change}")

    def read():
        return approvals.read_scoring_authority(
            checkout, pin, frozen_at, lambda history, *_: history.blob(pin, "freeze.json")
        )

    if change == "ok":
        result = read()
        assert result.pin == pin and result.extra == b"fixture\n"
        assert result.authorization["commit"] == chain.commits["prediction"]
        assert type(result) is approvals.ScoringAuthority
        assert not isinstance(result, approvals.Authority | approvals.TagAuthority)
        assert result.deployment_sha256 is None
        assert unchangeable(result, read(), approvals.Authority) > 0
        assert result.extra is not None

        from validation import v03_fit_environment as producer

        monkeypatch.setattr(producer, "_check_bootstrap", lambda *_: None)
        monkeypatch.setattr(producer, "read_authority", lambda *args, **kw: result)
        monkeypatch.setattr(
            producer,
            "load_deployment",
            lambda *_: pytest.fail("Scoring authority read a deployment"),
        )
        with pytest.raises(ValueError, match="requires a stage authority"):
            producer.run_producer(checkout, "fit", "unused", [])
    else:
        message = {
            "wrong-pin": "verified scoring main pin changed",
            "same-commit": r"validation/v03-approvals/attempt-2/prediction\.json: required Git order",
            "earlier-freeze": r"validation/v03-approvals/attempt-2/prediction\.json: required Git order",
            "absent-freeze": "absent from pinned main history",
            "malformed-pin": "requires its verified main pin and freeze commit",
            "malformed-freeze": "requires its verified main pin and freeze commit",
        }[change]
        with pytest.raises(approvals.AuthorityError, match=message):
            read()


@pytest.mark.parametrize("stage", ("matrix", "fit"))
def test_scoring_run_is_digest_bound_without_root_identity(public_root, tmp_path, stage):
    root, directory = public_root
    marker = approvals.reserve_marker(root, stage, IDENTITY, SHA, authorization(stage))
    expected = write_outputs(directory, stage)
    reference = approvals.publish_index(root, stage, marker, expected)
    scoring = tmp_path / "scoring"
    shutil.copytree(directory, scoring, ignore=shutil.ignore_patterns(approvals.ROOT_ID))
    descriptor = approvals.open_directory(str(scoring))
    try:
        run = approvals.read_scoring_run(descriptor, stage, reference["sha256"])
        assert run.root is None and run.reference == reference
        assert run.outputs == {
            name: canonical_json({"fixture": name}) for name in approvals.STAGE_OUTPUTS[stage]
        }
        with pytest.raises(approvals.AuthorityError, match="bytes differ from the bound digest"):
            approvals.read_scoring_run(descriptor, stage, "0" * 64)
    finally:
        os.close(descriptor)


@pytest.mark.parametrize("directory", [None, "3", b"3", False, 3.0])
def test_scoring_run_rejects_noninteger_descriptors(directory):
    with pytest.raises(approvals.AuthorityError, match="expected an open directory descriptor"):
        approvals.read_scoring_run(directory, "fit", SHA)


def test_scoring_run_rejects_other_stages_and_missing_sha(public_root):
    root, _ = public_root
    with pytest.raises(approvals.AuthorityError, match="expected a bound matrix or fit run"):
        approvals.read_scoring_run(root.descriptor, "geometry", SHA)
    with pytest.raises(approvals.AuthorityError, match="expected a bound matrix or fit run"):
        approvals.read_scoring_run(root.descriptor, "fit")


@pytest.mark.parametrize("stage", ("matrix", "fit"))
def test_scoring_run_rejects_at_fdcwd_even_with_valid_cwd_evidence(public_root, monkeypatch, stage):
    root, directory = public_root
    marker = approvals.reserve_marker(root, stage, IDENTITY, SHA, authorization(stage))
    expected = write_outputs(directory, stage)
    reference = approvals.publish_index(root, stage, marker, expected)
    monkeypatch.chdir(directory)
    with pytest.raises(approvals.AuthorityError, match="expected an open directory descriptor"):
        approvals.read_scoring_run(-100, stage, reference["sha256"])
    assert (
        approvals.read_scoring_run(root.descriptor, stage, reference["sha256"]).reference
        == reference
    )


@pytest.mark.parametrize("kind", ("closed", "regular-file", "out-of-range"))
def test_scoring_run_rejects_invalid_descriptors_before_reading(tmp_path, monkeypatch, kind):
    def refuse_read(*_args):
        pytest.fail("an invalid descriptor reached the evidence reader")

    monkeypatch.setattr(approvals, "read_regular", refuse_read)
    with pytest.raises(approvals.AuthorityError, match="expected an open directory descriptor"):
        if kind == "out-of-range":
            approvals.read_scoring_run(1 << 200, "fit", SHA)
        elif kind == "closed":
            fd = approvals.open_directory(str(tmp_path))
            os.close(fd)
            approvals.read_scoring_run(fd, "fit", SHA)
        else:
            with (tmp_path / "file").open("wb") as stream:
                approvals.read_scoring_run(stream.fileno(), "fit", SHA)
