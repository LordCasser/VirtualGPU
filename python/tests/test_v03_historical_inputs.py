"""Verify historical evidence binding using only synthetic inputs."""

import hashlib

import pytest

from validation import v03_historical_inputs as inputs
from validation.v03_historical_inputs import _verified_copy

REPORT = "reports/results/historical/case-session-1.json"
INDEX = "index/example.json"


def make_manifest(root, paths):
    data = "".join(f"{hashlib.sha256(raw).hexdigest()}  {path}\n" for path, raw in paths).encode()
    (root / "SHA256SUMS").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def archive(tmp_path):
    # The fixed directory name includes v03. Entries below it cannot.
    root = tmp_path / "v03-historical-inputs"
    files = [(REPORT, b'{"split":"holdout"}'), (INDEX, b"{}")]
    for name, data in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    digest = make_manifest(root, files)
    return root, digest


def test_exact_inventory_preserves_original_split_bytes(archive):
    root, digest = archive
    source = _verified_copy(root, digest, 1)
    assert source.manifest_sha256 == digest
    assert source.read(REPORT) == b'{"split":"holdout"}'
    with pytest.raises(ValueError, match="absent from"):
        source.read("index/unlisted.json")


@pytest.mark.parametrize(
    "mutation", ["missing", "extra", "content", "index", "manifest", "symlink"]
)
def test_reject_changed_archive(archive, mutation):
    root, digest = archive
    report = root / REPORT
    if mutation == "missing":
        report.unlink()
    elif mutation == "extra":
        (report.parent / "extra.json").write_bytes(b"{}")
    elif mutation == "content":
        report.write_bytes(b"{}")
    elif mutation == "index":
        (root / INDEX).write_bytes(b"[]")
    elif mutation == "manifest":
        (root / "SHA256SUMS").write_bytes(b"")
    else:
        report.unlink()
        report.symlink_to(root / INDEX)
    with pytest.raises(ValueError):
        _verified_copy(root, digest, 1)


@pytest.mark.parametrize(
    "name",
    (
        "reports/results/v03-gemm/case.json",
        "index/V03-profile.json",
        "reports/results/v0.3/case.json",
        "index/V0.3-profile.json",
        "../outside.json",
        "/outside.json",
    ),
)
def test_reject_unapproved_path_even_if_listed(archive, name):
    root, _ = archive
    digest = make_manifest(root, [(name, b"{}")])
    with pytest.raises(ValueError, match="Unapproved historical input path"):
        _verified_copy(root, digest, 1)


def test_recheck_report_after_initial_verification(archive):
    root, digest = archive
    source = _verified_copy(root, digest, 1)
    (root / REPORT).write_bytes(b'{"split":"development"}')
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        source.read(REPORT)


def test_public_verifier_requires_caller_supplied_copy(archive, monkeypatch):
    root, digest = archive
    monkeypatch.setattr(inputs, "MANIFEST_SHA256", digest)
    monkeypatch.setattr(inputs, "REPORT_COUNT", 1)
    assert inputs.verify_historical_inputs(root).read(REPORT) == b'{"split":"holdout"}'
    with pytest.raises(TypeError):
        inputs.verify_historical_inputs()


def test_archive_errors_do_not_expose_caller_paths(tmp_path):
    unavailable = tmp_path / "unavailable"
    with pytest.raises(ValueError, match="Unable to verify") as exc:
        inputs.verify_historical_inputs(unavailable)
    assert str(unavailable) not in str(exc.value)
    assert exc.value.__suppress_context__


def test_reject_symlinked_report_directory(archive):
    root, digest = archive
    directory = (root / REPORT).parent
    moved = directory.with_name("moved")
    directory.rename(moved)
    directory.symlink_to(moved, target_is_directory=True)
    with pytest.raises(ValueError, match="Unexpected historical report entry"):
        _verified_copy(root, digest, 1)
