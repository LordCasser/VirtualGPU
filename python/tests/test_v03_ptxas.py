"""Validate the toolchain pin with a local synthetic executable."""

import base64
from dataclasses import replace

import pytest

from validation.holdout import sha256
from validation.v03_ptxas import PtxasPin

VERSION = b"ptxas fixture full output\nrelease 13.4\n"


@pytest.fixture
def pinned(tmp_path):
    tool = tmp_path / "ptxas-blackwell"
    raw = b"#!/bin/sh\nprintf 'ptxas fixture full output\\nrelease 13.4\\n'\n"
    tool.write_bytes(raw)
    tool.chmod(0o700)
    return PtxasPin(tool, sha256(raw), VERSION, "sm_121")


def test_pin_verifies_exact_file_command_and_complete_version(tmp_path, pinned):
    from subprocess import check_output

    before = pinned.file_identity()
    command = [str(pinned.path), "--version"]
    pinned.check_command(command)
    pinned.check_version(check_output(command))
    assert before == pinned.file_identity()
    for suffix in (".o", ".cubin"):
        pinned.check_command(
            [
                str(pinned.path),
                "-lineinfo",
                "-v",
                "--regAllocOptLevel=2",
                "--gpu-name=sm_121a",
                str(tmp_path / "temporary.ptx"),
                "-o",
                str(tmp_path / ("temporary" + suffix)),
            ]
        )


def test_wrong_path_and_subprocess_are_rejected(tmp_path, pinned):
    with pytest.raises(ValueError, match="unregistered external program"):
        pinned.check_command(["ptxas-blackwell", "--version"])
    with pytest.raises(ValueError, match="unregistered external program"):
        pinned.check_command(["/usr/bin/python3", "-m", "different"])
    alias = tmp_path / "alias"
    alias.mkdir()
    link = alias / pinned.path.name
    link.symlink_to(pinned.path)
    with pytest.raises(ValueError, match="frozen ptxas path"):
        replace(pinned, path=link).file_identity()


def test_mismatched_sha_and_shortened_version_are_rejected(pinned):
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        replace(pinned, digest="0" * 64).file_identity()
    with pytest.raises(ValueError, match="complete ptxas version"):
        pinned.check_version(b"release 13.4\n")


def test_identity_check_distinguishes_same_bytes_replacement(tmp_path, pinned):
    identity = pinned.file_identity()
    replacement = tmp_path / "replacement"
    replacement.write_bytes(pinned.path.read_bytes())
    replacement.chmod(0o700)
    replacement.replace(pinned.path)
    assert pinned.file_identity() != identity


def test_probe_version_preserves_merged_stream_order_and_single_output_field(tmp_path):
    """DECISIONS-35 item 3: merged stderr->stdout real order is preserved and recorded as one field."""
    # Interleaved stderr/stdout/stderr (E, O, F) must yield real merged order b"EOF", not b"OEF".
    tool = tmp_path / "ptxas"
    raw = b"#!/bin/sh\nprintf 'E' >&2\nprintf 'O'\nprintf 'F' >&2\n"
    tool.write_bytes(raw)
    tool.chmod(0o700)
    pin = PtxasPin(tool, sha256(raw), b"EOF", "sm_89")
    captured = []
    stamp = pin.probe_version(tool_outputs=captured)
    assert stamp == pin.file_identity()
    assert captured == [
        {
            "tool": "sm_89:ptxas",
            "output_base64": base64.b64encode(b"EOF").decode("ascii"),
        }
    ]
    assert str(tmp_path) not in captured[0]["tool"]

    # Reordered stdout+stderr concatenation ("OEF") must be rejected against real merged stream ("EOF").
    wrong_order_pin = PtxasPin(tool, sha256(raw), b"OEF", "sm_89")
    with pytest.raises(ValueError, match="complete ptxas version"):
        wrong_order_pin.probe_version()

    fail_raw = b"#!/bin/sh\nprintf 'E' >&2\nprintf 'O'\nexit 7\n"
    fail_dir = tmp_path / "faildir"
    fail_dir.mkdir()
    reg_fail = fail_dir / "ptxas"
    reg_fail.write_bytes(fail_raw)
    reg_fail.chmod(0o700)
    fail_pin = PtxasPin(reg_fail, sha256(fail_raw), b"EO", "sm_89")
    fail_captured = []
    with pytest.raises(ValueError, match="--version command failed"):
        fail_pin.probe_version(tool_outputs=fail_captured)
    assert fail_captured == [
        {
            "tool": "sm_89:ptxas",
            "output_base64": base64.b64encode(b"EO").decode("ascii"),
        }
    ]
