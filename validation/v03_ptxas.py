"""Validate a private ptxas pin and the registered argument templates."""

import base64
import hashlib
import os
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

TARGETS = {"sm_89": ("ptxas", "sm_89"), "sm_121": ("ptxas-blackwell", "sm_121a")}


@dataclass(frozen=True)
class PtxasPin:
    path: Path
    digest: str
    version_output: bytes
    target: str

    def file_identity(self):
        basename, _ = TARGETS[self.target]
        if (
            not self.path.is_absolute()
            or self.path.name != basename
            or self.path.resolve(strict=True) != self.path
        ):
            raise ValueError("The frozen ptxas path must identify the regular bundled executable")
        fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or not info.st_mode & 0o111:
                raise ValueError("The frozen ptxas file is not a regular executable")
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            current = self.path.stat(follow_symlinks=False)
            identity = _identity(info)
            if _identity(current) != identity or _identity(os.fstat(stream.fileno())) != identity:
                raise ValueError("The frozen ptxas file changed during verification")
        if digest != self.digest:
            raise ValueError("Frozen ptxas SHA-256 mismatch")
        return identity

    def probe_version(self, *, tool_outputs=None):
        identity = self.file_identity()
        completed = subprocess.run(
            [os.fspath(self.path), "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        output = completed.stdout
        if tool_outputs is not None:
            tool_outputs.append(
                {
                    "tool": f"{self.target}:{self.path.name}",
                    "output_base64": base64.b64encode(output).decode("ascii"),
                }
            )
        if completed.returncode != 0:
            raise ValueError("The frozen ptxas --version command failed")
        self.check_version(output)
        if self.file_identity() != identity:
            raise ValueError("The frozen ptxas changed while probing its version")
        return identity

    def check_version(self, raw):
        if not raw or raw != self.version_output:
            raise ValueError("The complete ptxas version output differs from its freeze")

    def check_command(self, argv):
        if not isinstance(argv, (list, tuple)) or not argv or argv[0] != os.fspath(self.path):
            raise ValueError("An unregistered external program was requested")
        if list(argv[1:]) == ["--version"]:
            return
        _, target_sm = TARGETS[self.target]
        expected = ["-lineinfo", "-v", "--regAllocOptLevel=2", f"--gpu-name={target_sm}"]
        if len(argv) != 8 or list(argv[1:5]) != expected or argv[6] != "-o":
            raise ValueError("The ptxas command differs from the registered template")
        source, output = Path(argv[5]), Path(argv[7])
        if (
            not source.is_absolute()
            or not output.is_absolute()
            or source.parent != output.parent
            or source.suffix != ".ptx"
            or output.suffix not in (".cubin", ".o")
        ):
            raise ValueError("The ptxas command requires paired absolute temporary files")


def _identity(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )
