"""Check the installed wheel's native extension and bundled profile files."""

import hashlib
import json
from pathlib import Path

import virtualgpu
from virtualgpu import _core


def main() -> None:
    print("virtualgpu", virtualgpu.__version__)
    for name in ("kernel_ir", "gpu_profile"):
        assert "$schema" in json.loads(_core.schema(name)), name

    source = Path(__file__).resolve().parents[1] / "profiles"
    expected = {p.stem: p for p in source.glob("*.json")}
    profiles = virtualgpu.list_profiles()
    assert profiles == sorted(expected), (profiles, sorted(expected))
    for name in profiles:
        installed = hashlib.sha256(virtualgpu.profile_path(name).read_bytes()).digest()
        assert installed == hashlib.sha256(expected[name].read_bytes()).digest(), name


if __name__ == "__main__":
    main()
