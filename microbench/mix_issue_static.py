"""Generate the candidate bodies for the offline balanced-chain SASS check.

This matrix describes one compile-time function per variant. It does not
select a capture inventory or start a compiler or a CUDA process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

from microbench.mix_issue_kernel import CUDA_HEADER, emit_kernel
from microbench.mix_issue_points import (
    BODY_SIZES,
    MIX_RATIOS,
    OPCODES,
    PAIRS,
    PURE_CHAINS,
    TOTAL_MIX_CHAINS,
    balanced_recipe,
)


def static_matrix():
    """The complete pre-selection matrix, independent of the eventual fallback."""
    pure = (((op,), (1,), chains) for op, chains in product(OPCODES, PURE_CHAINS))
    mixed = product(PAIRS, MIX_RATIOS, TOTAL_MIX_CHAINS)
    result = {}
    for (opcodes, ratio, chains), body in product((*pure, *mixed), BODY_SIZES):
        names = "_".join(op.lower() for op in opcodes)
        split = "".join(str(part) for part in ratio)
        name = f"mix_{names}_r{split}_c{chains}_b{body}"
        result[name] = {
            "opcodes": opcodes,
            "ratio": ratio,
            "chains": chains,
            "body": body,
            "recipe": balanced_recipe(opcodes, ratio, chains, body),
        }
    return result


def generate(output):
    variants = static_matrix()
    source = "\n".join(
        (CUDA_HEADER, *(emit_kernel(name, spec["recipe"]) for name, spec in variants.items()))
    ).encode()
    descriptor = {
        "type": "mix-issue-static-matrix-v1",
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "variants": variants,
    }
    output.mkdir(exist_ok=False)
    (output / "mix_issue.cu").write_bytes(source)
    (output / "matrix.json").write_text(json.dumps(descriptor, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.output)


if __name__ == "__main__":
    main()
