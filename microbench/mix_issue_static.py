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
from microbench.mix_issue_points import BODY_SIZES, MOTIFS, OPCODES, PAIRS

MIX_RATIOS = ((1, 3), (1, 1), (3, 1))
TOTAL_MIX_CHAINS = (4, 8)
PURE_CHAINS = (1, 2, 4, 8)


def balanced_recipe(opcodes, ratio, total_chains, body):
    """Emit the registered source motif and independent per-opcode round robins."""
    if body not in BODY_SIZES:
        raise ValueError("body must have a registered size")
    if len(opcodes) == 1:
        if opcodes[0] not in OPCODES or ratio != (1,) or total_chains not in PURE_CHAINS:
            raise ValueError("unregistered pure shape")
    elif opcodes not in PAIRS or ratio not in MIX_RATIOS or total_chains not in TOTAL_MIX_CHAINS:
        raise ValueError("unregistered mixed shape")
    quotas = tuple(total_chains * part // sum(ratio) for part in ratio)
    states = [0] * len(opcodes)
    recipe = []
    motif = MOTIFS[ratio]
    for i in range(body):
        j = motif[i % len(motif)]
        recipe.append((opcodes[j], states[j]))
        states[j] = (states[j] + 1) % quotas[j]
    return tuple(recipe)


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
