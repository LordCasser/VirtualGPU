"""The registered full and 1:1-only mix-study inventories."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import product

BODY_SIZES = (256, 512)
CALIBRATION = "calibration"
JUDGMENT = "judgment"
OPCODES = ("FFMA", "FADD", "FMUL", "IADD3", "LOP3")
FP_OPCODES = frozenset(("FFMA", "FADD", "FMUL"))
INT_OPCODES = frozenset(("IADD3", "LOP3"))
PAIRS = (
    ("FFMA", "LOP3"),
    ("FADD", "IADD3"),
    ("FMUL", "IADD3"),
    ("IADD3", "LOP3"),
    ("FADD", "LOP3"),
)
MOTIFS = {
    (1,): (0,),
    (1, 3): (0, 1, 1, 1),
    (1, 1): (0, 1, 0, 1),
    (3, 1): (0, 0, 0, 1),
}
MIX_RATIOS = ((1, 3), (1, 1), (3, 1))
TOTAL_MIX_CHAINS = (4, 8)
PURE_CHAINS = (1, 2, 4, 8)


def validate_selection(selection):
    if (
        not isinstance(selection, dict)
        or selection.keys() != {"mode", "static_qualification_sha256"}
        or selection["mode"] not in ("full", "one_to_one")
        or not isinstance(selection["static_qualification_sha256"], str)
        or not re.fullmatch(r"[0-9a-f]{64}", selection["static_qualification_sha256"])
    ):
        raise ValueError("an independently approved static inventory selection is required")


def balanced_recipe(opcodes, ratio, total_chains, body):
    if body not in BODY_SIZES:
        raise ValueError("unregistered payload body size")
    if len(opcodes) == 1:
        if opcodes[0] not in OPCODES or ratio != (1,) or total_chains not in PURE_CHAINS:
            raise ValueError("unregistered pure shape")
    elif opcodes not in PAIRS or ratio not in MIX_RATIOS or total_chains not in TOTAL_MIX_CHAINS:
        raise ValueError("unregistered mixed shape")
    quotas = tuple(total_chains * part // sum(ratio) for part in ratio)
    states = [0] * len(opcodes)
    result = []
    motif = MOTIFS[ratio]
    for i in range(body):
        op = motif[i % len(motif)]
        result.append((opcodes[op], states[op]))
        states[op] = (states[op] + 1) % quotas[op]
    return tuple(result)


@dataclass(frozen=True)
class Point:
    kind: str
    opcodes: tuple[str, ...]
    ratio: tuple[int, ...]
    warps: int
    chains: int

    @property
    def id(self) -> str:
        ops = "-".join(op.lower() for op in self.opcodes)
        ratio = "-".join(str(n) for n in self.ratio)
        return f"{self.kind}-{ops}-r{ratio}-w{self.warps}-c{self.chains}"

    @property
    def stratum_id(self) -> str | None:
        if self.kind != "mixed":
            return None
        ops = "-".join(op.lower() for op in self.opcodes)
        return f"{ops}-c{self.chains}"

    def recipe(self, body: int) -> tuple[tuple[str, int], ...]:
        """A warp's ordered (opcode, per-opcode chain number) for one trip."""
        return balanced_recipe(self.opcodes, self.ratio, self.chains, body)


def points(phase: str, *, selection: dict) -> tuple[Point, ...]:
    validate_selection(selection)
    if phase == CALIBRATION:
        throughput = (
            Point("throughput", (op,), (1,), warps, 8)
            for op, warps in product(OPCODES, (1, 2, 4, 8, 16, 32))
        )
        latency = (Point("latency", (op,), (1,), 1, 1) for op in OPCODES)
        return (*throughput, *latency)
    if phase == JUDGMENT:
        ratios = MIX_RATIOS if selection["mode"] == "full" else ((1, 1),)
        mixed = (
            Point("mixed", pair, ratio, warps, chains)
            for pair, ratio, warps, chains in product(
                PAIRS, ratios, (2, 8, 16, 32), TOTAL_MIX_CHAINS
            )
        )
        regression = (
            Point("regression", (op,), (1,), warps, chains)
            for op, warps, chains in product(OPCODES, (8, 32), (2, 4))
        )
        return (*mixed, *regression)
    raise ValueError(f"unregistered mix issue phase: {phase}")


def physical_inventory(phase: str, *, selection: dict) -> frozenset[tuple[str, int]]:
    return frozenset(
        (point.id, body) for point, body in product(points(phase, selection=selection), BODY_SIZES)
    )
