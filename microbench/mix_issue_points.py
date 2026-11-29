"""The single inventory and ordered body definitions for the registered mix study."""

from __future__ import annotations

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

    def recipe(self, body: int) -> tuple[tuple[str, int], ...]:
        """A warp's ordered (opcode, per-opcode chain number) for one trip."""
        if body not in BODY_SIZES:
            raise ValueError(f"unregistered payload body size: {body}")
        motif = MOTIFS[self.ratio]
        next_chain = [0] * len(self.opcodes)
        result = []
        for i in range(body):
            op = motif[i % len(motif)]
            result.append((self.opcodes[op], next_chain[op]))
            next_chain[op] = (next_chain[op] + 1) % self.chains
        return tuple(result)


def points(phase: str) -> tuple[Point, ...]:
    if phase == CALIBRATION:
        throughput = (
            Point("throughput", (op,), (1,), warps, 8)
            for op, warps in product(OPCODES, (1, 2, 4, 8, 16, 32))
        )
        latency = (Point("latency", (op,), (1,), 1, 1) for op in OPCODES)
        return (*throughput, *latency)
    if phase == JUDGMENT:
        mixed = (
            Point("mixed", pair, ratio, warps, chains)
            for pair, ratio, warps, chains in product(
                PAIRS, ((1, 3), (1, 1), (3, 1)), (2, 8, 16, 32), (1, 8)
            )
        )
        regression = (
            Point("regression", (op,), (1,), warps, chains)
            for op, warps, chains in product(OPCODES, (8, 32), (2, 4))
        )
        return (*mixed, *regression)
    raise ValueError(f"unregistered mix issue phase: {phase}")


def physical_inventory(phase: str) -> frozenset[tuple[str, int]]:
    return frozenset((point.id, body) for point, body in product(points(phase), BODY_SIZES))
