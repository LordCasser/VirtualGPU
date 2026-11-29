"""Public SASS operand forms and straight-line effects for mix issue auditing.

Unknown forms, implicit carries and predicated writes have no proved effect.
Only the instruction forms decoded here can take part in the terminal proof.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import product

REG = re.compile(r"U?R\d+")
CBANK = re.compile(r"c\[0x0\]\[(0x[0-9a-f]+)\]")
ADDRESS = re.compile(r"(?:desc\[(UR\d+)\])?\[(R\d+)\.64(?:\+(0x[0-9a-f]+))?\]")
TIMER = {"SR_CLOCKLO", "SR_GLOBALTIMERLO"}
SM = {"SR_VIRTUALSMID", "SR_SMID"}
CONVERGENCE = {"BSSY", "BSYNC", "BSSY.RECONVERGENT", "BSYNC.RECONVERGENT"}
COPY = {"MOV", "UMOV", "LDC", "ULDC", "LDCU"}
PAIR_COPY = {"LDC.64", "ULDC.64", "LDCU.64"}
WIDE = {"IMAD.WIDE.U32", "IMAD.WIDE.S32", "UIMAD.WIDE.U32"}
# Exact opcode and number of 32-bit words. Cache/scope does not alter
# the effective address or the value registers for these forms.
LOADS = {
    "LDG.E": 1,
    "LDG.E.CONSTANT": 1,
    "LDG.E.STRONG.SM": 1,
    "LDG.E.STRONG.GPU": 1,
    "LDG.E.STRONG.SYS": 1,
    "LDG.E.SYS": 1,
    "LDG.E.64": 2,
    "LDG.E.64.CONSTANT": 2,
    "LDG.E.64.STRONG.SM": 2,
    "LDG.E.64.STRONG.GPU": 2,
    "LDG.E.64.STRONG.SYS": 2,
    "LDG.E.128": 4,
    "LDG.E.128.CONSTANT": 4,
    "LDG.E.128.STRONG.SM": 4,
    "LDG.E.128.STRONG.GPU": 4,
    "LDG.E.128.STRONG.SYS": 4,
}
STORES = {
    "STG.E": 1,
    "STG.E.SYS": 1,
    "STG.E.STRONG.GPU": 1,
    "STG.E.EF": 1,
    "STG.E.64": 2,
    "STG.E.128": 4,
}
# For x:x, the high word of a left shift by 5 and the low word of
# a right shift by 27 both yield (x << 5) | (x >> 27) in 32 bits.
# Neither SASS spelling has been confirmed in this study's output.
# Bind each candidate to the pinned PTX and rely on correct lowering.
ROTATE = {
    "SHF.L.W.U32.HI": "0x5",
    "SHF.R.W.U32": "0x1b",
}


def literal(word):
    if word in ("RZ", "URZ"):
        return 0
    if re.fullmatch(r"-?0x[0-9a-f]+", word):
        return int(word, 16) & 0xFFFFFFFF
    return None


def scalar(word):
    return REG.fullmatch(word) or CBANK.fullmatch(word) or literal(word) is not None


def registers(first, width):
    reg = re.fullmatch(r"(U?R)(\d+)", first)
    if reg is None:
        raise ValueError(f"invalid register range {first}")
    return tuple(f"{reg[1]}{int(reg[2]) + i}" for i in range(width))


@dataclass(frozen=True)
class Effect:
    kind: str
    reads: tuple
    writes: tuple
    operand: str | None = None


def effect(insn):
    """Declare all explicitly supported reads and writes, including both 64-bit words."""
    a = insn.operands
    op = insn.op
    if insn.pred and op not in {"BRA", "BRA.U"}:
        raise ValueError("predicated write or control instruction")
    if op in COPY | PAIR_COPY and len(a) == 2:
        width = 2 if op in PAIR_COPY else 1
        destination = registers(a[0], width)
        if not scalar(a[1]):
            raise ValueError("unverified scalar copy source")
        source = (a[1],)
        if width == 2:
            if REG.fullmatch(a[1]):
                source = registers(a[1], 2)
            elif (slot := CBANK.fullmatch(a[1])) is not None:
                source = (a[1], f"c[0x0][0x{int(slot[1], 16) + 4:x}]")
            else:
                raise ValueError("unverified 64-bit load source")
        return Effect("copy", source, destination)
    if (
        op == "IMAD.MOV.U32"
        and len(a) == 4
        and all(word in {"RZ", "URZ"} for word in a[1:3])
        and scalar(a[3])
    ):
        return Effect("copy", (a[3],), registers(a[0], 1))
    if (
        op in ("S2R", "S2UR")
        and len(a) == 2
        and a[1] in SM | {"SR_TID.X", "SR_CTAID.X", "SR_NTID.X"}
    ):
        return Effect("special", (a[1],), registers(a[0], 1))
    if op == "CS2R" and len(a) == 2 and a[1] in TIMER:
        return Effect("clock", (a[1],), registers(a[0], 2))
    if op in WIDE and len(a) == 4:
        if REG.fullmatch(a[3]):
            pair = registers(a[3], 2)
        elif (slot := CBANK.fullmatch(a[3])) is not None:
            pair = (a[3], f"c[0x0][0x{int(slot[1], 16) + 4:x}]")
        else:
            raise ValueError("unverified wide addend")
        if not all(scalar(word) for word in a[1:3]):
            raise ValueError("unverified wide multiplier operand")
        return Effect("wide", (*a[1:3], *pair), registers(a[0], 2))
    if op in ("IMAD", "IMAD.U32", "UIMAD") and len(a) == 4 and all(scalar(word) for word in a[1:]):
        return Effect("index", tuple(a[1:]), registers(a[0], 1))
    if op in ("IADD3", "UIADD3") and (
        len(a) == 4 or len(a) == 6 and a[1:3] in (["PT", "PT"], ["UPT", "UPT"])
    ):
        if not all(scalar(word) for word in a[-3:]):
            raise ValueError("unverified addition operand")
        return Effect("add", tuple(a[-3:]), registers(a[0], 1))
    if op in LOADS | STORES and len(a) == 2:
        addr = ADDRESS.fullmatch(a[1 if op in LOADS else 0])
        if addr is None:
            raise ValueError("unverified global address form")
        words = LOADS[op] if op in LOADS else STORES[op]
        value_reg = a[0 if op in LOADS else 1]
        values = ("RZ",) * words if value_reg == "RZ" else registers(value_reg, words)
        if op in LOADS and value_reg == "RZ":
            raise ValueError("load destination is the zero register")
        address_registers = (*registers(addr[2], 2), *([addr[1]] if addr[1] else []))
        return Effect(
            "load" if op in LOADS else "store",
            address_registers if op in LOADS else (*address_registers, *values),
            values if op in LOADS else (),
            addr[0],
        )
    if op in ROTATE and len(a) == 4 and a[1] == a[3] and REG.fullmatch(a[1]) and a[2] == ROTATE[op]:
        return Effect("rotate", (a[1],), registers(a[0], 1), a[2])
    if op == "LOP3.LUT" and len(a) == 6 and a[-1] == "!PT" and literal(a[-2]) is not None:
        if not all(scalar(word) for word in a[1:4]) or not 0 <= literal(a[-2]) <= 255:
            raise ValueError("invalid LUT")
        return Effect("lut", tuple(a[1:4]), registers(a[0], 1), a[-2])
    if op == "XOR" and len(a) == 3 and all(scalar(word) for word in a[1:]):
        return Effect("lut", (*a[1:], "RZ"), registers(a[0], 1), "0x3c")
    if re.fullmatch(r"U?ISETP\.(LT|GE|GT|LE)\.U32\.AND", op) and len(a) == 5:
        if (
            (a[1], a[4]) not in (("PT", "PT"), ("UPT", "UPT"))
            or not re.fullmatch(r"U?P\d+", a[0])
            or not all(scalar(word) for word in a[2:4])
        ):
            raise ValueError("terminal compare has additional predicate effects")
        return Effect("compare", tuple(a[2:4]), (a[0],), op.split(".")[1])
    if (
        op in {"SEL", "USEL"}
        and len(a) == 4
        and all(scalar(word) for word in a[1:3])
        and re.fullmatch(r"!?U?P\d+", a[3])
    ):
        return Effect("select", tuple(a[1:]), registers(a[0], 1))
    if op in CONVERGENCE:
        lanes = a if op.startswith("BSSY") else a[:1]
        if not lanes or not re.fullmatch(r"B\d+", lanes[0]):
            raise ValueError("unverified convergence barrier")
        if op.startswith("BSSY") and len(a) == 2 and literal(a[1]) is not None:
            return Effect("join_set", (), (a[0],), a[1])
        if op.startswith("BSYNC") and len(a) == 1:
            return Effect("join", (a[0],), ())
        raise ValueError("unverified convergence operand form")
    if op in ("BRA", "BRA.U"):
        guard = insn.pred.removeprefix("@")
        if op == "BRA.U" and len(a) == 2 and not guard:
            guard = a[0]
        elif len(a) != 1:
            raise ValueError("unverified branch operand form")
        if literal(a[-1]) is None or (guard and not re.fullmatch(r"!?U?P\d+", guard)):
            raise ValueError("unverified branch target or predicate")
        return Effect("branch", (guard,) if guard else (), (), a[-1])
    if op in ("NOP", "EXIT") and not insn.args:
        return Effect(op.lower(), (), ())
    raise ValueError(f"unsupported instruction form: {op} {insn.args}")


@dataclass(frozen=True)
class Address:
    root: str
    index: tuple = ()
    offset: int = 0


@dataclass(frozen=True)
class WordPair:
    value: object
    high: bool


@dataclass(frozen=True)
class InputWord:
    address: Address


@dataclass(frozen=True)
class Fold:
    salt: Address
    chains: tuple = ()
    rotated: bool = False


@dataclass
class State:
    constants: dict
    registers: dict = field(default_factory=dict)

    def fork(self):
        return State(self.constants, self.registers.copy())

    def read(self, name):
        if name is None:
            return None
        if (value := literal(name)) is not None:
            return value
        return self.registers.get(
            name, self.constants.get(name, ("cbank", name) if CBANK.fullmatch(name) else None)
        )

    def write(self, names, values):
        self.registers.update(zip(names, values, strict=True))

    def pair(self, names, value):
        self.write(names, (WordPair(value, False), WordPair(value, True)))

    def read_pair(self, names):
        low, high = (self.read(name) for name in names)
        if isinstance(low, WordPair) and not low.high and high == WordPair(low.value, True):
            return low.value
        return None


def address_value(state, instruction):
    address = ADDRESS.fullmatch(instruction.operand)
    value = state.read_pair(registers(address[2], 2))
    if not isinstance(value, Address):
        return None
    return Address(
        value.root, value.index, value.offset + (literal(address[3]) if address[3] else 0)
    )


def apply_address_instruction(state, decoded):
    """Track exact paired pointer words and address arithmetic without guessing roots."""
    values = tuple(state.read(reg) for reg in decoded.reads)
    if decoded.kind == "copy":
        state.write(decoded.writes, values)
    elif decoded.kind == "special":
        state.write(decoded.writes, (("special", decoded.reads[0]),))
    elif decoded.kind == "index":
        state.write(
            decoded.writes, (("index", *values) if all(v is not None for v in values) else None,)
        )
    elif decoded.kind == "add":
        symbolic = [v for v in values if not isinstance(v, int)]
        if (
            len(symbolic) == 1
            and symbolic[0] is not None
            and sum(v for v in values if isinstance(v, int)) == 0
        ):
            state.write(decoded.writes, (symbolic[0],))
        elif all(isinstance(v, int) for v in values):
            state.write(decoded.writes, (sum(values) & 0xFFFFFFFF,))
        else:
            state.write(decoded.writes, (None,))
    elif decoded.kind == "wide":
        base = state.read_pair(decoded.reads[2:])
        left, right = values[:2]
        if isinstance(left, int) and not isinstance(right, int):
            left, right = right, left
        address = None
        if isinstance(base, Address) and isinstance(right, int):
            if isinstance(left, int):
                address = Address(base.root, base.index, base.offset + left * right)
            elif isinstance(left, tuple) and not base.index and right == 48:
                address = Address(base.root, left, base.offset)
        state.pair(decoded.writes, address)
    else:
        raise ValueError("non-address instruction in address evaluation")


def exact_xor_lut(decoded, values):
    """Prove exactly two logical inputs by evaluating the public LUT bit truth table.

    Aliased inputs share a variable. An unknown is independent of everything
    else, and a constant is evaluated at its actual value for every bit.
    """
    candidates = [
        v
        for v in values
        if isinstance(v, Fold)
        and v.rotated
        or isinstance(v, tuple)
        and len(v) == 2
        and v[0] == "chain"
    ]
    folds = [v for v in candidates if isinstance(v, Fold)]
    chains = [v[1] for v in candidates if isinstance(v, tuple)]
    if len(set(folds)) != 1 or len(set(chains)) != 1:
        raise ValueError("fold LUT does not have one rotated state and one chain")
    left, chain = folds[0], chains[0]
    if chain in left.chains:
        raise ValueError("chain enters the terminal fold twice")
    right = ("chain", chain)
    terms = [v if v is not None else ("unknown", i) for i, v in enumerate(values)]
    variables = tuple(dict.fromkeys(v for v in terms if not isinstance(v, int)))
    lut = literal(decoded.operand)
    for assignment in product((0, 1), repeat=len(variables)):
        bits = dict(zip(variables, assignment, strict=True))
        for i in range(32):
            actual = [((term >> i) & 1) if isinstance(term, int) else bits[term] for term in terms]
            index = actual[0] * 4 + actual[1] * 2 + actual[2]
            if (lut >> index) & 1 != bits[left] ^ bits[right]:
                raise ValueError("terminal LUT omits, cancels or changes a required XOR input")
    return Fold(left.salt, (*left.chains, chain))


@dataclass(frozen=True)
class Seed:
    field: InputWord
    mask: int


def seed_lut(decoded, values):
    """Recognize a seed word XOR a fixed 32-bit mask without trusting the LUT operands."""
    variables = {
        value.field if isinstance(value, Seed) else value
        for value in values
        if not isinstance(value, int)
    }
    if len(variables) != 1 or not isinstance(field := next(iter(variables)), InputWord):
        return None
    terms = [Seed(value, 0) if isinstance(value, InputWord) else value for value in values]
    mask = 0
    table = literal(decoded.operand)
    for bit in range(32):
        output = []
        for variable in (0, 1):
            bits = [((word if isinstance(word, int) else word.mask) >> bit) & 1 for word in terms]
            bits = [
                bit_value ^ variable if isinstance(word, Seed) else bit_value
                for bit_value, word in zip(bits, terms, strict=True)
            ]
            output.append((table >> (bits[0] * 4 + bits[1] * 2 + bits[2])) & 1)
        if output[0] == output[1]:
            return None
        mask |= output[0] << bit
    return Seed(field, mask)
