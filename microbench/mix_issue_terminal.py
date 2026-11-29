"""Prove timed SASS paths and the provenance of all stored sample words."""

from microbench.mix_issue_points import FP_OPCODES
from microbench.mix_issue_semantics import (
    LOADS,
    Address,
    Fold,
    InputWord,
    Seed,
    State,
    WordPair,
    address_value,
    apply_address_instruction,
    effect,
    exact_xor_lut,
    literal,
    seed_lut,
)

ADDRESS_OPS = {"copy", "special", "wide", "index", "add"}
START = ("SR_CLOCKLO", "SR_GLOBALTIMERLO")
END = START[::-1]


def prove_entry(rows, parameters):
    constants = {
        slot: WordPair(Address(root), bool(i))
        for root in ("input", "output")
        for i, slot in enumerate(parameters[root])
    }
    constants[parameters["trip"]] = ("trip_count",)
    state = State(constants)
    starts = []
    synced = False
    loaded = set()
    for row in rows:
        if row.op in {"BAR.SYNC", "BAR.SYNC.DEFER_BLOCKING"} and not row.pred and row.args == "0x0":
            if starts or synced:
                raise ValueError("unexpected entry synchronization")
            synced = True
            continue
        decoded = effect(row)
        kind = decoded.kind
        if kind == "load" and not starts:
            address = address_value(state, decoded)
            if not address or address.root != "input" or not address.index:
                raise ValueError("input load has unverified record provenance")
            fields = [
                Address(address.root, address.index, address.offset + 4 * i)
                for i in range(len(decoded.writes))
            ]
            if any(field.offset not in range(0, 48, 4) for field in fields):
                raise ValueError("input load is outside the record")
            state.write(decoded.writes, tuple(InputWord(field) for field in fields))
            loaded.update(fields)
        elif (
            kind == "clock"
            and synced
            and len(starts) < 2
            and decoded.reads == (START[len(starts)],)
        ):
            starts.append(row.pc)
            state.pair(decoded.writes, ("start", decoded.reads[0], row.pc))
        elif kind in ADDRESS_OPS:
            apply_address_instruction(state, decoded)
        elif kind == "lut" and not starts:
            seed = seed_lut(decoded, tuple(state.read(reg) for reg in decoded.reads))
            state.write(decoded.writes, (seed,))
        elif kind != "nop":
            raise ValueError("unsupported entry instruction or unbracketed start markers")
    if len(starts) != 2:
        raise ValueError("missing start markers")
    return state, tuple(starts), loaded


def predicate_direction(decoded, state, ordered_chains, loaded, input_index):
    left, right = tuple(state.read(reg) for reg in decoded.reads)
    op = decoded.operand
    if isinstance(right, Fold):
        left, right = right, left
        op = {"LT": "GT", "GE": "LE", "GT": "LT", "LE": "GE"}[op]
    if (
        not isinstance(left, Fold)
        or left.rotated
        or left.chains != ordered_chains
        or left.salt.index != input_index
        or left.salt.offset != 40
        or left.salt not in loaded
        or not isinstance(right, InputWord)
        or right.address != Address("input", left.salt.index, 44)
        or right.address not in loaded
        or op not in {"LT", "GE"}
    ):
        raise ValueError("predicate lacks every final chain or independent same-record inputs")
    return left, op == "LT"


def walk_marker_path(rows, first, state, checksum, tag, starts):
    pc = first
    markers = []
    stores = {}
    join = None
    trace = []
    epilogue = []
    visited = set()
    back_jumps = []
    store_rows = []
    while pc in rows and pc not in visited:
        visited.add(pc)
        row = rows[pc]
        decoded = effect(row)
        kind = decoded.kind
        if kind == "clock" and len(markers) < 2 and decoded.reads == (END[len(markers)],):
            markers.append(pc)
            state.pair(decoded.writes, ("end", decoded.reads[0], pc))
        elif kind in {"copy", "nop"} or (len(markers) == 2 and kind in ADDRESS_OPS):
            if kind != "nop":
                if kind == "special" and decoded.reads[0] not in {"SR_SMID", "SR_VIRTUALSMID"}:
                    raise ValueError("unverified special-register read after marker")
                apply_address_instruction(state, decoded)
        elif kind == "select" and len(markers) == 2:
            left, right, guard = decoded.reads
            value = state.read(guard.lstrip("!"))
            if not isinstance(value, bool):
                raise ValueError("data select uses an unverified predicate")
            state.write(
                decoded.writes, (state.read(left if value != guard.startswith("!") else right),)
            )
        elif kind == "join" and len(markers) == 2 and join is None:
            join = (decoded.reads[0], pc)
        elif kind == "store" and len(markers) == 2:
            store_rows.append(row.report())
            address = address_value(state, decoded)
            inputs = decoded.reads[3 if decoded.operand.startswith("desc[") else 2 :]
            if not address or address.root != "output" or address.index != checksum.salt.index:
                raise ValueError("store does not use the output parameter and sample index")
            for i, reg in enumerate(inputs):
                field = address.offset + 4 * i
                if field in stores:
                    raise ValueError("overlapping output stores")
                stores[field] = state.read(reg)
        elif (
            kind == "branch"
            and not decoded.reads
            and (target := literal(decoded.operand)) in rows
            and (target > pc or len(markers) == 2)
        ):
            (trace if len(markers) < 2 else epilogue).append(row.op)
            if target < pc:
                back_jumps.append((pc, target))
            pc = target
            continue
        elif kind == "exit" and len(markers) == 2:
            break
        else:
            raise ValueError("unverified marker path operation or premature synchronization/store")
        (trace if len(markers) < 2 or kind == "clock" else epilogue).append(row.op)
        pc += 16
    else:
        raise ValueError("marker path does not reach an EXIT")
    expected = {
        offset + 4 * i: WordPair(value, bool(i))
        for offset, value in (
            (0, ("start", START[0], starts[0])),
            (8, ("end", END[1], markers[1])),
            (16, ("start", START[1], starts[1])),
            (24, ("end", END[0], markers[0])),
        )
        for i in range(2)
    }
    expected.update({32: stores.get(32), 36: checksum, 40: tag})
    if stores.get(44) == 0:
        expected[44] = 0
    if (
        stores.get(32) not in {("special", "SR_SMID"), ("special", "SR_VIRTUALSMID")}
        or stores != expected
    ):
        raise ValueError("stored offsets or values do not match the registered sample")
    return {
        "markers": markers,
        "ops": trace,
        "epilogue": epilogue,
        "join": join,
        "back_jumps": back_jumps,
        "stores": store_rows,
    }


def chain_order(state, currents, chains, opcodes):
    order = {}
    records = set()
    for chain in chains:
        seed = state.read(chain["initial"])
        if isinstance(seed, InputWord):
            seed = Seed(seed, 0)
        opcode = chain["opcode"]
        if not isinstance(seed, Seed) or seed.field.address.offset != (
            0 if opcode in FP_OPCODES else 4
        ):
            raise ValueError("unverified source-order chain ID from its entry seed")
        key = (opcodes.index(opcode), seed.mask)
        if key in order:
            raise ValueError("duplicate chain ID within an opcode")
        order[key] = currents[chain["final"]]
        records.add(seed.field.address.index)
    if len(records) != 1 or any(
        sorted(mask for index, mask in order if index == i)
        != list(range(sum(index == i for index, _ in order)))
        for i in range(len(opcodes))
    ):
        raise ValueError("chain IDs do not match the registered contiguous per-opcode IDs")
    return tuple(order[key] for key in sorted(order)), records.pop()


def prove_terminal(rows, start, back, currents, written, parameters, chains, opcodes, counter):
    entry = [row for row in rows if row.pc < start]
    state, starts, loaded = prove_entry(entry, parameters)
    if state.read(counter) != ("trip_count",):
        raise ValueError("loop counter does not start from the trip-count parameter")
    ordered_chains, input_index = chain_order(state, currents, chains, opcodes)
    state.write(written, (None,) * len(written))
    for reg, chain in currents.items():
        state.write((reg,), (("chain", chain),))
    terminal = {row.pc: row for row in rows if row.pc > back.pc}
    fold = []
    rotations = []
    comparison = None
    join = None
    prefix = []
    for row in terminal.values():
        decoded = effect(row)
        prefix.append(row.op)
        kind = decoded.kind
        if kind == "branch" and comparison is not None and decoded.reads:
            branch = decoded
            branch_pc = row.pc
            break
        if kind == "join_set" and join is None:
            join = (decoded.writes[0], literal(decoded.operand))
        elif kind == "compare" and comparison is None:
            checksum, success = predicate_direction(
                decoded, state, ordered_chains, loaded, input_index
            )
            comparison = decoded
        elif kind == "rotate" and comparison is None:
            value = state.read(decoded.reads[0])
            if isinstance(value, InputWord) and value.address.offset == 40:
                value = Fold(value.address)
            if not isinstance(value, Fold) or value.rotated:
                raise ValueError("terminal rotate is not rotate-left-5 of the current fold")
            state.write(decoded.writes, (Fold(value.salt, value.chains, True),))
            fold.append("rotate")
            rotations.append(
                {
                    "pc": f"{row.pc:04x}",
                    "opcode": row.op,
                    "shift": decoded.operand,
                }
            )
        elif kind == "lut" and comparison is None:
            values = tuple(state.read(reg) for reg in decoded.reads)
            state.write(decoded.writes, (exact_xor_lut(decoded, values),))
            fold.append("xor")
        elif kind == "copy":
            apply_address_instruction(state, decoded)
        elif kind != "nop":
            raise ValueError("unverified work before the real terminal conditional branch")
    else:
        raise ValueError("missing real terminal conditional branch")
    if fold != ["rotate", "xor"] * len(currents):
        raise ValueError("the terminal must use precisely one rotate/XOR step per chain")
    condition = branch.reads[0]
    taken = literal(branch.operand)
    if (
        condition.lstrip("!") != comparison.writes[0]
        or taken not in terminal
        or taken <= branch_pc + 16
    ):
        raise ValueError("terminal branch has wrong predicate or target")
    taken_tag = int(success != condition.startswith("!"))
    taken_state, fallthrough_state = state.fork(), state.fork()
    taken_state.write(comparison.writes, (not condition.startswith("!"),))
    fallthrough_state.write(comparison.writes, (condition.startswith("!"),))
    paths = [
        walk_marker_path(terminal, taken, taken_state, checksum, taken_tag, starts),
        walk_marker_path(
            terminal, branch_pc + 16, fallthrough_state, checksum, 1 - taken_tag, starts
        ),
    ]
    if set(paths[0]["markers"]) & set(paths[1]["markers"]):
        raise ValueError("the two branches share a native end marker")
    common = paths[0]["join"]
    if paths[1]["join"] != common or (join is None) != (common is None):
        raise ValueError("unpaired convergence control")
    if common is not None and (join[0] != common[0] or join[1] not in (common[1], common[1] + 16)):
        raise ValueError("wrong convergence barrier or continuation")
    paths_by_tag = paths if taken_tag == 0 else paths[::-1]
    return {
        "fold": fold,
        "rotations": rotations,
        "input_loads": [row.report() for row in entry if row.op in LOADS],
        "stores_by_tag": [path["stores"] for path in paths_by_tag],
        "post_marker_back_jumps": sorted({jump for path in paths for jump in path["back_jumps"]}),
        "native_prefix": prefix,
        "comparison": "unsigned fold < threshold",
        "branch": "split",
        "taken": paths_by_tag[1]["ops"],
        "fallthrough": paths_by_tag[0]["ops"],
        "taken_markers": paths[0]["markers"],
        "fallthrough_markers": paths[1]["markers"],
        "convergence": common is not None,
        "output": [path["epilogue"] for path in paths_by_tag],
        "native_compare": comparison.operand,
        "native_taken_tag": taken_tag,
    }
