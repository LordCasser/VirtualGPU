"""Emit the register-only CUDA kernel for a mix-study recipe.

The recipe is one warp's ordered (opcode, chain) sequence for one trip.
Point selection stays with the caller. SASS qualification is mandatory
because volatile PTX does not guarantee the native instruction sequence.
"""

from __future__ import annotations

import re

OPERANDS = {
    "FFMA": "fma.rn.f32 {x}, {x}, {a}, {b};",
    "FADD": "add.rn.f32 {x}, {x}, {a};",
    "FMUL": "mul.rn.f32 {x}, {x}, {a};",
    "IADD3": "add.u32 tmp, {x}, {a}; add.u32 {x}, tmp, {b};",
    "LOP3": "lop3.b32 {x}, {x}, {a}, {b}, 0x96;",
}
FLOAT_OPS = frozenset(("FFMA", "FADD", "FMUL"))
BODY_SIZES = (256, 512)

CUDA_HEADER = """#include <cuda_runtime.h>
#include <stdint.h>

namespace mix_issue {
struct Sample {
  uint64_t cycle_start, cycle_end, ns_start, ns_end;
  uint32_t sm, checksum;
};

struct Inputs {
  uint32_t fp_seed, int_seed;
  uint32_t ffma_mul, ffma_add, fadd, fmul, iadd_a, iadd_b, lop_a, lop_b;
};
}
"""

INPUT_FIELDS = {
    "FFMA": ("ffma_mul", "ffma_add"),
    "FADD": ("fadd",),
    "FMUL": ("fmul",),
    "IADD3": ("iadd_a", "iadd_b"),
    "LOP3": ("lop_a", "lop_b"),
}


def emit_kernel(name, recipe):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("invalid kernel name")
    if len(recipe) not in BODY_SIZES:
        raise ValueError("invalid payload body size")
    slots = tuple(dict.fromkeys(recipe))
    for opcode, chain in slots:
        if opcode not in OPERANDS or type(chain) is not int or not 0 <= chain < 8:
            raise ValueError("unsupported opcode or chain")
    opcodes = tuple(dict.fromkeys(opcode for opcode, _ in slots))

    variables = []
    for opcode, chain in slots:
        var = f"x_{opcode.lower()}_{chain}"
        seed = "fp_seed" if opcode in FLOAT_OPS else "int_seed"
        variables.append((var, opcode, seed, chain))
    indices = {(opcode, chain): f"%{i}" for i, (_, opcode, _, chain) in enumerate(variables)}
    offset = len(variables)
    cycle_start, cycle_end, ns_start, ns_end, checksum, trips = range(offset, offset + 6)
    source = {}
    for opcode in opcodes:
        fields = INPUT_FIELDS[opcode]
        source[opcode] = tuple(range(offset + 6, offset + 6 + len(fields)))
        offset += len(fields)

    # The counter, predicate and back edge are the only intended in-loop
    # non-payload work. Native lowering of IADD3 must fuse the two PTX adds.
    ptx = [
        "{ .reg .s32 remaining; .reg .pred again; .reg .b32 tmp;",
        f"mov.s32 remaining, %{trips};",
        f"mov.u64 %{cycle_start}, %%clock64;",
        f"mov.u64 %{ns_start}, %%globaltimer;",
        "mix_payload:",
    ]
    for opcode, chain in recipe:
        operands = source[opcode]
        ptx.append(
            OPERANDS[opcode].format(
                x=indices[opcode, chain],
                a=f"%{operands[0]}",
                b=f"%{operands[-1]}",
            )
        )
    ptx.extend(
        [
            "add.s32 remaining, remaining, -1;",
            "setp.gt.s32 again, remaining, 0;",
            "@again bra mix_payload;",
            f"xor.b32 %{checksum}, %0, %{len(variables) - 1};"
            if len(variables) > 1
            else f"mov.b32 %{checksum}, %0;",
        ]
    )
    if len(variables) > 2:
        for i in range(1, len(variables) - 1):
            ptx.append(f"xor.b32 %{checksum}, %{checksum}, %{i};")
    ptx.extend(
        [
            f"mov.u64 %{ns_end}, %%globaltimer;",
            f"mov.u64 %{cycle_end}, %%clock64;",
            "}",
        ]
    )
    outputs = [
        f'"+{"f" if opcode in FLOAT_OPS else "r"}"({var})' for var, opcode, _, _ in variables
    ]
    outputs.extend(
        [
            '"=l"(s.cycle_start)',
            '"=l"(s.cycle_end)',
            '"=l"(s.ns_start)',
            '"=l"(s.ns_end)',
            '"=r"(s.checksum)',
        ]
    )
    inputs = ['"r"(trip_count)']
    for opcode in opcodes:
        for field in INPUT_FIELDS[opcode]:
            operands = f"__uint_as_float(in.{field})" if opcode in FLOAT_OPS else f"in.{field}"
            inputs.append(f'"{"f" if opcode in FLOAT_OPS else "r"}"({operands})')

    lines = [
        f'extern "C" __global__ void {name}(',
        "    const mix_issue::Inputs* inputs, mix_issue::Sample* output, int trip_count) {",
        "  const auto tid = blockIdx.x * blockDim.x + threadIdx.x;",
        "  const auto in = inputs[tid];",
    ]
    for var, opcode, seed, chain in variables:
        if opcode in FLOAT_OPS:
            # Low bits distinguish chains without changing the exponent.
            lines.append(f"  float {var} = __uint_as_float(in.{seed} ^ {chain}u);")
        else:
            lines.append(f"  uint32_t {var} = in.{seed} ^ {chain}u;")
    lines.extend(["  mix_issue::Sample s;", "  __syncthreads();", "  asm volatile("])
    lines.extend(f'      "{item}\\n\\t"' for item in ptx)
    lines.extend(
        [
            "      : " + ", ".join(outputs),
            "      : " + ", ".join(inputs),
            '      : "memory");',
            '  asm volatile("mov.u32 %0, %%smid;" : "=r"(s.sm));',
            "  output[tid] = s;",
            "}",
        ]
    )
    return "\n".join(lines) + "\n"
