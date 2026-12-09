"""Row-major GEMM storage shared by NVIDIA and Ascend KernelIR extraction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from .compiler import MockTensor
from .ttgir import dtype_bits


class GemmLayout(NamedTuple):
    stride_am: int
    stride_bk: int
    stride_cm: int

    def bases(
        self,
        M: int,
        N: int,
        K: int,
        elem_bytes: int,
        base_a: int = 0,
        base_b: int | None = None,
        base_c: int | None = None,
    ) -> tuple[int, int, int]:
        # Each virtual allocation ends after its last logical element, including gaps between rows.
        if base_b is None:
            base_b = align_up(base_a + ((M - 1) * self.stride_am + K) * elem_bytes)
        if base_c is None:
            base_c = align_up(base_b + ((K - 1) * self.stride_bk + N) * elem_bytes)
        return base_a, base_b, base_c


def align_up(value: int, alignment: int = 256) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def resolve_layout(
    args: Mapping[str, Any],
    N: int,
    K: int,
    strides_a: tuple[int, int] | None,
    strides_b: tuple[int, int] | None,
    strides_c: tuple[int, int] | None,
) -> GemmLayout:
    def leading_stride(
        tensor: str, row: str, col: str, width: int, explicit: tuple[int, int] | None
    ) -> int:
        expected = explicit if explicit is not None else (width, 1)
        actual = (args.get(row, expected[0]), args.get(col, expected[1]))
        if explicit is not None and actual != explicit:
            raise ValueError(
                f"{tensor}: explicit strides {explicit} disagree with kernel arguments {actual}"
            )
        if any(not isinstance(v, int) or isinstance(v, bool) for v in actual):
            raise ValueError(f"{tensor}: strides must be integers, got {actual}")
        if actual[1] != 1 or actual[0] < width:
            raise ValueError(
                f"unsupported GEMM layout for {tensor}: strides {actual}; "
                f"expected a row stride >= {width} and a unit column stride"
            )
        return actual[0]

    return GemmLayout(
        leading_stride("A", "stride_am", "stride_ak", K, strides_a),
        leading_stride("B", "stride_bk", "stride_bn", N, strides_b),
        leading_stride("C", "stride_cm", "stride_cn", N, strides_c),
    )


def bind_arguments(fn, call_args, config, runtime_names=None):
    """Bind kernel parameters separately from launch options using the declared JIT signature."""
    kernel_kwargs = {name: config[name] for name in fn.arg_names if name in config}
    if runtime_names is None:
        return fn.signature.bind_partial(*(call_args or ()), **kernel_kwargs)
    # Ascend's ASTSource binder receives declared constexprs separately from the runtime tuple.
    positional = dict(zip(runtime_names, call_args or ()))
    return fn.signature.bind_partial(**positional, **kernel_kwargs)


def prepare_gemm_call(
    fn: Any,
    call_args: tuple[Any, ...] | None,
    config: Mapping[str, Any],
    dtype: str,
    M: int,
    N: int,
    K: int,
    strides_a: tuple[int, int] | None,
    strides_b: tuple[int, int] | None,
    strides_c: tuple[int, int] | None,
    base_a: int = 0x10000,
    base_b: int | None = None,
    base_c: int | None = None,
    runtime_names: Sequence[str] | None = None,
) -> tuple[dict[str, Any], GemmLayout]:
    bound = bind_arguments(fn, call_args, config, runtime_names)
    if call_args is None:
        # Explicit geometry supplies a synthetic launch argument in place of a Python default.
        for strides, names in (
            (strides_a, ("stride_am", "stride_ak")),
            (strides_b, ("stride_bk", "stride_bn")),
            (strides_c, ("stride_cm", "stride_cn")),
        ):
            if strides is not None:
                for name, value in zip(names, strides):
                    if name in fn.arg_names:
                        bound.arguments.setdefault(name, value)
    supplied_names = set(bound.arguments)
    bound.apply_defaults()
    layout = resolve_layout(bound.arguments, N, K, strides_a, strides_b, strides_c)
    if call_args is None:
        for arg, stride, width in zip(("stride_am", "stride_bk", "stride_cm"), layout, (K, N, N)):
            if stride != width and arg not in fn.arg_names:
                raise ValueError(
                    f"cannot pass padded layout: kernel has no {arg} argument; supply call_args"
                )
        bases = layout.bases(M, N, K, dtype_bits(dtype) // 8, base_a, base_b, base_c)
        a, b, c = (MockTensor(dtype, ptr=base) for base in bases)
        values = {
            "a_ptr": a,
            "b_ptr": b,
            "c_ptr": c,
            "A": a,
            "B": b,
            "C": c,
            "M": M,
            "N": N,
            "K": K,
            "stride_am": layout.stride_am,
            "stride_ak": 1,
            "stride_bk": layout.stride_bk,
            "stride_bn": 1,
            "stride_cm": layout.stride_cm,
            "stride_cn": 1,
        }
        for name in fn.arg_names:
            if name in values and name not in supplied_names:
                bound.arguments[name] = values[name]
    return bound.arguments, layout


def scalar_arguments(names: Sequence[str], call_args: tuple[Any, ...]) -> dict[str, int]:
    # The CTA evaluator consumes runtime integers. Pointer values only affect AOT specialization.
    return {
        name: value
        for name, value in zip(names, call_args)
        if isinstance(value, int) and not isinstance(value, bool)
    }


def build_access_maps(
    cta_tile_coords: list[tuple[int, int]],
    *,
    M: int,
    N: int,
    K: int,
    block_m: int,
    block_n: int,
    block_k: int,
    elem_bytes: int,
    layout: GemmLayout,
    base_a: int,
    base_b: int,
    base_c: int,
) -> dict[str, dict[str, Any]]:
    """Build strided_2d_per_outer_tile access_map entries for a given CTA tile sequence."""
    entries_a: list[list[Any]] = []
    entries_b: list[list[Any]] = []
    entries_c: list[list[Any]] = []

    stride_a_bytes = layout.stride_am * elem_bytes
    stride_b_bytes = layout.stride_bk * elem_bytes
    stride_c_bytes = layout.stride_cm * elem_bytes

    step_a_bytes = block_k * elem_bytes
    step_b_bytes = block_k * stride_b_bytes
    k_masked = (K % block_k) != 0

    for pid_m, pid_n in cta_tile_coords:
        row_start = pid_m * block_m
        col_start = pid_n * block_n
        eff_m = max(0, min(block_m, M - row_start))
        eff_n = max(0, min(block_n, N - col_start))
        m_masked = eff_m < block_m
        n_masked = eff_n < block_n

        # A tile: [eff_m, block_k] stepping along K
        entries_a.append(
            [
                pid_m,
                pid_n,
                base_a + row_start * stride_a_bytes,
                eff_m,
                min(block_k, K) * elem_bytes,
                stride_a_bytes,
                step_a_bytes,
                m_masked or k_masked,
            ]
        )

        # B tile: [block_k, eff_n] stepping along K
        entries_b.append(
            [
                pid_m,
                pid_n,
                base_b + col_start * elem_bytes,
                min(block_k, K),
                eff_n * elem_bytes,
                stride_b_bytes,
                step_b_bytes,
                n_masked or k_masked,
            ]
        )

        # C tile: [eff_m, eff_n] epilogue store (no K step)
        entries_c.append(
            [
                pid_m,
                pid_n,
                base_c + row_start * stride_c_bytes + col_start * elem_bytes,
                eff_m,
                eff_n * elem_bytes,
                stride_c_bytes,
                0,
                m_masked or n_masked,
            ]
        )

    return {
        "acc_A": {
            "encoding": "strided_2d_per_outer_tile",
            "sidecar_ref": None,
            "entries": entries_a,
        },
        "acc_B": {
            "encoding": "strided_2d_per_outer_tile",
            "sidecar_ref": None,
            "entries": entries_b,
        },
        "acc_C": {
            "encoding": "strided_2d_per_outer_tile",
            "sidecar_ref": None,
            "entries": entries_c,
        },
    }
