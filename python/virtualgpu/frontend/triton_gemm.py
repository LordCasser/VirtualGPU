"""First-version Triton GEMM extractor emitting KernelIR v0.1."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from virtualgpu.frontend.compiler import (
    ARTIFACT_HASH_VERSION,
    CompiledArtifacts,
    _canonical_json,
    _compute_aot_cache_key,
    compile_triton_aot,
    compile_triton_aot_batch,
    default_aot_cache_dir,
    find_bundled_ptxas,
    get_ptxas_version,
    parse_arch_number,
    specialize_triton_call,
)
from virtualgpu.frontend.gemm_layout import (
    GemmLayout,
    build_access_maps,
    prepare_gemm_call,
    scalar_arguments,
)
from virtualgpu.frontend.scalar_eval import evaluate_ttgir_cta_offsets
from virtualgpu.frontend.ttgir import dtype_bits, parse_ttgir_summary

KERNEL_IR_CACHE_VERSION = "6"
_IR_MEMORY_CACHE: dict[str, tuple[dict[str, Any], str]] = {}


def _default_ir_cache_dir(cache_dir: str | Path | None) -> Path:
    base = Path(cache_dir) if cache_dir is not None else default_aot_cache_dir()
    return base / "kernel_ir"


def _compute_ir_cache_key(
    *,
    fn: Any,
    signature: dict[str, str],
    constexprs: dict[Any, Any],
    attrs: dict[Any, Any] | None,
    options: dict[str, Any],
    target_arch: str,
    M: int,
    N: int,
    K: int,
    dtype: str,
    acc_dtype: str,
    layout: GemmLayout,
    call_args: tuple[Any, ...],
    config: dict[str, Any],
    triton_version: str,
    assembler_version: str,
) -> str:
    aot_key = _compute_aot_cache_key(
        fn=fn,
        signature=signature,
        constexprs=constexprs,
        attrs=attrs,
        options=options,
        target_arch=target_arch,
        warp_size=32,
        triton_version=triton_version,
        assembler_version=assembler_version,
    )
    payload = {
        "ir_cache_version": KERNEL_IR_CACHE_VERSION,
        "aot_key": aot_key,
        "shape": [M, N, K],
        "dtype": dtype,
        "acc_dtype": acc_dtype,
        "row_strides": layout,
        "runtime_integers": scalar_arguments(fn.arg_names, call_args),
        "config": _canonical_json(config),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_ir_cache(ir_key: str, cache_dir: str | Path | None) -> tuple[dict[str, Any], str] | None:
    if ir_key in _IR_MEMORY_CACHE:
        return _IR_MEMORY_CACHE[ir_key]
    disk_path = _default_ir_cache_dir(cache_dir) / f"{ir_key}.json"
    if disk_path.is_file():
        try:
            ir_text = disk_path.read_text(encoding="utf-8")
            ir_dict = json.loads(ir_text)
            entry = (ir_dict, ir_text)
            _IR_MEMORY_CACHE[ir_key] = entry
            return entry
        except (OSError, ValueError, TypeError):
            return None
    return None


def _store_ir_cache(ir_key: str, ir_dict: dict[str, Any], cache_dir: str | Path | None) -> str:
    ir_text = json.dumps(ir_dict)
    _IR_MEMORY_CACHE[ir_key] = (ir_dict, ir_text)
    ir_dir = _default_ir_cache_dir(cache_dir)
    try:
        ir_dir.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(prefix=".ir_", suffix=".tmp", dir=str(ir_dir))
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                f.write(ir_text)
            os.replace(tmp_name, ir_dir / f"{ir_key}.json")
        except OSError:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
    except OSError:
        pass
    return ir_text


def _recover_cta_tile_coords(
    ttgir: str,
    grid: tuple[int, int, int],
    *,
    fn: Any,
    call_args: tuple[Any, ...],
    signature: dict[str, str],
    M: int,
    N: int,
    K: int,
    block_m: int,
    block_n: int,
    stride_am: int,
    stride_bk: int,
) -> tuple[list[tuple[int, int]], bool, bool, bool]:
    """Use the TTGIR scalar evaluator to recover per-CTA (pid_m, pid_n) order.

    Returns (coords, used_fallback, data_dependent, has_nested_loop).
    """
    # Map non-constexpr runtime parameters in tt.func order to their integer values.
    param_int_values: list[int | None] = []
    runtime_int_args: dict[str, int] = {}
    for arg_name, val in zip(fn.arg_names, call_args):
        if signature.get(arg_name) == "constexpr":
            continue
        if isinstance(val, int) and not isinstance(val, bool):
            param_int_values.append(val)
            runtime_int_args[arg_name] = val
        else:
            param_int_values.append(None)

    ev = evaluate_ttgir_cta_offsets(
        ttgir=ttgir,
        grid=grid,
        runtime_int_args=runtime_int_args,
        param_int_values=param_int_values,
    )
    total_ctas = grid[0] * grid[1] * grid[2]

    # Case 1: Pointer offsets recovered for A (arg 0) and B (arg 1).
    offs_a = ev.ptr_elem_offsets.get(0)
    offs_b = ev.ptr_elem_offsets.get(1)
    if (
        offs_a is not None
        and offs_b is not None
        and len(offs_a) == total_ctas
        and len(offs_b) == total_ctas
    ):
        coords: list[tuple[int, int]] = []
        for oa, ob in zip(offs_a, offs_b):
            row_start = oa // stride_am if stride_am > 0 else 0
            col_start = ob % stride_bk if stride_bk > 0 else ob
            coords.append((row_start // block_m, col_start // block_n))
        return coords, False, ev.data_dependent, ev.has_nested_loop

    # Case 2: TMA 2D coordinates recovered for A (arg 0) and B (arg 1).
    tma_a = ev.tma_coords.get(0)
    tma_b = ev.tma_coords.get(1)
    if (
        tma_a is not None
        and tma_b is not None
        and len(tma_a) == total_ctas
        and len(tma_b) == total_ctas
    ):
        coords = [(ca[0] // block_m, cb[1] // block_n) for ca, cb in zip(tma_a, tma_b)]
        return coords, False, ev.data_dependent, ev.has_nested_loop

    # Fallback: linear row-major tile order.
    num_pid_m = math.ceil(M / block_m)
    num_pid_n = math.ceil(N / block_n)
    linear = [(pm, pn) for pm in range(num_pid_m) for pn in range(num_pid_n)]
    return linear, True, ev.data_dependent, ev.has_nested_loop


def _assemble_gemm_kernel_ir(
    fn: Any,
    artifacts: CompiledArtifacts,
    *,
    M: int,
    N: int,
    K: int,
    config: dict[str, int],
    dtype: str,
    call_args: tuple[Any, ...],
    signature: dict[str, str],
    layout: GemmLayout,
) -> dict[str, Any]:
    block_m = int(config.get("BLOCK_SIZE_M", config.get("BLOCK_M", config.get("BM", 128))))
    block_n = int(config.get("BLOCK_SIZE_N", config.get("BLOCK_N", config.get("BN", 128))))
    block_k = int(config.get("BLOCK_SIZE_K", config.get("BLOCK_K", config.get("BK", 32))))
    num_stages = int(config.get("num_stages", 3))

    elem_bits = dtype_bits(dtype)
    elem_bytes = elem_bits // 8
    base_a, base_b, base_c = layout.bases(M, N, K, elem_bytes)

    summary = parse_ttgir_summary(
        ttgir=artifacts.ttgir,
        ptx=artifacts.ptx,
        requested_num_stages=num_stages,
        element_bytes=elem_bytes,
    )

    diagnostics = list(summary.diagnostics)
    unsupported_features = list(summary.unsupported_features)
    if artifacts.ptxas.ptxas_only_spill:
        diagnostics.append("ptxas_only_spill")

    num_pid_m = math.ceil(M / block_m)
    num_pid_n = math.ceil(N / block_n)
    uses_2d_grid = "tt.get_program_id y" in artifacts.ttgir
    grid = (num_pid_m, num_pid_n, 1) if uses_2d_grid else (num_pid_m * num_pid_n, 1, 1)
    k_trips = math.ceil(K / block_k)

    cta_tile_coords, used_linear_fallback, data_dependent, has_nested_loop = (
        _recover_cta_tile_coords(
            artifacts.ttgir,
            grid,
            fn=fn,
            call_args=call_args,
            signature=signature,
            M=M,
            N=N,
            K=K,
            block_m=block_m,
            block_n=block_n,
            stride_am=layout.stride_am,
            stride_bk=layout.stride_bk,
        )
    )
    if has_nested_loop:
        diagnostics.append("persistent_kernel_unmodeled")
    if used_linear_fallback:
        diagnostics.append("linear_access_fallback")
    if data_dependent and "data_dependent_address" not in unsupported_features:
        unsupported_features.append("data_dependent_address")

    tile_bytes_a = block_m * block_k * elem_bytes
    tile_bytes_b = block_k * block_n * elem_bytes
    tile_bytes_c = block_m * block_n * elem_bytes

    prologue_ops: list[dict[str, Any]] = []
    # The MMA operands are read with ldmatrix, once per warp that needs them: count those bytes from the
    # PTX and fall back to the TTGIR tile sizes (each tile once per CTA) only when the loop has none.
    ttgir_tile_bytes = summary.smem_load_bytes_per_iter or (tile_bytes_a + tile_bytes_b)
    operand_bytes = summary.loop_ptx_ldmatrix_bytes or ttgir_tile_bytes
    smem_load_bytes = operand_bytes + summary.loop_ptx_ld_shared_bytes
    pipeline_ops: list[dict[str, Any]] = [
        {
            "op_id": "load_A",
            "kind": "gmem_load",
            "warp_group_id": 0,
            "stage_offset": summary.prefetch_distance,
            "tensor_id": "A",
            "nominal_bytes_per_cta": tile_bytes_a,
            "transfer_width_bytes": summary.transfer_width_bytes,
            "access_ref": "acc_A",
        },
        {
            "op_id": "load_B",
            "kind": "gmem_load",
            "warp_group_id": 0,
            "stage_offset": summary.prefetch_distance,
            "tensor_id": "B",
            "nominal_bytes_per_cta": tile_bytes_b,
            "transfer_width_bytes": summary.transfer_width_bytes,
            "access_ref": "acc_B",
        },
        {
            "op_id": "smem_load_AB",
            "kind": "smem_load",
            "warp_group_id": 0,
            "stage_offset": 0,
            "bytes_per_cta": smem_load_bytes,
            "ttgir_tile_bytes_per_cta": ttgir_tile_bytes,
            "ptx_ldmatrix_bytes_per_cta": summary.loop_ptx_ldmatrix_bytes,
        },
    ]
    if summary.loop_ptx_st_shared_bytes > 0:
        pipeline_ops.append(
            {
                "op_id": "smem_store_AB",
                "kind": "smem_store",
                "warp_group_id": 0,
                "stage_offset": 0,
                "bytes_per_cta": summary.loop_ptx_st_shared_bytes,
            }
        )

    if summary.mma is not None:
        im, in_, ik = summary.mma.inst_mnk
        mma_count = (
            sum(d.count for d in summary.mma_dots)
            if summary.mma_dots
            else max(
                1, math.ceil(block_m / im) * math.ceil(block_n / in_) * math.ceil(block_k / ik)
            )
        )
        pipeline_ops.append(
            {
                "op_id": "mma_0",
                "kind": "mma",
                "warp_group_id": 0,
                "stage_offset": 0,
                "op_class": summary.mma.op_class,
                "tile_mnk": [block_m, block_n, block_k],
                "inst_mnk": [im, in_, ik],
                "a_dtype": summary.mma.a_dtype,
                "b_dtype": summary.mma.b_dtype,
                "acc_dtype": summary.mma.acc_dtype,
                "count": mma_count,
            }
        )

    barrier_count = summary.loop_ptx_barriers or summary.loop_barriers
    if barrier_count > 0:
        pipeline_ops.append(
            {
                "op_id": "stage_sync",
                "kind": "barrier",
                "warp_group_id": 0,
                "stage_offset": 0,
                "count": barrier_count,
            }
        )

    epilogue_ops: list[dict[str, Any]] = [
        {
            "op_id": "epilogue_cast",
            "kind": "alu",
            "warp_group_id": 0,
            "stage_offset": 0,
            "dtype": dtype,
            "count": max(1, (block_m * block_n) // (summary.num_warps * summary.warp_size)),
        },
        {
            "op_id": "store_C",
            "kind": "gmem_store",
            "warp_group_id": 0,
            "stage_offset": 0,
            "tensor_id": "C",
            "nominal_bytes_per_cta": tile_bytes_c,
            "transfer_width_bytes": summary.store_transfer_width_bytes
            or summary.transfer_width_bytes,
            "access_ref": "acc_C",
        },
    ]

    access_map = build_access_maps(
        cta_tile_coords,
        M=M,
        N=N,
        K=K,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        elem_bytes=elem_bytes,
        layout=layout,
        base_a=base_a,
        base_b=base_b,
        base_c=base_c,
    )

    return {
        "schema_version": "0.1",
        "metadata": {
            "kernel_name": artifacts.kernel_name,
            "target_vendor": "nvidia",
            "target_arch": artifacts.target_arch,
            "frontend": "triton",
            "toolchain": {
                "compiler": "triton",
                "compiler_version": artifacts.triton_version,
                "assembler": artifacts.ptxas.assembler,
                "assembler_version": artifacts.ptxas.assembler_version,
                "target_sm_compiled": artifacts.ptxas.target_sm,
                "enable_fp_fusion": artifacts.enable_fp_fusion,
                "artifact_hash_version": ARTIFACT_HASH_VERSION,
                "ptx_sha256": artifacts.ptx_sha256,
                "ttgir_sha256": artifacts.ttgir_sha256,
            },
            "config": dict(config),
        },
        "launch": {
            "grid": list(grid),
            "cluster_shape": list(summary.cluster_shape),
            "num_warps": summary.num_warps,
            "warp_size": summary.warp_size,
            "warp_groups": [{"id": 0, "role": "unified", "num_warps": summary.num_warps}],
            "dynamic_smem_bytes": 0,
        },
        "resources": {
            "source": "assembler_report",
            "registers_per_thread": artifacts.ptxas.registers_per_thread,
            "static_smem_bytes": artifacts.static_smem_bytes,
            "stack_frame_bytes": artifacts.ptxas.stack_frame_bytes,
            "spill_stores_bytes": artifacts.ptxas.spill_stores_bytes,
            "spill_loads_bytes": artifacts.ptxas.spill_loads_bytes,
            "spill_scope": artifacts.ptxas.spill_scope,
            "barriers": artifacts.ptxas.barriers,
        },
        "tensors": [
            {
                "id": "A",
                "dtype": dtype,
                "element_bits": elem_bits,
                "shape": [M, K],
                "strides": [layout.stride_am, 1],
                "base_addr": base_a,
                "cache_policy": "default",
            },
            {
                "id": "B",
                "dtype": dtype,
                "element_bits": elem_bits,
                "shape": [K, N],
                "strides": [layout.stride_bk, 1],
                "base_addr": base_b,
                "cache_policy": "default",
            },
            {
                "id": "C",
                "dtype": dtype,
                "element_bits": elem_bits,
                "shape": [M, N],
                "strides": [layout.stride_cm, 1],
                "base_addr": base_c,
                "cache_policy": "streaming",
            },
        ],
        "body": {
            "outer_loop": {
                "trip_count_mode": "uniform",
                "trip_counts": 1,
            },
            "prologue": {"ops": prologue_ops},
            "pipeline_loop": {
                "trip_count_mode": "uniform",
                "trip_counts": k_trips,
                "num_stages": summary.num_stages,
                "prefetch_distance": summary.prefetch_distance,
                "async_copy": summary.async_copy,
                "ops": pipeline_ops,
            },
            "epilogue": {
                "overlaps_next_tile": False,
                "ops": epilogue_ops,
            },
        },
        "access_map": access_map,
        "diagnostics": diagnostics,
        "unsupported_features": unsupported_features,
    }


def _specialize_gemm(
    fn,
    call_args,
    config,
    target_arch,
    dtype,
    M,
    N,
    K,
    strides_a,
    strides_b,
    strides_c,
    enable_fp_fusion,
    ptr_offset_a=0x10000,
    ptr_offset_b=None,
    ptr_offset_c=None,
):
    named_args, layout = prepare_gemm_call(
        fn,
        call_args,
        config,
        dtype,
        M,
        N,
        K,
        strides_a,
        strides_b,
        strides_c,
        ptr_offset_a,
        ptr_offset_b,
        ptr_offset_c,
    )
    kwargs = {**config, **named_args}
    kwargs.setdefault("enable_fp_fusion", enable_fp_fusion)
    spec = specialize_triton_call(fn, target_arch, (), kwargs, enable_fp_fusion=enable_fp_fusion)
    # Preserve declaration order for the TTGIR scalar evaluator, including slots specialized away.
    ordered = tuple(named_args.get(name) for name in fn.arg_names)
    return ordered, layout, spec


def extract_gemm_kernel_ir(
    fn: Any,
    *,
    M: int,
    N: int,
    K: int,
    config: dict[str, int],
    target_arch: str,
    dtype: str = "f16",
    acc_dtype: str = "f32",
    call_args: tuple[Any, ...] | None = None,
    strides_a: tuple[int, int] | None = None,
    strides_b: tuple[int, int] | None = None,
    strides_c: tuple[int, int] | None = None,
    ptr_offset_a: int = 0x10000,
    ptr_offset_b: int | None = None,
    ptr_offset_c: int | None = None,
    enable_fp_fusion: bool = True,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Compile a Triton GEMM kernel offline using Triton's runtime JIT binder
    and emit a KernelIR v0.1 dictionary (with two-level KernelIR caching).
    """
    from virtualgpu.frontend.ascend_compiler import is_ascend_arch

    if is_ascend_arch(target_arch):
        from virtualgpu.frontend.triton_ascend_gemm import extract_ascend_gemm_kernel_ir

        return extract_ascend_gemm_kernel_ir(
            fn,
            M=M,
            N=N,
            K=K,
            config=config,
            target_arch=target_arch,
            dtype=dtype,
            acc_dtype=acc_dtype,
            call_args=call_args,
            strides_a=strides_a,
            strides_b=strides_b,
            strides_c=strides_c,
            cache_dir=cache_dir,
            use_cache=use_cache,
        )

    import triton

    num_warps = int(config.get("num_warps", 4))
    num_stages = int(config.get("num_stages", 3))
    call_args, layout, spec = _specialize_gemm(
        fn,
        call_args,
        config,
        target_arch,
        dtype,
        M,
        N,
        K,
        strides_a,
        strides_b,
        strides_c,
        enable_fp_fusion,
        ptr_offset_a,
        ptr_offset_b,
        ptr_offset_c,
    )
    options_dict, signature, constexprs, attrs = spec

    arch_num = parse_arch_number(target_arch)

    ir_key: str | None = None
    if use_cache:
        _, ptxas_path = find_bundled_ptxas(arch_num)
        assembler_ver = get_ptxas_version(ptxas_path)
        ir_key = _compute_ir_cache_key(
            fn=fn,
            signature=signature,
            constexprs=constexprs,
            attrs=attrs,
            options=options_dict,
            target_arch=f"sm_{arch_num}",
            M=M,
            N=N,
            K=K,
            dtype=dtype,
            acc_dtype=acc_dtype,
            layout=layout,
            call_args=call_args,
            config=config,
            triton_version=triton.__version__,
            assembler_version=assembler_ver,
        )
        cached = _load_ir_cache(ir_key, cache_dir)
        if cached is not None:
            return cached[0]

    artifacts = compile_triton_aot(
        fn=fn,
        signature=signature,
        constexprs=constexprs,
        target_arch=target_arch,
        num_warps=num_warps,
        num_stages=num_stages,
        attrs=attrs,
        options=options_dict,
        enable_fp_fusion=enable_fp_fusion,
        cache_dir=cache_dir,
        use_cache=use_cache,
    )

    ir_dict = _assemble_gemm_kernel_ir(
        fn,
        artifacts,
        M=M,
        N=N,
        K=K,
        config=config,
        dtype=dtype,
        call_args=call_args,
        signature=signature,
        layout=layout,
    )
    if use_cache and ir_key is not None:
        _store_ir_cache(ir_key, ir_dict, cache_dir)
    return ir_dict


def extract_gemm_kernel_ir_batch(
    fn: Any,
    *,
    M: int,
    N: int,
    K: int,
    configs: Sequence[dict[str, int]],
    target_arch: str,
    dtype: str = "f16",
    acc_dtype: str = "f32",
    call_args: tuple[Any, ...] | None = None,
    strides_a: tuple[int, int] | None = None,
    strides_b: tuple[int, int] | None = None,
    strides_c: tuple[int, int] | None = None,
    enable_fp_fusion: bool = True,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    max_workers: int | None = None,
) -> list[tuple[dict[str, Any], str] | Exception]:
    """Batch-extract (ir_dict, ir_json) with KernelIR caching and parallel AOT compilation."""
    from virtualgpu.frontend.ascend_compiler import is_ascend_arch

    if is_ascend_arch(target_arch):
        from virtualgpu.frontend.triton_ascend_gemm import extract_ascend_gemm_kernel_ir_batch

        return extract_ascend_gemm_kernel_ir_batch(
            fn,
            M=M,
            N=N,
            K=K,
            configs=configs,
            target_arch=target_arch,
            dtype=dtype,
            acc_dtype=acc_dtype,
            call_args=call_args,
            strides_a=strides_a,
            strides_b=strides_b,
            strides_c=strides_c,
            cache_dir=cache_dir,
            use_cache=use_cache,
        )

    import triton

    arch_num = parse_arch_number(target_arch)
    _, ptxas_path = find_bundled_ptxas(arch_num)
    assembler_ver = get_ptxas_version(ptxas_path)

    results: list[tuple[dict[str, Any], str] | Exception | None] = [None] * len(configs)
    pending_indices: list[int] = []
    pending_specs: list[dict[str, Any]] = []
    pending_keys: list[str | None] = []
    pending_geometry: list[tuple[tuple[Any, ...], GemmLayout, dict[str, str]]] = []

    for idx, cfg in enumerate(configs):
        num_warps = int(cfg.get("num_warps", 4))
        num_stages = int(cfg.get("num_stages", 3))
        try:
            ordered_args, layout, spec = _specialize_gemm(
                fn,
                call_args,
                cfg,
                target_arch,
                dtype,
                M,
                N,
                K,
                strides_a,
                strides_b,
                strides_c,
                enable_fp_fusion,
            )
            options_dict, signature, constexprs, attrs = spec
            ir_key: str | None = None
            if use_cache:
                ir_key = _compute_ir_cache_key(
                    fn=fn,
                    signature=signature,
                    constexprs=constexprs,
                    attrs=attrs,
                    options=options_dict,
                    target_arch=f"sm_{arch_num}",
                    M=M,
                    N=N,
                    K=K,
                    dtype=dtype,
                    acc_dtype=acc_dtype,
                    layout=layout,
                    call_args=ordered_args,
                    config=cfg,
                    triton_version=triton.__version__,
                    assembler_version=assembler_ver,
                )
                cached = _load_ir_cache(ir_key, cache_dir)
                if cached is not None:
                    results[idx] = cached
                    continue

        except Exception as exc:
            results[idx] = exc
            continue
        pending_indices.append(idx)
        pending_specs.append(
            {
                "signature": signature,
                "constexprs": constexprs,
                "num_warps": num_warps,
                "num_stages": num_stages,
                "attrs": attrs,
                "options": options_dict,
            }
        )
        pending_keys.append(ir_key)
        pending_geometry.append((ordered_args, layout, signature))

    if pending_specs:
        compiled_list = compile_triton_aot_batch(
            fn,
            pending_specs,
            target_arch=target_arch,
            enable_fp_fusion=enable_fp_fusion,
            cache_dir=cache_dir,
            use_cache=use_cache,
            max_workers=max_workers,
        )
        for pos, art_or_err in enumerate(compiled_list):
            idx = pending_indices[pos]
            if isinstance(art_or_err, Exception):
                results[idx] = art_or_err
                continue
            ordered_args, layout, signature = pending_geometry[pos]
            try:
                ir_dict = _assemble_gemm_kernel_ir(
                    fn,
                    art_or_err,
                    M=M,
                    N=N,
                    K=K,
                    config=configs[idx],
                    dtype=dtype,
                    call_args=ordered_args,
                    signature=signature,
                    layout=layout,
                )
                ir_key = pending_keys[pos]
                if use_cache and ir_key is not None:
                    ir_text = _store_ir_cache(ir_key, ir_dict, cache_dir)
                else:
                    ir_text = json.dumps(ir_dict)
                results[idx] = (ir_dict, ir_text)
            except Exception as exc:
                results[idx] = exc

    return [r for r in results if r is not None]
