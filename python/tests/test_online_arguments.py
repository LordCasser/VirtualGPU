import inspect
from types import SimpleNamespace

import pytest
from virtualgpu.autotune import _bind_online_call, prune_configs_by


def jit(fn, constexpr):
    signature = inspect.signature(fn)
    return SimpleNamespace(
        signature=signature,
        params=[SimpleNamespace(name=n, is_constexpr=n in constexpr) for n in signature.parameters],
    )


def test_bind_online_defaults_keywords_and_config():
    def gemm(a, b, c, M, N, K, stride_am=80, BLOCK_M=16):
        pass

    fn = jit(gemm, {"BLOCK_M"})
    tensors = [object() for _ in range(3)]
    args = dict(zip(fn.signature.parameters, [*tensors, 32, 24, 64]))
    configs = [SimpleNamespace(kwargs={"BLOCK_M": 32})]
    assert _bind_online_call(fn, configs, args, {}).args == (*tensors, 32, 24, 64, 80)
    for n in (0, 3, len(args)):
        positional = dict(list(args.items())[:n])
        keyword = dict(list(args.items())[n:])
        bound = _bind_online_call(fn, configs, positional, dict(keyword, stride_am=96, num_warps=8))
        assert bound.args == (*tensors, 32, 24, 64, 96)
        assert "BLOCK_M" not in bound.arguments


@pytest.mark.parametrize("strict", [False, True])
def test_interleaved_config_parameter_preserves_hardware_fallback(strict):
    def gemm(a, BLOCK_M, b, c, M, N, K):
        pass

    fn = jit(gemm, {"BLOCK_M"})
    configs = [{"BLOCK_M": 32}, {"BLOCK_M": 64}]
    pruner = prune_configs_by(fn, profile="rtx4070", strict=strict)["early_config_prune"]
    kwargs = {"b": object(), "c": object(), "M": 8, "N": 16, "K": 32}
    if strict:
        with pytest.raises(ValueError, match="Cannot bind b"):
            pruner(configs, {"a": object()}, **kwargs)
    else:
        with pytest.warns(UserWarning, match="Cannot bind b"):
            assert pruner(configs, {"a": object()}, **kwargs) == configs


def test_ascend_reports_caller_supplied_constexpr_instead_of_shifting_arguments():
    def gemm(A, B, C, M, N, K, SCALE, stride_am):
        pass

    fn = jit(gemm, {"SCALE"})
    pruner = prune_configs_by(fn, profile="ascend910b3", strict=True)["early_config_prune"]
    with pytest.raises(ValueError, match="requires constexpr arguments in Config"):
        pruner([{"BLOCK_M": 32}], {}, A=1, B=2, C=3, M=4, N=5, K=6, SCALE=2, stride_am=64)
