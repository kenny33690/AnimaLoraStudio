"""Anima 加载的随机初始化跳过：构建 2B 模型时这段曾占 ~60s。

权重随后会被完整 checkpoint 覆盖，随机初始化纯属浪费；但必须保证 checkpoint
没有缺参数，否则会留下未初始化内存。这里锁两件事：
- ``skip_random_init`` 只关随机分布初始化，且退出后恢复原函数；
- ``_assert_skip_init_safe`` 对缺失参数 fail-loud（llm_adapter 整块缺失例外）。
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from training.model_loading import skip_random_init


def test_skip_random_init_noops_and_restores() -> None:
    import torch.nn.init as init

    names = ("trunc_normal_", "kaiming_uniform_", "uniform_", "normal_")
    originals = {name: getattr(init, name) for name in names}

    tensor = torch.ones(8)
    with skip_random_init():
        assert init.trunc_normal_(tensor) is tensor
        assert init.kaiming_uniform_(tensor) is tensor
        assert init.uniform_(tensor) is tensor
        assert init.normal_(tensor) is tensor
        # 未初始化内容不变（no-op）
        assert torch.equal(tensor, torch.ones(8))
        # 确定性初始化不受影响
        zeros = torch.ones(4)
        init.zeros_(zeros)
        assert torch.equal(zeros, torch.zeros(4))

    for name in names:
        assert getattr(init, name) is originals[name], name


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.real = nn.Parameter(torch.zeros(2))
        self.llm_adapter = nn.Module()
        self.llm_adapter.proj = nn.Parameter(torch.zeros(2))
        self.register_buffer("derived", torch.zeros(2))


def test_assert_skip_init_safe_accepts_derived_buffer() -> None:
    from training.families.anima.loader import _assert_skip_init_safe

    model = _Model()
    # 派生 buffer 不在 checkpoint 里，但由 __init__ 重算
    _assert_skip_init_safe(model, {"missing": ["derived"]}, {"real"})


def test_assert_skip_init_safe_allows_fully_absent_llm_adapter() -> None:
    from training.families.anima.loader import _assert_skip_init_safe

    model = _Model()
    # 整块 llm_adapter 缺失 -> loader 置 None；不参与前向
    _assert_skip_init_safe(
        model,
        {"missing": ["llm_adapter.proj"]},
        {"real"},
    )


def test_assert_skip_init_safe_rejects_partial_llm_adapter() -> None:
    from training.families.anima.loader import _assert_skip_init_safe

    model = _Model()
    # 只要 checkpoint 里有任何 llm_adapter 键，缺失的 adapter 参数就必须报错
    with pytest.raises(RuntimeError, match="缺少"):
        _assert_skip_init_safe(
            model,
            {"missing": ["llm_adapter.proj"]},
            {"real", "llm_adapter.blocks.0.weight"},
        )


def test_assert_skip_init_safe_rejects_missing_real_param() -> None:
    from training.families.anima.loader import _assert_skip_init_safe

    model = _Model()
    with pytest.raises(RuntimeError, match="real"):
        _assert_skip_init_safe(model, {"missing": ["real"]}, {"derived"})
