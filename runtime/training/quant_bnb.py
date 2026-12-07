"""bitsandbytes NF4 底模：把冻结的 Linear 换成 ``bnb.nn.Linear4bit``（QLoRA）。

QLoRA 的核心是「量化底模 + 全精度低秩适配器」：底模权重以 4-bit NormalFloat
（NF4）常驻显存，前向时由 bitsandbytes 逐层反量化成计算 dtype；适配器仍以
bf16 训练。这与本仓已有的 fp8 / int8 底模是同一套语义（见
``training.phases.models`` 的量化底模校验与 ``utils/lycoris_adapter`` 的 bypass），
区别只在量化位宽与实现方。

调用顺序（重要，决定显存峰值）：

1. loader 在 CPU 上以 bf16 构建模型并流式加载权重（不保留整份 state_dict）；
2. :func:`replace_linear_with_4bit` 在 CPU 上把 Linear 换成 Linear4bit
   （只搬运参数引用，不复制权重）；
3. 最后 ``model.to(cuda)`` —— bitsandbytes 在此时才真正量化并释放 CPU 侧的
   bf16 权重。

必须先 2 后 3：如果先上卡再替换，GPU 上会同时存在 bf16 原权重和 4-bit 打包
权重。反过来先量化再加载也不可行——Linear4bit 需要先拿到浮点权重。

约束（与 fp8 / int8 底模同口径，由 ``training.phases.models`` 提前 fail-fast）：

- 仅 CUDA：``Linear4bit`` 的量化 kernel 没有 CPU 实现；
- 必须开梯度检查点，否则反量化的临时 bf16 权重会被 autograd 全量驻留；
- 不支持 DoRA / Ortho / T-LoRA / Riemann：它们要读底模权重的原始数值或形状，
  4-bit 打包后的数值/形状都不是原值；
- 暂不支持 block swap：4-bit 已显著缩小底模，而 pinned 打包按 int8/浮点
  字节数估算，混用会低估/错估。
"""

from __future__ import annotations

import importlib.util
import logging
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:  # pragma: no cover - 仅类型标注
    from types import ModuleType

logger = logging.getLogger(__name__)


#: 低于该元素数的 Linear 不做 4-bit：AdaLN / 小投影层量化收益很小，反而会触发
#: bnb 的非对齐慢路径（inner dim 不是 64 的倍数时 warn + fallback）。
MIN_4BIT_NUMEL = 64 * 1024


def bnb_available() -> bool:
    """只探测安装，不 import（避免在父进程提前初始化 CUDA / 打 warning）。"""
    return importlib.util.find_spec("bitsandbytes") is not None


def require_bnb() -> "ModuleType":
    if not bnb_available():
        raise RuntimeError(
            "QLoRA 4-bit 底模需要 bitsandbytes：pip install 'bitsandbytes>=0.50'。"
            "Windows 官方轮子支持有限；未安装时请改用 bf16 / int8 / fp8 底模。"
        )
    import bitsandbytes as bnb  # noqa: PLC0415

    return bnb


def is_bnb_4bit_linear(module: nn.Module) -> bool:
    """不 import bitsandbytes 的识别（适配器注入在父进程里跑）。"""
    return isinstance(module, nn.Linear) and module.__class__.__name__ == "Linear4bit"


def _set_submodule(root: nn.Module, dotted: str, new: nn.Module) -> None:
    parent_name, _, attr = dotted.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    setattr(parent, attr, new)


def replace_linear_with_4bit(
    model: nn.Module,
    *,
    compute_dtype: torch.dtype,
    quant_type: str = "nf4",
    double_quant: bool = True,
    min_numel: int = MIN_4BIT_NUMEL,
    require_aligned: bool = True,
    before_replace=None,
) -> dict[str, int]:
    """把 ``model`` 里满足条件的 ``nn.Linear`` 原地换成 ``Linear4bit``。

    返回统计：``replaced`` / ``skipped_small`` / ``skipped_nonfloat`` /
    ``skipped_unaligned``。调用方随后必须执行 ``model.to(device)`` 才会真正
    量化（见模块 docstring）。

    ``require_aligned``：``in_features`` 不是 64 的倍数时跳过。bnb 的快速
    kernel 要求内维按 blocksize 对齐，否则每次前向都会 warning 并退化到慢
    路径；这类层通常很小（如 Anima 的 patch embed 68 → hidden），保留 bf16
    对显存几乎无影响。
    """
    if quant_type not in {"nf4", "fp4"}:
        raise ValueError(f"不支持的 4-bit quant_type={quant_type!r}，可选 nf4 / fp4")
    bnb = require_bnb()
    Linear4bit = bnb.nn.Linear4bit
    Params4bit = bnb.nn.Params4bit

    stats = {
        "replaced": 0,
        "skipped_small": 0,
        "skipped_nonfloat": 0,
        "skipped_unaligned": 0,
    }
    # 先快照：替换会改变父子关系，不能边遍历 named_modules 边改
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or isinstance(module, Linear4bit):
            continue
        if not module.weight.is_floating_point():
            stats["skipped_nonfloat"] += 1
            continue
        if module.weight.numel() < min_numel:
            stats["skipped_small"] += 1
            continue
        if require_aligned and module.in_features % 64:
            stats["skipped_unaligned"] += 1
            continue
        if before_replace is not None:
            # Ortho / T-LoRA(ortho)：用原始浮点权重预计算 SVD 基，随后才压成 4-bit。
            before_replace(name, module)

        new = Linear4bit(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            compute_dtype=compute_dtype,
            compress_statistics=double_quant,
            quant_type=quant_type,
            quant_storage=torch.uint8,
            device=module.weight.device,
        )
        # 直接接管原 Parameter 的存储（不 copy）；old module 被替换后由它持有。
        new.weight = Params4bit(
            module.weight.data,
            requires_grad=False,
            quant_type=quant_type,
            compress_statistics=double_quant,
            quant_storage=torch.uint8,
            module=new,
        )
        if module.bias is not None:
            new.bias = module.bias
        _set_submodule(model, name, new)
        stats["replaced"] += 1

    lost = (
        stats["replaced"] + stats["skipped_small"]
        + stats["skipped_nonfloat"] + stats["skipped_unaligned"]
    )
    logger.info(
        "qlora: replaced %d Linear with NF4 (skipped %d small, %d non-float, "
        "%d unaligned; total %d)",
        stats["replaced"], stats["skipped_small"], stats["skipped_nonfloat"],
        stats["skipped_unaligned"], lost,
    )
    return stats
