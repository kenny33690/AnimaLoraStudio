"""QLoRA 4-bit 底模：bitsandbytes NF4 替换 + 流式加载 + 组合校验。

覆盖三块互相独立的逻辑：

1. ``replace_linear_with_4bit`` 的替换/跳层/前向与反向（需要 bnb + CUDA）；
2. LyCORIS 在 NF4 底模上强制 bypass，LoKr 不读打包后的 ``weight.shape``；
3. ``_validate_qlora_base`` 的 fail-fast（不依赖 bnb / CUDA 真跑）；
4. ``_load_weights_streaming`` 的前缀剥离与逐 key 加载（无需 CUDA）。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from training.quant_bnb import (
    bnb_available,
    is_bnb_4bit_linear,
    replace_linear_with_4bit,
)

_HAS_BNB = bnb_available()
_HAS_CUDA = torch.cuda.is_available()
_NEED_4BIT = pytest.mark.skipif(
    not (_HAS_BNB and _HAS_CUDA), reason="bitsandbytes + CUDA required",
)


class _TinyLinearModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.big = nn.Linear(256, 256, bias=True)
        self.small = nn.Linear(8, 8, bias=False)
        self.blocks = nn.ModuleList([nn.Linear(256, 256, bias=False)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks[0](self.big(x)) + self.small(x[..., :8]).sum(-1, keepdim=True)


# ─── 1. NF4 替换 ────────────────────────────────────────────────────────────


@_NEED_4BIT
def test_replace_linear_with_4bit_swaps_only_large_layers() -> None:
    torch.manual_seed(0)
    model = _TinyLinearModel().to(torch.bfloat16)
    stats = replace_linear_with_4bit(model, compute_dtype=torch.bfloat16, min_numel=1024)

    assert stats == {
        "replaced": 2, "skipped_small": 1,
        "skipped_nonfloat": 0, "skipped_unaligned": 0,
    }
    assert is_bnb_4bit_linear(model.big)
    assert is_bnb_4bit_linear(model.blocks[0])
    assert not is_bnb_4bit_linear(model.small)

    model = model.to("cuda")
    assert model.big.weight.dtype == torch.uint8
    x = torch.randn(4, 256, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    y = model(x)
    assert y.dtype == torch.bfloat16
    y.sum().backward()
    # 底模冻结，但梯度必须能穿过 4-bit 前向回到输入（LoRA bypass 依赖它）
    assert x.grad is not None and torch.isfinite(x.grad).all()


@_NEED_4BIT
def test_replace_linear_is_idempotent() -> None:
    model = _TinyLinearModel().to(torch.bfloat16)
    replace_linear_with_4bit(model, compute_dtype=torch.bfloat16, min_numel=1024)
    model = model.to("cuda")
    # 再次替换不应把已量化的层再包一层
    stats = replace_linear_with_4bit(model, compute_dtype=torch.bfloat16, min_numel=1024)
    assert stats["replaced"] == 0


@_NEED_4BIT
def test_replace_skips_unaligned_inner_dim() -> None:
    """in_features 不是 64 倍数（Anima patch embed 68）保留 bf16，避免慢路径。"""
    class _Misaligned(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(68, 1024, bias=False)

    model = _Misaligned().to(torch.bfloat16)
    stats = replace_linear_with_4bit(model, compute_dtype=torch.bfloat16, min_numel=1024)
    assert stats["replaced"] == 0 and stats["skipped_unaligned"] == 1
    assert not is_bnb_4bit_linear(model.proj)

    # 显式关闭对齐要求时仍可替换（bnb 会退化为慢 kernel）
    stats = replace_linear_with_4bit(
        model, compute_dtype=torch.bfloat16, min_numel=1024, require_aligned=False,
    )
    assert stats["replaced"] == 1
    assert is_bnb_4bit_linear(model.proj)


def test_replace_linear_requires_bnb(monkeypatch) -> None:
    from training import quant_bnb

    monkeypatch.setattr(quant_bnb, "bnb_available", lambda: False)
    with pytest.raises(RuntimeError, match="bitsandbytes"):
        replace_linear_with_4bit(_TinyLinearModel(), compute_dtype=torch.float32)


# ─── 2. LyCORIS 在 NF4 底模上强制 bypass ───────────────────────────────────—


class _MockDiT(nn.Module):
    """对齐 ANIMA_PRESET 的 target_name。"""

    def __init__(self, d: int = 64) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.output_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


@_NEED_4BIT
def test_lokr_on_nf4_base_forces_bypass_and_trains() -> None:
    pytest.importorskip("lycoris")
    from training.families.anima.preset import ANIMA_PRESET
    from utils.lycoris_adapter import AnimaLycorisAdapter

    torch.manual_seed(0)
    model = _MockDiT().to(torch.bfloat16)
    replace_linear_with_4bit(model, compute_dtype=torch.bfloat16, min_numel=0)
    model = model.to("cuda")

    adapter = AnimaLycorisAdapter(
        preset=ANIMA_PRESET, algo="lokr", rank=8, alpha=8, factor=8,
    )
    adapter.inject(model)
    modes = [bool(getattr(m, "bypass_mode", False)) for m in adapter.network.loras]
    assert modes and all(modes), f"NF4 底模下 LoKr 必须走 bypass，实际 {modes}"

    x = torch.randn(2, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    model(x).sum().backward()
    assert any(p.grad is not None for p in adapter.get_params())


@_NEED_4BIT
def test_riemann_on_nf4_base_uses_logical_dims_and_trains() -> None:
    """Riemann 用 in/out_features 建基；不能读打包后的 [N, K/2] shape。"""
    from training.families.anima.preset import ANIMA_PRESET
    from utils.riemann_lora_adapter import RiemannLoRAAdapter

    torch.manual_seed(0)
    model = _MockDiT(d=64).to(torch.bfloat16)
    replace_linear_with_4bit(model, compute_dtype=torch.bfloat16, min_numel=0)
    model = model.to("cuda")

    # 前提：4-bit 打包后 weight 是扁平 uint8（numel=K*N/2），不是逻辑 [64, 64]
    packed = model.q_proj.weight
    assert packed.dtype == torch.uint8
    assert packed.numel() == 64 * 64 // 2
    assert tuple(packed.shape) != (64, 64)

    adapter = RiemannLoRAAdapter(rank=4, preset=ANIMA_PRESET)
    adapter.inject(model)
    assert adapter.loras, "preset 应至少匹配一个 q/k/v/output_proj"
    for layer in adapter.loras:
        assert tuple(layer.a_l.shape) == (64, 4)
        assert tuple(layer.lora_b.shape) == (64, 4)
        assert tuple(layer.b_r.shape) == (64, 4)

    x = torch.randn(2, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    model(x).sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in adapter.get_params()
    )


@_NEED_4BIT
def test_ortho_on_nf4_uses_precomputed_basis() -> None:
    from training.families.anima.preset import ANIMA_PRESET
    from utils.ortho_adapter import (
        OrthoLoRAAdapter,
        _lora_name,
        build_qlora_basis_hook,
    )

    torch.manual_seed(0)
    model = _MockDiT(d=64).to(torch.bfloat16)
    hook, plan = build_qlora_basis_hook(ANIMA_PRESET, rank=4)
    replace_linear_with_4bit(
        model, compute_dtype=torch.bfloat16, min_numel=0, before_replace=hook,
    )
    model = model.to("cuda")
    assert len(plan) == 4, "预设应覆盖 q/k/v/output_proj"

    # 哨兵基：注入后必须用 plan 里的值，而不是重新读 packed weight 现算
    target = "q_proj"
    _P, Q = plan[target]
    sentinel = torch.zeros_like(_P)
    sentinel[0, 0] = 1.0
    plan[target] = (sentinel, Q)

    adapter = OrthoLoRAAdapter(preset=ANIMA_PRESET, rank=4, alpha=4)
    adapter.set_init_plan(plan)
    adapter.inject(model)
    by_name = {layer.lora_name: layer for layer in adapter.loras}
    layer = by_name[_lora_name(target)]
    assert torch.equal(layer.P_basis.cpu(), sentinel)

    x = torch.randn(2, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    model(x).sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in adapter.get_params()
    )


def test_basis_hook_rejects_cuda_when_unavailable(monkeypatch) -> None:
    from utils import ortho_adapter

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        ortho_adapter.build_qlora_basis_hook({}, rank=4, svd_device="cuda")


@_NEED_4BIT
def test_ortho_qlora_basis_hook_computes_on_cuda() -> None:
    """svd_device=cuda：SVD 在 GPU 上算，P/Q 仍以 CPU bf16 存 plan。"""
    from training.families.anima.preset import ANIMA_PRESET
    from utils.ortho_adapter import build_qlora_basis_hook

    torch.manual_seed(0)
    model = _MockDiT(d=64).to(torch.bfloat16)
    hook, plan = build_qlora_basis_hook(
        ANIMA_PRESET, rank=4, svd_device="cuda",
    )
    replace_linear_with_4bit(
        model, compute_dtype=torch.bfloat16, min_numel=0, before_replace=hook,
    )
    assert len(plan) == 4
    for P, Q in plan.values():
        assert P.device.type == "cpu" and Q.device.type == "cpu"
        assert P.dtype == torch.bfloat16 and Q.dtype == torch.bfloat16
        assert tuple(P.shape) == (64, 4) and tuple(Q.shape) == (4, 64)


@_NEED_4BIT
def test_ortho_on_nf4_without_plan_raises() -> None:
    """没有预计算基时必须 fail-fast，不能拿 uint8 打包权重去 SVD。"""
    from training.families.anima.preset import ANIMA_PRESET
    from utils.ortho_adapter import OrthoLoRAAdapter

    model = _MockDiT(d=64).to(torch.bfloat16)
    replace_linear_with_4bit(model, compute_dtype=torch.bfloat16, min_numel=0)
    model = model.to("cuda")

    adapter = OrthoLoRAAdapter(preset=ANIMA_PRESET, rank=4, alpha=4)
    with pytest.raises(RuntimeError, match="SVD"):
        adapter.inject(model)


# ─── 3. 组合校验 fail-fast ──────────────────────────────────────────────────


def _ctx(**args_overrides):
    from training.families.anima import ANIMA_SPEC

    args = SimpleNamespace(
        qlora_base=True,
        grad_checkpoint=True,
        lora_dora=False,
        lora_type="lora",
        tlora_use_ortho=False,
        lora_rank=4,
        blocks_to_swap=0,
        transformer_path="",
    )
    for key, value in args_overrides.items():
        setattr(args, key, value)
    return SimpleNamespace(args=args, family=SimpleNamespace(spec=ANIMA_SPEC))


@pytest.fixture
def _qlora_env(monkeypatch):
    from training import quant_bnb
    from training.phases import models

    monkeypatch.setattr(quant_bnb, "bnb_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    return models


def test_validate_qlora_accepts_supported_combo(_qlora_env) -> None:
    assert _qlora_env._validate_qlora_base(_ctx()) is True


def test_validate_qlora_accepts_riemann(_qlora_env) -> None:
    """Riemann 只依赖 in/out_features，4-bit 底模下同样成立。"""
    assert _qlora_env._validate_qlora_base(_ctx(lora_type="riemann")) is True


def test_validate_qlora_accepts_ortho(_qlora_env) -> None:
    """Ortho 的 SVD 基在量化前预计算，4-bit 底模下可训练。"""
    assert _qlora_env._validate_qlora_base(_ctx(lora_type="ortho")) is True


def test_validate_qlora_accepts_tlora_ortho(_qlora_env) -> None:
    """T-LoRA 只有 Ortho 路径（use_ortho=true）能吃预计算的基。"""
    assert _qlora_env._validate_qlora_base(
        _ctx(lora_type="tlora", tlora_use_ortho=True)
    ) is True


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"grad_checkpoint": False}, "grad_checkpoint"),
        ({"lora_dora": True}, "lora_dora"),
        ({"lora_type": "tlora"}, "tlora_use_ortho"),
        ({"blocks_to_swap": 8}, "blocks_to_swap"),
    ],
)
def test_validate_qlora_rejects_incompatible_combo(_qlora_env, overrides, match) -> None:
    with pytest.raises(RuntimeError, match=match):
        _qlora_env._validate_qlora_base(_ctx(**overrides))


def test_validate_qlora_rejects_other_family(monkeypatch) -> None:
    from training import quant_bnb
    from training.families.krea2 import KREA2_SPEC
    from training.phases import models

    monkeypatch.setattr(quant_bnb, "bnb_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    ctx = SimpleNamespace(
        args=SimpleNamespace(
            qlora_base=True, grad_checkpoint=True, lora_dora=False,
            lora_type="lora", blocks_to_swap=0, transformer_path="",
        ),
        family=SimpleNamespace(spec=KREA2_SPEC),
    )
    with pytest.raises(RuntimeError, match="不支持 QLoRA"):
        models._validate_qlora_base(ctx)


def test_validate_qlora_off_is_noop(_qlora_env) -> None:
    assert _qlora_env._validate_qlora_base(_ctx(qlora_base=False)) is False


# ─── 4. 流式加载 ────────────────────────────────────────────────────────────


def test_stream_load_strips_prefix_and_skips_derived(tmp_path) -> None:
    from safetensors.torch import save_file

    from training.model_loading import _load_weights_streaming

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(4, 4)
            self.b = nn.Linear(4, 4)

    torch.manual_seed(0)
    ref = _Model()
    path = tmp_path / "tiny.safetensors"
    save_file(
        {f"model.{k}": v.clone() for k, v in ref.state_dict().items()},
        str(path),
    )

    model = _Model()
    info = _load_weights_streaming(model, path, label="Transformer")

    assert info["remap"] == "model."
    assert info["coverage"] == pytest.approx(1.0)
    assert info["missing"] == [] and info["unexpected"] == []
    for key, value in ref.state_dict().items():
        assert torch.equal(model.state_dict()[key], value)


def test_stream_load_rejects_shape_mismatch(tmp_path) -> None:
    from safetensors.torch import save_file

    from training.model_loading import _load_weights_streaming

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(4, 4)

    path = tmp_path / "bad.safetensors"
    save_file({"a.weight": torch.zeros(8, 8), "a.bias": torch.zeros(8)}, str(path))

    with pytest.raises(RuntimeError, match="加载失败"):
        _load_weights_streaming(_Model(), path, label="Transformer")
