"""Anima 族加载器（多模型 PR-2b，自 training/models.py 函数级迁入）。

load_anima_model / load_text_encoders 是族知识（checkpoint 形状推断两档、
llm_adapter 缺失兜底、Qwen+T5 双 encoder）；VAEWrapper / load_vae 为跨族
共享资产留在 training.vae（D6）。
"""

from __future__ import annotations

import contextlib
import logging
import re
from pathlib import Path

from studio.infrastructure.log_messages import msg
from studio.services.inference.checkpoint_arch import (
    AnimaCheckpointArch,
    inspect_anima_checkpoint,
)
from training.model_loading import (
    _load_safetensors_state_dict,
    _load_weights_best_effort,
    _load_weights_streaming,
    skip_random_init,
)

logger = logging.getLogger(__name__)

#: checkpoint 里随模型一起存下来的 RoPE 派生缓冲（第三方训练器会把
#: ``pos_embedder.seq / dim_spatial_range / dim_temporal_range`` 存进文件）。
#: 它们不是权重，形状与值都由本地建模配置决定（seq 长度 = max_img_h // patch），
#: 与写文件那边的配置无关。根因修在建模侧（三者均 ``persistent=False``，不参与
#: load_state_dict 的形状比对）；这里加载前再剥一遍，只为不把它们记成 unexpected。
_DERIVED_BUFFER_RE = re.compile(r"(?:^|\.)pos_embedder\.")


def swapped_param_ratio_from_header(checkpoint_path, blocks_to_swap: int) -> float:
    """换出层占全模型参数的比例，从 safetensors header 数 numel（不读 payload）。

    krea2 用固定 config 数 meta 模型参数；Anima 的层数由 checkpoint 决定
    （官方 2B=28 层 / 14B=36 层 / 第三方插层扩展版更多），header 才是版本真相，
    且数参数天然 dtype 无关（显存折扣必须按比例乘文件实际大小，见 krea2 loader
    同名函数的说明）。
    """
    if blocks_to_swap <= 0:
        return 0.0
    return inspect_anima_checkpoint(checkpoint_path).swapped_param_ratio(blocks_to_swap)


def arch_to_config(arch: AnimaCheckpointArch) -> dict:
    """底模架构 → ``Anima(**config)`` 构造参数（纯函数，可单测）。

    层数 / 通道数 / 输入通道来自 header；其余是 Anima 族固定的建模常量。
    """
    if arch.num_heads is None:
        raise RuntimeError(f"未知的 model_channels={arch.model_channels}")
    return dict(
        max_img_h=1024, max_img_w=1024, max_frames=128,
        in_channels=arch.in_channels, out_channels=16,
        patch_spatial=2, patch_temporal=1,
        concat_padding_mask=True,
        model_channels=arch.model_channels,
        num_blocks=arch.num_blocks, num_heads=arch.num_heads,
        crossattn_emb_channels=1024,
        pos_emb_cls="rope3d", pos_emb_learnable=True,
        pos_emb_interpolation="crop",
        use_adaln_lora=True, adaln_lora_dim=256,
        rope_h_extrapolation_ratio=4.0 if arch.in_channels == 16 else 3.0,
        rope_w_extrapolation_ratio=4.0 if arch.in_channels == 16 else 3.0,
        rope_t_extrapolation_ratio=1.0,
    )


def drop_derived_buffers(sd: dict) -> dict:
    """剥掉 checkpoint 里的 RoPE 派生缓冲（见 ``_DERIVED_BUFFER_RE``）。返回新 dict。"""
    dropped = [k for k in sd if _DERIVED_BUFFER_RE.search(k)]
    if not dropped:
        return sd
    logger.debug(
        "dropping %d derived RoPE buffer(s) from checkpoint (recomputed from local config): %s",
        len(dropped), ", ".join(dropped[:4]),
    )
    dropped_set = set(dropped)
    return {k: v for k, v in sd.items() if k not in dropped_set}


def _assert_skip_init_safe(model, info: dict, loaded_keys) -> None:
    """跳过随机初始化后，checkpoint 必须覆盖全部参数。

    llm_adapter 例外：checkpoint 完全没有它时 loader 会显式禁用（置 None），
    不会被前向使用；但只缺一部分仍会报错（不能一半随机一半加载）。派生
    RoPE buffer 不是 Parameter，由 __init__ 重算。
    """
    has_llm_adapter = any("llm_adapter" in key for key in loaded_keys)
    param_names = set(dict(model.named_parameters()).keys())
    missing = sorted(
        key for key in info.get("missing", ())
        if key in param_names
        and (has_llm_adapter or not key.startswith("llm_adapter."))
    )
    if missing:
        preview = ", ".join(missing[:8])
        raise RuntimeError(
            f"Transformer checkpoint 缺少 {len(missing)} 个参数（{preview}），"
            f"不能跳过随机初始化——这些参数会保持未初始化内存。请使用完整权重。"
        )


def place_model_for_block_swap(model, device, dtype, blocks_to_swap: int) -> int:
    """换出层不上卡的模型放置：CPU 内 cast 到 dtype，只把非换出部分搬上 GPU。

    §9.4 纪律（docs/design/block-swap.md）：**不能全量上卡再搬下来**——那样
    GPU 瞬时峰值仍等于完整模型，小卡目标不成立。换出层留在 CPU（dtype 已
    cast），pinned 化由 ``PinnedBlockSwap._build`` 就地接管（已在 CPU 的张量
    只 pin、不重复拷贝）。

    返回实际换出层数（clamp 到总层数——blocks_to_swap 是全局设置，用户可能
    按层数更多的版本调的值喂给层数少的版本，超界按全量换出处理）。
    """
    import torch

    from training.sysmem import check_pinned_budget

    total = len(model.blocks)
    num_swap = min(int(blocks_to_swap), total)
    first = total - num_swap
    swapped_prefixes = tuple(f"blocks.{i}." for i in range(first, total))

    # pinned 预算护栏先行（B6：fail-fast，此刻尚无任何 GPU / pinned 分配）
    elem = torch.empty(0, dtype=dtype).element_size()
    need = sum(
        p.numel() for n, p in model.named_parameters()
        if n.startswith(swapped_prefixes)
    ) * elem
    check_pinned_budget(need, blocks=num_swap)

    model.to(dtype=dtype)  # CPU 内 cast（fp32 构建 → 目标 dtype）
    target = torch.device(device)
    for name, param in model.named_parameters():
        if not name.startswith(swapped_prefixes):
            param.data = param.data.to(target)
    for name, buf in model.named_buffers():
        if not name.startswith(swapped_prefixes):
            buf.data = buf.data.to(target)
    logger.debug(
        "block_swap: placement swapped=%d/%d pinned=%.2f GB rest_on_gpu=true",
        num_swap, total, need / 1024 ** 3,
    )
    return num_swap


def load_anima_model(transformer_path, device, dtype, repo_root, *,
                     flash_attn: bool = True, blocks_to_swap: int = 0,
                     attention_backend: str = "",
                     build_dtype=None, qlora: bool = False,
                     pre_quantize=None, skip_init: bool = True):
    """加载 Anima transformer 模型。

    `flash_attn=False` 显式禁用 flash_attn fast path（attention_backend=xformers/none
    时由 caller 传入），让 caller 完全决定 attention 实现 —— PR #17 那版默认
    fn(True) 强制开 flash_attn 不让用户关，与 cfg.attention_backend 解耦不彻底。

    `attention_backend` 只用于日志：告诉用户「flash_attn 没开是因为你选了哪个
    backend」，与「装没装 flash_attn 包」是两个不同的原因。

    `qlora=True`：底模在 CPU 上以 bf16 构建、流式加载权重，再原地替换成
    bitsandbytes NF4 Linear，最后 `.to(device)` 触发量化。底模冻结，LoRA 走
    LyCORIS bypass。与 block swap 暂不兼容（见 training.quant_bnb）。

    `pre_quantize`：QLoRA 专用的量化前钩子 ``fn(name, Linear)``；在每层被替换
    成 4-bit 之前调用，此时权重仍是原始浮点。Ortho / T-LoRA(ortho) 用它预
    计算 SVD 基（见 utils.ortho_adapter.build_qlora_basis_hook）。

    `skip_init=True`（默认）：建模型时跳过随机分布初始化——权重马上会被
    checkpoint 覆盖，Anima 2B 在 CPU 上这段随机初始化约 60s。加载后会校验
    checkpoint 覆盖了全部参数，缺失参数直接报错（不会留下未初始化内存）。
    只有“建完不加载完整权重”的特殊调用才需要设 False。
    """
    # repo_root 参数保留但已不使用（sister 契约签名「可加不可减不可改」）：模型
    # 代码随仓库发布，走正常 import —— 单一模块身份，exec-load 已退役（多模型
    # PR-2a），attention backend 开关不再需要跨模块别名广播。
    from modeling.anima import anima_modeling, cosmos_predict2_modeling

    Anima = anima_modeling.Anima

    # attention backend 全局开关：set_attention_backend() 一次性清掉未选中的 fast path
    flash_enabled = False
    for module in (cosmos_predict2_modeling, anima_modeling):
        set_backend = getattr(module, "set_attention_backend", None)
        if set_backend is not None:
            try:
                effective = str(set_backend("flash_attn" if flash_attn else "none"))
                flash_enabled = (effective == "flash_attn") or flash_enabled
                continue
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Attention backend could not be set: %s — attention falls back "
                    "to PyTorch SDPA", exc,
                )
                continue
        fn = getattr(module, "set_flash_attn_enabled", None)
        if fn is None:
            continue
        try:
            flash_enabled = bool(fn(flash_attn)) or flash_enabled
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "flash_attn could not be enabled: %s — attention falls back to "
                "PyTorch SDPA", exc,
            )
    if flash_enabled:
        logger.info(msg("train.flash_attn_on"))
    elif not flash_attn:
        # 「设置里关掉」与「包没装」是两个确定原因，各给一条确定文案。
        logger.info(msg(
            "train.flash_attn_off_by_setting",
            backend=attention_backend or "none",
        ))
    else:
        logger.info(msg("train.flash_attn_off_missing"))

    # 从 checkpoint header 推断架构（层数由文件决定，不查表）
    arch = inspect_anima_checkpoint(transformer_path)
    if qlora:
        if blocks_to_swap > 0:
            raise ValueError(
                "QLoRA 4-bit 底模暂不支持 block swap：请把 blocks_to_swap 设为 0。"
            )
        # 4-bit 底模同样先以目标 dtype 建，避免 fp32 的 2× 峰值。
        build_dtype = build_dtype or dtype
    init_ctx = skip_random_init() if skip_init else contextlib.nullcontext()
    with init_ctx:
        if build_dtype is not None:
            # 直接以目标 dtype 构建，避免「fp32 建 → cast」的 2× 峰值。
            # 显式写 dtype 的 buffer（RoPE 的 seq / dim_*_range）仍是 fp32；其余
            # persistent buffer 会被 checkpoint 权重覆盖，不受构建 dtype 影响。
            import torch

            prev_dtype = torch.get_default_dtype()
            torch.set_default_dtype(build_dtype)
            try:
                model = Anima(**arch_to_config(arch))
            finally:
                torch.set_default_dtype(prev_dtype)
            logger.info(
                "loader: built Anima directly in %s (no fp32 staging copy)%s",
                build_dtype, " [qlora]" if qlora else "",
            )
        else:
            model = Anima(**arch_to_config(arch))

    # 加载权重
    if qlora:
        # 流式加载：峰值只多一个张量，避免整份 bf16 state_dict 与模型同时驻留
        # （9.7GB 内存机器上这是能否起来的关键）。派生 RoPE buffer 交给本地重算。
        info = _load_weights_streaming(
            model, Path(transformer_path), label="Transformer",
            skip_key=lambda key: bool(_DERIVED_BUFFER_RE.search(key)),
            cast_dtype=dtype,
        )
        loaded_keys = info.pop("_loaded_keys", set())
    else:
        sd = drop_derived_buffers(_load_safetensors_state_dict(Path(transformer_path)))
        info = _load_weights_best_effort(model, sd, label="Transformer")
        loaded_keys = set(sd.keys())
        del sd
    if skip_init:
        _assert_skip_init_safe(model, info, loaded_keys)
    del info

    # 如果 checkpoint 中完全没有 llm_adapter 权重，随机初始化会把 cross-attn 条件搞乱，直接禁用更安全
    has_llm_adapter = any("llm_adapter" in k for k in loaded_keys)
    if not has_llm_adapter and hasattr(model, "llm_adapter"):
        try:
            model.llm_adapter = None
            logger.warning(
                "The model file has no text-adapter weights: the adapter is "
                "disabled and the text encoder output is fed to the model directly"
            )
        except Exception:
            pass
    if qlora:
        # 必须先在 CPU 完成替换，再 .to(device)：Linear4bit 在 to(cuda) 时才
        # 真正量化并释放 bf16 原权重；先上卡再换会同时占 bf16 + 4-bit 两份。
        from training.quant_bnb import replace_linear_with_4bit

        model.requires_grad_(False)
        stats = replace_linear_with_4bit(
            model, compute_dtype=dtype, before_replace=pre_quantize,
        )
        if stats["replaced"] == 0:
            raise RuntimeError(
                "QLoRA 没有替换任何 Linear：底模可能已经是量化格式，或模型结构与 "
                "预期不符。请检查 transformer_path。"
            )
        logger.info(msg(
            "train.qlora_base_ready",
            replaced=stats["replaced"],
            skipped=(
                stats["skipped_small"] + stats["skipped_nonfloat"]
                + stats["skipped_unaligned"]
            ),
        ))
        # 不能传 dtype=：会把 uint8 打包权重转回浮点，bnb 的量化状态会失效。
        model = model.to(device=device)
    elif blocks_to_swap > 0:
        place_model_for_block_swap(model, device, dtype, blocks_to_swap)
    else:
        model = model.to(device=device, dtype=dtype)
    model.requires_grad_(False)

    # 公开架构事实：LoRA 元数据 / 出图侧兼容判定按它取层数，不再各自数一遍
    model.checkpoint_arch = arch
    logger.info(msg(
        "train.anima_model_loaded", channels=arch.model_channels, blocks=arch.num_blocks,
    ))
    return model


def load_anima_model_inference(transformer_path, device, dtype, repo_root, *,
                               flash_attn: bool = True, blocks_to_swap: int = 0,
                               attention_backend: str = ""):
    """推理专用加载路径（与训练路径分离）。

    与 ``load_anima_model`` 的唯一区别：模型直接以 ``dtype`` 构建，不再先建
    fp32 再 cast。9.7GB 内存的机器上，2.09B 模型的 fp32 峰值 ~8.4GB 是 OOM /
    换页风暴的主因；直接 bf16 构建把这段峰值砍到 ~4.2GB，训练路径完全不动。
    """
    return load_anima_model(
        transformer_path, device, dtype, repo_root,
        flash_attn=flash_attn,
        blocks_to_swap=blocks_to_swap,
        attention_backend=attention_backend,
        build_dtype=dtype,
    )


def load_text_encoders(
    qwen_path,
    t5_tokenizer_path,
    device,
    dtype,
    *,
    comfy_qwen: bool = False,
    t5_fast: bool = False,
):
    """加载文本编码器（Qwen + T5）。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer, T5Tokenizer, T5TokenizerFast

    # Qwen
    qwen_tokenizer = AutoTokenizer.from_pretrained(qwen_path, trust_remote_code=True)
    if comfy_qwen:
        from training.families.anima.comfy_qwen import load_comfy_qwen3_encoder

        qwen_model = load_comfy_qwen3_encoder(qwen_path, device=device, dtype=dtype)
    else:
        qwen_model = AutoModelForCausalLM.from_pretrained(
            qwen_path, torch_dtype=dtype, trust_remote_code=True
        ).to(device).eval().requires_grad_(False)

    # T5 tokenizer
    t5_cls = T5TokenizerFast if t5_fast else T5Tokenizer
    if t5_tokenizer_path and Path(t5_tokenizer_path).exists():
        t5_tokenizer = t5_cls.from_pretrained(t5_tokenizer_path)
    else:
        logger.warning(
            "T5 tokenizer not found locally (t5_tokenizer_path=%s): downloading "
            "google/t5-v1_1-xxl from Hugging Face — this needs a working internet "
            "connection",
            t5_tokenizer_path or "unset",
        )
        try:
            t5_tokenizer = t5_cls.from_pretrained("google/t5-v1_1-xxl")
        except Exception as e:
            raise RuntimeError(
                f"T5 tokenizer 下载失败（google/t5-v1_1-xxl）：{type(e).__name__}: {e}\n"
                f"请检查网络后重试；或在 Studio 设置页下载 t5_tokenizer 模型，"
                f"并确认 t5_tokenizer_path（当前值：{t5_tokenizer_path or '未配置'}）指向该目录。"
            ) from e

    logger.info(msg("train.text_encoder_loaded"))
    return qwen_model, qwen_tokenizer, t5_tokenizer
