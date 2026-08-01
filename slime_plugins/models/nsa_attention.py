"""Megatron core-attention adapter for the project NSA training kernel.

The existing Dense-to-Sparse implementation registers NSA as a Hugging Face
attention backend.  Slime trains with Megatron-Core instead, so the HF registry
is never consulted.  This module adapts Megatron's packed THD Q/K/V tensors to
the ``[1, total_tokens, heads, head_dim]`` layout expected by the existing NSA
kernel without copying the Triton implementation into Slime.

Select :func:`get_nsa_spec` through Megatron's ``--spec`` option and provide the
NSA settings through Slime's ``--custom-config-path`` YAML file.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from torch import Tensor

from slime.utils.misc import load_function
from slime_plugins.models.flash_dot_product_attention import FlashDotProductAttention


class NSACoreAttention(MegatronModule):
    """Call the existing causal NSA Triton kernel from Megatron SelfAttention.

    The first MVP intentionally supports the layout used by Slime dynamic-batch
    training only: packed THD, no context parallelism, no attention dropout and
    no attention bias.  Unsupported modes fail loudly instead of silently
    falling back to a semantically different attention implementation.
    """

    _sparse_forward_reported = False

    def __init__(
        self,
        config: TransformerConfig,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        attention_dropout: float | None = None,
        softmax_scale: float | None = None,
        cp_comm_type: str = "p2p",
        pg_collection: ProcessGroupCollection | None = None,
    ) -> None:
        super().__init__(config=config)
        self.config = config
        self.layer_number = max(1, layer_number)
        self.layer_index = self.layer_number - 1

        assert config.context_parallel_size == 1, "NSA training MVP does not support context parallelism"
        dropout = config.attention_dropout if attention_dropout is None else attention_dropout
        assert dropout == 0.0, "NSA training kernel does not implement attention dropout"

        self.block_size = int(config.slime_nsa_block_size)
        self.block_counts = int(config.slime_nsa_block_counts)
        self.window_offset = int(config.slime_nsa_window_offset)
        self.dense_layers = frozenset(int(layer) for layer in config.slime_nsa_dense_layers)
        self.nsa_func: Callable[..., Tensor] = load_function(config.slime_nsa_kernel_path)

        assert self.block_size > 0, "nsa_block_size must be positive"
        assert self.block_counts > 0, "nsa_block_counts must be positive"

        # Layers explicitly excluded from sparsity still need a packed-sequence
        # implementation. Megatron's local DotProductAttention rejects THD, so
        # reuse Slime's existing FlashAttention adapter for those layers.
        self.dense_attention = FlashDotProductAttention(
            config=config,
            layer_number=layer_number,
            attn_mask_type=attn_mask_type,
            attention_type=attention_type,
            attention_dropout=attention_dropout,
            softmax_scale=softmax_scale,
            cp_comm_type=cp_comm_type,
            pg_collection=pg_collection,
        )

    @staticmethod
    def _as_thd(tensor: Tensor, name: str) -> Tensor:
        """Normalize Megatron packed Q/K/V to ``[total_tokens, heads, dim]``."""

        if tensor.ndim == 4:
            assert tensor.size(1) == 1, f"packed {name} must have dummy batch size 1, got {tensor.shape}"
            tensor = tensor.squeeze(1)
        assert tensor.ndim == 3, f"packed {name} must be THD, got {tensor.shape}"
        return tensor.contiguous()

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None,
        attn_mask_type: AttnMaskType | None = None,
        attention_bias: Tensor | None = None,
        packed_seq_params: PackedSeqParams | None = None,
    ) -> Tensor:
        """对 packed 样本执行稠密 Attention，或者调用项目已有的稀疏 NSA Kernel。

        Megatron 已经在进入本函数前完成 Q/K/V 线性投影，因此这里接收的不是
        hidden state，而是准备送入核心 Attention 计算的 query、key 和 value。
        本函数的主要职责是把 Megatron 的输入格式转换为 ``nsa_func`` 所需格式。
        """

        # 第 1 步：部分层可以明确保留为稠密 Attention。
        # 例如 dense_layers=[0, 1] 时，第 0、1 层直接复用 Slime 已有的
        # FlashAttention 实现，不进入后面的 NSA 稀疏路径。
        if self.layer_index in self.dense_layers:
            return self.dense_attention(
                query,
                key,
                value,
                attention_mask,
                attn_mask_type=attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
            )

        # 第 2 步：检查当前输入是否属于 NSA MVP 支持的范围。
        # 当前版本不支持 attention bias，并且要求动态 batch 已经被 Megatron
        # 打包成 THD（Total tokens, Heads, head Dimension）格式。
        assert attention_bias is None, "NSA training MVP does not support attention bias"
        assert packed_seq_params is not None, "NSA training requires packed_seq_params"
        assert packed_seq_params.qkv_format == "thd", (
            f"NSA training requires qkv_format='thd', got {packed_seq_params.qkv_format!r}"
        )

        # 第 3 步：统一 Q/K/V 的形状。
        # Megatron 可能传入 [T, 1, H, D]，也可能已经是 [T, H, D]；
        # _as_thd() 会去掉 packed 输入中无实际意义的 batch=1 维，最终统一为：
        #   query: [总 token 数 T, Query head 数 HQ, head 维度 D]
        #   key/value: [总 token 数 T, KV head 数 H, head 维度 D]
        query = self._as_thd(query, "query")
        key = self._as_thd(key, "key")
        value = self._as_thd(value, "value")

        # 当前处理的是 self-attention，所以 Q、K、V 覆盖的 token 总数必须相同；
        # NSA Kernel 当前也要求 K 和 V 的整体形状一致。
        assert query.size(0) == key.size(0) == value.size(0), "NSA self-attention requires equal Q/K/V lengths"
        assert key.shape == value.shape, "NSA key/value shapes must match"

        # 第 4 步：取得 cu_seqlens（每条样本在 packed token 流中的边界）。
        # 例如两条序列长度分别为 3 和 5，则所有 token 会拼成长度 8，
        # cu_seqlens=[0, 3, 8]，表示第一条占 [0,3)，第二条占 [3,8)。
        cu_seqlens = packed_seq_params.cu_seqlens_q
        assert cu_seqlens is not None, "NSA training requires cu_seqlens_q"
        if packed_seq_params.cu_seqlens_kv is not None:
            # self-attention 的 Q 与 KV 来自同一批序列，因此二者边界必须完全相同。
            assert torch.equal(cu_seqlens, packed_seq_params.cu_seqlens_kv), (
                "NSA self-attention requires identical query and KV sequence boundaries"
            )
        # NSA Triton Kernel 要求 cu_seqlens 位于同一 GPU、使用 int32 且内存连续。
        cu_seqlens = cu_seqlens.to(device=query.device, dtype=torch.int32).contiguous()

        # 第一次真正走到稀疏路径时打印一次关键信息，用来确认训练没有静默回退
        # 到稠密 Attention。类变量保证整个进程只打印一次，避免每层每步刷屏。
        if not NSACoreAttention._sparse_forward_reported:
            print(
                "NSA sparse training active: "
                f"layer={self.layer_index}, tokens={query.size(0)}, "
                f"block_size={self.block_size}, block_counts={self.block_counts}, "
                f"q_heads={query.size(1)}, kv_heads={key.size(1)}",
                flush=True,
            )
            NSACoreAttention._sparse_forward_reported = True

        # 第 5 步：调用 Dense-to-Sparse 已有的 NSA Kernel。
        # nsa_func 要求 [B, T, H, D]，而上面统一后的 Megatron packed Tensor 是
        # [T, H, D]，因此用 unsqueeze(0) 临时补出 B=1：
        #   q/k/v            来自 Megatron 当前层
        #   cu_seqlens       来自 packed_seq_params
        #   block_* / window 来自 Slime NSA 配置
        output = self.nsa_func(
            q=query.unsqueeze(0),
            k=key.unsqueeze(0),
            v=value.unsqueeze(0),
            cu_seqlens=cu_seqlens,
            block_size=self.block_size,
            block_counts=self.block_counts,
            window_offset=self.window_offset,
        )

        # 第 6 步：Kernel 应返回 [1, T, HQ, D]。检查后去掉临时添加的 B=1，
        # 恢复成 Megatron 后续 o_proj 所期望的 [T, HQ, D]。
        assert output.shape == (1, *query.shape), (
            f"NSA kernel returned {output.shape}, expected {(1, *query.shape)}"
        )
        return output.squeeze(0).contiguous()


def get_nsa_spec(args, config: TransformerConfig, vp_stage=None):
    """Build the normal Qwen Megatron layer spec with NSA as core attention."""

    del vp_stage  # Layer numbering is supplied by Megatron when modules are built.

    config.slime_nsa_kernel_path = getattr(
        args, "nsa_kernel_path", "block_sparse_attention.nsa.nsa_func"
    )
    config.slime_nsa_block_size = getattr(args, "nsa_block_size", 16)
    config.slime_nsa_block_counts = getattr(args, "nsa_block_counts", 32)
    config.slime_nsa_window_offset = getattr(args, "nsa_window_offset", 0)
    config.slime_nsa_dense_layers = getattr(args, "nsa_dense_layers", [0, 1])

    common_kwargs = dict(
        num_experts=args.num_experts,
        moe_grouped_gemm=args.moe_grouped_gemm,
        qk_layernorm=args.qk_layernorm,
        multi_latent_attention=args.multi_latent_attention,
        moe_use_legacy_grouped_gemm=args.moe_use_legacy_grouped_gemm,
    )
    if args.transformer_impl == "transformer_engine":
        layer_spec = get_gpt_layer_with_transformer_engine_spec(**common_kwargs)
    else:
        layer_spec = get_gpt_layer_local_spec(
            **common_kwargs,
            normalization=args.normalization,
        )

    assert not args.multi_latent_attention, "NSA training MVP currently supports GQA/MHA, not MLA"
    layer_spec.submodules.self_attention.submodules.core_attention = NSACoreAttention
    return layer_spec
