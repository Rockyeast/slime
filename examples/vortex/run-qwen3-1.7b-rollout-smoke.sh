#!/usr/bin/env bash
# Slime + SGLang 0.5.12.post1 + Vortex 的单 GPU 最小验证。
#
# 这里只运行一轮 Student rollout，不初始化 Megatron 训练模型，也不做参数更新。
# 目标是先证明：Slime 参数 -> SGLang ServerArgs -> Vortex plugin -> 稀疏推理
# 这条路径能够完整启动并生成回答。
#
# 运行前需要：
#   1. 使用 Slime 的 SGLang 0.5.12.post1 镜像/环境；
#   2. 在同一 Python 环境安装 vortex_torch；
#   3. 准备 DAPO-Math-17K 数据文件。

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SLIME_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-1.7B}"
PROMPT_DATA="${PROMPT_DATA:-/root/dapo-math-17k/dapo-math-17k.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-/tmp/slime_vortex_rollout_smoke}"
MEGATRON_PATH="${MEGATRON_PATH:-/root/Megatron-LM}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8265}"

# VortexConfig 会作为一个 JSON 字符串整体传入 SGLang。
# 如需换稀疏算法或 top-k，可以在运行脚本前 export VORTEX_CONFIG='...'.
if [[ -z "${VORTEX_CONFIG:-}" ]]; then
    VORTEX_CONFIG='{"module_name":"gqa_block_sparse_attention","attention_backend":"flashinfer","impl_backend":"triton","block_size":16,"topk_val":30,"topk_ratio":0.0,"block_reserved_bos":1,"block_reserved_eos":2,"layers_skip":[0],"max_seq_lens":1024,"workload_chunk_size":32,"dtype":"bfloat16"}'
fi

if [[ ! -f "${PROMPT_DATA}" ]]; then
    echo "找不到训练数据：${PROMPT_DATA}" >&2
    echo "请先设置 PROMPT_DATA=/实际路径/dapo-math-17k.jsonl" >&2
    exit 1
fi

# JSON 写错时在占用 GPU 之前直接失败。
python3 -c 'import json, sys; json.loads(sys.argv[1])' "${VORTEX_CONFIG}"

mkdir -p "${OUTPUT_DIR}"
cd "${SLIME_ROOT}"
source "${SLIME_ROOT}/scripts/models/qwen3-1.7B.sh"

# 先做纯 CPU 参数检查，不成功就不占用 GPU。
python3 examples/vortex/check_integration.py \
    --sglang-vortex-config "${VORTEX_CONFIG}"

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_PATH}"
    # rollout-only 不读取训练权重；保留该字段以满足 Slime 通用参数结构。
    --ref-load "${MODEL_PATH}"
)

ROLLOUT_ARGS=(
    --prompt-data "${PROMPT_DATA}"
    --input-key prompt
    --label-key label
    --apply-chat-template
    # 当前目标 Student 是 Qwen3 non-thinking 路径。
    --apply-chat-template-kwargs '{"enable_thinking":false}'
    --rollout-shuffle
    --rm-type deepscaler
    --num-rollout 1
    --rollout-batch-size 1
    --n-samples-per-prompt 1
    --num-steps-per-rollout 1
    --global-batch-size 1
    --rollout-max-response-len 256
    --rollout-temperature 1
    --debug-rollout-only
    --save-debug-rollout-data "${OUTPUT_DIR}/rollout_{rollout_id}.pt"
)

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 1
    --sglang-mem-fraction-static 0.6
    --sglang-page-size 16
    --sglang-attention-backend flashinfer
    # smoke test 不需要预编译大量 CUDA Graph，关闭后可显著缩短启动时间。
    --sglang-disable-cuda-graph
    # Slime 加上 sglang_ 前缀，启动 engine 时再还原为 ServerArgs.vortex。
    --sglang-vortex-config "${VORTEX_CONFIG}"
)

MISC_ARGS=(
    --advantage-estimator grpo
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size 1
    --expert-tensor-parallel-size 1
    --attention-backend flash
    --actor-num-nodes 1
    --actor-num-gpus-per-node 1
    --rollout-num-gpus 1
)

ray start --head \
    --node-ip-address 127.0.0.1 \
    --num-gpus 1 \
    --disable-usage-stats \
    --dashboard-host 127.0.0.1 \
    --dashboard-port "${RAY_DASHBOARD_PORT}"
trap 'ray stop --force >/dev/null 2>&1 || true' EXIT

ray job submit --address="http://127.0.0.1:${RAY_DASHBOARD_PORT}" \
    --runtime-env-json "{\"env_vars\":{\"PYTHONPATH\":\"${MEGATRON_PATH}\",\"CUDA_DEVICE_MAX_CONNECTIONS\":\"1\"}}" \
    -- python3 train.py \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${ROLLOUT_ARGS[@]}" \
    "${SGLANG_ARGS[@]}" \
    "${MISC_ARGS[@]}"

echo "Vortex rollout smoke test 完成，结果位于 ${OUTPUT_DIR}。"
