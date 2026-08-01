#!/usr/bin/env bash
# Minimal single-GPU validation for Slime + SGLang 0.5.12.post1 + Vortex.
#
# This runs one Student rollout without initializing the Megatron training model
# or updating parameters. It verifies the complete path from Slime arguments to
# SGLang ServerArgs, the Vortex plugin, sparse inference, and generated output.
#
# Requirements:
#   1. Slime's SGLang 0.5.12.post1 image/environment;
#   2. vortex_torch installed in the same Python environment;
#   3. a local DAPO-Math-17K data file.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SLIME_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-1.7B}"
PROMPT_DATA="${PROMPT_DATA:-/root/dapo-math-17k/dapo-math-17k.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-/tmp/slime_vortex_rollout_smoke}"
MEGATRON_PATH="${MEGATRON_PATH:-/root/Megatron-LM}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8265}"

# VortexConfig is passed to SGLang as one JSON string. Export VORTEX_CONFIG
# before launching to select another sparse algorithm or top-k setting.
if [[ -z "${VORTEX_CONFIG:-}" ]]; then
    VORTEX_CONFIG='{"module_name":"gqa_block_sparse_attention","attention_backend":"flashinfer","impl_backend":"triton","block_size":16,"topk_val":30,"topk_ratio":0.0,"block_reserved_bos":1,"block_reserved_eos":2,"layers_skip":[0],"max_seq_lens":1024,"workload_chunk_size":32,"dtype":"bfloat16"}'
fi

if [[ ! -f "${PROMPT_DATA}" ]]; then
    echo "Prompt data does not exist: ${PROMPT_DATA}" >&2
    echo "Set PROMPT_DATA=/path/to/dapo-math-17k.jsonl" >&2
    exit 1
fi

# Reject malformed JSON before allocating a GPU.
python3 -c 'import json, sys; json.loads(sys.argv[1])' "${VORTEX_CONFIG}"

mkdir -p "${OUTPUT_DIR}"
cd "${SLIME_ROOT}"
source "${SLIME_ROOT}/scripts/models/qwen3-1.7B.sh"

# Run a CPU-only argument preflight before allocating a GPU.
python3 examples/vortex/check_integration.py \
    --sglang-vortex-config "${VORTEX_CONFIG}"

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_PATH}"
    # Rollout-only mode does not load training state; keep this field for Slime's common argument contract.
    --ref-load "${MODEL_PATH}"
)

ROLLOUT_ARGS=(
    --prompt-data "${PROMPT_DATA}"
    --input-key prompt
    --label-key label
    --apply-chat-template
    # Use the non-thinking path for the current Qwen3 Student.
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
    # The smoke test does not need a large CUDA Graph warmup; disabling it shortens startup.
    --sglang-disable-cuda-graph
    # Slime adds the sglang_ prefix and restores ServerArgs.vortex when launching the engine.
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

echo "Vortex rollout smoke test completed. Results: ${OUTPUT_DIR}"
