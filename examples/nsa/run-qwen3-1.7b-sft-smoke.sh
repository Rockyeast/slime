#!/usr/bin/env bash
# Single-GPU, single-batch, single-optimizer-step Slime + Megatron + NSA validation.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SLIME_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to a local Qwen3-1.7B Hugging Face checkpoint}"
MEGATRON_CKPT="${MEGATRON_CKPT:?Set MEGATRON_CKPT to a persistent checkpoint directory}"
NSA_SOURCE_ROOT="${NSA_SOURCE_ROOT:?Set NSA_SOURCE_ROOT so block_sparse_attention.nsa is importable}"
PROMPT_DATA="${PROMPT_DATA:-${SLIME_ROOT}/examples/nsa/smoke-sft.jsonl}"
MEGATRON_PATH="${MEGATRON_PATH:-/root/Megatron-LM}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8266}"

for path in "${MODEL_PATH}" "${PROMPT_DATA}" "${NSA_SOURCE_ROOT}/block_sparse_attention/nsa.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "Required path does not exist: ${path}" >&2
        exit 1
    fi
done

cd "${SLIME_ROOT}"
source "${SLIME_ROOT}/scripts/models/qwen3-1.7B.sh"

export PYTHONPATH="${SLIME_ROOT}:${NSA_SOURCE_ROOT}:${MEGATRON_PATH}:${PYTHONPATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Convert Hugging Face weights only when the Megatron cache is absent; later Modal runs reuse the Volume.
if [[ ! -f "${MEGATRON_CKPT}/latest_checkpointed_iteration.txt" ]]; then
    echo "First run: converting Qwen3-1.7B Hugging Face weights to a Megatron checkpoint."
    python3 tools/convert_hf_to_torch_dist.py \
        "${MODEL_ARGS[@]}" \
        --hf-checkpoint "${MODEL_PATH}" \
        --save "${MEGATRON_CKPT}" \
        --bf16 \
        --tensor-model-parallel-size 1 \
        --pipeline-model-parallel-size 1 \
        --context-parallel-size 1 \
        --attention-backend flash
fi

python3 examples/nsa/check_integration.py \
    --spec slime_plugins.models.nsa_attention get_nsa_spec \
    --custom-config-path examples/nsa/nsa-qwen3-1.7b.yaml

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_PATH}"
    # When the output directory is absent, Slime uses ref-load as the initial Student weights.
    --ref-load "${MEGATRON_CKPT}"
)

SFT_ARGS=(
    --rollout-function-path slime.rollout.sft_rollout.generate_rollout
    --prompt-data "${PROMPT_DATA}"
    --input-key messages
    --num-rollout 1
    --rollout-batch-size 1
    --global-batch-size 1
    --num-steps-per-rollout 1
    --loss-type sft_loss
    --calculate-per-token-loss
    --disable-compute-advantages-and-returns
    --debug-train-only
)

NSA_ARGS=(
    --spec slime_plugins.models.nsa_attention get_nsa_spec
    --custom-config-path examples/nsa/nsa-qwen3-1.7b.yaml
    --qkv-format thd
)

PERF_ARGS=(
    --actor-num-nodes 1
    --actor-num-gpus-per-node 1
    --num-gpus-per-node 1
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size 1
    --expert-tensor-parallel-size 1
    --use-dynamic-batch-size
    --max-tokens-per-gpu 1024
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-5
    --lr-decay-style constant
    --weight-decay 0.0
    --adam-beta1 0.9
    --adam-beta2 0.95
)

MISC_ARGS=(
    --bf16
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --attention-backend flash
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
)

ray start --head \
    --node-ip-address 127.0.0.1 \
    --num-gpus 1 \
    --disable-usage-stats \
    --dashboard-host 127.0.0.1 \
    --dashboard-port "${RAY_DASHBOARD_PORT}"
trap 'ray stop --force >/dev/null 2>&1 || true' EXIT

ray job submit --address="http://127.0.0.1:${RAY_DASHBOARD_PORT}" \
    --runtime-env-json "{\"env_vars\":{\"PYTHONPATH\":\"${PYTHONPATH}\",\"CUDA_DEVICE_MAX_CONNECTIONS\":\"1\"}}" \
    -- python3 train.py \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${SFT_ARGS[@]}" \
    "${NSA_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${MISC_ARGS[@]}"

echo "NSA SFT smoke test completed: one batch, one backward pass, and one optimizer step."
