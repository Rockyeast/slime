#!/usr/bin/env bash
# Evaluate any compatible Hugging Face checkpoint with Slime, SGLang, and Vortex.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SLIME_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
source "${SCRIPT_DIR}/common.sh"

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the Hugging Face checkpoint or model directory to evaluate}"
EVAL_DATA="${EVAL_DATA:?Set EVAL_DATA to the evaluation JSONL/JSON/Parquet file}"
OUTPUT_DIR="${OUTPUT_DIR:-/tmp/slime_nsa_eval}"
MODEL_ARGS_SCRIPT="${MODEL_ARGS_SCRIPT:-scripts/models/qwen3-1.7B.sh}"
MODEL_ARGS_SCRIPT_PATH="$(nsa_resolve_path "${SLIME_ROOT}" "${MODEL_ARGS_SCRIPT}")"
MEGATRON_PATH="${MEGATRON_PATH:-/root/Megatron-LM}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8267}"
RAY_GCS_PORT="${RAY_GCS_PORT:-6379}"

EVAL_NAME="${EVAL_NAME:-AIME}"
EVAL_INPUT_KEY="${EVAL_INPUT_KEY:-prompt}"
EVAL_LABEL_KEY="${EVAL_LABEL_KEY:-label}"
EVAL_MAX_RESPONSE_LEN="${EVAL_MAX_RESPONSE_LEN:-1024}"
EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-0.0}"
EVAL_TOP_P="${EVAL_TOP_P:-1.0}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-1}"
RM_TYPE="${RM_TYPE:-math}"
CHAT_TEMPLATE_KWARGS="${CHAT_TEMPLATE_KWARGS:-}"
if [[ -z "${CHAT_TEMPLATE_KWARGS}" ]]; then
    CHAT_TEMPLATE_KWARGS='{"enable_thinking":false}'
fi

ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS:-1}"
ROLLOUT_GPUS_PER_ENGINE="${ROLLOUT_GPUS_PER_ENGINE:-1}"
TP_SIZE="${TP_SIZE:-${ROLLOUT_GPUS_PER_ENGINE}}"
SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.6}"
SGLANG_PAGE_SIZE="${SGLANG_PAGE_SIZE:-16}"

nsa_require_path "${EVAL_DATA}"
nsa_require_path "${MODEL_ARGS_SCRIPT_PATH}"
nsa_require_positive_int "EVAL_MAX_RESPONSE_LEN" "${EVAL_MAX_RESPONSE_LEN}"
nsa_require_positive_int "N_SAMPLES_PER_PROMPT" "${N_SAMPLES_PER_PROMPT}"
nsa_require_positive_int "ROLLOUT_NUM_GPUS" "${ROLLOUT_NUM_GPUS}"
nsa_require_positive_int "ROLLOUT_GPUS_PER_ENGINE" "${ROLLOUT_GPUS_PER_ENGINE}"
nsa_require_positive_int "TP_SIZE" "${TP_SIZE}"

if [[ -z "${VORTEX_CONFIG:-}" ]]; then
    VORTEX_CONFIG='{"module_name":"gqa_block_sparse_attention","attention_backend":"flashinfer","impl_backend":"triton","block_size":16,"topk_val":30,"topk_ratio":0.0,"block_reserved_bos":1,"block_reserved_eos":2,"layers_skip":[0],"max_seq_lens":4096,"workload_chunk_size":32,"dtype":"bfloat16"}'
fi
python3 -c 'import json, sys; json.loads(sys.argv[1])' "${VORTEX_CONFIG}"
python3 -c 'import json, sys; value=json.loads(sys.argv[1]); assert isinstance(value, dict)' "${CHAT_TEMPLATE_KWARGS}"

mkdir -p "${OUTPUT_DIR}"
cd "${SLIME_ROOT}"
source "${MODEL_ARGS_SCRIPT_PATH}"

export PYTHONPATH="${SLIME_ROOT}:${MEGATRON_PATH}:${PYTHONPATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS=1

python3 examples/vortex/check_integration.py --sglang-vortex-config "${VORTEX_CONFIG}"

EVAL_ARGS=(
    --rollout-function-path slime.rollout.sglang_rollout.generate_rollout
    --eval-function-path slime.rollout.sglang_rollout.generate_rollout
    --eval-interval 1
    --eval-prompt-data "${EVAL_NAME}" "${EVAL_DATA}"
    --eval-input-key "${EVAL_INPUT_KEY}"
    --eval-label-key "${EVAL_LABEL_KEY}"
    --n-samples-per-eval-prompt "${N_SAMPLES_PER_PROMPT}"
    --eval-temperature "${EVAL_TEMPERATURE}"
    --eval-top-p "${EVAL_TOP_P}"
    --eval-max-response-len "${EVAL_MAX_RESPONSE_LEN}"
    --apply-chat-template
    --apply-chat-template-kwargs "${CHAT_TEMPLATE_KWARGS}"
    --rm-type "${RM_TYPE}"
    # num-rollout=0 selects Slime's evaluation-only path without parameter updates.
    --num-rollout 0
    --rollout-batch-size 1
    --global-batch-size 1
    --debug-rollout-only
    --save-debug-rollout-data "${OUTPUT_DIR}/rollout_{rollout_id}.pt"
)

SGLANG_ARGS=(
    --rollout-num-gpus "${ROLLOUT_NUM_GPUS}"
    --rollout-num-gpus-per-engine "${ROLLOUT_GPUS_PER_ENGINE}"
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC}"
    --sglang-page-size "${SGLANG_PAGE_SIZE}"
    --sglang-attention-backend flashinfer
    --sglang-disable-cuda-graph
    --sglang-vortex-config "${VORTEX_CONFIG}"
)

MISC_ARGS=(
    --hf-checkpoint "${MODEL_PATH}"
    --ref-load "${MODEL_PATH}"
    --tensor-model-parallel-size "${TP_SIZE}"
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size 1
    --expert-tensor-parallel-size 1
    --attention-backend flash
)

ray start --head \
    --node-ip-address 127.0.0.1 \
    --port "${RAY_GCS_PORT}" \
    --num-gpus "${ROLLOUT_NUM_GPUS}" \
    --disable-usage-stats \
    --dashboard-host 127.0.0.1 \
    --dashboard-port "${RAY_DASHBOARD_PORT}"
nsa_register_ray_session
trap 'nsa_stop_registered_ray_session >/dev/null 2>&1 || true' EXIT

ray job submit --address="http://127.0.0.1:${RAY_DASHBOARD_PORT}" \
    --runtime-env-json "{\"env_vars\":{\"PYTHONPATH\":\"${PYTHONPATH}\",\"CUDA_DEVICE_MAX_CONNECTIONS\":\"1\"}}" \
    -- python3 train.py \
    "${MODEL_ARGS[@]}" \
    "${EVAL_ARGS[@]}" \
    "${SGLANG_ARGS[@]}" \
    "${MISC_ARGS[@]}"

echo "Vortex evaluation completed. Per-sample artifacts: ${OUTPUT_DIR}"
