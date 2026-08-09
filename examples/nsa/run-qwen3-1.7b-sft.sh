#!/usr/bin/env bash
# Run checkpointable and resumable SFT with the NSA kernel in Slime/Megatron.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SLIME_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
source "${SCRIPT_DIR}/common.sh"

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to a local Hugging Face checkpoint}"
MEGATRON_CKPT="${MEGATRON_CKPT:?Set MEGATRON_CKPT to the initial Megatron checkpoint}"
PROMPT_DATA="${PROMPT_DATA:?Set PROMPT_DATA to the messages-format SFT JSONL/Parquet file}"
SAVE_DIR="${SAVE_DIR:?Set SAVE_DIR to the training checkpoint output directory}"

# Defaults retain the validated Qwen3-1.7B setup. For another compatible model,
# replace these configuration files instead of copying the entire launch script.
MODEL_ARGS_SCRIPT="${MODEL_ARGS_SCRIPT:-scripts/models/qwen3-1.7B.sh}"
NSA_CONFIG_PATH="${NSA_CONFIG_PATH:-examples/nsa/nsa-qwen3-1.7b.yaml}"
NSA_SPEC_MODULE="${NSA_SPEC_MODULE:-slime_plugins.models.nsa_attention}"
NSA_SPEC_FUNCTION="${NSA_SPEC_FUNCTION:-get_nsa_spec}"
MODEL_ARGS_SCRIPT_PATH="$(nsa_resolve_path "${SLIME_ROOT}" "${MODEL_ARGS_SCRIPT}")"
NSA_CONFIG_FILE="$(nsa_resolve_path "${SLIME_ROOT}" "${NSA_CONFIG_PATH}")"

# TRAIN_STEPS is the number of additional parameter updates for this invocation.
# A resume reads the saved rollout id and runs TRAIN_STEPS more updates after it.
TRAIN_STEPS="${TRAIN_STEPS:-5}"
BATCH_SIZE="${BATCH_SIZE:-1}"
SAVE_INTERVAL="${SAVE_INTERVAL:-${TRAIN_STEPS}}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-4096}"
RESUME_CKPT="${RESUME_CKPT:-}"
SAVE_HF_PATTERN="${SAVE_HF_PATTERN:-${SAVE_DIR}/hf/rollout_{rollout_id}}"
MEGATRON_PATH="${MEGATRON_PATH:-/root/Megatron-LM}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8266}"
RAY_GCS_PORT="${RAY_GCS_PORT:-6379}"

nsa_require_positive_int "TRAIN_STEPS" "${TRAIN_STEPS}"
nsa_require_positive_int "BATCH_SIZE" "${BATCH_SIZE}"
nsa_require_positive_int "SAVE_INTERVAL" "${SAVE_INTERVAL}"

for path in \
    "${MODEL_PATH}" \
    "${MEGATRON_CKPT}" \
    "${PROMPT_DATA}" \
    "${MODEL_ARGS_SCRIPT_PATH}" \
    "${NSA_CONFIG_FILE}"; do
    nsa_require_path "${path}"
done

cd "${SLIME_ROOT}"
source "${MODEL_ARGS_SCRIPT_PATH}"

export PYTHONPATH="${SLIME_ROOT}:${MEGATRON_PATH}:${PYTHONPATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Slime uses Megatron-Bridge to export the distributed training checkpoint into
# the Hugging Face layout consumed by SGLang/Vortex.
nsa_require_python_module "megatron.bridge"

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
    --spec "${NSA_SPEC_MODULE}" "${NSA_SPEC_FUNCTION}" \
    --custom-config-path "${NSA_CONFIG_FILE}"

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_PATH}"
    --ref-load "${MEGATRON_CKPT}"
    --save "${SAVE_DIR}"
    --save-interval "${SAVE_INTERVAL}"
    --save-hf "${SAVE_HF_PATTERN}"
)

if [[ -n "${RESUME_CKPT}" ]]; then
    loaded_rollout_id="$(nsa_latest_rollout_id "${RESUME_CKPT}")"
    num_rollout="$(nsa_resume_num_rollouts "${RESUME_CKPT}" "${TRAIN_STEPS}")"
    CKPT_ARGS+=(
        --load "${RESUME_CKPT}"
        # The checkpoint records the old total step count. Extending training changes
        # lr_decay_steps/wd_incr_steps, so preserve num_steps while overriding the
        # scheduler boundary with this invocation's longer total.
        --override-opt-param-scheduler
    )
    echo "Resuming after rollout ${loaded_rollout_id} for ${TRAIN_STEPS} additional steps."
else
    num_rollout="${TRAIN_STEPS}"
    echo "Starting a fresh run for ${TRAIN_STEPS} steps."
fi

SFT_ARGS=(
    --rollout-function-path slime.rollout.sft_rollout.generate_rollout
    --prompt-data "${PROMPT_DATA}"
    --input-key messages
    --rollout-shuffle
    --num-rollout "${num_rollout}"
    --rollout-batch-size "${BATCH_SIZE}"
    --global-batch-size "${BATCH_SIZE}"
    --num-steps-per-rollout 1
    --loss-type sft_loss
    --calculate-per-token-loss
    --disable-compute-advantages-and-returns
    # SFT consumes existing responses and does not need an SGLang rollout engine.
    --debug-train-only
)

NSA_ARGS=(
    --spec "${NSA_SPEC_MODULE}" "${NSA_SPEC_FUNCTION}"
    --custom-config-path "${NSA_CONFIG_FILE}"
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
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LR:-1e-5}"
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
    --port "${RAY_GCS_PORT}" \
    --num-gpus 1 \
    --disable-usage-stats \
    --dashboard-host 127.0.0.1 \
    --dashboard-port "${RAY_DASHBOARD_PORT}"
nsa_register_ray_session
trap 'nsa_stop_registered_ray_session >/dev/null 2>&1 || true' EXIT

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

final_rollout_id="$((num_rollout - 1))"
final_hf_checkpoint="${SAVE_HF_PATTERN/\{rollout_id\}/${final_rollout_id}}"
nsa_require_hf_checkpoint "${final_hf_checkpoint}"
echo "NSA SFT completed: ${TRAIN_STEPS} updates, latest rollout=${final_rollout_id}."
echo "Megatron checkpoint: ${SAVE_DIR}"
echo "Hugging Face checkpoint: ${final_hf_checkpoint}"
