#!/usr/bin/env bash
# Run checkpointable and resumable DPO over chosen/rejected pairs with Slime/Megatron and NSA.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SLIME_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
source "${SCRIPT_DIR}/common.sh"

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the Hugging Face checkpoint/tokenizer}"
POLICY_CKPT="${POLICY_CKPT:?Set POLICY_CKPT to the post-SFT Megatron checkpoint}"
REF_CKPT="${REF_CKPT:-${POLICY_CKPT}}"
PREFERENCE_DATA="${PREFERENCE_DATA:?Set PREFERENCE_DATA to normalized preference JSONL/Parquet}"
SAVE_DIR="${SAVE_DIR:?Set SAVE_DIR to the DPO checkpoint output directory}"

MODEL_ARGS_SCRIPT="${MODEL_ARGS_SCRIPT:-scripts/models/qwen3-1.7B.sh}"
NSA_CONFIG_PATH="${NSA_CONFIG_PATH:-examples/nsa/nsa-qwen3-1.7b.yaml}"
NSA_SPEC_MODULE="${NSA_SPEC_MODULE:-slime_plugins.models.nsa_attention}"
NSA_SPEC_FUNCTION="${NSA_SPEC_FUNCTION:-get_nsa_spec}"
MODEL_ARGS_SCRIPT_PATH="$(nsa_resolve_path "${SLIME_ROOT}" "${MODEL_ARGS_SCRIPT}")"
NSA_CONFIG_FILE="$(nsa_resolve_path "${SLIME_ROOT}" "${NSA_CONFIG_PATH}")"

# BATCH_SIZE counts preference pairs; every pair expands to chosen/rejected sequences.
TRAIN_STEPS="${TRAIN_STEPS:-3}"
BATCH_SIZE="${BATCH_SIZE:-1}"
SAVE_INTERVAL="${SAVE_INTERVAL:-${TRAIN_STEPS}}"
RESUME_CKPT="${RESUME_CKPT:-}"
SAVE_HF_PATTERN="${SAVE_HF_PATTERN:-${SAVE_DIR}/hf/rollout_{rollout_id}}"
MEGATRON_PATH="${MEGATRON_PATH:-/root/Megatron-LM}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8270}"
RAY_GCS_PORT="${RAY_GCS_PORT:-6379}"

nsa_require_positive_int "TRAIN_STEPS" "${TRAIN_STEPS}"
nsa_require_positive_int "BATCH_SIZE" "${BATCH_SIZE}"
nsa_require_positive_int "SAVE_INTERVAL" "${SAVE_INTERVAL}"

for path in \
    "${MODEL_PATH}" \
    "${POLICY_CKPT}/latest_checkpointed_iteration.txt" \
    "${REF_CKPT}/latest_checkpointed_iteration.txt" \
    "${PREFERENCE_DATA}" \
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

python3 examples/nsa/check_integration.py \
    --spec "${NSA_SPEC_MODULE}" "${NSA_SPEC_FUNCTION}" \
    --custom-config-path "${NSA_CONFIG_FILE}"

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_PATH}"
    --ref-load "${REF_CKPT}"
    --save "${SAVE_DIR}"
    --save-interval "${SAVE_INTERVAL}"
    --save-hf "${SAVE_HF_PATTERN}"
)

if [[ -n "${RESUME_CKPT}" ]]; then
    loaded_rollout_id="$(nsa_latest_rollout_id "${RESUME_CKPT}")"
    num_rollout="$(nsa_resume_num_rollouts "${RESUME_CKPT}" "${TRAIN_STEPS}")"
    CKPT_ARGS+=(
        --load "${RESUME_CKPT}"
        --override-opt-param-scheduler
    )
    echo "Resuming DPO after rollout ${loaded_rollout_id} for ${TRAIN_STEPS} additional steps."
else
    num_rollout="${TRAIN_STEPS}"
    CKPT_ARGS+=(
        --load "${POLICY_CKPT}"
        # DPO starts a new training phase: load SFT weights but create a new optimizer and scheduler.
        --no-load-optim
        --no-load-rng
        --finetune
        --start-rollout-id 0
    )
    echo "Starting fresh DPO from the SFT policy for ${TRAIN_STEPS} steps."
fi

DPO_ARGS=(
    --rollout-function-path examples.nsa.dpo_rollout.generate_rollout
    --prompt-data "${PREFERENCE_DATA}"
    --input-key messages
    --metadata-key metadata
    --rollout-shuffle
    --num-rollout "${num_rollout}"
    --rollout-batch-size "${BATCH_SIZE}"
    # Megatron counts sequences in the global batch; each pair contributes two sequences.
    --global-batch-size "$((BATCH_SIZE * 2))"
    # The two sample slots for each preference prompt carry chosen and rejected.
    --n-samples-per-prompt 2
    --num-steps-per-rollout 1
    --micro-batch-size 2
    --loss-type custom_loss
    --custom-loss-function-path examples.nsa.dpo_loss.dpo_loss_function
    --dpo-beta "${DPO_BETA:-0.1}"
    --dpo-label-smoothing "${DPO_LABEL_SMOOTHING:-0.0}"
    # use-kl-loss loads the frozen Reference. The DPO loss consumes ref_log_probs
    # directly, so advantages/returns and the additional KL penalty stay disabled.
    --use-kl-loss
    --kl-loss-coef 0.0
    --kl-coef 0.0
    --disable-compute-advantages-and-returns
    --disable-rewards-normalization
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
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LR:-5e-7}"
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
    "${DPO_ARGS[@]}" \
    "${NSA_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${MISC_ARGS[@]}"

final_rollout_id="$((num_rollout - 1))"
final_hf_checkpoint="${SAVE_HF_PATTERN/\{rollout_id\}/${final_rollout_id}}"
nsa_require_hf_checkpoint "${final_hf_checkpoint}"
echo "NSA DPO completed: ${TRAIN_STEPS} updates, latest rollout=${final_rollout_id}."
echo "Megatron checkpoint: ${SAVE_DIR}"
echo "Hugging Face checkpoint: ${final_hf_checkpoint}"
