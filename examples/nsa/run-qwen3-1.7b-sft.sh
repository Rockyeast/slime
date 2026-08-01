#!/usr/bin/env bash
# 在 Slime/Megatron 训练端使用 NSA kernel 运行可保存、可恢复的 SFT。

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SLIME_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
source "${SCRIPT_DIR}/common.sh"

MODEL_PATH="${MODEL_PATH:?请设置 MODEL_PATH 为本地 Hugging Face checkpoint}"
MEGATRON_CKPT="${MEGATRON_CKPT:?请设置 MEGATRON_CKPT 为初始 Megatron checkpoint}"
NSA_SOURCE_ROOT="${NSA_SOURCE_ROOT:?请设置 NSA_SOURCE_ROOT，使 block_sparse_attention.nsa 可导入}"
PROMPT_DATA="${PROMPT_DATA:?请设置 PROMPT_DATA 为 messages 格式的 SFT JSONL/Parquet}"
SAVE_DIR="${SAVE_DIR:?请设置 SAVE_DIR 为训练 checkpoint 输出目录}"

# 默认仍是已经验收的 Qwen3-1.7B 配置；迁移其他兼容模型时只需替换这两个文件，
# 不需要复制整份训练脚本。
MODEL_ARGS_SCRIPT="${MODEL_ARGS_SCRIPT:-scripts/models/qwen3-1.7B.sh}"
NSA_CONFIG_PATH="${NSA_CONFIG_PATH:-examples/nsa/nsa-qwen3-1.7b.yaml}"
NSA_SPEC_MODULE="${NSA_SPEC_MODULE:-slime_plugins.models.nsa_attention}"
NSA_SPEC_FUNCTION="${NSA_SPEC_FUNCTION:-get_nsa_spec}"
MODEL_ARGS_SCRIPT_PATH="$(nsa_resolve_path "${SLIME_ROOT}" "${MODEL_ARGS_SCRIPT}")"
NSA_CONFIG_FILE="$(nsa_resolve_path "${SLIME_ROOT}" "${NSA_CONFIG_PATH}")"

# TRAIN_STEPS 表示“本次命令额外执行多少次参数更新”。fresh run 默认 5 步；
# resume 时会读取 checkpoint 中的 rollout id，再在它后面继续 TRAIN_STEPS 步。
TRAIN_STEPS="${TRAIN_STEPS:-5}"
BATCH_SIZE="${BATCH_SIZE:-1}"
SAVE_INTERVAL="${SAVE_INTERVAL:-${TRAIN_STEPS}}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-4096}"
RESUME_CKPT="${RESUME_CKPT:-}"
SAVE_HF_PATTERN="${SAVE_HF_PATTERN:-${SAVE_DIR}/hf/rollout_{rollout_id}}"
MEGATRON_PATH="${MEGATRON_PATH:-/root/Megatron-LM}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8266}"

nsa_require_positive_int "TRAIN_STEPS" "${TRAIN_STEPS}"
nsa_require_positive_int "BATCH_SIZE" "${BATCH_SIZE}"
nsa_require_positive_int "SAVE_INTERVAL" "${SAVE_INTERVAL}"

for path in \
    "${MODEL_PATH}" \
    "${MEGATRON_CKPT}" \
    "${PROMPT_DATA}" \
    "${NSA_SOURCE_ROOT}/block_sparse_attention/nsa.py" \
    "${MODEL_ARGS_SCRIPT_PATH}" \
    "${NSA_CONFIG_FILE}"; do
    nsa_require_path "${path}"
done

cd "${SLIME_ROOT}"
source "${MODEL_ARGS_SCRIPT_PATH}"

export PYTHONPATH="${SLIME_ROOT}:${NSA_SOURCE_ROOT}:${MEGATRON_PATH}:${PYTHONPATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS=1

if [[ ! -f "${MEGATRON_CKPT}/latest_checkpointed_iteration.txt" ]]; then
    echo "首次运行：把 Qwen3-1.7B HF 权重转换成 Megatron checkpoint。"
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
        # checkpoint 记录了旧的总训练步数。继续追加 step 时，新旧 scheduler 的
        # lr_decay_steps/wd_incr_steps 必然不同，因此保留已训练的 num_steps，
        # 但用本次更长的总步数覆盖 scheduler 边界。
        --override-opt-param-scheduler
    )
    echo "恢复训练：从 rollout ${loaded_rollout_id} 后继续 ${TRAIN_STEPS} 步。"
else
    num_rollout="${TRAIN_STEPS}"
    echo "全新训练：执行 ${TRAIN_STEPS} 步。"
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
    # SFT 直接读取已有回答，不需要额外启动 SGLang rollout engine。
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

final_rollout_id="$((num_rollout - 1))"
echo "NSA SFT 完成：本次更新 ${TRAIN_STEPS} 步，最新 rollout=${final_rollout_id}。"
echo "Megatron checkpoint：${SAVE_DIR}"
echo "Hugging Face checkpoint：${SAVE_HF_PATTERN/\{rollout_id\}/${final_rollout_id}}"
