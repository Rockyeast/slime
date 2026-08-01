#!/usr/bin/env bash
# SFT、DPO 和评测脚本共享的路径解析与参数校验函数。

if [[ -n "${SLIME_NSA_COMMON_SH_LOADED:-}" ]]; then
    return 0
fi
readonly SLIME_NSA_COMMON_SH_LOADED=1

nsa_resolve_path() {
    local root="$1"
    local value="$2"
    if [[ "${value}" = /* ]]; then
        printf '%s\n' "${value}"
    else
        printf '%s/%s\n' "${root}" "${value}"
    fi
}

nsa_require_positive_int() {
    local name="$1"
    local value="$2"
    if [[ ! "${value}" =~ ^[1-9][0-9]*$ ]]; then
        echo "${name} 必须是正整数，收到：${value}" >&2
        return 1
    fi
}

nsa_require_path() {
    local path="$1"
    if [[ ! -e "${path}" ]]; then
        echo "找不到必需文件：${path}" >&2
        return 1
    fi
}

nsa_latest_rollout_id() {
    local checkpoint="$1"
    local latest_file="${checkpoint}/latest_checkpointed_iteration.txt"
    nsa_require_path "${latest_file}" || return 1

    local rollout_id
    rollout_id="$(tr -d '[:space:]' < "${latest_file}")"
    if [[ ! "${rollout_id}" =~ ^[0-9]+$ ]]; then
        echo "无法解析 checkpoint rollout id：${rollout_id}" >&2
        return 1
    fi
    printf '%s\n' "${rollout_id}"
}

nsa_resume_num_rollouts() {
    local checkpoint="$1"
    local additional_steps="$2"
    nsa_require_positive_int "TRAIN_STEPS" "${additional_steps}" || return 1

    local loaded_rollout_id
    loaded_rollout_id="$(nsa_latest_rollout_id "${checkpoint}")" || return 1
    printf '%s\n' "$((loaded_rollout_id + 1 + additional_steps))"
}
