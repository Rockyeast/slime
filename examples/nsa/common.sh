#!/usr/bin/env bash
# Shared path resolution and argument validation helpers for SFT, DPO, and evaluation.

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
        echo "${name} must be a positive integer, got: ${value}" >&2
        return 1
    fi
}

nsa_require_path() {
    local path="$1"
    if [[ ! -e "${path}" ]]; then
        echo "Required path does not exist: ${path}" >&2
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
        echo "Could not parse checkpoint rollout id: ${rollout_id}" >&2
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
