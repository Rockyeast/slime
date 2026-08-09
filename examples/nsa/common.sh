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

nsa_require_python_module() {
    local module="$1"
    if ! python3 -c "import ${module}" >/dev/null 2>&1; then
        echo "Required Python module is not importable: ${module}" >&2
        return 1
    fi
}

nsa_require_hf_checkpoint() {
    local path="$1"
    nsa_require_path "${path}/config.json" || return 1

    if ! compgen -G "${path}/*.safetensors" >/dev/null \
        && ! compgen -G "${path}/pytorch_model*.bin" >/dev/null; then
        echo "Hugging Face checkpoint has no model weight files: ${path}" >&2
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

# Record the Ray session created by the current launcher.  Cleanup must be scoped
# to this directory because shared login accounts may have unrelated Ray jobs.
nsa_register_ray_session() {
    local ray_root="${RAY_TMPDIR:-/tmp}/ray"
    NSA_RAY_SESSION_DIR="$(readlink -f "${ray_root}/session_latest")"
    export NSA_RAY_SESSION_DIR
    nsa_require_path "${NSA_RAY_SESSION_DIR}"
}

nsa_stop_registered_ray_session() {
    if [[ -z "${NSA_RAY_SESSION_DIR:-}" ]]; then
        return 0
    fi

    python3 - "${NSA_RAY_SESSION_DIR}" <<'PY'
import os
import signal
import sys
import time

session = os.fsencode(sys.argv[1])
uid = os.getuid()
pids = []
for entry in os.listdir("/proc"):
    if not entry.isdigit():
        continue
    try:
        if os.stat(f"/proc/{entry}").st_uid != uid:
            continue
        command = open(f"/proc/{entry}/cmdline", "rb").read()
    except OSError:
        continue
    if session in command:
        pids.append(int(entry))

for pid in pids:
    if pid == os.getpid():
        continue
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass

time.sleep(3)
for pid in pids:
    if pid == os.getpid():
        continue
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        continue
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
PY
}
