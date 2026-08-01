#!/usr/bin/env bash
# Backward-compatible wrapper that selects Qwen3-1.7B before calling the generic Vortex evaluator.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_ARGS_SCRIPT="${MODEL_ARGS_SCRIPT:-scripts/models/qwen3-1.7B.sh}"
exec bash "${SCRIPT_DIR}/eval-vortex.sh" "$@"
