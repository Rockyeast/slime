#!/usr/bin/env bash
# 向后兼容入口：为 Qwen3-1.7B 设置模型配置后调用通用 Vortex 评测脚本。

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_ARGS_SCRIPT="${MODEL_ARGS_SCRIPT:-scripts/models/qwen3-1.7B.sh}"
exec bash "${SCRIPT_DIR}/eval-vortex.sh" "$@"
