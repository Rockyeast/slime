# Slime × Vortex Inference Integration

This directory validates **sparse Student rollout** without running full training. The target path is:

```text
Slime --sglang-vortex-config
  -> args.sglang_vortex
  -> SGLang ServerArgs.vortex
  -> vortex_torch plugin
  -> Vortex KV pool / sparse attention backend
```

## Environment

This branch is based on Slime commit `56740126`; its Docker base image contains
`SGLang v0.5.12.post1-cu129`. Install `vortex_torch` in the same Python
environment that runs Slime. If the image already contains the remaining dependencies, use:

```bash
python3 -m pip install -e /workspace/vortex_torch --no-deps
```

`--no-deps` prevents pip from replacing the SGLang, Torch, and CUDA versions
already aligned in the Slime image. Install any missing Vortex-specific dependencies
through the environment setup instead.

## Step 1: CPU preflight

This step loads no model and uses no GPU. It only checks plugin and argument registration:

```bash
python3 examples/vortex/check_integration.py \
  --sglang-vortex-config '{"module_name":"gqa_block_sparse_attention"}'
```

On success it prints:

```text
Slime -> SGLang -> Vortex argument preflight passed
```

## Step 2: Single-GPU rollout

```bash
MODEL_PATH=Qwen/Qwen3-1.7B \
PROMPT_DATA=/path/to/dapo-math-17k.jsonl \
bash examples/vortex/run-qwen3-1.7b-rollout-smoke.sh
```

The script uses the Qwen3 non-thinking template with `enable_thinking=false`.
It generates `1 prompt × 1 response` with at most 256 response tokens and uses
`--debug-rollout-only` to skip training-model initialization, loss, backward,
and optimizer steps. Output defaults to `/tmp/slime_vortex_rollout_smoke/rollout_0.pt`.

Passing this test proves only that Vortex rollout is connected. It does not
validate SFT, DPO, OPD, or online weight synchronization.

During GPU validation, the Ray-created SGLang engine printed `Loaded plugin vortex`
and `Registered Vortex hooks`, then generated a response successfully. The integration
also fails closed: if a Vortex configuration is supplied but sparse mode is inactive,
the engine raises an error instead of silently running dense attention.

The validated scope is Qwen3-1.7B, one GPU, and SGLang 0.5.12.post1. Tensor
parallelism, multi-node execution, and other SGLang versions require separate
compatibility validation.
