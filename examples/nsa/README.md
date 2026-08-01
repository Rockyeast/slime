# Slime + Vortex + NSA SFT/DPO Infrastructure

This directory provides single-GPU-validated SFT and DPO infrastructure. The
inference path uses SGLang + Vortex, while the training path calls the existing
Dense-to-Sparse NSA Triton forward/backward kernel.

Call path:

```text
Slime --spec
  -> get_nsa_spec()
  -> Megatron SelfAttention
  -> NSACoreAttention
  -> block_sparse_attention.nsa.nsa_func
  -> ParallelNSAFunction.forward/backward
```

Current MVP boundaries:

- packed THD self-attention is supported;
- Qwen3 GQA is supported;
- selected early layers can remain on dense FlashAttention;
- Context Parallel, MLA, and attention dropout are not supported yet;
- the kernel is reused from the Dense-to-Sparse checkout rather than copied into Slime.

GPU validation must observe a finite loss, backward pass, and optimizer step.
Successful model construction or forward execution alone does not validate the
training integration.

## Validation status

| Capability | Evidence | Current boundary |
| --- | --- | --- |
| Vortex rollout | A Ray-created SGLang engine loaded the plugin, registered hooks, and generated a response | SGLang 0.5.12.post1; validated on one GPU |
| NSA SFT | Five real MATH updates followed by one resumed update with model/optimizer/data state restored | Qwen3-1.7B, packed THD, CP=1 |
| NSA DPO | Three real UltraFeedback updates followed by one resumed update; a separate continuous 50-step run also completed | Reference-based DPO, complete-pair micro-batches, CP=1 |
| Standalone evaluation | The same Vortex entry point loaded SFT and DPO Hugging Face checkpoints and scored AIME responses | Small-sample validation is not a formal quality benchmark |

The `+1` in `5+1 steps` and `3+1 steps` is a real resumed training update, not
just a checkpoint-existence check. Re-running GPU resume tests is unnecessary
for basic infrastructure validation.

## Generic configuration

The filenames retain Qwen3-1.7B for command compatibility, but the SFT/DPO
scripts no longer hard-code the model configuration or NSA YAML. Defaults point
to the validated setup:

```bash
MODEL_ARGS_SCRIPT=scripts/models/qwen3-1.7B.sh
NSA_CONFIG_PATH=examples/nsa/nsa-qwen3-1.7b.yaml
NSA_SPEC_MODULE=slime_plugins.models.nsa_attention
NSA_SPEC_FUNCTION=get_nsa_spec
```

To migrate to another compatible GQA/MHA model, provide the corresponding
Slime/Megatron model-arguments script and NSA YAML, then override the first two
variables. The adapter fails explicitly for MLA, Context Parallel, and attention
dropout instead of silently falling back to dense attention.

## SFT training flow

`run-qwen3-1.7b-sft-smoke.sh` validates a single parameter update. The minimal
production-shaped SFT flow consists of three entry points:

1. `prepare_math_data.py` converts MATH `problem/solution` records into Slime
   `messages`, and converts AIME `prompt/answer` records into evaluation data.
2. `run-qwen3-1.7b-sft.sh` trains with NSA, supports configurable step counts,
   saves Megatron and Hugging Face checkpoints, and restores model/optimizer/data
   state through `RESUME_CKPT`.
3. `eval-vortex.sh` performs no training. It generates answers from an exported
   Hugging Face checkpoint with SGLang + Vortex and reports metrics through
   Slime's rule-based scorer. `eval-qwen3-1.7b-vortex.sh` remains as a
   backward-compatible wrapper.

Prepare real MATH-8K data:

```bash
python3 examples/nsa/prepare_math_data.py sft \
  --input /path/to/MATH-8k/train.jsonl \
  --output /data/math8k-sft.jsonl
```

For a fresh run, `TRAIN_STEPS=5` performs five parameter updates. For a resume,
it means five additional updates. The script reads
`latest_checkpointed_iteration.txt`, computes Slime's required total rollout
count, and uses Megatron's `--override-opt-param-scheduler` to extend scheduler
boundaries while restoring saved optimizer state and consumed-step counts:

```bash
TRAIN_STEPS=5 PROMPT_DATA=/data/math8k-sft.jsonl \
SAVE_DIR=/checkpoints/qwen3-sft ... \
bash examples/nsa/run-qwen3-1.7b-sft.sh

TRAIN_STEPS=1 RESUME_CKPT=/checkpoints/qwen3-sft \
PROMPT_DATA=/data/math8k-sft.jsonl SAVE_DIR=/checkpoints/qwen3-sft ... \
bash examples/nsa/run-qwen3-1.7b-sft.sh
```

`modal_nsa_sft_pipeline.py` is the Modal end-to-end validation entry point. By
default it trains on eight real MATH records for 5+1 steps and evaluates on two
AIME24 problems. This scale proves connectivity, not model quality.

## DPO training flow

DPO reuses the same Megatron, NSA, checkpoint, and Vortex evaluation
infrastructure. It adds preference data handling and a pairwise loss:

1. `prepare_preference_data.py` normalizes each `chosen/rejected` pair into one
   shared prompt plus two assistant responses.
2. `dpo_rollout.py` expands each pair into adjacent chosen and rejected
   sequences while preserving a shared logical `pair_id`.
3. `dpo_loss.py` computes Policy and frozen-Reference sequence log-probabilities
   for both responses and applies a standard reference-based DPO loss.
4. `run-qwen3-1.7b-dpo.sh` starts a new optimizer from an SFT checkpoint and
   supports checkpoint save and resume.
5. `eval-vortex.sh` reuses the same standalone Vortex evaluation entry point as SFT.

`BATCH_SIZE` counts preference pairs. Every pair expands to `[chosen, rejected]`.
`micro_batch_size=2` prevents dynamic token packing from separating the two
branches, while Megatron's global batch counts twice as many sequences. The
Reference is the frozen pre-DPO SFT checkpoint:

```bash
python3 examples/nsa/prepare_preference_data.py \
  --input /data/ultrafeedback-prefs.jsonl \
  --output /data/ultrafeedback-dpo.jsonl

TRAIN_STEPS=3 POLICY_CKPT=/checkpoints/qwen3-sft \
REF_CKPT=/checkpoints/qwen3-sft PREFERENCE_DATA=/data/ultrafeedback-dpo.jsonl \
SAVE_DIR=/checkpoints/qwen3-dpo ... \
bash examples/nsa/run-qwen3-1.7b-dpo.sh

TRAIN_STEPS=1 RESUME_CKPT=/checkpoints/qwen3-dpo \
POLICY_CKPT=/checkpoints/qwen3-sft REF_CKPT=/checkpoints/qwen3-sft \
PREFERENCE_DATA=/data/ultrafeedback-dpo.jsonl SAVE_DIR=/checkpoints/qwen3-dpo ... \
bash examples/nsa/run-qwen3-1.7b-dpo.sh
```

`modal_nsa_dpo_pipeline.py` is the Modal validation entry point. It reads real
UltraFeedback Binarized pairs, runs 3+1 steps, and evaluates on two AIME24
problems. This also validates connectivity rather than quality.

For a stability and small-scale quality comparison capped at 50 steps on a
personal Modal budget:

```bash
modal run modal_nsa_dpo_pipeline.py --mode quality50
```

This mode enforces hard limits: at most 50 DPO steps, ten AIME24 problems, and
1,024 generated tokens per problem, with a single checkpoint save at the end.
It evaluates the SFT baseline and DPO-50 under identical Vortex settings to
detect instability or an obvious regression. It is not a complete benchmark.

## Generic evaluation entry point

SFT, DPO, and other compatible checkpoints use the same command. Checkpoint
training type does not change evaluation behavior:

```bash
MODEL_PATH=/checkpoints/model/hf/rollout_5 \
EVAL_DATA=/data/aime24-eval.jsonl \
OUTPUT_DIR=/results/model-aime \
EVAL_MAX_RESPONSE_LEN=4096 \
bash examples/nsa/eval-vortex.sh
```

Common overrides include `MODEL_ARGS_SCRIPT`, `EVAL_NAME`, `EVAL_INPUT_KEY`,
`EVAL_LABEL_KEY`, `RM_TYPE`, `EVAL_TEMPERATURE`, `EVAL_TOP_P`, `TP_SIZE`, and the
full `VORTEX_CONFIG`. When increasing response length, also update and validate
Vortex `max_seq_lens` and the model context length.

## Modal validation entry points

These entry points isolate failures at different layers. They are not four
independent production training implementations:

| File | Purpose |
| --- | --- |
| `modal_vortex_smoke.py` | Validate only Slime/SGLang/Vortex rollout |
| `modal_nsa_train_smoke.py` | Validate one NSA forward/backward/update |
| `modal_nsa_sft_pipeline.py` | Real SFT, 5+1-step resume, Hugging Face export, and Vortex evaluation |
| `modal_nsa_dpo_pipeline.py --mode smoke` | Real DPO, 3+1-step resume, Hugging Face export, and Vortex evaluation |
| `modal_nsa_dpo_pipeline.py --mode quality50` | Budget-capped 50-step stability and before/after comparison |

Use `examples/nsa/*.sh` for normal delivery. The Modal files are cloud
validation and failure-isolation tools.

## Local checks

The following checks do not require a GPU:

```bash
bash -n examples/nsa/*.sh examples/vortex/*.sh
python3 -m py_compile examples/nsa/*.py slime_plugins/models/nsa_attention.py
python3 -m pytest tests/test_nsa_dpo_objective.py tests/test_nsa_infrastructure.py
git diff --check
```

Full-scale model reproduction, dense/sparse quality comparisons, and large-sample
statistics are outside this infrastructure-validation scope.
