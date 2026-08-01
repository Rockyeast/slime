# Slime + Vortex + NSA 的 SFT/DPO 基础设施

这一目录提供已经通过单 GPU 验收的 SFT/DPO 基础设施。推理侧使用
SGLang + Vortex，训练侧调用 Dense-to-Sparse 已有的 NSA Triton
forward/backward kernel。

调用链：

```text
Slime --spec
  -> get_nsa_spec()
  -> Megatron SelfAttention
  -> NSACoreAttention
  -> block_sparse_attention.nsa.nsa_func
  -> ParallelNSAFunction.forward/backward
```

当前 MVP 的边界：

- 支持 packed THD 自注意力；
- 支持 Qwen3 的 GQA；
- 前两层可保留为稠密 FlashAttention；
- 暂不支持 Context Parallel、MLA、Attention dropout；
- Kernel 仍从 Dense-to-Sparse 工作树复用，没有在 Slime 中复制一份。

GPU 验收必须同时看到一次有限 loss、backward 和 optimizer step。仅成功构建模型
或完成 forward 不算训练侧接入完成。

## 当前验收状态

| 能力 | 已有验收 | 当前边界 |
| --- | --- | --- |
| Vortex rollout | Ray 创建的 SGLang engine 加载 plugin、注册 hooks 并成功生成回答 | SGLang 0.5.12.post1；单卡已验收 |
| NSA SFT | 真实 MATH 数据完成 5 step，随后从 model/optimizer/data 状态恢复 1 step | Qwen3-1.7B、packed THD、CP=1 |
| NSA DPO | 真实 UltraFeedback 完成 3 step，随后恢复 1 step；另完成连续 50-step 验证 | reference-based DPO、完整 pair micro-batch、CP=1 |
| 独立评测 | 同一个 Vortex 入口加载 SFT 和 DPO 的 HF checkpoint 并在 AIME 上评分 | 小样本验收不是正式质量 benchmark |

`5+1 step` 和 `3+1 step` 中的 `+1` 就是实际断点续训，不是只检查 checkpoint
文件存在，因此无需为了基础设施验收重复运行 GPU resume 测试。

## 通用参数

文件名保留 Qwen3-1.7B 是为了兼容已有命令，但 SFT/DPO 脚本不再把模型配置和
NSA YAML 写死。默认值是已经验收的配置：

```bash
MODEL_ARGS_SCRIPT=scripts/models/qwen3-1.7B.sh
NSA_CONFIG_PATH=examples/nsa/nsa-qwen3-1.7b.yaml
NSA_SPEC_MODULE=slime_plugins.models.nsa_attention
NSA_SPEC_FUNCTION=get_nsa_spec
```

迁移到另一个 GQA/MHA 模型时，先提供对应的 Slime/Megatron model-args 脚本和 NSA
YAML，再覆盖前两个变量。当前 adapter 不支持 MLA、Context Parallel 或 Attention
dropout；遇到这些配置会明确失败，不会静默退回 dense attention。

## 真实 SFT 训练流程

`run-qwen3-1.7b-sft-smoke.sh` 只验证一次参数更新。正式的最小 SFT 流程由以下
三个入口组成：

1. `prepare_math_data.py`：把 MATH 的 `problem/solution` 转成 Slime 的
   `messages` 数据，并把 AIME 的 `prompt/answer` 转成独立评测数据；
2. `run-qwen3-1.7b-sft.sh`：使用 NSA 训练，可配置 step 数，保存 Megatron 与
   Hugging Face checkpoint，并可通过 `RESUME_CKPT` 恢复 optimizer/model/data 状态；
3. `eval-vortex.sh`：不训练，使用 SGLang + Vortex 对导出的 Hugging Face
   checkpoint 生成答案，并用 Slime 的规则评分器统计指标。
   `eval-qwen3-1.7b-vortex.sh` 是保留给旧命令的兼容包装。

例如先准备真实 MATH-8K 数据：

```bash
python3 examples/nsa/prepare_math_data.py sft \
  --input /path/to/MATH-8k/train.jsonl \
  --output /data/math8k-sft.jsonl
```

fresh run 的 `TRAIN_STEPS=5` 表示执行 5 次参数更新。恢复训练时仍表示“本次额外
执行 5 步”，脚本会读取 `latest_checkpointed_iteration.txt` 自动计算 Slime 所需的
总 rollout 数，并通过 Megatron 的 `--override-opt-param-scheduler` 延长 scheduler
边界；已经保存的 optimizer 状态和已消费步数仍会恢复：

```bash
TRAIN_STEPS=5 PROMPT_DATA=/data/math8k-sft.jsonl \
SAVE_DIR=/checkpoints/qwen3-sft ... \
bash examples/nsa/run-qwen3-1.7b-sft.sh

TRAIN_STEPS=1 RESUME_CKPT=/checkpoints/qwen3-sft \
PROMPT_DATA=/data/math8k-sft.jsonl SAVE_DIR=/checkpoints/qwen3-sft ... \
bash examples/nsa/run-qwen3-1.7b-sft.sh
```

Modal 上的端到端流程验收入口是 `modal_nsa_sft_pipeline.py`。默认只用 8 条真实
MATH 数据跑 5+1 step，并用 2 道 AIME24 检查评测链路；这个规模只能证明基础设施
连通，不能作为模型质量结论。

## 真实 DPO 训练流程

DPO 复用同一套 Megatron、NSA、checkpoint 和 Vortex 评测基础设施，只新增偏好
数据与成对 loss：

1. `prepare_preference_data.py`：把 `chosen/rejected` 对规范化为公共 prompt 加两个
   assistant response；
2. `dpo_rollout.py`：每个偏好对展开为相邻的 chosen/rejected 两条独立序列，并保留
   相同的逻辑 `pair_id`；
3. `dpo_loss.py`：计算 Policy 与固定 Reference 在两条回答上的序列 log-prob，执行
   标准 reference-based DPO loss；
4. `run-qwen3-1.7b-dpo.sh`：从 SFT checkpoint 启动新的 optimizer，支持保存和恢复；
5. `eval-vortex.sh`：继续复用 SFT 阶段的同一个独立 Vortex 评测入口。

脚本中的 `BATCH_SIZE` 单位是偏好对。每对固定展开为 `[chosen, rejected]`，并使用
`micro_batch_size=2` 保证两条分支不会被动态 token packing 拆开；传给 Megatron 的
global batch 则按两倍序列数计算。Reference 固定为
DPO 开始前的 SFT checkpoint，不随 Policy 更新：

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

Modal 验收入口是 `modal_nsa_dpo_pipeline.py`。它读取真实 UltraFeedback Binarized
偏好对，执行 3+1 step，并复用两道 AIME24 做链路评测；同样不代表模型质量。

在个人 Modal 额度下进行最多 50 step 的稳定性和小规模质量对比：

```bash
modal run modal_nsa_dpo_pipeline.py --mode quality50
```

该模式有硬限制：DPO 最多 50 step、AIME24 最多 10 道、每道最多生成 1024
token，并且训练期间只在最后保存一次 checkpoint。它分别使用完全相同的 Vortex
配置评测 SFT baseline 和 DPO-50，适合检查训练是否稳定以及是否出现明显质量回退，
仍不等同于完整 benchmark。

## 通用评测入口

SFT、DPO 或其他兼容 checkpoint 都使用同一条命令；checkpoint 的训练类型不会改变
评测逻辑：

```bash
MODEL_PATH=/checkpoints/model/hf/rollout_5 \
EVAL_DATA=/data/aime24-eval.jsonl \
OUTPUT_DIR=/results/model-aime \
EVAL_MAX_RESPONSE_LEN=4096 \
bash examples/nsa/eval-vortex.sh
```

常用覆盖项包括 `MODEL_ARGS_SCRIPT`、`EVAL_NAME`、`EVAL_INPUT_KEY`、
`EVAL_LABEL_KEY`、`RM_TYPE`、`EVAL_TEMPERATURE`、`EVAL_TOP_P`、`TP_SIZE` 和完整的
`VORTEX_CONFIG`。提高回答长度时，也要同步检查 Vortex 配置中的 `max_seq_lens` 和
模型上下文长度，不能只改一个数字。

## Modal 验收入口的分工

这些入口保留的是不同层级的故障定位，并非四份正式训练实现：

| 文件 | 用途 |
| --- | --- |
| `modal_vortex_smoke.py` | 只检查 Slime/SGLang/Vortex rollout |
| `modal_nsa_train_smoke.py` | 只检查 NSA 的单次 forward/backward/update |
| `modal_nsa_sft_pipeline.py` | 真实 SFT、5+1 step resume、HF 导出和 Vortex 评测 |
| `modal_nsa_dpo_pipeline.py --mode smoke` | 真实 DPO、3+1 step resume、HF 导出和 Vortex 评测 |
| `modal_nsa_dpo_pipeline.py --mode quality50` | 有硬预算上限的 50-step 稳定性与前后对照 |

日常交付使用 `examples/nsa/*.sh`；Modal 文件只承担云端验收和故障定位。

## 本地交付检查

以下检查不需要 GPU：

```bash
bash -n examples/nsa/*.sh examples/vortex/*.sh
python3 -m py_compile examples/nsa/*.py slime_plugins/models/nsa_attention.py
python3 -m pytest tests/test_nsa_dpo_objective.py tests/test_nsa_infrastructure.py
git diff --check
```

正式大模型复现、dense/sparse 质量对比和大样本统计不属于上述基础设施验收。
