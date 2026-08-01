# Slime × Vortex 推理接入

这个目录验证 **Student 稀疏 rollout**，不运行完整训练。目标链路是：

```text
Slime --sglang-vortex-config
  -> args.sglang_vortex
  -> SGLang ServerArgs.vortex
  -> vortex_torch plugin
  -> Vortex KV pool / sparse attention backend
```

## 环境前提

当前分支基于 Slime 提交 `56740126`，Docker 基础镜像对应
`SGLang v0.5.12.post1-cu129`。`vortex_torch` 必须安装在运行 Slime 的同一个
Python 环境中。若镜像已经包含其余依赖，可以用：

```bash
python3 -m pip install -e /workspace/vortex_torch --no-deps
```

`--no-deps` 是为了避免 pip 擅自替换 Slime 镜像中已经对齐的 SGLang、Torch
和 CUDA 依赖；缺少 Vortex 自身依赖时应由环境安装脚本补齐。

## 第一步：CPU preflight

这一步不加载模型、不占 GPU，只检查 plugin 和参数注册：

```bash
python3 examples/vortex/check_integration.py \
  --sglang-vortex-config '{"module_name":"gqa_block_sparse_attention"}'
```

成功时会输出：

```text
Slime -> SGLang -> Vortex argument preflight passed
```

## 第二步：单 GPU rollout

```bash
MODEL_PATH=Qwen/Qwen3-1.7B \
PROMPT_DATA=/实际路径/dapo-math-17k.jsonl \
bash examples/vortex/run-qwen3-1.7b-rollout-smoke.sh
```

脚本按 `enable_thinking=false` 使用 Qwen3 non-thinking 模板，只生成
`1 prompt × 1 response`，最大回答长度 256 token，并通过
`--debug-rollout-only` 跳过训练模型初始化、loss、backward 和 optimizer step。
生成结果默认写到 `/tmp/slime_vortex_rollout_smoke/rollout_0.pt`。

这个测试通过只能证明 Vortex rollout 接入成功；它还不能证明 SFT、DPO、
OPD 或在线权重同步已经完成。

实际 GPU 验收中，Ray 创建的独立 SGLang engine 已打印 `Loaded plugin vortex`、
`Registered Vortex hooks` 并成功生成回答。接入还包含 fail-closed 检查：用户明确提供
Vortex 配置但 engine 没有启用稀疏模式时会直接报错，不会静默运行 dense attention。

当前已验收范围是 Qwen3-1.7B、单卡和 SGLang 0.5.12.post1。TP、多节点和其他
SGLang 版本需要独立兼容性验证，不能由单卡结果自动推出。
