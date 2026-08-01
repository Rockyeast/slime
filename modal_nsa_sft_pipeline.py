"""Modal validation: real MATH SFT -> checkpoint -> resume -> Vortex AIME evaluation.

Run:

    modal run modal_nsa_sft_pipeline.py

By default this trains on eight real MATH-8K records for 5+1 steps and evaluates
two AIME24 problems. This validates the pipeline rather than model quality; a
full experiment should remove ``--max-samples`` and increase evaluation coverage.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import modal


APP_NAME = "slime-nsa-sft-pipeline"
SLIME_IMAGE = "slimerl/slime:nightly-dev-20260525a"
SLIME_ROOT = "/workspace/slime"
NSA_SOURCE_ROOT = "/workspace/nsa_source"
VORTEX_ROOT = "/workspace/vortex_torch"
SOURCE_DATA_ROOT = "/workspace/source_data"
HF_HOME = "/mnt/hf-cache"
BASE_MEGATRON_CKPT = "/checkpoints/qwen3-1.7b-megatron"

LOCAL_DENSE_ROOT = Path(os.environ.get("DENSE_TO_SPARSE_ROOT", "/home/rockyeast/Dense-to-Sparse")).resolve()
LOCAL_VORTEX_ROOT = Path(os.environ.get("VORTEX_LOCAL_DIR", "/home/rockyeast/vortex_torch")).resolve()
LOCAL_MATH_DATA = LOCAL_DENSE_ROOT / "datasets/oprd/test_data/MATH-8k/train.jsonl"
LOCAL_AIME_DATA = LOCAL_DENSE_ROOT / "datasets/oprd/test_data/AIME24/test.json"

if modal.is_local():
    required = (
        LOCAL_DENSE_ROOT / "verl/block_sparse_attention/nsa.py",
        LOCAL_VORTEX_ROOT / "pyproject.toml",
        LOCAL_MATH_DATA,
        LOCAL_AIME_DATA,
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Missing Modal SFT validation input: {path}")

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("vortex-hf-cache", create_if_missing=True)
checkpoint_volume = modal.Volume.from_name("slime-nsa-checkpoints", create_if_missing=True)

download_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface_hub[hf_xet]==0.36.2"
)

runtime_image = (
    modal.Image.from_registry(SLIME_IMAGE)
    .env(
        {
            "HF_HOME": HF_HOME,
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": f"{SLIME_ROOT}:{NSA_SOURCE_ROOT}:/root/Megatron-LM",
            "TORCH_CUDA_ARCH_LIST": "12.0",
            "MAX_JOBS": "16",
        }
    )
    .add_local_dir("slime", f"{SLIME_ROOT}/slime", copy=True, ignore=["**/__pycache__/**", "*.pyc"])
    .add_local_dir(
        "slime_plugins", f"{SLIME_ROOT}/slime_plugins", copy=True, ignore=["**/__pycache__/**", "*.pyc"]
    )
    .add_local_dir("scripts/models", f"{SLIME_ROOT}/scripts/models", copy=True)
    .add_local_dir("examples/nsa", f"{SLIME_ROOT}/examples/nsa", copy=True)
    .add_local_dir("examples/vortex", f"{SLIME_ROOT}/examples/vortex", copy=True)
    .add_local_file("train.py", f"{SLIME_ROOT}/train.py", copy=True)
    .add_local_file(
        "tools/convert_hf_to_torch_dist.py",
        f"{SLIME_ROOT}/tools/convert_hf_to_torch_dist.py",
        copy=True,
    )
    .add_local_dir(
        LOCAL_DENSE_ROOT / "verl/block_sparse_attention",
        f"{NSA_SOURCE_ROOT}/block_sparse_attention",
        copy=True,
        ignore=["**/__pycache__/**", "*.pyc"],
    )
    .add_local_dir(
        LOCAL_VORTEX_ROOT,
        VORTEX_ROOT,
        copy=True,
        ignore=[
            ".git/**",
            ".worktrees/**",
            "**/__pycache__/**",
            "*.pyc",
            "third_party/**",
            "papers/**",
            "assets/**",
            "build/**",
            "docs/**",
            "tests/**",
            "submissions/**",
            "AI/**",
            "algorithm_scientist/**",
            "notes/**",
            "docker/**",
            "vortex_torch.egg-info/**",
            "*.html",
        ],
    )
    .add_local_file(LOCAL_MATH_DATA, f"{SOURCE_DATA_ROOT}/math8k.jsonl", copy=True)
    .add_local_file(LOCAL_AIME_DATA, f"{SOURCE_DATA_ROOT}/aime24.json", copy=True)
    .run_commands(
        f"python -m pip install -e {VORTEX_ROOT} --no-deps",
        (
            "python -c \"import importlib.metadata as m; "
            "assert m.version('sglang').startswith('0.5.12'); "
            "import vortex_torch; from block_sparse_attention.nsa import nsa_func; "
            "print('sglang', m.version('sglang')); "
            "print('vortex_torch', vortex_torch.__version__); "
            "print('nsa_func', nsa_func.__module__)\""
        ),
    )
)


@app.function(
    image=download_image,
    cpu=4,
    memory=8192,
    timeout=30 * 60,
    volumes={HF_HOME: hf_cache},
    env={"HF_HOME": HF_HOME},
)
def prepare_model() -> None:
    from huggingface_hub import snapshot_download

    print("model ready:", snapshot_download(repo_id="Qwen/Qwen3-1.7B"))
    hf_cache.commit()


def _run(command: list[str], env: dict[str, str]) -> None:
    subprocess.run(command, cwd=SLIME_ROOT, env=env, check=True)


@app.function(
    image=runtime_image,
    gpu="RTX-PRO-6000",
    cpu=16,
    memory=65536,
    timeout=60 * 60,
    volumes={HF_HOME: hf_cache, "/checkpoints": checkpoint_volume},
)
def validate_pipeline() -> None:
    from huggingface_hub import snapshot_download

    model_path = snapshot_download(repo_id="Qwen/Qwen3-1.7B", local_files_only=True)
    run_id = int(time.time())
    save_dir = f"/checkpoints/qwen3-1.7b-nsa-sft-{run_id}"
    prepared_dir = Path("/tmp/slime_nsa_sft_data")
    prepared_dir.mkdir(parents=True, exist_ok=True)
    sft_data = prepared_dir / "math8k-sft.jsonl"
    eval_data = prepared_dir / "aime24-eval.jsonl"

    _run(
        [
            "python3",
            "examples/nsa/prepare_math_data.py",
            "sft",
            "--input",
            f"{SOURCE_DATA_ROOT}/math8k.jsonl",
            "--output",
            str(sft_data),
            "--max-samples",
            "8",
        ],
        os.environ.copy(),
    )
    _run(
        [
            "python3",
            "examples/nsa/prepare_math_data.py",
            "eval",
            "--input",
            f"{SOURCE_DATA_ROOT}/aime24.json",
            "--output",
            str(eval_data),
            "--max-samples",
            "2",
        ],
        os.environ.copy(),
    )

    base_env = os.environ.copy()
    base_env.update(
        {
            "MODEL_PATH": model_path,
            "MEGATRON_CKPT": BASE_MEGATRON_CKPT,
            "NSA_SOURCE_ROOT": NSA_SOURCE_ROOT,
            "PROMPT_DATA": str(sft_data),
            "SAVE_DIR": save_dir,
            "MEGATRON_PATH": "/root/Megatron-LM",
            "BATCH_SIZE": "1",
            "SAVE_INTERVAL": "5",
        }
    )

    # Stage 1: train for five steps on real MATH data and save a checkpoint.
    first_env = base_env | {"TRAIN_STEPS": "5", "RAY_DASHBOARD_PORT": "8266"}
    _run(["bash", "examples/nsa/run-qwen3-1.7b-sft.sh"], first_env)
    # Persist the five-step checkpoint before resume/evaluation so later failures do not repeat training.
    checkpoint_volume.commit()

    # Stage 2: restore optimizer/model/data state from the saved checkpoint and train one more step.
    resume_env = base_env | {
        "TRAIN_STEPS": "1",
        "SAVE_INTERVAL": "1",
        "RESUME_CKPT": save_dir,
        "RAY_DASHBOARD_PORT": "8267",
    }
    _run(["bash", "examples/nsa/run-qwen3-1.7b-sft.sh"], resume_env)

    # After resume the latest rollout is 5; evaluate the exported Hugging Face weights with Vortex.
    hf_checkpoint = f"{save_dir}/hf/rollout_5"
    eval_env = os.environ.copy()
    eval_env.update(
        {
            "MODEL_PATH": hf_checkpoint,
            "EVAL_DATA": str(eval_data),
            "OUTPUT_DIR": f"{save_dir}/eval",
            "MEGATRON_PATH": "/root/Megatron-LM",
            "RAY_DASHBOARD_PORT": "8268",
            "EVAL_MAX_RESPONSE_LEN": "256",
            "N_SAMPLES_PER_PROMPT": "1",
        }
    )
    _run(["bash", "examples/nsa/eval-vortex.sh"], eval_env)

    checkpoint_volume.commit()
    print(f"SFT pipeline validation succeeded: {save_dir}")


@app.local_entrypoint()
def main() -> None:
    prepare_model.remote()
    validate_pipeline.remote()
