"""Run one Slime/Megatron NSA SFT optimizer step on Modal.

Run from the Slime checkout:

    modal run modal_nsa_train_smoke.py
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal


APP_NAME = "slime-nsa-0512-train-smoke"
SLIME_IMAGE = "slimerl/slime:nightly-dev-20260525a"
SLIME_ROOT = "/workspace/slime"
NSA_SOURCE_ROOT = "/workspace/nsa_source"
HF_HOME = "/mnt/hf-cache"
MEGATRON_CKPT = "/checkpoints/qwen3-1.7b-megatron"

LOCAL_NSA_SOURCE = Path(
    os.environ.get("NSA_LOCAL_DIR", "/home/rockyeast/Dense-to-Sparse")
).expanduser().resolve()
if modal.is_local() and not (LOCAL_NSA_SOURCE / "verl/block_sparse_attention/nsa.py").is_file():
    raise ValueError(f"Dense-to-Sparse NSA source not found under {LOCAL_NSA_SOURCE}")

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
    .add_local_dir(
        "slime",
        f"{SLIME_ROOT}/slime",
        copy=True,
        ignore=["**/__pycache__", "**/__pycache__/**", "*.pyc"],
    )
    .add_local_dir(
        "slime_plugins",
        f"{SLIME_ROOT}/slime_plugins",
        copy=True,
        ignore=["**/__pycache__", "**/__pycache__/**", "*.pyc"],
    )
    .add_local_dir("scripts/models", f"{SLIME_ROOT}/scripts/models", copy=True)
    .add_local_dir("examples/nsa", f"{SLIME_ROOT}/examples/nsa", copy=True)
    .add_local_file("train.py", f"{SLIME_ROOT}/train.py", copy=True)
    .add_local_file(
        "tools/convert_hf_to_torch_dist.py",
        f"{SLIME_ROOT}/tools/convert_hf_to_torch_dist.py",
        copy=True,
    )
    # Reuse only the project NSA package. Slime does not import the VERL
    # trainer, workers or configuration system.
    .add_local_dir(
        LOCAL_NSA_SOURCE / "verl/block_sparse_attention",
        f"{NSA_SOURCE_ROOT}/block_sparse_attention",
        copy=True,
        ignore=["**/__pycache__", "**/__pycache__/**", "*.pyc"],
    )
    .run_commands(
        (
            "python -c \"import importlib.metadata as m; "
            "assert m.version('sglang').startswith('0.5.12'); "
            "import fla, megatron.core; "
            "from block_sparse_attention.nsa import nsa_func; "
            "print('sglang', m.version('sglang')); "
            "print('nsa_func', nsa_func.__module__)\""
        )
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
    """Populate the persistent Hugging Face cache without reserving a GPU."""

    from huggingface_hub import snapshot_download

    model_path = snapshot_download(repo_id="Qwen/Qwen3-1.7B")
    print(f"model ready: {model_path}")
    hf_cache.commit()


@app.function(
    image=runtime_image,
    gpu="RTX-PRO-6000",
    cpu=16,
    memory=65536,
    timeout=45 * 60,
    volumes={HF_HOME: hf_cache, "/checkpoints": checkpoint_volume},
)
def train_smoke() -> None:
    """Convert the checkpoint if needed, then run one NSA optimizer step."""

    from huggingface_hub import snapshot_download

    model_path = snapshot_download(repo_id="Qwen/Qwen3-1.7B", local_files_only=True)
    env = os.environ.copy()
    env.update(
        {
            "MODEL_PATH": model_path,
            "MEGATRON_CKPT": MEGATRON_CKPT,
            "NSA_SOURCE_ROOT": NSA_SOURCE_ROOT,
            "MEGATRON_PATH": "/root/Megatron-LM",
        }
    )

    subprocess.run(
        ["bash", "examples/nsa/run-qwen3-1.7b-sft-smoke.sh"],
        cwd=SLIME_ROOT,
        env=env,
        check=True,
    )
    checkpoint_volume.commit()


@app.local_entrypoint()
def main() -> None:
    prepare_model.remote()
    train_smoke.remote()
