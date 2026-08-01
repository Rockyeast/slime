"""Run the Slime + SGLang 0.5.12 + Vortex rollout MVP on Modal.

The image starts from Slime's historical release image matching commit
``56740126``. Model and dataset downloads happen in a CPU function; the GPU
function only runs the one-response rollout smoke test.

Run from the Slime checkout:

    modal run modal_vortex_smoke.py
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal


APP_NAME = "slime-vortex-0512-smoke"
SLIME_IMAGE = "slimerl/slime:nightly-dev-20260525a"
SLIME_ROOT = "/workspace/slime"
VORTEX_ROOT = "/workspace/vortex_torch"
# The historical Slime image already has files under /root/.cache/huggingface,
# and Modal refuses to mount a Volume onto a non-empty image path.
HF_HOME = "/mnt/hf-cache"
DATA_DIR = "/data/dapo-math-17k"
OUTPUT_DIR = "/output/slime-vortex-0512"

LOCAL_VORTEX_ROOT = Path(
    os.environ.get("VORTEX_LOCAL_DIR", "/home/rockyeast/vortex_torch")
).expanduser().resolve()
if modal.is_local() and not (LOCAL_VORTEX_ROOT / "pyproject.toml").is_file():
    raise ValueError(f"Not a vortex_torch checkout: {LOCAL_VORTEX_ROOT}")

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("vortex-hf-cache", create_if_missing=True)
data_volume = modal.Volume.from_name("slime-vortex-data", create_if_missing=True)
output_volume = modal.Volume.from_name("slime-vortex-runs", create_if_missing=True)


download_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface_hub[hf_xet]==0.36.2"
)


runtime_image = (
    modal.Image.from_registry(SLIME_IMAGE)
    .env(
        {
            "HF_HOME": HF_HOME,
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": f"{SLIME_ROOT}:/root/Megatron-LM",
            "TORCH_CUDA_ARCH_LIST": "12.0",
            "MAX_JOBS": "16",
        }
    )
    # Only upload the Slime files used by this MVP. Dependencies and Megatron
    # already come from the historical release image.
    .add_local_dir(
        "slime",
        f"{SLIME_ROOT}/slime",
        copy=True,
        ignore=["**/__pycache__", "**/__pycache__/**", "*.pyc"],
    )
    .add_local_dir(
        "scripts/models",
        f"{SLIME_ROOT}/scripts/models",
        copy=True,
    )
    .add_local_dir(
        "examples/vortex",
        f"{SLIME_ROOT}/examples/vortex",
        copy=True,
    )
    .add_local_file("train.py", f"{SLIME_ROOT}/train.py", copy=True)
    .add_local_dir(
        LOCAL_VORTEX_ROOT,
        VORTEX_ROOT,
        copy=True,
        ignore=[
            ".git",
            ".git/**",
            ".worktrees",
            ".worktrees/**",
            "**/__pycache__",
            "**/__pycache__/**",
            "*.pyc",
            "third_party",
            "third_party/**",
            "papers",
            "papers/**",
            "assets",
            "assets/**",
            "build",
            "build/**",
            "docs",
            "docs/**",
            "tests",
            "tests/**",
            "submissions",
            "submissions/**",
            "AI",
            "AI/**",
            "algorithm_scientist",
            "algorithm_scientist/**",
            "notes",
            "notes/**",
            "docker",
            "docker/**",
            "vortex_torch.egg-info",
            "vortex_torch.egg-info/**",
            "*.html",
        ],
    )
    .run_commands(
        f"python -m pip install -e {VORTEX_ROOT} --no-deps",
        (
            "python -c \"import importlib.metadata as m; "
            "assert m.version('sglang').startswith('0.5.12'); "
            "import vortex_torch; "
            "print('sglang', m.version('sglang')); "
            "print('vortex_torch', vortex_torch.__version__)\""
        ),
    )
)


@app.function(
    image=download_image,
    cpu=4,
    memory=8192,
    timeout=30 * 60,
    volumes={HF_HOME: hf_cache, "/data": data_volume},
    env={"HF_HOME": HF_HOME},
)
def prepare_assets() -> None:
    """Populate persistent volumes without reserving a GPU."""

    from huggingface_hub import snapshot_download

    model_path = snapshot_download(repo_id="Qwen/Qwen3-1.7B")
    print(f"model ready: {model_path}")

    dataset_path = snapshot_download(
        repo_id="zhuzilin/dapo-math-17k",
        repo_type="dataset",
        local_dir=DATA_DIR,
    )
    print(f"dataset ready: {dataset_path}")
    hf_cache.commit()
    data_volume.commit()


@app.function(
    image=runtime_image,
    gpu="RTX-PRO-6000",
    cpu=16,
    memory=65536,
    timeout=45 * 60,
    volumes={
        HF_HOME: hf_cache,
        "/data": data_volume,
        "/output": output_volume,
    },
)
def rollout_smoke() -> None:
    """Run one non-thinking sparse Student response and persist the artifact."""

    env = os.environ.copy()
    env.update(
        {
            "MODEL_PATH": "Qwen/Qwen3-1.7B",
            "PROMPT_DATA": f"{DATA_DIR}/dapo-math-17k.jsonl",
            "OUTPUT_DIR": OUTPUT_DIR,
            "MEGATRON_PATH": "/root/Megatron-LM",
        }
    )

    subprocess.run(
        ["bash", "examples/vortex/run-qwen3-1.7b-rollout-smoke.sh"],
        cwd=SLIME_ROOT,
        env=env,
        check=True,
    )
    output_volume.commit()


@app.local_entrypoint()
def main() -> None:
    prepare_assets.remote()
    rollout_smoke.remote()
