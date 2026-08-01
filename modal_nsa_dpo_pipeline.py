"""Modal validation: UltraFeedback DPO -> checkpoint -> resume -> Vortex AIME evaluation.

Run:

    modal run modal_nsa_dpo_pipeline.py

By default this locates the latest SFT checkpoint in the
``slime-nsa-checkpoints`` Volume and trains on eight real UltraFeedback
preference pairs for 3+1 steps. This validates infrastructure, not model quality.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import time
from pathlib import Path

import modal


APP_NAME = "slime-nsa-dpo-pipeline"
SLIME_IMAGE = "slimerl/slime:nightly-dev-20260525a"
SLIME_ROOT = "/workspace/slime"
NSA_SOURCE_ROOT = "/workspace/nsa_source"
VORTEX_ROOT = "/workspace/vortex_torch"
SOURCE_DATA_ROOT = "/workspace/source_data"
HF_HOME = "/mnt/hf-cache"
PREFERENCE_VOLUME_ROOT = "/preference-data"
# This path comes from the SFT run validated through 5+1 steps, resume, and Vortex evaluation.
# The 50-step comparison pins it explicitly to avoid selecting an unvalidated run by timestamp.
VALIDATED_SFT_CHECKPOINT = Path("/checkpoints/qwen3-1.7b-nsa-sft-1785594918")

LOCAL_DENSE_ROOT = Path(os.environ.get("DENSE_TO_SPARSE_ROOT", "/home/rockyeast/Dense-to-Sparse")).resolve()
LOCAL_VORTEX_ROOT = Path(os.environ.get("VORTEX_LOCAL_DIR", "/home/rockyeast/vortex_torch")).resolve()
LOCAL_AIME_DATA = LOCAL_DENSE_ROOT / "datasets/oprd/test_data/AIME24/test.json"

if modal.is_local():
    required = (
        LOCAL_DENSE_ROOT / "verl/block_sparse_attention/nsa.py",
        LOCAL_VORTEX_ROOT / "pyproject.toml",
        LOCAL_AIME_DATA,
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Missing Modal DPO validation input: {path}")

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("vortex-hf-cache", create_if_missing=True)
checkpoint_volume = modal.Volume.from_name("slime-nsa-checkpoints", create_if_missing=True)
preference_volume = modal.Volume.from_name("slime-nsa-preference-data", create_if_missing=True)

download_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "datasets==4.0.0",
    "huggingface_hub[hf_xet]==0.36.2",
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
    .add_local_file("examples/__init__.py", f"{SLIME_ROOT}/examples/__init__.py", copy=True)
    .add_local_dir("examples/nsa", f"{SLIME_ROOT}/examples/nsa", copy=True)
    .add_local_dir("examples/vortex", f"{SLIME_ROOT}/examples/vortex", copy=True)
    .add_local_file("train.py", f"{SLIME_ROOT}/train.py", copy=True)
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
    volumes={HF_HOME: hf_cache, PREFERENCE_VOLUME_ROOT: preference_volume},
    env={"HF_HOME": HF_HOME},
)
def prepare_inputs() -> None:
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    print("model ready:", snapshot_download(repo_id="Qwen/Qwen3-1.7B"))
    # Sixty-four cached pairs cover the smoke test and the budget-capped 50-step validation.
    # Data preparation runs in a CPU container and consumes no GPU allocation.
    output = Path(PREFERENCE_VOLUME_ROOT) / "ultrafeedback-train-prefs-64.jsonl"
    dataset = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs", streaming=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in itertools.islice(dataset, 64):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    hf_cache.commit()
    preference_volume.commit()
    print("preference data ready:", output)


def _run(command: list[str], env: dict[str, str]) -> None:
    subprocess.run(command, cwd=SLIME_ROOT, env=env, check=True)


def _latest_sft_checkpoint() -> Path:
    candidates = [
        path
        for path in Path("/checkpoints").glob("qwen3-1.7b-nsa-sft-*")
        if (path / "latest_checkpointed_iteration.txt").is_file()
    ]
    if not candidates:
        raise FileNotFoundError(
            "No SFT checkpoint exists in slime-nsa-checkpoints; run modal_nsa_sft_pipeline.py first"
        )
    return max(candidates, key=lambda path: int(path.name.rsplit("-", 1)[-1]))


def _latest_rollout_id(checkpoint: Path) -> int:
    value = (checkpoint / "latest_checkpointed_iteration.txt").read_text(encoding="utf-8").strip()
    if not value.isdigit():
        raise ValueError(f"Could not parse checkpoint rollout id: {checkpoint} -> {value!r}")
    return int(value)


def _run_vortex_eval(
    *,
    model_path: str,
    eval_data: Path,
    output_dir: str,
    dashboard_port: int,
    max_response_len: int,
) -> None:
    eval_env = os.environ.copy()
    eval_env.update(
        {
            "MODEL_PATH": model_path,
            "EVAL_DATA": str(eval_data),
            "OUTPUT_DIR": output_dir,
            "MEGATRON_PATH": "/root/Megatron-LM",
            "RAY_DASHBOARD_PORT": str(dashboard_port),
            "EVAL_MAX_RESPONSE_LEN": str(max_response_len),
            "N_SAMPLES_PER_PROMPT": "1",
        }
    )
    # SFT and DPO checkpoints share one evaluator; MODEL_PATH alone selects the model.
    _run(["bash", "examples/nsa/eval-vortex.sh"], eval_env)


@app.function(
    image=runtime_image,
    gpu="RTX-PRO-6000",
    cpu=16,
    memory=65536,
    timeout=60 * 60,
    volumes={
        HF_HOME: hf_cache,
        "/checkpoints": checkpoint_volume,
        PREFERENCE_VOLUME_ROOT: preference_volume,
    },
)
def validate_pipeline() -> None:
    from huggingface_hub import snapshot_download

    model_path = snapshot_download(repo_id="Qwen/Qwen3-1.7B", local_files_only=True)
    sft_checkpoint = _latest_sft_checkpoint()
    run_id = int(time.time())
    save_dir = f"/checkpoints/qwen3-1.7b-nsa-dpo-{run_id}"
    prepared_dir = Path("/tmp/slime_nsa_dpo_data")
    prepared_dir.mkdir(parents=True, exist_ok=True)
    preference_data = prepared_dir / "ultrafeedback-dpo.jsonl"
    eval_data = prepared_dir / "aime24-eval.jsonl"

    _run(
        [
            "python3",
            "examples/nsa/prepare_preference_data.py",
            "--input",
            f"{PREFERENCE_VOLUME_ROOT}/ultrafeedback-train-prefs-64.jsonl",
            "--output",
            str(preference_data),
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
            "POLICY_CKPT": str(sft_checkpoint),
            "REF_CKPT": str(sft_checkpoint),
            "NSA_SOURCE_ROOT": NSA_SOURCE_ROOT,
            "PREFERENCE_DATA": str(preference_data),
            "SAVE_DIR": save_dir,
            "MEGATRON_PATH": "/root/Megatron-LM",
            "BATCH_SIZE": "1",
            "SAVE_INTERVAL": "3",
        }
    )

    first_env = base_env | {"TRAIN_STEPS": "3", "RAY_DASHBOARD_PORT": "8270"}
    _run(["bash", "examples/nsa/run-qwen3-1.7b-dpo.sh"], first_env)
    checkpoint_volume.commit()

    resume_env = base_env | {
        "TRAIN_STEPS": "1",
        "SAVE_INTERVAL": "1",
        "RESUME_CKPT": save_dir,
        "RAY_DASHBOARD_PORT": "8271",
    }
    _run(["bash", "examples/nsa/run-qwen3-1.7b-dpo.sh"], resume_env)

    hf_checkpoint = f"{save_dir}/hf/rollout_3"
    _run_vortex_eval(
        model_path=hf_checkpoint,
        eval_data=eval_data,
        output_dir=f"{save_dir}/eval",
        dashboard_port=8272,
        max_response_len=256,
    )

    checkpoint_volume.commit()
    print(f"DPO pipeline validation succeeded: {save_dir}")


@app.function(
    image=runtime_image,
    gpu="RTX-PRO-6000",
    cpu=16,
    memory=65536,
    timeout=60 * 60,
    volumes={
        HF_HOME: hf_cache,
        "/checkpoints": checkpoint_volume,
        PREFERENCE_VOLUME_ROOT: preference_volume,
    },
)
def validate_quality50(
    train_steps: int = 50,
    eval_samples: int = 10,
    eval_max_response_len: int = 1024,
) -> None:
    """Run one cost-capped DPO stability test and a fair SFT/DPO eval pair."""
    if not 1 <= train_steps <= 50:
        raise ValueError(f"train_steps must be in 1..50, got {train_steps}")
    if not 1 <= eval_samples <= 10:
        raise ValueError(f"eval_samples must be in 1..10, got {eval_samples}")
    if not 128 <= eval_max_response_len <= 1024:
        raise ValueError(
            f"eval_max_response_len must be in 128..1024, got {eval_max_response_len}"
        )

    from huggingface_hub import snapshot_download

    started_at = time.monotonic()
    model_path = snapshot_download(repo_id="Qwen/Qwen3-1.7B", local_files_only=True)
    sft_checkpoint = VALIDATED_SFT_CHECKPOINT
    if not (sft_checkpoint / "latest_checkpointed_iteration.txt").is_file():
        raise FileNotFoundError(f"Validated SFT checkpoint does not exist: {sft_checkpoint}")
    sft_rollout_id = _latest_rollout_id(sft_checkpoint)
    sft_hf_checkpoint = sft_checkpoint / "hf" / f"rollout_{sft_rollout_id}"
    if not sft_hf_checkpoint.is_dir():
        raise FileNotFoundError(f"SFT Hugging Face checkpoint for baseline evaluation is missing: {sft_hf_checkpoint}")
    print(f"Pinned SFT baseline: {sft_checkpoint}, rollout={sft_rollout_id}")

    run_id = int(time.time())
    save_dir = f"/checkpoints/qwen3-1.7b-nsa-dpo50-{run_id}"
    prepared_dir = Path("/tmp/slime_nsa_dpo50_data")
    prepared_dir.mkdir(parents=True, exist_ok=True)
    preference_data = prepared_dir / "ultrafeedback-dpo50.jsonl"
    eval_data = prepared_dir / "aime24-eval.jsonl"

    _run(
        [
            "python3",
            "examples/nsa/prepare_preference_data.py",
            "--input",
            f"{PREFERENCE_VOLUME_ROOT}/ultrafeedback-train-prefs-64.jsonl",
            "--output",
            str(preference_data),
            "--max-samples",
            str(train_steps),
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
            str(eval_samples),
        ],
        os.environ.copy(),
    )

    train_env = os.environ.copy()
    train_env.update(
        {
            "MODEL_PATH": model_path,
            "POLICY_CKPT": str(sft_checkpoint),
            "REF_CKPT": str(sft_checkpoint),
            "NSA_SOURCE_ROOT": NSA_SOURCE_ROOT,
            "PREFERENCE_DATA": str(preference_data),
            "SAVE_DIR": save_dir,
            "MEGATRON_PATH": "/root/Megatron-LM",
            "TRAIN_STEPS": str(train_steps),
            "BATCH_SIZE": "1",
            # Save only at the end to avoid repeatedly exporting 1.7B weights during validation.
            "SAVE_INTERVAL": str(train_steps),
            "RAY_DASHBOARD_PORT": "8280",
        }
    )
    print(f"Starting budget-capped DPO for {train_steps} steps with one checkpoint save.")
    _run(["bash", "examples/nsa/run-qwen3-1.7b-dpo.sh"], train_env)

    dpo_hf_checkpoint = f"{save_dir}/hf/rollout_{train_steps - 1}"
    print(f"Evaluating the SFT baseline: {eval_samples} samples x {eval_max_response_len} tokens max")
    _run_vortex_eval(
        model_path=str(sft_hf_checkpoint),
        eval_data=eval_data,
        output_dir=f"{save_dir}/eval_sft",
        dashboard_port=8281,
        max_response_len=eval_max_response_len,
    )
    print(f"Evaluating DPO-{train_steps} under the same settings")
    _run_vortex_eval(
        model_path=dpo_hf_checkpoint,
        eval_data=eval_data,
        output_dir=f"{save_dir}/eval_dpo",
        dashboard_port=8282,
        max_response_len=eval_max_response_len,
    )

    checkpoint_volume.commit()
    elapsed_minutes = (time.monotonic() - started_at) / 60
    print(
        "DPO cost-capped comparison succeeded: "
        f"steps={train_steps}, eval_samples={eval_samples}, "
        f"elapsed_minutes={elapsed_minutes:.1f}, output={save_dir}"
    )


@app.local_entrypoint()
def main(mode: str = "smoke") -> None:
    prepare_inputs.remote()
    if mode == "smoke":
        validate_pipeline.remote()
    elif mode == "quality50":
        validate_quality50.remote()
    else:
        raise ValueError(f"Unknown mode {mode}; expected smoke or quality50")
