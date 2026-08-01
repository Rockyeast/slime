from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import pytest

from examples.nsa.prepare_math_data import _eval_records, _sft_records
from examples.nsa.prepare_preference_data import normalize_record


REPO_ROOT = Path(__file__).resolve().parents[1]
COMMON_SH = REPO_ROOT / "examples/nsa/common.sh"
SHELL_ENTRYPOINTS = (
    REPO_ROOT / "examples/nsa/run-qwen3-1.7b-sft.sh",
    REPO_ROOT / "examples/nsa/run-qwen3-1.7b-dpo.sh",
    REPO_ROOT / "examples/nsa/eval-vortex.sh",
    REPO_ROOT / "examples/nsa/eval-qwen3-1.7b-vortex.sh",
)


def _run_common(expression: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", f'source "$1"; {expression}', "bash", str(COMMON_SH)],
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.unit
def test_shell_entrypoints_have_valid_syntax() -> None:
    for script in (COMMON_SH, *SHELL_ENTRYPOINTS):
        subprocess.run(["bash", "-n", str(script)], check=True)


@pytest.mark.unit
def test_resume_rollout_math(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "latest_checkpointed_iteration.txt").write_text("49\n", encoding="utf-8")

    result = _run_common(f'nsa_resume_num_rollouts "{checkpoint}" 1')

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "51"


@pytest.mark.unit
def test_resume_rejects_malformed_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "latest_checkpointed_iteration.txt").write_text("latest", encoding="utf-8")

    result = _run_common(f'nsa_resume_num_rollouts "{checkpoint}" 1')

    assert result.returncode != 0
    assert "Could not parse checkpoint rollout id" in result.stderr


@pytest.mark.unit
def test_preference_normalization_preserves_one_shared_prompt() -> None:
    prompt = {"role": "user", "content": "2+2?"}
    row = {
        "chosen": [prompt, {"role": "assistant", "content": "4"}],
        "rejected": [prompt, {"role": "assistant", "content": "5"}],
        "prompt_id": "math-1",
    }

    normalized = normalize_record(row, 0)

    assert normalized == {
        "messages": [prompt],
        "metadata": {
            "chosen": {"role": "assistant", "content": "4"},
            "rejected": {"role": "assistant", "content": "5"},
            "prompt_id": "math-1",
        },
    }


@pytest.mark.unit
def test_preference_normalization_rejects_different_prompts() -> None:
    row = {
        "chosen": [
            {"role": "user", "content": "question A"},
            {"role": "assistant", "content": "answer"},
        ],
        "rejected": [
            {"role": "user", "content": "question B"},
            {"role": "assistant", "content": "answer"},
        ],
    }

    with pytest.raises(ValueError, match="prompts differ"):
        normalize_record(row, 0)


@pytest.mark.unit
def test_math_data_supports_sft_and_eval_contracts() -> None:
    sft_args = argparse.Namespace(problem_key="problem", solution_key="solution")
    [sft] = list(_sft_records([{"problem": "1+1", "solution": "2", "answer": "2"}], sft_args))
    assert sft["messages"][-1] == {"role": "assistant", "content": "2"}

    eval_args = argparse.Namespace(problem_key="prompt", answer_key="answer")
    [evaluation] = list(_eval_records([{"prompt": "1+1", "answer": 2}], eval_args))
    assert evaluation["label"] == "2"
    assert evaluation["prompt"].endswith("put the final answer within \\boxed{}.")


@pytest.mark.unit
def test_validation_entrypoints_keep_gpu_budgets_explicit() -> None:
    dpo_source = (REPO_ROOT / "modal_nsa_dpo_pipeline.py").read_text(encoding="utf-8")
    assert "1 <= train_steps <= 50" in dpo_source
    assert "1 <= eval_samples <= 10" in dpo_source

    readme = (REPO_ROOT / "examples/nsa/README.md").read_text(encoding="utf-8")
    assert "5+1 step" in readme
    assert "3+1 step" in readme


@pytest.mark.unit
def test_sft_and_dpo_reuse_the_generic_vortex_eval() -> None:
    for pipeline in ("modal_nsa_sft_pipeline.py", "modal_nsa_dpo_pipeline.py"):
        source = (REPO_ROOT / pipeline).read_text(encoding="utf-8")
        assert 'examples/nsa/eval-vortex.sh' in source


@pytest.mark.unit
def test_training_entrypoints_accept_external_model_configuration() -> None:
    for script in (
        REPO_ROOT / "examples/nsa/run-qwen3-1.7b-sft.sh",
        REPO_ROOT / "examples/nsa/run-qwen3-1.7b-dpo.sh",
    ):
        source = script.read_text(encoding="utf-8")
        assert "MODEL_ARGS_SCRIPT" in source
        assert "NSA_CONFIG_PATH" in source
        assert 'source "${SCRIPT_DIR}/common.sh"' in source
