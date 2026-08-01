"""Reference-based Direct Preference Optimization loss for Slime.

Every micro-batch must contain complete ``chosen, rejected`` pairs. The launch
script uses a static micro-batch size of two so pair order cannot be split by
dynamic token packing.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable

import torch

from examples.nsa.dpo_objective import pairwise_dpo_loss
from slime.backends.megatron_utils.loss import get_log_probs_and_entropy
from slime.utils.types import RolloutBatch

__all__ = ["dpo_loss_function"]


def _masked_sequence_log_probs(
    token_log_probs: list[torch.Tensor], loss_masks: list[torch.Tensor]
) -> list[torch.Tensor]:
    sequence_log_probs = []
    for log_probs, mask in zip(token_log_probs, loss_masks, strict=True):
        mask = mask.to(device=log_probs.device, dtype=log_probs.dtype)
        if log_probs.numel() != mask.numel():
            raise ValueError(
                "DPO currently requires context_parallel_size=1 so response log-probs and masks align; "
                f"got {log_probs.numel()} log-probs and {mask.numel()} mask entries"
            )
        sequence_log_probs.append((log_probs * mask).sum())
    return sequence_log_probs


def dpo_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute standard reference-based DPO over complete preference pairs."""
    del sum_of_sample_mean  # DPO reduces by preference pair, not by token.

    if getattr(args, "context_parallel_size", 1) != 1:
        raise ValueError("NSA DPO MVP currently requires --context-parallel-size 1")
    ref_log_probs = batch.get("ref_log_probs")
    rewards = batch.get("rewards")
    if ref_log_probs is None:
        raise ValueError("DPO requires reference log-probs; launch with --use-kl-loss and --ref-load")
    if rewards is None:
        raise ValueError("DPO batch is missing chosen/rejected labels")
    if len(rewards) % 2 != 0:
        raise ValueError(f"DPO micro-batch must contain complete pairs, got {len(rewards)} samples")

    _, result = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        with_entropy=False,
        max_seq_lens=batch.get("max_seq_lens"),
    )
    policy_sequence = _masked_sequence_log_probs(result["log_probs"], batch["loss_masks"])
    reference_sequence = _masked_sequence_log_probs(ref_log_probs, batch["loss_masks"])

    pair_losses = []
    margins = []
    chosen_rewards = []
    rejected_rewards = []
    for index in range(0, len(rewards), 2):
        first_reward = float(rewards[index])
        second_reward = float(rewards[index + 1])
        if (first_reward, second_reward) != (1.0, 0.0):
            raise ValueError(
                "DPO pair order was broken by scheduling; expected chosen/rejected rewards [1, 0], "
                f"got {[first_reward, second_reward]}"
            )

        pair_loss, margin = pairwise_dpo_loss(
            policy_sequence[index],
            policy_sequence[index + 1],
            reference_sequence[index],
            reference_sequence[index + 1],
            beta=args.dpo_beta,
            label_smoothing=args.dpo_label_smoothing,
        )
        pair_losses.append(pair_loss)
        margins.append(margin)
        chosen_rewards.append(args.dpo_beta * (policy_sequence[index] - reference_sequence[index]).detach())
        rejected_rewards.append(args.dpo_beta * (policy_sequence[index + 1] - reference_sequence[index + 1]).detach())

    pair_mean_loss = torch.stack(pair_losses).mean()
    margin = torch.stack(margins).mean()
    chosen_reward = torch.stack(chosen_rewards).mean()
    rejected_reward = torch.stack(rejected_rewards).mean()
    accuracy = (torch.stack(margins) > 0).float().mean()
    # Slime's outer reducer normalizes both the differentiable loss and every
    # reported metric by the global *sequence* count. Every DPO example has two
    # sequences, so each pair-level contribution must be multiplied by two to
    # recover a mean over preference pairs after that outer normalization.
    pair_to_sequence_scale = 2
    optimization_loss = pair_mean_loss * pair_to_sequence_scale
    return optimization_loss, {
        "loss": pair_mean_loss.detach() * pair_to_sequence_scale,
        "dpo_margin": margin.detach() * pair_to_sequence_scale,
        "dpo_accuracy": accuracy.detach() * pair_to_sequence_scale,
        "dpo_chosen_reward": chosen_reward * pair_to_sequence_scale,
        "dpo_rejected_reward": rejected_reward * pair_to_sequence_scale,
    }
