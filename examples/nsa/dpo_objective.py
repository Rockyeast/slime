"""Pure PyTorch DPO objective, kept independent from Megatron for unit tests."""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["pairwise_dpo_loss"]


def pairwise_dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    reference_chosen: torch.Tensor,
    reference_rejected: torch.Tensor,
    *,
    beta: float,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-pair DPO loss and the unscaled preference margin."""
    if beta <= 0:
        raise ValueError(f"dpo_beta must be positive, got {beta}")
    if not 0 <= label_smoothing < 0.5:
        raise ValueError(f"dpo_label_smoothing must be in [0, 0.5), got {label_smoothing}")

    preference_margin = (policy_chosen - policy_rejected) - (reference_chosen - reference_rejected)
    scaled_margin = beta * preference_margin
    loss = -(1 - label_smoothing) * F.logsigmoid(scaled_margin) - label_smoothing * F.logsigmoid(-scaled_margin)
    return loss, preference_margin
