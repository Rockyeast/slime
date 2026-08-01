import math

import torch

from examples.nsa.dpo_objective import pairwise_dpo_loss


def test_dpo_is_log_two_when_policy_matches_reference() -> None:
    loss, margin = pairwise_dpo_loss(
        torch.tensor(-2.0),
        torch.tensor(-3.0),
        torch.tensor(-2.0),
        torch.tensor(-3.0),
        beta=0.1,
        label_smoothing=0.0,
    )

    assert torch.isclose(loss, torch.tensor(math.log(2.0)))
    assert margin.item() == 0.0


def test_dpo_rewards_policy_for_increasing_chosen_margin() -> None:
    baseline_loss, _ = pairwise_dpo_loss(
        torch.tensor(-2.0),
        torch.tensor(-3.0),
        torch.tensor(-2.0),
        torch.tensor(-3.0),
        beta=0.1,
        label_smoothing=0.0,
    )
    improved_loss, improved_margin = pairwise_dpo_loss(
        torch.tensor(-1.0),
        torch.tensor(-3.0),
        torch.tensor(-2.0),
        torch.tensor(-3.0),
        beta=0.1,
        label_smoothing=0.0,
    )

    assert improved_margin.item() > 0.0
    assert improved_loss.item() < baseline_loss.item()
