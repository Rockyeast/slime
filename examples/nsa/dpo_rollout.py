"""Read offline preference pairs and turn each pair into two training samples.

One source record becomes a compact rollout containing ``chosen`` and
``rejected`` siblings. They receive adjacent sequence ids so Slime/Megatron can
pack them into one static micro-batch; ``pair_id`` preserves their logical
preference-pair identity.
"""

from __future__ import annotations

import copy
import logging

from slime.utils.mask_utils import MultiTurnLossMaskGenerator
from slime.utils.processing_utils import load_tokenizer

__all__ = ["generate_rollout"]

logger = logging.getLogger(__name__)

TOKENIZER = None
MASK_GENERATOR = None
SAMPLE_PRINTED = False


def _branch_messages(prompt: list[dict], response: dict) -> list[dict]:
    """Build one branch and exclude historical assistant turns from DPO."""
    messages = copy.deepcopy(prompt)
    for message in messages:
        if message.get("role") == "assistant":
            message["step_loss_mask"] = 0
    final_response = copy.deepcopy(response)
    final_response["step_loss_mask"] = 1
    messages.append(final_response)
    return messages


def _materialize_branch(base_sample, response: dict, *, chosen: bool, pair_id: int):
    branch = copy.deepcopy(base_sample)
    messages = _branch_messages(base_sample.prompt, response)
    tools = base_sample.metadata.get("tools")
    token_ids, full_loss_mask = MASK_GENERATOR.get_loss_mask(messages, tools=tools)
    response_length = MASK_GENERATOR.get_response_lengths([full_loss_mask])[0]
    if response_length <= 0:
        raise ValueError("DPO branch contains no assistant response tokens")

    # Sample stores only the response suffix of the full loss mask.
    branch.tokens = token_ids
    branch.response = str(response.get("content", ""))
    branch.response_length = response_length
    branch.loss_mask = full_loss_mask[-response_length:]
    branch.reward = 1.0 if chosen else 0.0
    # Megatron's global batch size is measured in sequences, so each branch
    # needs its own rollout id. Adjacency plus micro_batch_size=2 keeps the pair
    # together; train_metadata retains the logical pair id.
    branch.rollout_id = branch.index
    branch.train_metadata = {"pair_id": pair_id, "is_chosen": chosen}
    return branch


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    """Load preference records and return ``[[chosen, rejected], ...]``."""
    assert not evaluation
    assert args.rollout_global_dataset
    assert args.n_samples_per_prompt == 2, "DPO maps two samples per prompt to chosen/rejected"

    global TOKENIZER, MASK_GENERATOR, SAMPLE_PRINTED
    if TOKENIZER is None:
        TOKENIZER = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
    if MASK_GENERATOR is None:
        MASK_GENERATOR = MultiTurnLossMaskGenerator(TOKENIZER, tokenizer_type=args.loss_mask_type)

    source_groups = data_buffer.get_samples(args.rollout_batch_size)
    pairs = []
    for group in source_groups:
        chosen_base, rejected_base = group
        metadata = chosen_base.metadata
        chosen = metadata.get("chosen")
        rejected = metadata.get("rejected")
        if not isinstance(chosen_base.prompt, list):
            raise TypeError("DPO prompt must be an OpenAI-style message list")
        if not isinstance(chosen, dict) or not isinstance(rejected, dict):
            raise TypeError("DPO metadata must contain chosen/rejected assistant messages")
        if chosen.get("role") != "assistant" or rejected.get("role") != "assistant":
            raise ValueError("DPO chosen/rejected terminal messages must have role=assistant")

        pair_id = int(chosen_base.group_index)
        chosen_sample = _materialize_branch(chosen_base, chosen, chosen=True, pair_id=pair_id)
        rejected_sample = _materialize_branch(rejected_base, rejected, chosen=False, pair_id=pair_id)
        pairs.append([chosen_sample, rejected_sample])

        if not SAMPLE_PRINTED:
            logger.info(
                "DPO pair example: pair_id=%s chosen_tokens=%s rejected_tokens=%s",
                pair_id,
                chosen_sample.response_length,
                rejected_sample.response_length,
            )
            SAMPLE_PRINTED = True

    return pairs
