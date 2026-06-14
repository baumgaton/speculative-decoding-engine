from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch


@dataclass(frozen=True)
class GreedyAcceptanceResult:
    draft_token_ids: list[int]
    target_token_ids: list[int]
    accepted_token_ids: list[int]
    rejected_token_ids: list[int]
    output_token_ids: list[int]
    accepted_prefix_len: int
    reject_position: int | None
    corrected_token_id: int | None
    bonus_token_id: int | None
    is_all_accepted: bool
    proposed_tokens: int
    accepted_tokens_per_step: int
    acceptance_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SamplingAcceptanceResult:
    draft_token_ids: list[int]
    target_token_ids: list[int]
    accepted_token_ids: list[int]
    rejected_token_ids: list[int]
    output_token_ids: list[int]
    accepted_prefix_len: int
    reject_position: int | None
    corrected_token_id: int | None
    bonus_token_id: int | None
    is_all_accepted: bool
    proposed_tokens: int
    accepted_tokens_per_step: int
    acceptance_rate: float
    draft_token_probabilities: list[float]
    target_token_probabilities: list[float]
    acceptance_probabilities: list[float]
    random_values: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def greedy_acceptance(
    draft_token_ids: Sequence[int],
    target_token_ids: Sequence[int],
    *,
    target_next_token_id: int | None = None,
) -> GreedyAcceptanceResult:
    """Apply greedy speculative decoding acceptance to one verified draft block.

    `target_token_ids[i]` is the Target model greedy token for the position where
    `draft_token_ids[i]` was proposed. If every draft token is accepted and a
    `target_next_token_id` is supplied, it is appended as the Target bonus token.
    """

    draft = list(draft_token_ids)
    target = list(target_token_ids)
    if len(draft) != len(target):
        raise ValueError(
            f"draft and target token lists must have the same length: {len(draft)} != {len(target)}"
        )
    if any(token_id < 0 for token_id in draft + target):
        raise ValueError("token ids must be non-negative")
    if target_next_token_id is not None and target_next_token_id < 0:
        raise ValueError("target_next_token_id must be non-negative")

    accepted_prefix_len = 0
    reject_position: int | None = None
    corrected_token_id: int | None = None

    for index, (draft_token_id, target_token_id) in enumerate(zip(draft, target)):
        if draft_token_id != target_token_id:
            reject_position = index
            corrected_token_id = target_token_id
            break
        accepted_prefix_len += 1

    is_all_accepted = reject_position is None
    accepted_token_ids = draft[:accepted_prefix_len]
    rejected_token_ids = [] if is_all_accepted else draft[accepted_prefix_len:]

    bonus_token_id = target_next_token_id if is_all_accepted else None
    output_token_ids = list(accepted_token_ids)
    if is_all_accepted:
        if bonus_token_id is not None:
            output_token_ids.append(bonus_token_id)
    elif corrected_token_id is not None:
        output_token_ids.append(corrected_token_id)

    proposed_tokens = len(draft)
    acceptance_rate = accepted_prefix_len / proposed_tokens if proposed_tokens else 0.0
    return GreedyAcceptanceResult(
        draft_token_ids=draft,
        target_token_ids=target,
        accepted_token_ids=accepted_token_ids,
        rejected_token_ids=rejected_token_ids,
        output_token_ids=output_token_ids,
        accepted_prefix_len=accepted_prefix_len,
        reject_position=reject_position,
        corrected_token_id=corrected_token_id,
        bonus_token_id=bonus_token_id,
        is_all_accepted=is_all_accepted,
        proposed_tokens=proposed_tokens,
        accepted_tokens_per_step=accepted_prefix_len,
        acceptance_rate=acceptance_rate,
    )


def greedy_acceptance_from_verify_result(verify_result: Any) -> GreedyAcceptanceResult:
    return greedy_acceptance(
        verify_result.draft_token_ids,
        verify_result.target_token_ids,
        target_next_token_id=verify_result.next_token_id,
    )


def sampling_acceptance(
    draft_token_ids: Sequence[int],
    target_token_ids: Sequence[int],
    *,
    draft_token_probabilities: Sequence[float],
    target_token_probabilities: Sequence[float],
    draft_distributions: Sequence[torch.Tensor],
    target_distributions: Sequence[torch.Tensor],
    target_next_distribution: torch.Tensor | None = None,
    random_values: Sequence[float] | None = None,
    generator: torch.Generator | None = None,
) -> SamplingAcceptanceResult:
    """Apply probabilistic speculative decoding acceptance to one draft block.

    Each draft token x_i is accepted with probability min(1, p_i(x_i) / q_i(x_i)).
    On reject, the corrected token is sampled from normalize(max(p_i - q_i, 0)).
    If every draft token is accepted, a bonus token is sampled from the Target
    next-token distribution.
    """

    draft = list(draft_token_ids)
    target = list(target_token_ids)
    draft_probs = [float(value) for value in draft_token_probabilities]
    target_probs = [float(value) for value in target_token_probabilities]
    if len(draft) != len(target):
        raise ValueError(
            f"draft and target token lists must have the same length: {len(draft)} != {len(target)}"
        )
    if len(draft) != len(draft_probs) or len(draft) != len(target_probs):
        raise ValueError("token probability lists must match draft token length")
    if len(draft) != len(draft_distributions) or len(draft) != len(target_distributions):
        raise ValueError("distribution lists must match draft token length")
    if any(token_id < 0 for token_id in draft + target):
        raise ValueError("token ids must be non-negative")
    if any(probability < 0.0 for probability in draft_probs + target_probs):
        raise ValueError("token probabilities must be non-negative")
    if random_values is not None and len(random_values) < len(draft):
        raise ValueError("random_values must provide at least one value per draft token")

    accepted_prefix_len = 0
    reject_position: int | None = None
    corrected_token_id: int | None = None
    acceptance_probabilities: list[float] = []
    sampled_random_values: list[float] = []

    for index, (draft_probability, target_probability) in enumerate(zip(draft_probs, target_probs)):
        acceptance_probability = 1.0 if draft_probability <= 0.0 else min(1.0, target_probability / draft_probability)
        acceptance_probabilities.append(float(acceptance_probability))
        random_value = (
            float(random_values[index])
            if random_values is not None
            else float(torch.rand((), generator=generator).item())
        )
        sampled_random_values.append(random_value)
        if random_value > acceptance_probability:
            reject_position = index
            corrected_token_id = sample_from_residual_distribution(
                target_distributions[index],
                draft_distributions[index],
                generator=generator,
            )
            break
        accepted_prefix_len += 1

    is_all_accepted = reject_position is None
    accepted_token_ids = draft[:accepted_prefix_len]
    rejected_token_ids = [] if is_all_accepted else draft[accepted_prefix_len:]
    bonus_token_id = (
        sample_from_distribution(target_next_distribution, generator=generator)
        if is_all_accepted and target_next_distribution is not None
        else None
    )
    output_token_ids = list(accepted_token_ids)
    if is_all_accepted:
        if bonus_token_id is not None:
            output_token_ids.append(bonus_token_id)
    elif corrected_token_id is not None:
        output_token_ids.append(corrected_token_id)

    proposed_tokens = len(draft)
    acceptance_rate = accepted_prefix_len / proposed_tokens if proposed_tokens else 0.0
    return SamplingAcceptanceResult(
        draft_token_ids=draft,
        target_token_ids=target,
        accepted_token_ids=accepted_token_ids,
        rejected_token_ids=rejected_token_ids,
        output_token_ids=output_token_ids,
        accepted_prefix_len=accepted_prefix_len,
        reject_position=reject_position,
        corrected_token_id=corrected_token_id,
        bonus_token_id=bonus_token_id,
        is_all_accepted=is_all_accepted,
        proposed_tokens=proposed_tokens,
        accepted_tokens_per_step=accepted_prefix_len,
        acceptance_rate=acceptance_rate,
        draft_token_probabilities=draft_probs,
        target_token_probabilities=target_probs,
        acceptance_probabilities=acceptance_probabilities,
        random_values=sampled_random_values,
    )


def sample_from_residual_distribution(
    target_distribution: torch.Tensor,
    draft_distribution: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> int:
    target = _as_probability_vector(target_distribution)
    draft = _as_probability_vector(draft_distribution).to(device=target.device, dtype=target.dtype)
    if target.shape != draft.shape:
        raise ValueError(f"distribution shapes must match: {tuple(target.shape)} != {tuple(draft.shape)}")
    residual = torch.clamp(target - draft, min=0.0)
    if not torch.isfinite(residual).all() or float(residual.sum().detach().cpu().item()) <= 0.0:
        residual = target
    return sample_from_distribution(residual, generator=generator)


def sample_from_distribution(
    distribution: torch.Tensor | None,
    *,
    generator: torch.Generator | None = None,
) -> int | None:
    if distribution is None:
        return None
    probabilities = _as_probability_vector(distribution)
    total = probabilities.sum()
    if not torch.isfinite(probabilities).all() or float(total.detach().cpu().item()) <= 0.0:
        raise ValueError("distribution must contain finite positive probability mass")
    probabilities = probabilities / total
    sampled = torch.multinomial(probabilities, num_samples=1, generator=generator)
    return int(sampled.item())


def _as_probability_vector(distribution: torch.Tensor) -> torch.Tensor:
    probabilities = distribution.detach().float()
    if probabilities.ndim != 1:
        probabilities = probabilities.reshape(-1)
    if torch.any(probabilities < 0):
        raise ValueError("distribution probabilities must be non-negative")
    return probabilities
