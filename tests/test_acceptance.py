from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spec_decode.acceptance import (
    greedy_acceptance,
    greedy_acceptance_from_verify_result,
    sampling_acceptance,
)


def test_greedy_acceptance_empty_candidates() -> None:
    result = greedy_acceptance([], [])

    assert result.accepted_prefix_len == 0
    assert result.reject_position is None
    assert result.corrected_token_id is None
    assert result.bonus_token_id is None
    assert result.is_all_accepted is True
    assert result.acceptance_rate == 0.0
    assert result.output_token_ids == []


def test_greedy_acceptance_all_accepted_without_bonus() -> None:
    result = greedy_acceptance([1, 2, 3], [1, 2, 3])

    assert result.accepted_prefix_len == 3
    assert result.reject_position is None
    assert result.corrected_token_id is None
    assert result.bonus_token_id is None
    assert result.is_all_accepted is True
    assert result.accepted_token_ids == [1, 2, 3]
    assert result.rejected_token_ids == []
    assert result.output_token_ids == [1, 2, 3]
    assert result.acceptance_rate == 1.0


def test_greedy_acceptance_all_accepted_with_bonus_token() -> None:
    result = greedy_acceptance([1, 2], [1, 2], target_next_token_id=9)

    assert result.accepted_prefix_len == 2
    assert result.corrected_token_id is None
    assert result.bonus_token_id == 9
    assert result.output_token_ids == [1, 2, 9]


def test_greedy_acceptance_first_token_reject() -> None:
    result = greedy_acceptance([1, 2, 3], [7, 2, 3])

    assert result.accepted_prefix_len == 0
    assert result.reject_position == 0
    assert result.corrected_token_id == 7
    assert result.is_all_accepted is False
    assert result.accepted_token_ids == []
    assert result.rejected_token_ids == [1, 2, 3]
    assert result.output_token_ids == [7]
    assert result.acceptance_rate == 0.0


def test_greedy_acceptance_middle_reject_truncates_later_draft_tokens() -> None:
    result = greedy_acceptance([1, 2, 3, 4], [1, 2, 8, 4])

    assert result.accepted_prefix_len == 2
    assert result.reject_position == 2
    assert result.corrected_token_id == 8
    assert result.accepted_token_ids == [1, 2]
    assert result.rejected_token_ids == [3, 4]
    assert result.output_token_ids == [1, 2, 8]
    assert result.acceptance_rate == 0.5


def test_greedy_acceptance_ignores_bonus_token_on_reject() -> None:
    result = greedy_acceptance([1, 2], [1, 8], target_next_token_id=9)

    assert result.reject_position == 1
    assert result.corrected_token_id == 8
    assert result.bonus_token_id is None
    assert result.output_token_ids == [1, 8]


def test_greedy_acceptance_requires_equal_lengths() -> None:
    with pytest.raises(ValueError):
        greedy_acceptance([1, 2], [1])


def test_greedy_acceptance_rejects_negative_token_ids() -> None:
    with pytest.raises(ValueError):
        greedy_acceptance([1, -2], [1, -2])


def test_greedy_acceptance_from_verify_result() -> None:
    verify_result = SimpleNamespace(
        draft_token_ids=[1, 2],
        target_token_ids=[1, 2],
        next_token_id=9,
    )

    result = greedy_acceptance_from_verify_result(verify_result)

    assert result.is_all_accepted is True
    assert result.bonus_token_id == 9
    assert result.output_token_ids == [1, 2, 9]


def test_sampling_acceptance_all_accepts_and_samples_bonus_token() -> None:
    result = sampling_acceptance(
        [1, 2],
        [1, 2],
        draft_token_probabilities=[0.5, 0.25],
        target_token_probabilities=[0.5, 0.25],
        draft_distributions=[
            torch.tensor([0.0, 0.5, 0.5]),
            torch.tensor([0.0, 0.25, 0.75]),
        ],
        target_distributions=[
            torch.tensor([0.0, 0.5, 0.5]),
            torch.tensor([0.0, 0.25, 0.75]),
        ],
        target_next_distribution=torch.tensor([0.0, 0.0, 0.0, 1.0]),
        random_values=[0.2, 0.9],
    )

    assert result.is_all_accepted is True
    assert result.accepted_prefix_len == 2
    assert result.bonus_token_id == 3
    assert result.output_token_ids == [1, 2, 3]
    assert result.acceptance_probabilities == [1.0, 1.0]


def test_sampling_acceptance_rejects_and_samples_residual_correction() -> None:
    result = sampling_acceptance(
        [1],
        [2],
        draft_token_probabilities=[0.8],
        target_token_probabilities=[0.2],
        draft_distributions=[torch.tensor([0.0, 0.8, 0.2])],
        target_distributions=[torch.tensor([0.0, 0.2, 0.8])],
        random_values=[0.9],
    )

    assert result.is_all_accepted is False
    assert result.accepted_prefix_len == 0
    assert result.reject_position == 0
    assert result.corrected_token_id == 2
    assert result.output_token_ids == [2]
    assert result.acceptance_probabilities == [0.25]
    assert result.random_values == [0.9]
