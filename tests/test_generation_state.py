from __future__ import annotations

from types import SimpleNamespace

import pytest

from spec_decode.generation_state import (
    STOP_EOS,
    STOP_MAX_NEW_TOKENS,
    GenerationState,
)


def test_initial_state_tracks_prompt_position_and_attention() -> None:
    state = GenerationState.from_prompt([10, 11], max_new_tokens=4, eos_token_id=99)

    assert state.prompt_length == 2
    assert state.generated_length == 0
    assert state.current_length == 2
    assert state.all_token_ids == [10, 11]
    assert state.position_ids == [0, 1]
    assert state.attention_mask == [1, 1]
    assert state.remaining_new_tokens == 4
    assert state.is_finished is False


def test_append_accepted_tokens_grows_lengths_positions_and_attention() -> None:
    state = GenerationState.from_prompt([10, 11], max_new_tokens=5, eos_token_id=99)

    result = state.append_accepted_tokens([1, 2])

    assert result.appended_token_ids == [1, 2]
    assert result.truncated_token_ids == []
    assert state.generated_token_ids == [1, 2]
    assert state.all_token_ids == [10, 11, 1, 2]
    assert state.current_length == 4
    assert state.position_ids == [0, 1, 2, 3]
    assert state.attention_mask == [1, 1, 1, 1]
    assert [step.position_id for step in state.steps] == [2, 3]
    assert [step.source for step in state.steps] == ["accepted", "accepted"]


def test_append_corrected_token_records_source() -> None:
    state = GenerationState.from_prompt([10], max_new_tokens=3, eos_token_id=99)

    state.append_accepted_tokens([1])
    result = state.append_corrected_token(7)

    assert result.appended_token_ids == [7]
    assert state.generated_token_ids == [1, 7]
    assert state.steps[-1].source == "corrected"
    assert state.steps[-1].position_id == 2


def test_eos_stops_generation_and_truncates_later_tokens() -> None:
    state = GenerationState.from_prompt([10], max_new_tokens=5, eos_token_id=99)

    result = state.append_accepted_tokens([1, 99, 2])

    assert state.generated_token_ids == [1, 99]
    assert state.stop_reason == STOP_EOS
    assert state.is_finished is True
    assert result.appended_token_ids == [1, 99]
    assert result.truncated_token_ids == [2]
    assert state.steps[-1].is_eos is True


def test_max_new_tokens_stops_generation_and_truncates_later_tokens() -> None:
    state = GenerationState.from_prompt([10], max_new_tokens=2, eos_token_id=99)

    result = state.append_accepted_tokens([1, 2, 3])

    assert state.generated_token_ids == [1, 2]
    assert state.stop_reason == STOP_MAX_NEW_TOKENS
    assert state.is_finished is True
    assert result.appended_token_ids == [1, 2]
    assert result.truncated_token_ids == [3]
    assert state.remaining_new_tokens == 0


def test_zero_max_new_tokens_is_finished_immediately() -> None:
    state = GenerationState.from_prompt([10], max_new_tokens=0, eos_token_id=99)

    assert state.is_finished is True
    assert state.stop_reason == STOP_MAX_NEW_TOKENS
    with pytest.raises(ValueError):
        state.append_corrected_token(1)


def test_snapshot_is_serializable_debug_trace() -> None:
    state = GenerationState.from_prompt([10, 11], max_new_tokens=4, eos_token_id=99)
    state.append_accepted_tokens([1])
    state.append_corrected_token(7)

    debug = state.to_debug_dict()

    assert debug["prompt_token_ids"] == [10, 11]
    assert debug["generated_token_ids"] == [1, 7]
    assert debug["all_token_ids"] == [10, 11, 1, 7]
    assert debug["position_ids"] == [0, 1, 2, 3]
    assert debug["attention_mask"] == [1, 1, 1, 1]
    assert debug["steps"][0]["source"] == "accepted"
    assert debug["steps"][1]["source"] == "corrected"


def test_append_acceptance_result_appends_accepted_and_corrected_token() -> None:
    state = GenerationState.from_prompt([10], max_new_tokens=5, eos_token_id=99)
    acceptance = SimpleNamespace(
        accepted_token_ids=[1, 2],
        corrected_token_id=8,
        bonus_token_id=None,
    )

    results = state.append_acceptance_result(acceptance)

    assert [result.source for result in results] == ["accepted", "corrected"]
    assert state.generated_token_ids == [1, 2, 8]
    assert [step.source for step in state.steps] == ["accepted", "accepted", "corrected"]


def test_append_acceptance_result_appends_bonus_when_all_accepted() -> None:
    state = GenerationState.from_prompt([10], max_new_tokens=5, eos_token_id=99)
    acceptance = SimpleNamespace(
        accepted_token_ids=[1, 2],
        corrected_token_id=None,
        bonus_token_id=9,
    )

    state.append_acceptance_result(acceptance)

    assert state.generated_token_ids == [1, 2, 9]
    assert [step.source for step in state.steps] == ["accepted", "accepted", "bonus"]


def test_invalid_token_ids_raise() -> None:
    with pytest.raises(ValueError):
        GenerationState.from_prompt([-1], max_new_tokens=1)

    state = GenerationState.from_prompt([1], max_new_tokens=2)
    with pytest.raises(TypeError):
        state.append_accepted_tokens([1, "bad"])  # type: ignore[list-item]

