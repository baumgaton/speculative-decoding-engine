from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spec_decode.baseline_engine import BaselineDecodeConfig, BaselineEngine
from spec_decode.config import PromptConfig
from spec_decode.speculative_engine import SpeculativeDecodeConfig, SpeculativeEngine


class FakeTokenizer:
    eos_token_id = 99
    pad_token_id = 0
    chat_template = None

    def __call__(self, text, add_special_tokens=False, return_attention_mask=True):
        del add_special_tokens, return_attention_mask
        input_ids = [10, 11] if text else [10]
        return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}

    def decode(self, token_ids, skip_special_tokens=True):
        tokens = list(token_ids)
        if skip_special_tokens:
            tokens = [token for token in tokens if token != self.eos_token_id]
        return " ".join(str(token) for token in tokens)


def make_legacy_cache(seq_len: int):
    key = torch.zeros((1, 1, seq_len, 1), dtype=torch.float32)
    value = torch.zeros((1, 1, seq_len, 1), dtype=torch.float32)
    return ((key, value),)


class FakeAutoRegressiveModel:
    def __init__(self, next_token_by_position: dict[int, int], vocab_size: int = 128) -> None:
        self.next_token_by_position = next_token_by_position
        self.vocab_size = vocab_size
        self.calls = 0
        self.parameter = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        yield self.parameter

    def __call__(self, input_ids, attention_mask, past_key_values=None, use_cache=True):
        del past_key_values, use_cache
        batch, input_len = input_ids.shape
        total_len = attention_mask.shape[1]
        first_absolute_position = total_len - input_len
        logits = torch.full((batch, input_len, self.vocab_size), -1000.0, device=input_ids.device)
        for local_position in range(input_len):
            absolute_position = first_absolute_position + local_position
            predicted_position = absolute_position + 1
            token_id = self.next_token_by_position.get(predicted_position, 0)
            logits[:, local_position, token_id] = 1000.0
        self.calls += 1
        return SimpleNamespace(logits=logits, past_key_values=make_legacy_cache(total_len))


def run_target_baseline(next_tokens: dict[int, int], *, max_new_tokens: int, eos_token_id: int = 99):
    engine = BaselineEngine(
        FakeAutoRegressiveModel(next_tokens),
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
        decode_config=BaselineDecodeConfig(max_new_tokens=max_new_tokens, eos_token_id=eos_token_id),
    )
    return engine.generate("hello")


def run_speculative(
    draft_tokens: dict[int, int],
    target_tokens: dict[int, int],
    *,
    draft_length: int,
    max_new_tokens: int,
    eos_token_id: int = 99,
):
    engine = SpeculativeEngine(
        FakeAutoRegressiveModel(draft_tokens),
        FakeAutoRegressiveModel(target_tokens),
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
        decode_config=SpeculativeDecodeConfig(
            draft_length=draft_length,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        ),
    )
    return engine.generate("hello")


def assert_no_cache_length_mismatch(result) -> None:
    for step in result.steps:
        assert step.draft_cache_length == step.context_length + len(step.draft_token_ids) - 1
        assert step.target_cache_length == step.context_length + len(step.draft_token_ids)


def test_speculative_engine_all_accepts_and_adds_bonus_tokens() -> None:
    next_tokens = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6}
    engine = SpeculativeEngine(
        FakeAutoRegressiveModel(next_tokens),
        FakeAutoRegressiveModel(next_tokens),
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
        decode_config=SpeculativeDecodeConfig(draft_length=2, max_new_tokens=5),
    )

    result = engine.generate("hello")

    assert result.generated_token_ids == [1, 2, 3, 4, 5]
    assert result.generated_text == "1 2 3 4 5"
    assert result.metrics.generated_tokens == 5
    assert result.metrics.target_forward_count == 2
    assert result.metrics.draft_forward_count == 4
    assert result.metrics.target_forward_count <= result.metrics.generated_tokens
    assert result.metrics.acceptance_rate == 1.0
    assert result.metrics.accepted_tokens_per_step == [2, 2]
    assert result.steps[0].output_token_ids == [1, 2, 3]
    assert result.steps[1].output_token_ids == [4, 5, 6]
    assert result.final_state["stop_reason"] == "max_new_tokens"
    assert_no_cache_length_mismatch(result)


@pytest.mark.parametrize("draft_length", [1, 2, 4, 8])
def test_speculative_matches_target_only_greedy_for_draft_lengths(draft_length: int) -> None:
    next_tokens = {position: token for position, token in zip(range(2, 20), range(1, 19))}
    baseline = run_target_baseline(next_tokens, max_new_tokens=8)

    result = run_speculative(
        next_tokens,
        next_tokens,
        draft_length=draft_length,
        max_new_tokens=8,
    )

    assert result.generated_token_ids == baseline.generated_token_ids
    assert result.generated_text == baseline.generated_text
    assert result.metrics.target_forward_count <= baseline.metrics.target_forward_count
    assert result.metrics.acceptance_rate == 1.0
    assert_no_cache_length_mismatch(result)


def test_speculative_engine_rejects_and_appends_corrected_token() -> None:
    draft_tokens = {2: 7, 3: 8}
    target_tokens = {2: 1, 3: 2}
    engine = SpeculativeEngine(
        FakeAutoRegressiveModel(draft_tokens),
        FakeAutoRegressiveModel(target_tokens),
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
        decode_config=SpeculativeDecodeConfig(draft_length=2, max_new_tokens=1),
    )

    result = engine.generate("hello")

    assert result.generated_token_ids == [1]
    assert result.steps[0].draft_token_ids == [7]
    assert result.steps[0].target_token_ids == [1]
    assert result.steps[0].accepted_prefix_len == 0
    assert result.steps[0].reject_position == 0
    assert result.steps[0].corrected_token_id == 1
    assert result.metrics.acceptance_rate == 0.0
    assert result.final_state["stop_reason"] == "max_new_tokens"
    assert_no_cache_length_mismatch(result)


def test_speculative_first_token_reject_matches_target_only_greedy() -> None:
    draft_tokens = {position: 80 + position for position in range(2, 12)}
    target_tokens = {position: token for position, token in zip(range(2, 12), range(1, 11))}
    baseline = run_target_baseline(target_tokens, max_new_tokens=5)

    result = run_speculative(
        draft_tokens,
        target_tokens,
        draft_length=4,
        max_new_tokens=5,
    )

    assert result.generated_token_ids == baseline.generated_token_ids
    assert all(step.accepted_prefix_len == 0 for step in result.steps)
    assert all(step.reject_position == 0 for step in result.steps)
    assert result.metrics.acceptance_rate == 0.0
    assert_no_cache_length_mismatch(result)


def test_speculative_middle_reject_matches_target_only_greedy() -> None:
    target_tokens = {position: token for position, token in zip(range(2, 12), range(1, 11))}
    draft_tokens = {
        2: 1,
        3: 2,
        4: 88,
        5: 4,
        6: 5,
        7: 6,
        8: 7,
        9: 8,
        10: 9,
        11: 10,
    }
    baseline = run_target_baseline(target_tokens, max_new_tokens=6)

    result = run_speculative(
        draft_tokens,
        target_tokens,
        draft_length=4,
        max_new_tokens=6,
    )

    assert result.generated_token_ids == baseline.generated_token_ids
    assert result.steps[0].accepted_prefix_len == 2
    assert result.steps[0].reject_position == 2
    assert result.steps[0].corrected_token_id == 3
    assert result.steps[0].output_token_ids == [1, 2, 3]
    assert result.metrics.acceptance_rate > 0.0
    assert_no_cache_length_mismatch(result)


def test_speculative_engine_stops_on_eos() -> None:
    next_tokens = {2: 99, 3: 1}
    engine = SpeculativeEngine(
        FakeAutoRegressiveModel(next_tokens),
        FakeAutoRegressiveModel(next_tokens),
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
        decode_config=SpeculativeDecodeConfig(draft_length=2, max_new_tokens=8),
    )

    result = engine.generate("hello")

    assert result.generated_token_ids == [99]
    assert result.generated_text == ""
    assert result.steps[0].accepted_prefix_len == 1
    assert result.metrics.target_forward_count == 1
    assert result.final_state["stop_reason"] == "eos"
    assert_no_cache_length_mismatch(result)


def test_speculative_eos_matches_target_only_greedy() -> None:
    next_tokens = {2: 1, 3: 99, 4: 3}
    baseline = run_target_baseline(next_tokens, max_new_tokens=8)

    result = run_speculative(
        next_tokens,
        next_tokens,
        draft_length=4,
        max_new_tokens=8,
    )

    assert result.generated_token_ids == baseline.generated_token_ids
    assert result.generated_token_ids == [1, 99]
    assert result.final_state["stop_reason"] == "eos"
    assert_no_cache_length_mismatch(result)


def test_speculative_max_new_tokens_stops_at_exact_limit() -> None:
    next_tokens = {position: token for position, token in zip(range(2, 20), range(1, 19))}

    result = run_speculative(
        next_tokens,
        next_tokens,
        draft_length=8,
        max_new_tokens=3,
    )

    assert result.generated_token_ids == [1, 2, 3]
    assert result.metrics.generated_tokens == 3
    assert result.final_state["stop_reason"] == "max_new_tokens"
    assert result.final_state["remaining_new_tokens"] == 0
    assert_no_cache_length_mismatch(result)


def test_speculative_output_is_stable_for_fixed_prompt_and_config() -> None:
    next_tokens = {position: token for position, token in zip(range(2, 20), range(1, 19))}

    first = run_speculative(next_tokens, next_tokens, draft_length=4, max_new_tokens=8)
    second = run_speculative(next_tokens, next_tokens, draft_length=4, max_new_tokens=8)

    assert first.generated_token_ids == second.generated_token_ids
    assert first.generated_text == second.generated_text
    assert [step.output_token_ids for step in first.steps] == [step.output_token_ids for step in second.steps]
    assert [step.accepted_prefix_len for step in first.steps] == [
        step.accepted_prefix_len for step in second.steps
    ]


def test_sampling_speculative_matches_greedy_when_distributions_are_one_hot() -> None:
    next_tokens = {position: token for position, token in zip(range(2, 12), range(1, 11))}
    engine = SpeculativeEngine(
        FakeAutoRegressiveModel(next_tokens),
        FakeAutoRegressiveModel(next_tokens),
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
        decode_config=SpeculativeDecodeConfig(
            mode="sampling",
            draft_length=2,
            max_new_tokens=5,
            temperature=1.0,
        ),
    )

    result = engine.generate("hello")

    assert result.generated_token_ids == [1, 2, 3, 4, 5]
    assert result.metrics.acceptance_rate == 1.0
    assert all(step.mode == "sampling" for step in result.steps)
    assert all(step.acceptance_probabilities == [1.0, 1.0] for step in result.steps[:-1])
    assert_no_cache_length_mismatch(result)


def test_sampling_speculative_rejects_with_residual_correction() -> None:
    engine = SpeculativeEngine(
        FakeAutoRegressiveModel({2: 7, 3: 8}),
        FakeAutoRegressiveModel({2: 1, 3: 2}),
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
        decode_config=SpeculativeDecodeConfig(
            mode="sampling",
            draft_length=2,
            max_new_tokens=1,
            temperature=1.0,
        ),
    )

    result = engine.generate("hello")

    assert result.generated_token_ids == [1]
    assert result.steps[0].mode == "sampling"
    assert result.steps[0].accepted_prefix_len == 0
    assert result.steps[0].reject_position == 0
    assert result.steps[0].corrected_token_id == 1
    assert result.steps[0].acceptance_probabilities == [0.0]
    assert result.metrics.acceptance_rate == 0.0
    assert_no_cache_length_mismatch(result)
