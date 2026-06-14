from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spec_decode.config import PromptConfig
from spec_decode.draft_generator import DraftDecodeConfig, DraftGenerator


class FakeTokenizer:
    eos_token_id = 9
    pad_token_id = 0
    chat_template = None

    def __call__(self, text, add_special_tokens=False, return_attention_mask=True):
        del add_special_tokens, return_attention_mask
        input_ids = [1, 2] if text else [1]
        return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}

    def decode(self, token_ids, skip_special_tokens=True):
        tokens = list(token_ids)
        if skip_special_tokens:
            tokens = [token for token in tokens if token != self.eos_token_id]
        return " ".join(str(token) for token in tokens)


class FakeModel:
    def __init__(self, next_tokens: list[int], vocab_size: int = 16) -> None:
        self.next_tokens = next_tokens
        self.vocab_size = vocab_size
        self.calls = 0
        self.parameter = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        yield self.parameter

    def __call__(self, input_ids, attention_mask, past_key_values=None, use_cache=True):
        del attention_mask, past_key_values, use_cache
        token = self.next_tokens[min(self.calls, len(self.next_tokens) - 1)]
        logits = torch.full(
            (input_ids.shape[0], input_ids.shape[1], self.vocab_size),
            -1000.0,
            device=input_ids.device,
        )
        logits[:, -1, token] = 1000.0
        self.calls += 1
        return SimpleNamespace(logits=logits, past_key_values=f"cache-{self.calls}")


def test_draft_generator_returns_requested_candidates() -> None:
    generator = DraftGenerator(
        FakeModel([3, 4, 5, 6]),
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
        decode_config=DraftDecodeConfig(draft_length=4),
    )

    result = generator.generate_candidates("hello")

    assert result.prompt_token_ids == [1, 2]
    assert result.candidate_token_ids == [3, 4, 5, 6]
    assert result.candidate_text == "3 4 5 6"
    assert result.metrics.candidate_tokens == 4
    assert result.metrics.draft_forward_count == 4
    assert result.metrics.stop_reason == "draft_length"
    assert [step.position_id for step in result.steps] == [2, 3, 4, 5]
    assert [step.attention_mask_length for step in result.steps] == [2, 3, 4, 5]


def test_draft_generator_stops_on_eos() -> None:
    generator = DraftGenerator(
        FakeModel([3, 9, 5]),
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
        decode_config=DraftDecodeConfig(draft_length=8),
    )

    result = generator.generate_candidates("hello")

    assert result.candidate_token_ids == [3, 9]
    assert result.candidate_text == "3"
    assert result.metrics.stop_reason == "eos"
    assert result.metrics.draft_forward_count == 2


def test_draft_generator_zero_length_does_not_call_model() -> None:
    model = FakeModel([3])
    generator = DraftGenerator(
        model,
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
        decode_config=DraftDecodeConfig(draft_length=0),
    )

    result = generator.generate_candidates("hello")

    assert result.candidate_token_ids == []
    assert result.steps == []
    assert model.calls == 0
    assert result.metrics.draft_forward_count == 0


def test_draft_generator_rejects_non_greedy_mode() -> None:
    generator = DraftGenerator(
        FakeModel([3]),
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
        decode_config=DraftDecodeConfig(draft_length=1, mode="sampling"),
    )

    with pytest.raises(NotImplementedError):
        generator.generate_candidates("hello")

