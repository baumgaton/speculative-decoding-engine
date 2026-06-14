from __future__ import annotations

from types import SimpleNamespace

import torch

from spec_decode.baseline_engine import BaselineDecodeConfig, BaselineEngine
from spec_decode.config import PromptConfig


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


def test_baseline_generate_greedy_until_eos() -> None:
    model = FakeModel([3, 4, 9])
    engine = BaselineEngine(
        model,
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
        decode_config=BaselineDecodeConfig(max_new_tokens=8),
    )

    result = engine.generate("hello")

    assert result.prompt_token_ids == [1, 2]
    assert result.generated_token_ids == [3, 4, 9]
    assert result.generated_text == "3 4"
    assert result.metrics.stop_reason == "eos"
    assert result.metrics.target_forward_count == 3
    assert result.metrics.generated_tokens == 3
    assert result.metrics.ttft_s is not None
    assert len(result.metrics.forward_latencies_s) == 3


def test_baseline_generate_stops_at_max_new_tokens() -> None:
    model = FakeModel([3, 4, 5])
    engine = BaselineEngine(
        model,
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
        decode_config=BaselineDecodeConfig(max_new_tokens=2),
    )

    result = engine.generate("hello")

    assert result.generated_token_ids == [3, 4]
    assert result.metrics.stop_reason == "max_new_tokens"
    assert result.metrics.target_forward_count == 2


def test_baseline_generate_zero_new_tokens_does_not_call_model() -> None:
    model = FakeModel([3])
    engine = BaselineEngine(
        model,
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
        decode_config=BaselineDecodeConfig(max_new_tokens=0),
    )

    result = engine.generate("hello")

    assert result.generated_token_ids == []
    assert result.generated_text == ""
    assert model.calls == 0
    assert result.metrics.target_forward_count == 0
    assert result.metrics.ttft_s is None

