from __future__ import annotations

from types import SimpleNamespace

import torch

from spec_decode.config import PromptConfig
from spec_decode.target_verifier import TargetVerifier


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


class FakeTargetModel:
    def __init__(self, position_tokens: dict[int, int], vocab_size: int = 16) -> None:
        self.position_tokens = position_tokens
        self.vocab_size = vocab_size
        self.calls = 0
        self.parameter = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        yield self.parameter

    def __call__(self, input_ids, attention_mask, use_cache=True):
        del attention_mask, use_cache
        logits = torch.full(
            (input_ids.shape[0], input_ids.shape[1], self.vocab_size),
            -1000.0,
            device=input_ids.device,
        )
        for position in range(input_ids.shape[1]):
            token_id = self.position_tokens.get(position, 0)
            logits[:, position, token_id] = 1000.0
        self.calls += 1
        return SimpleNamespace(logits=logits, past_key_values=f"cache-{self.calls}")


def test_target_verifier_maps_candidate_positions() -> None:
    model = FakeTargetModel({1: 3, 2: 8, 3: 5})
    verifier = TargetVerifier(
        model,
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
        top_k=2,
    )

    result = verifier.verify("hello", [3, 4])

    assert model.calls == 1
    assert result.prompt_token_ids == [1, 2]
    assert result.verify_input_ids == [1, 2, 3, 4]
    assert result.target_token_ids == [3, 8]
    assert result.next_token_id == 5
    assert [position.logit_position for position in result.positions] == [1, 2]
    assert [position.is_match for position in result.positions] == [True, False]
    assert result.metrics.target_forward_count == 1
    assert result.metrics.draft_tokens == 2


def test_target_verifier_supports_empty_draft_tokens() -> None:
    model = FakeTargetModel({1: 7})
    verifier = TargetVerifier(
        model,
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
    )

    result = verifier.verify("hello", [])

    assert result.draft_token_ids == []
    assert result.target_token_ids == []
    assert result.next_token_id == 7
    assert result.positions == []
    assert result.metrics.verify_input_tokens == 2


def test_target_verifier_top_k_can_be_disabled() -> None:
    model = FakeTargetModel({1: 3})
    verifier = TargetVerifier(
        model,
        FakeTokenizer(),
        prompt_config=PromptConfig(use_chat_template=False),
        top_k=0,
    )

    result = verifier.verify("hello", [3])

    assert result.positions[0].top_tokens == []

