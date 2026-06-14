from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spec_decode.kv_cache import (
    cache_info,
    cache_layer_count,
    cache_sequence_length,
    rebuild_kv_cache,
    rollback_draft_cache,
    rollback_target_cache_after_reject,
    truncate_cache,
    validate_cache_lengths,
)


def make_legacy_cache(seq_len: int, *, layers: int = 2, heads: int = 2, dim: int = 3):
    cache = []
    for layer_idx in range(layers):
        base = layer_idx * 10_000
        key = torch.arange(base, base + heads * seq_len * dim, dtype=torch.float32).reshape(1, heads, seq_len, dim)
        value = key + 1_000
        cache.append((key, value))
    return tuple(cache)


class FakeCacheModel:
    def __init__(self) -> None:
        self.parameter = torch.nn.Parameter(torch.zeros(1))
        self.calls = 0

    def parameters(self):
        yield self.parameter

    def __call__(self, input_ids, attention_mask, use_cache=True):
        del attention_mask, use_cache
        self.calls += 1
        return SimpleNamespace(past_key_values=make_legacy_cache(input_ids.shape[1], layers=1))


def test_cache_sequence_length_and_info_for_legacy_cache() -> None:
    cache = make_legacy_cache(5, layers=3)

    assert cache_sequence_length(cache) == 5
    assert cache_layer_count(cache) == 3
    info = cache_info(cache)
    assert info.sequence_length == 5
    assert info.layer_count == 3


def test_truncate_legacy_cache_returns_shorter_copy() -> None:
    cache = make_legacy_cache(6, layers=2)

    truncated = truncate_cache(cache, 4)

    assert cache_sequence_length(truncated) == 4
    assert cache_sequence_length(cache) == 6
    assert truncated[0][0].shape[-2] == 4
    assert torch.equal(truncated[0][0], cache[0][0][..., :4, :])


def test_truncate_to_longer_length_is_noop_for_legacy_cache() -> None:
    cache = make_legacy_cache(3)

    truncated = truncate_cache(cache, 8)

    assert cache_sequence_length(truncated) == 3


def test_rollback_draft_cache_to_prompt_plus_accepted_prefix() -> None:
    cache = make_legacy_cache(9)

    rolled = rollback_draft_cache(cache, prompt_length=5, accepted_prefix_len=2)

    assert cache_sequence_length(rolled) == 7


def test_reject_rolls_target_cache_back_to_accepted_prefix() -> None:
    verify_cache = make_legacy_cache(9)

    rolled = rollback_target_cache_after_reject(verify_cache, prompt_length=5, accepted_prefix_len=1)

    assert cache_sequence_length(rolled) == 6


def test_validate_cache_lengths_passes_for_matching_lengths() -> None:
    cache = make_legacy_cache(4)

    validation = validate_cache_lengths(cache, token_length=4, attention_mask_length=4)

    assert validation.is_valid is True
    assert validation.cache_length == 4


def test_validate_cache_lengths_raises_for_mismatched_token_length() -> None:
    cache = make_legacy_cache(4)

    with pytest.raises(ValueError, match="length mismatch"):
        validate_cache_lengths(cache, token_length=5)


def test_validate_cache_lengths_raises_for_mismatched_attention_mask() -> None:
    cache = make_legacy_cache(4)

    with pytest.raises(ValueError, match="attention mask mismatch"):
        validate_cache_lengths(cache, token_length=4, attention_mask_length=3)


def test_rebuild_kv_cache_with_fake_model() -> None:
    model = FakeCacheModel()

    result = rebuild_kv_cache(model, [10, 11, 12])

    assert model.calls == 1
    assert result.token_ids == [10, 11, 12]
    assert result.attention_mask == [1, 1, 1]
    assert result.cache_length == 3
    assert cache_sequence_length(result.past_key_values) == 3


def test_rebuild_kv_cache_empty_tokens_returns_empty_cache() -> None:
    model = FakeCacheModel()

    result = rebuild_kv_cache(model, [])

    assert model.calls == 0
    assert result.past_key_values is None
    assert result.cache_length == 0


def test_full_accept_target_cache_keeps_verified_tokens() -> None:
    prompt = [10, 11, 12]
    accepted = [1, 2, 3]
    target_verify_cache = make_legacy_cache(len(prompt) + len(accepted))

    validation = validate_cache_lengths(
        target_verify_cache,
        token_length=len(prompt) + len(accepted),
        attention_mask_length=len(prompt) + len(accepted),
    )

    assert validation.cache_length == 6


def test_reject_then_corrected_token_cache_can_be_rebuilt() -> None:
    model = FakeCacheModel()
    prompt = [10, 11, 12]
    accepted = [1]
    corrected = [8]
    draft_verify_cache = make_legacy_cache(len(prompt) + 4)

    rolled_draft_cache = rollback_draft_cache(
        draft_verify_cache,
        prompt_length=len(prompt),
        accepted_prefix_len=len(accepted),
    )
    rebuilt_target_cache = rebuild_kv_cache(model, prompt + accepted + corrected)

    assert cache_sequence_length(rolled_draft_cache) == 4
    assert rebuilt_target_cache.cache_length == 5
    validate_cache_lengths(
        rebuilt_target_cache.past_key_values,
        token_length=len(prompt) + len(accepted) + len(corrected),
        attention_mask_length=len(prompt) + len(accepted) + len(corrected),
    )

