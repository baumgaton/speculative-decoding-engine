from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch


@dataclass(frozen=True)
class KVCacheInfo:
    cache_type: str
    sequence_length: int
    layer_count: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KVCacheValidation:
    cache_length: int
    token_length: int
    attention_mask_length: int | None
    is_valid: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KVCacheRebuildResult:
    past_key_values: Any
    token_ids: list[int]
    attention_mask: list[int]
    cache_length: int
    rebuild_latency_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_ids": self.token_ids,
            "attention_mask": self.attention_mask,
            "cache_length": self.cache_length,
            "rebuild_latency_s": self.rebuild_latency_s,
        }


def cache_sequence_length(past_key_values: Any) -> int:
    if past_key_values is None:
        return 0

    if hasattr(past_key_values, "get_seq_length"):
        return int(past_key_values.get_seq_length())

    first_layer = _first_legacy_layer(past_key_values)
    if first_layer is None:
        return 0
    key = first_layer[0]
    if not torch.is_tensor(key):
        raise TypeError(f"unsupported key cache tensor type: {type(key)!r}")
    if key.ndim < 2:
        raise ValueError(f"expected key cache tensor with at least 2 dims, got shape={tuple(key.shape)}")
    return int(key.shape[-2])


def cache_layer_count(past_key_values: Any) -> int | None:
    if past_key_values is None:
        return 0
    if isinstance(past_key_values, (tuple, list)):
        return len(past_key_values)
    if hasattr(past_key_values, "layers"):
        try:
            return len(past_key_values.layers)
        except TypeError:
            return None
    return None


def cache_info(past_key_values: Any) -> KVCacheInfo:
    return KVCacheInfo(
        cache_type=type(past_key_values).__name__ if past_key_values is not None else "None",
        sequence_length=cache_sequence_length(past_key_values),
        layer_count=cache_layer_count(past_key_values),
    )


def truncate_cache(past_key_values: Any, max_length: int, *, in_place: bool = False) -> Any:
    if max_length < 0:
        raise ValueError("max_length must be non-negative")
    if past_key_values is None:
        return None

    if hasattr(past_key_values, "crop"):
        cache = past_key_values if in_place else copy.deepcopy(past_key_values)
        cache.crop(max_length)
        return cache

    if isinstance(past_key_values, tuple):
        return tuple(_truncate_legacy_layer(layer, max_length) for layer in past_key_values)
    if isinstance(past_key_values, list):
        return [_truncate_legacy_layer(layer, max_length) for layer in past_key_values]

    raise TypeError(f"unsupported past_key_values type for truncation: {type(past_key_values)!r}")


def rollback_cache_to_length(past_key_values: Any, target_length: int, *, in_place: bool = False) -> Any:
    return truncate_cache(past_key_values, target_length, in_place=in_place)


def rollback_draft_cache(
    past_key_values: Any,
    *,
    prompt_length: int,
    accepted_prefix_len: int,
    in_place: bool = False,
) -> Any:
    if prompt_length < 0:
        raise ValueError("prompt_length must be non-negative")
    if accepted_prefix_len < 0:
        raise ValueError("accepted_prefix_len must be non-negative")
    return rollback_cache_to_length(
        past_key_values,
        prompt_length + accepted_prefix_len,
        in_place=in_place,
    )


def rollback_target_cache_after_reject(
    past_key_values: Any,
    *,
    prompt_length: int,
    accepted_prefix_len: int,
    in_place: bool = False,
) -> Any:
    return rollback_draft_cache(
        past_key_values,
        prompt_length=prompt_length,
        accepted_prefix_len=accepted_prefix_len,
        in_place=in_place,
    )


def validate_cache_lengths(
    past_key_values: Any,
    *,
    token_length: int,
    attention_mask_length: int | None = None,
    name: str = "cache",
) -> KVCacheValidation:
    if token_length < 0:
        raise ValueError("token_length must be non-negative")
    if attention_mask_length is not None and attention_mask_length < 0:
        raise ValueError("attention_mask_length must be non-negative")

    cache_length = cache_sequence_length(past_key_values)
    if cache_length != token_length:
        raise ValueError(f"{name} length mismatch: cache_length={cache_length}, token_length={token_length}")
    if attention_mask_length is not None and attention_mask_length != token_length:
        raise ValueError(
            f"{name} attention mask mismatch: attention_mask_length={attention_mask_length}, token_length={token_length}"
        )

    return KVCacheValidation(
        cache_length=cache_length,
        token_length=token_length,
        attention_mask_length=attention_mask_length,
        is_valid=True,
    )


@torch.inference_mode()
def rebuild_kv_cache(
    model: Any,
    token_ids: Sequence[int],
    *,
    device: torch.device | str | None = None,
) -> KVCacheRebuildResult:
    tokens = list(token_ids)
    _validate_token_ids(tokens, "token_ids")

    if not tokens:
        return KVCacheRebuildResult(
            past_key_values=None,
            token_ids=[],
            attention_mask=[],
            cache_length=0,
            rebuild_latency_s=0.0,
        )

    resolved_device = torch.device(device) if device is not None else _model_device(model)
    input_ids = torch.tensor([tokens], dtype=torch.long, device=resolved_device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=resolved_device)

    _synchronize_if_needed(resolved_device)
    start = time.perf_counter()
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    _synchronize_if_needed(resolved_device)
    latency = time.perf_counter() - start

    past_key_values = outputs.past_key_values
    cache_length = cache_sequence_length(past_key_values)
    validate_cache_lengths(
        past_key_values,
        token_length=len(tokens),
        attention_mask_length=len(tokens),
        name="rebuilt cache",
    )
    return KVCacheRebuildResult(
        past_key_values=past_key_values,
        token_ids=tokens,
        attention_mask=[1] * len(tokens),
        cache_length=cache_length,
        rebuild_latency_s=latency,
    )


def _first_legacy_layer(past_key_values: Any) -> Any | None:
    if not isinstance(past_key_values, (tuple, list)) or not past_key_values:
        return None
    first_layer = past_key_values[0]
    if not isinstance(first_layer, (tuple, list)) or len(first_layer) < 2:
        raise TypeError("legacy cache layers must be tuples/lists containing key and value tensors")
    return first_layer


def _truncate_legacy_layer(layer: Any, max_length: int) -> Any:
    if not isinstance(layer, (tuple, list)) or len(layer) < 2:
        raise TypeError("legacy cache layers must be tuples/lists containing key and value tensors")

    truncated_items = []
    for item in layer:
        if torch.is_tensor(item):
            truncated_items.append(_truncate_tensor_sequence(item, max_length))
        else:
            truncated_items.append(item)
    return tuple(truncated_items) if isinstance(layer, tuple) else truncated_items


def _truncate_tensor_sequence(tensor: torch.Tensor, max_length: int) -> torch.Tensor:
    if tensor.ndim < 2:
        return tensor
    if tensor.shape[-2] <= max_length:
        return tensor
    slices = [slice(None)] * tensor.ndim
    slices[-2] = slice(0, max_length)
    return tensor[tuple(slices)].contiguous()


def _model_device(model: Any) -> torch.device:
    try:
        parameter = next(model.parameters())
    except StopIteration:
        return torch.device("cpu")
    return parameter.device


def _synchronize_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _validate_token_ids(token_ids: Sequence[int], name: str) -> None:
    if any(not isinstance(token_id, int) for token_id in token_ids):
        raise TypeError(f"{name} must contain int token ids")
    if any(token_id < 0 for token_id in token_ids):
        raise ValueError(f"{name} must contain non-negative token ids")

