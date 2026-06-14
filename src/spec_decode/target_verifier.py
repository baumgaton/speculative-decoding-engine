from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import torch

from spec_decode.config import PromptConfig
from spec_decode.tokenizer_utils import encode_prompt


@dataclass(frozen=True)
class TopLogit:
    token_id: int
    token_text: str
    logit: float


@dataclass(frozen=True)
class VerifyPosition:
    candidate_index: int
    logit_position: int
    draft_token_id: int
    draft_token_text: str
    target_token_id: int
    target_token_text: str
    is_match: bool
    draft_token_logit: float
    target_token_logit: float
    top_tokens: list[TopLogit]


@dataclass(frozen=True)
class VerifyMetrics:
    prompt_tokens: int
    draft_tokens: int
    verify_input_tokens: int
    target_forward_count: int
    verify_latency_s: float
    peak_memory_bytes: int | None


@dataclass(frozen=True)
class TargetVerifyResult:
    prompt: str
    formatted_prompt: str
    prompt_token_ids: list[int]
    draft_token_ids: list[int]
    verify_input_ids: list[int]
    draft_text: str
    target_token_ids: list[int]
    target_text: str
    next_token_id: int
    next_token_text: str
    positions: list[VerifyPosition]
    metrics: VerifyMetrics

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _synchronize_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _model_device(model: Any) -> torch.device:
    try:
        parameter = next(model.parameters())
    except StopIteration:
        return torch.device("cpu")
    return parameter.device


def _reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_memory(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    return int(torch.cuda.max_memory_allocated(device))


class TargetVerifier:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        prompt_config: PromptConfig | None = None,
        top_k: int = 5,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.prompt_config = prompt_config or PromptConfig()
        self.top_k = top_k

    @torch.inference_mode()
    def verify(
        self,
        prompt: str,
        draft_token_ids: list[int],
        *,
        top_k: int | None = None,
    ) -> TargetVerifyResult:
        if any(token_id < 0 for token_id in draft_token_ids):
            raise ValueError("draft_token_ids must be non-negative")

        prompt_encoding = encode_prompt(
            self.tokenizer,
            prompt,
            use_chat_template=self.prompt_config.use_chat_template,
            add_generation_prompt=self.prompt_config.add_generation_prompt,
            add_special_tokens=self.prompt_config.add_special_tokens,
            enable_thinking=self.prompt_config.enable_thinking,
            system_prompt=self.prompt_config.system_prompt,
        )
        if not prompt_encoding.input_ids:
            raise ValueError("prompt encoding must contain at least one token")

        device = _model_device(self.model)
        verify_input_ids = prompt_encoding.input_ids + list(draft_token_ids)
        input_ids = torch.tensor([verify_input_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)

        _reset_peak_memory(device)
        _synchronize_if_needed(device)
        forward_start = time.perf_counter()
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        _synchronize_if_needed(device)
        verify_latency = time.perf_counter() - forward_start

        logits = outputs.logits[0]
        prompt_len = len(prompt_encoding.input_ids)
        resolved_top_k = self.top_k if top_k is None else top_k
        positions: list[VerifyPosition] = []
        target_token_ids: list[int] = []

        for candidate_index, draft_token_id in enumerate(draft_token_ids):
            logit_position = prompt_len - 1 + candidate_index
            position_logits = logits[logit_position]
            target_token_id = int(torch.argmax(position_logits, dim=-1).item())
            target_token_ids.append(target_token_id)
            top_tokens = self._top_tokens(position_logits, resolved_top_k)
            positions.append(
                VerifyPosition(
                    candidate_index=candidate_index,
                    logit_position=logit_position,
                    draft_token_id=draft_token_id,
                    draft_token_text=self.tokenizer.decode([draft_token_id], skip_special_tokens=False),
                    target_token_id=target_token_id,
                    target_token_text=self.tokenizer.decode([target_token_id], skip_special_tokens=False),
                    is_match=draft_token_id == target_token_id,
                    draft_token_logit=float(position_logits[draft_token_id].detach().float().item()),
                    target_token_logit=float(position_logits[target_token_id].detach().float().item()),
                    top_tokens=top_tokens,
                )
            )

        next_logit_position = prompt_len + len(draft_token_ids) - 1
        next_token_id = int(torch.argmax(logits[next_logit_position], dim=-1).item())

        return TargetVerifyResult(
            prompt=prompt,
            formatted_prompt=prompt_encoding.formatted_text,
            prompt_token_ids=prompt_encoding.input_ids,
            draft_token_ids=list(draft_token_ids),
            verify_input_ids=verify_input_ids,
            draft_text=self.tokenizer.decode(draft_token_ids, skip_special_tokens=True),
            target_token_ids=target_token_ids,
            target_text=self.tokenizer.decode(target_token_ids, skip_special_tokens=True),
            next_token_id=next_token_id,
            next_token_text=self.tokenizer.decode([next_token_id], skip_special_tokens=False),
            positions=positions,
            metrics=VerifyMetrics(
                prompt_tokens=prompt_len,
                draft_tokens=len(draft_token_ids),
                verify_input_tokens=len(verify_input_ids),
                target_forward_count=1,
                verify_latency_s=verify_latency,
                peak_memory_bytes=_peak_memory(device),
            ),
        )

    def _top_tokens(self, position_logits: torch.Tensor, top_k: int) -> list[TopLogit]:
        if top_k <= 0:
            return []
        count = min(top_k, position_logits.shape[-1])
        values, indices = torch.topk(position_logits, k=count)
        return [
            TopLogit(
                token_id=int(token_id.item()),
                token_text=self.tokenizer.decode([int(token_id.item())], skip_special_tokens=False),
                logit=float(logit.detach().float().item()),
            )
            for logit, token_id in zip(values, indices)
        ]

