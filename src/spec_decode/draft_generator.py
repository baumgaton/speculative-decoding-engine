from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import torch

from spec_decode.config import PromptConfig
from spec_decode.tokenizer_utils import encode_prompt


@dataclass(frozen=True)
class DraftDecodeConfig:
    draft_length: int = 4
    mode: str = "greedy"
    stop_on_eos: bool = True
    eos_token_id: int | None = None
    temperature: float = 0.0
    top_p: float | None = None
    top_k: int | None = None


@dataclass(frozen=True)
class DraftStep:
    step_index: int
    token_id: int
    token_text: str
    position_id: int
    attention_mask_length: int
    forward_latency_s: float


@dataclass(frozen=True)
class DraftMetrics:
    prompt_tokens: int
    candidate_tokens: int
    total_tokens: int
    draft_forward_count: int
    prefill_latency_s: float
    decode_step_latencies_s: list[float]
    forward_latencies_s: list[float]
    ttft_s: float | None
    tpot_s: float | None
    tokens_per_second: float
    total_latency_s: float
    peak_memory_bytes: int | None
    stop_reason: str


@dataclass(frozen=True)
class DraftGenerationResult:
    prompt: str
    formatted_prompt: str
    prompt_token_ids: list[int]
    candidate_token_ids: list[int]
    full_token_ids: list[int]
    candidate_text: str
    full_text: str
    steps: list[DraftStep]
    metrics: DraftMetrics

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


class DraftGenerator:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        prompt_config: PromptConfig | None = None,
        decode_config: DraftDecodeConfig | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.prompt_config = prompt_config or PromptConfig()
        self.decode_config = decode_config or DraftDecodeConfig()

    @torch.inference_mode()
    def generate_candidates(
        self,
        prompt: str,
        *,
        draft_length: int | None = None,
        stop_on_eos: bool | None = None,
        eos_token_id: int | None = None,
    ) -> DraftGenerationResult:
        decode_config = DraftDecodeConfig(
            draft_length=self.decode_config.draft_length if draft_length is None else draft_length,
            mode=self.decode_config.mode,
            stop_on_eos=self.decode_config.stop_on_eos if stop_on_eos is None else stop_on_eos,
            eos_token_id=self.decode_config.eos_token_id if eos_token_id is None else eos_token_id,
            temperature=self.decode_config.temperature,
            top_p=self.decode_config.top_p,
            top_k=self.decode_config.top_k,
        )
        if decode_config.draft_length < 0:
            raise ValueError("draft_length must be non-negative")
        if decode_config.mode != "greedy":
            raise NotImplementedError("only greedy draft generation is implemented")

        prompt_encoding = encode_prompt(
            self.tokenizer,
            prompt,
            use_chat_template=self.prompt_config.use_chat_template,
            add_generation_prompt=self.prompt_config.add_generation_prompt,
            add_special_tokens=self.prompt_config.add_special_tokens,
            enable_thinking=self.prompt_config.enable_thinking,
            system_prompt=self.prompt_config.system_prompt,
        )
        device = _model_device(self.model)
        input_ids = torch.tensor([prompt_encoding.input_ids], dtype=torch.long, device=device)
        attention_mask = torch.tensor([prompt_encoding.attention_mask], dtype=torch.long, device=device)
        resolved_eos = decode_config.eos_token_id
        if resolved_eos is None:
            resolved_eos = getattr(self.tokenizer, "eos_token_id", None)

        candidate_token_ids: list[int] = []
        forward_latencies: list[float] = []
        steps: list[DraftStep] = []
        past_key_values = None
        stop_reason = "draft_length"

        _reset_peak_memory(device)
        _synchronize_if_needed(device)
        total_start = time.perf_counter()

        if decode_config.draft_length == 0:
            _synchronize_if_needed(device)
            total_latency = time.perf_counter() - total_start
            prompt_text = self.tokenizer.decode(prompt_encoding.input_ids, skip_special_tokens=False)
            return DraftGenerationResult(
                prompt=prompt,
                formatted_prompt=prompt_encoding.formatted_text,
                prompt_token_ids=prompt_encoding.input_ids,
                candidate_token_ids=[],
                full_token_ids=prompt_encoding.input_ids,
                candidate_text="",
                full_text=prompt_text,
                steps=[],
                metrics=DraftMetrics(
                    prompt_tokens=len(prompt_encoding.input_ids),
                    candidate_tokens=0,
                    total_tokens=len(prompt_encoding.input_ids),
                    draft_forward_count=0,
                    prefill_latency_s=0.0,
                    decode_step_latencies_s=[],
                    forward_latencies_s=[],
                    ttft_s=None,
                    tpot_s=None,
                    tokens_per_second=0.0,
                    total_latency_s=total_latency,
                    peak_memory_bytes=_peak_memory(device),
                    stop_reason="draft_length",
                ),
            )

        current_input_ids = input_ids
        for step_index in range(decode_config.draft_length):
            _synchronize_if_needed(device)
            forward_start = time.perf_counter()
            outputs = self.model(
                input_ids=current_input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            _synchronize_if_needed(device)
            forward_latency = time.perf_counter() - forward_start
            forward_latencies.append(forward_latency)

            logits = outputs.logits[:, -1, :]
            next_token_id = int(torch.argmax(logits, dim=-1).item())
            token_text = self.tokenizer.decode([next_token_id], skip_special_tokens=False)
            position_id = len(prompt_encoding.input_ids) + len(candidate_token_ids)
            candidate_token_ids.append(next_token_id)
            past_key_values = outputs.past_key_values
            steps.append(
                DraftStep(
                    step_index=step_index,
                    token_id=next_token_id,
                    token_text=token_text,
                    position_id=position_id,
                    attention_mask_length=attention_mask.shape[1],
                    forward_latency_s=forward_latency,
                )
            )

            if decode_config.stop_on_eos and resolved_eos is not None and next_token_id == resolved_eos:
                stop_reason = "eos"
                break

            if step_index + 1 >= decode_config.draft_length:
                break

            current_input_ids = torch.tensor([[next_token_id]], dtype=torch.long, device=device)
            next_mask = torch.ones((attention_mask.shape[0], 1), dtype=attention_mask.dtype, device=device)
            attention_mask = torch.cat([attention_mask, next_mask], dim=1)

        _synchronize_if_needed(device)
        total_latency = time.perf_counter() - total_start

        full_token_ids = prompt_encoding.input_ids + candidate_token_ids
        candidate_text = self.tokenizer.decode(candidate_token_ids, skip_special_tokens=True)
        full_text = self.tokenizer.decode(full_token_ids, skip_special_tokens=True)
        candidate_count = len(candidate_token_ids)
        prefill_latency = forward_latencies[0] if forward_latencies else 0.0
        decode_step_latencies = forward_latencies[1:]
        ttft = prefill_latency if candidate_count > 0 else None
        tpot = (sum(decode_step_latencies) / len(decode_step_latencies)) if decode_step_latencies else None
        tokens_per_second = candidate_count / total_latency if total_latency > 0 else 0.0

        metrics = DraftMetrics(
            prompt_tokens=len(prompt_encoding.input_ids),
            candidate_tokens=candidate_count,
            total_tokens=len(full_token_ids),
            draft_forward_count=len(forward_latencies),
            prefill_latency_s=prefill_latency,
            decode_step_latencies_s=decode_step_latencies,
            forward_latencies_s=forward_latencies,
            ttft_s=ttft,
            tpot_s=tpot,
            tokens_per_second=tokens_per_second,
            total_latency_s=total_latency,
            peak_memory_bytes=_peak_memory(device),
            stop_reason=stop_reason,
        )
        return DraftGenerationResult(
            prompt=prompt,
            formatted_prompt=prompt_encoding.formatted_text,
            prompt_token_ids=prompt_encoding.input_ids,
            candidate_token_ids=candidate_token_ids,
            full_token_ids=full_token_ids,
            candidate_text=candidate_text,
            full_text=full_text,
            steps=steps,
            metrics=metrics,
        )

