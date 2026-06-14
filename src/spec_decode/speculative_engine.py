from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from spec_decode.acceptance import GreedyAcceptanceResult, SamplingAcceptanceResult, greedy_acceptance, sampling_acceptance
from spec_decode.config import PromptConfig
from spec_decode.generation_state import GenerationState
from spec_decode.kv_cache import cache_sequence_length
from spec_decode.tokenizer_utils import encode_prompt


@dataclass(frozen=True)
class SpeculativeDecodeConfig:
    draft_length: int = 4
    max_new_tokens: int = 128
    mode: str = "greedy"
    stop_on_eos: bool = True
    eos_token_id: int | None = None
    temperature: float = 1.0
    top_p: float | None = None
    top_k: int | None = None


@dataclass(frozen=True)
class SpeculativeStepTrace:
    step_index: int
    context_length: int
    requested_draft_length: int
    draft_token_ids: list[int]
    target_token_ids: list[int]
    target_next_token_id: int
    accepted_prefix_len: int
    reject_position: int | None
    corrected_token_id: int | None
    bonus_token_id: int | None
    output_token_ids: list[int]
    accepted_tokens_per_step: int
    acceptance_rate: float
    state_generated_length_after: int
    state_stop_reason_after: str | None
    draft_forward_count: int
    target_forward_count: int
    draft_latency_s: float
    target_verify_latency_s: float
    draft_cache_length: int
    target_cache_length: int
    mode: str = "greedy"
    draft_token_probabilities: list[float] = field(default_factory=list)
    target_token_probabilities: list[float] = field(default_factory=list)
    acceptance_probabilities: list[float] = field(default_factory=list)
    random_values: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class SpeculativeMetrics:
    prompt_tokens: int
    generated_tokens: int
    total_tokens: int
    draft_forward_count: int
    target_forward_count: int
    proposed_tokens: int
    accepted_tokens: int
    accepted_tokens_per_step: list[int]
    acceptance_rate: float
    tokens_per_target_forward: float
    tokens_per_second: float
    total_latency_s: float
    draft_latency_s: float
    target_verify_latency_s: float
    peak_memory_bytes: int | None
    stop_reason: str | None


@dataclass(frozen=True)
class SpeculativeGenerationResult:
    prompt: str
    formatted_prompt: str
    prompt_token_ids: list[int]
    generated_token_ids: list[int]
    full_token_ids: list[int]
    generated_text: str
    full_text: str
    steps: list[SpeculativeStepTrace]
    final_state: dict[str, Any]
    metrics: SpeculativeMetrics

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _DraftBlock:
    token_ids: list[int]
    forward_count: int
    latency_s: float
    cache_length: int
    token_probabilities: list[float] = field(default_factory=list)
    distributions: list[torch.Tensor] = field(default_factory=list)


@dataclass(frozen=True)
class _VerifyBlock:
    target_token_ids: list[int]
    next_token_id: int
    latency_s: float
    cache_length: int
    target_token_probabilities: list[float] = field(default_factory=list)
    target_distributions: list[torch.Tensor] = field(default_factory=list)
    next_distribution: torch.Tensor | None = None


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


class SpeculativeEngine:
    def __init__(
        self,
        draft_model: Any,
        target_model: Any,
        tokenizer: Any,
        *,
        prompt_config: PromptConfig | None = None,
        decode_config: SpeculativeDecodeConfig | None = None,
    ) -> None:
        self.draft_model = draft_model
        self.target_model = target_model
        self.tokenizer = tokenizer
        self.prompt_config = prompt_config or PromptConfig()
        self.decode_config = decode_config or SpeculativeDecodeConfig()

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        draft_length: int | None = None,
    ) -> SpeculativeGenerationResult:
        decode_config = SpeculativeDecodeConfig(
            draft_length=self.decode_config.draft_length if draft_length is None else draft_length,
            max_new_tokens=self.decode_config.max_new_tokens if max_new_tokens is None else max_new_tokens,
            mode=self.decode_config.mode,
            stop_on_eos=self.decode_config.stop_on_eos,
            eos_token_id=self.decode_config.eos_token_id,
            temperature=self.decode_config.temperature,
            top_p=self.decode_config.top_p,
            top_k=self.decode_config.top_k,
        )
        if decode_config.mode not in {"greedy", "sampling"}:
            raise ValueError(f"unsupported speculative decoding mode: {decode_config.mode}")
        if decode_config.draft_length <= 0:
            raise ValueError("draft_length must be positive")
        if decode_config.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if decode_config.mode == "sampling" and decode_config.temperature <= 0:
            raise ValueError("sampling mode requires temperature > 0")
        if decode_config.top_p is not None and not (0.0 < decode_config.top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1] when provided")
        if decode_config.top_k is not None and decode_config.top_k < 0:
            raise ValueError("top_k must be non-negative when provided")

        prompt_encoding = encode_prompt(
            self.tokenizer,
            prompt,
            use_chat_template=self.prompt_config.use_chat_template,
            add_generation_prompt=self.prompt_config.add_generation_prompt,
            add_special_tokens=self.prompt_config.add_special_tokens,
            enable_thinking=self.prompt_config.enable_thinking,
            system_prompt=self.prompt_config.system_prompt,
        )
        eos_token_id = decode_config.eos_token_id
        if eos_token_id is None and decode_config.stop_on_eos:
            eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        state = GenerationState.from_prompt(
            prompt_encoding.input_ids,
            max_new_tokens=decode_config.max_new_tokens,
            eos_token_id=eos_token_id,
        )

        device = _model_device(self.target_model)
        _reset_peak_memory(device)
        _synchronize_if_needed(device)
        total_start = time.perf_counter()

        traces: list[SpeculativeStepTrace] = []
        total_draft_forward_count = 0
        total_target_forward_count = 0
        total_draft_latency = 0.0
        total_target_latency = 0.0
        proposed_tokens_total = 0
        accepted_tokens_total = 0
        accepted_tokens_per_step: list[int] = []

        while not state.is_finished:
            step_index = len(traces)
            context_token_ids = state.all_token_ids
            requested_draft_length = min(decode_config.draft_length, state.remaining_new_tokens)
            if requested_draft_length <= 0:
                break

            draft = self._draft_block(
                context_token_ids,
                requested_draft_length,
                eos_token_id=eos_token_id,
                decode_config=decode_config,
            )
            if not draft.token_ids:
                break

            verify = self._verify_block(context_token_ids, draft.token_ids, decode_config=decode_config)
            acceptance = self._acceptance(draft=draft, verify=verify, decode_config=decode_config)
            state.append_acceptance_result(acceptance)

            total_draft_forward_count += draft.forward_count
            total_target_forward_count += 1
            total_draft_latency += draft.latency_s
            total_target_latency += verify.latency_s
            proposed_tokens_total += acceptance.proposed_tokens
            accepted_tokens_total += acceptance.accepted_prefix_len
            accepted_tokens_per_step.append(acceptance.accepted_tokens_per_step)

            traces.append(
                self._trace_step(
                    step_index=step_index,
                    context_length=len(context_token_ids),
                    requested_draft_length=requested_draft_length,
                    draft=draft,
                    verify=verify,
                    acceptance=acceptance,
                    mode=decode_config.mode,
                    state=state,
                )
            )

        _synchronize_if_needed(device)
        total_latency = time.perf_counter() - total_start
        generated_token_ids = list(state.generated_token_ids)
        full_token_ids = state.all_token_ids
        generated_text = self.tokenizer.decode(generated_token_ids, skip_special_tokens=True)
        full_text = self.tokenizer.decode(full_token_ids, skip_special_tokens=True)
        generated_count = len(generated_token_ids)
        acceptance_rate = accepted_tokens_total / proposed_tokens_total if proposed_tokens_total else 0.0
        tokens_per_second = generated_count / total_latency if total_latency > 0 else 0.0
        tokens_per_target_forward = (
            generated_count / total_target_forward_count if total_target_forward_count else 0.0
        )

        return SpeculativeGenerationResult(
            prompt=prompt,
            formatted_prompt=prompt_encoding.formatted_text,
            prompt_token_ids=prompt_encoding.input_ids,
            generated_token_ids=generated_token_ids,
            full_token_ids=full_token_ids,
            generated_text=generated_text,
            full_text=full_text,
            steps=traces,
            final_state=state.to_debug_dict(),
            metrics=SpeculativeMetrics(
                prompt_tokens=len(prompt_encoding.input_ids),
                generated_tokens=generated_count,
                total_tokens=len(full_token_ids),
                draft_forward_count=total_draft_forward_count,
                target_forward_count=total_target_forward_count,
                proposed_tokens=proposed_tokens_total,
                accepted_tokens=accepted_tokens_total,
                accepted_tokens_per_step=accepted_tokens_per_step,
                acceptance_rate=acceptance_rate,
                tokens_per_target_forward=tokens_per_target_forward,
                tokens_per_second=tokens_per_second,
                total_latency_s=total_latency,
                draft_latency_s=total_draft_latency,
                target_verify_latency_s=total_target_latency,
                peak_memory_bytes=_peak_memory(device),
                stop_reason=state.stop_reason,
            ),
        )

    def _draft_block(
        self,
        context_token_ids: list[int],
        draft_length: int,
        *,
        eos_token_id: int | None,
        decode_config: SpeculativeDecodeConfig,
    ) -> _DraftBlock:
        device = _model_device(self.draft_model)
        attention_mask = torch.ones((1, len(context_token_ids)), dtype=torch.long, device=device)
        current_input_ids = torch.tensor([context_token_ids], dtype=torch.long, device=device)
        past_key_values = None
        token_ids: list[int] = []
        token_probabilities: list[float] = []
        distributions: list[torch.Tensor] = []
        forward_count = 0
        last_cache_length = 0

        _synchronize_if_needed(device)
        start = time.perf_counter()
        for index in range(draft_length):
            outputs = self.draft_model(
                input_ids=current_input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            forward_count += 1
            logits = outputs.logits[:, -1, :]
            if decode_config.mode == "sampling":
                probabilities = _logits_to_probabilities(
                    logits[0],
                    temperature=decode_config.temperature,
                    top_p=decode_config.top_p,
                    top_k=decode_config.top_k,
                )
                next_token_id = _sample_token(probabilities)
                distributions.append(probabilities.detach())
                token_probabilities.append(float(probabilities[next_token_id].detach().float().cpu().item()))
            else:
                next_token_id = int(torch.argmax(logits, dim=-1).item())
            token_ids.append(next_token_id)
            past_key_values = outputs.past_key_values
            last_cache_length = cache_sequence_length(past_key_values)

            if eos_token_id is not None and next_token_id == eos_token_id:
                break
            if index + 1 >= draft_length:
                break
            current_input_ids = torch.tensor([[next_token_id]], dtype=torch.long, device=device)
            attention_mask = torch.cat(
                [attention_mask, torch.ones((1, 1), dtype=attention_mask.dtype, device=device)],
                dim=1,
            )
        _synchronize_if_needed(device)
        return _DraftBlock(
            token_ids=token_ids,
            forward_count=forward_count,
            latency_s=time.perf_counter() - start,
            cache_length=last_cache_length,
            token_probabilities=token_probabilities,
            distributions=distributions,
        )

    def _verify_block(
        self,
        context_token_ids: list[int],
        draft_token_ids: list[int],
        *,
        decode_config: SpeculativeDecodeConfig,
    ) -> _VerifyBlock:
        device = _model_device(self.target_model)
        verify_input_ids = context_token_ids + draft_token_ids
        input_ids = torch.tensor([verify_input_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)

        _synchronize_if_needed(device)
        start = time.perf_counter()
        outputs = self.target_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        _synchronize_if_needed(device)
        latency = time.perf_counter() - start

        logits = outputs.logits[0]
        context_len = len(context_token_ids)
        target_token_ids: list[int] = []
        target_token_probabilities: list[float] = []
        target_distributions: list[torch.Tensor] = []
        for candidate_index in range(len(draft_token_ids)):
            logit_position = context_len - 1 + candidate_index
            position_logits = logits[logit_position]
            target_token_ids.append(int(torch.argmax(position_logits, dim=-1).item()))
            if decode_config.mode == "sampling":
                probabilities = _logits_to_probabilities(
                    position_logits,
                    temperature=decode_config.temperature,
                    top_p=decode_config.top_p,
                    top_k=decode_config.top_k,
                )
                draft_token_id = draft_token_ids[candidate_index]
                target_distributions.append(probabilities.detach())
                target_token_probabilities.append(
                    float(probabilities[draft_token_id].detach().float().cpu().item())
                )

        next_logit_position = context_len + len(draft_token_ids) - 1
        next_distribution: torch.Tensor | None = None
        if decode_config.mode == "sampling":
            next_distribution = _logits_to_probabilities(
                logits[next_logit_position],
                temperature=decode_config.temperature,
                top_p=decode_config.top_p,
                top_k=decode_config.top_k,
            ).detach()
            next_token_id = int(torch.argmax(logits[next_logit_position], dim=-1).item())
        else:
            next_token_id = int(torch.argmax(logits[next_logit_position], dim=-1).item())
        return _VerifyBlock(
            target_token_ids=target_token_ids,
            next_token_id=next_token_id,
            latency_s=latency,
            cache_length=cache_sequence_length(outputs.past_key_values),
            target_token_probabilities=target_token_probabilities,
            target_distributions=target_distributions,
            next_distribution=next_distribution,
        )

    def _acceptance(
        self,
        *,
        draft: _DraftBlock,
        verify: _VerifyBlock,
        decode_config: SpeculativeDecodeConfig,
    ) -> GreedyAcceptanceResult | SamplingAcceptanceResult:
        if decode_config.mode == "sampling":
            return sampling_acceptance(
                draft.token_ids,
                verify.target_token_ids,
                draft_token_probabilities=draft.token_probabilities,
                target_token_probabilities=verify.target_token_probabilities,
                draft_distributions=draft.distributions,
                target_distributions=verify.target_distributions,
                target_next_distribution=verify.next_distribution,
            )
        return greedy_acceptance(
            draft.token_ids,
            verify.target_token_ids,
            target_next_token_id=verify.next_token_id,
        )

    def _trace_step(
        self,
        *,
        step_index: int,
        context_length: int,
        requested_draft_length: int,
        draft: _DraftBlock,
        verify: _VerifyBlock,
        acceptance: GreedyAcceptanceResult | SamplingAcceptanceResult,
        mode: str,
        state: GenerationState,
    ) -> SpeculativeStepTrace:
        return SpeculativeStepTrace(
            step_index=step_index,
            context_length=context_length,
            requested_draft_length=requested_draft_length,
            draft_token_ids=list(draft.token_ids),
            target_token_ids=list(verify.target_token_ids),
            target_next_token_id=verify.next_token_id,
            accepted_prefix_len=acceptance.accepted_prefix_len,
            reject_position=acceptance.reject_position,
            corrected_token_id=acceptance.corrected_token_id,
            bonus_token_id=acceptance.bonus_token_id,
            output_token_ids=acceptance.output_token_ids,
            accepted_tokens_per_step=acceptance.accepted_tokens_per_step,
            acceptance_rate=acceptance.acceptance_rate,
            state_generated_length_after=state.generated_length,
            state_stop_reason_after=state.stop_reason,
            draft_forward_count=draft.forward_count,
            target_forward_count=1,
            draft_latency_s=draft.latency_s,
            target_verify_latency_s=verify.latency_s,
            draft_cache_length=draft.cache_length,
            target_cache_length=verify.cache_length,
            mode=mode,
            draft_token_probabilities=list(getattr(acceptance, "draft_token_probabilities", [])),
            target_token_probabilities=list(getattr(acceptance, "target_token_probabilities", [])),
            acceptance_probabilities=list(getattr(acceptance, "acceptance_probabilities", [])),
            random_values=list(getattr(acceptance, "random_values", [])),
        )


def _logits_to_probabilities(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float | None,
    top_k: int | None,
) -> torch.Tensor:
    if temperature <= 0:
        probabilities = torch.zeros_like(logits, dtype=torch.float32)
        probabilities[int(torch.argmax(logits, dim=-1).item())] = 1.0
        return probabilities

    filtered = logits.detach().float() / temperature
    if top_k is not None and top_k > 0:
        keep = min(top_k, filtered.shape[-1])
        values, _ = torch.topk(filtered, k=keep)
        threshold = values[-1]
        filtered = torch.where(
            filtered < threshold,
            torch.full_like(filtered, -float("inf")),
            filtered,
        )

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        scatter_remove = torch.zeros_like(remove, dtype=torch.bool)
        scatter_remove.scatter_(0, sorted_indices, remove)
        filtered = filtered.masked_fill(scatter_remove, -float("inf"))

    probabilities = torch.softmax(filtered, dim=-1)
    if not torch.isfinite(probabilities).all() or float(probabilities.sum().detach().cpu().item()) <= 0.0:
        fallback = torch.zeros_like(logits, dtype=torch.float32)
        fallback[int(torch.argmax(logits, dim=-1).item())] = 1.0
        return fallback
    return probabilities


def _sample_token(probabilities: torch.Tensor) -> int:
    normalized = probabilities / probabilities.sum()
    return int(torch.multinomial(normalized, num_samples=1).item())
