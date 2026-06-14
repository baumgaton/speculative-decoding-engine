from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence


STOP_NOT_FINISHED = None
STOP_EOS = "eos"
STOP_MAX_NEW_TOKENS = "max_new_tokens"


@dataclass(frozen=True)
class GenerationStep:
    step_index: int
    source: str
    token_id: int
    position_id: int
    generated_length: int
    current_length: int
    is_eos: bool


@dataclass(frozen=True)
class GenerationAppendResult:
    source: str
    requested_token_ids: list[int]
    appended_token_ids: list[int]
    truncated_token_ids: list[int]
    stop_reason: str | None
    is_finished: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GenerationSnapshot:
    prompt_token_ids: list[int]
    generated_token_ids: list[int]
    all_token_ids: list[int]
    prompt_length: int
    generated_length: int
    current_length: int
    remaining_new_tokens: int
    position_ids: list[int]
    attention_mask: list[int]
    eos_token_id: int | None
    max_new_tokens: int
    stop_reason: str | None
    is_finished: bool
    steps: list[GenerationStep]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GenerationState:
    prompt_token_ids: list[int]
    max_new_tokens: int
    eos_token_id: int | None = None
    generated_token_ids: list[int] = field(default_factory=list)
    stop_reason: str | None = STOP_NOT_FINISHED
    steps: list[GenerationStep] = field(default_factory=list)

    def __post_init__(self) -> None:
        _validate_token_ids(self.prompt_token_ids, "prompt_token_ids")
        _validate_token_ids(self.generated_token_ids, "generated_token_ids")
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if self.eos_token_id is not None and self.eos_token_id < 0:
            raise ValueError("eos_token_id must be non-negative")
        if len(self.generated_token_ids) > self.max_new_tokens:
            raise ValueError("generated_token_ids length exceeds max_new_tokens")
        if self.stop_reason not in {STOP_NOT_FINISHED, STOP_EOS, STOP_MAX_NEW_TOKENS}:
            raise ValueError(f"unsupported stop_reason: {self.stop_reason}")

        if self.stop_reason is STOP_NOT_FINISHED:
            if self.generated_token_ids and self.eos_token_id in self.generated_token_ids:
                self.stop_reason = STOP_EOS
            elif len(self.generated_token_ids) >= self.max_new_tokens:
                self.stop_reason = STOP_MAX_NEW_TOKENS

    @classmethod
    def from_prompt(
        cls,
        prompt_token_ids: Sequence[int],
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> GenerationState:
        return cls(
            prompt_token_ids=list(prompt_token_ids),
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        )

    @property
    def prompt_length(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def generated_length(self) -> int:
        return len(self.generated_token_ids)

    @property
    def current_length(self) -> int:
        return self.prompt_length + self.generated_length

    @property
    def remaining_new_tokens(self) -> int:
        return max(self.max_new_tokens - self.generated_length, 0)

    @property
    def is_finished(self) -> bool:
        return self.stop_reason is not STOP_NOT_FINISHED

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.generated_token_ids

    @property
    def position_ids(self) -> list[int]:
        return list(range(self.current_length))

    @property
    def attention_mask(self) -> list[int]:
        return [1] * self.current_length

    def append_accepted_tokens(self, token_ids: Sequence[int]) -> GenerationAppendResult:
        return self.append_tokens(token_ids, source="accepted")

    def append_corrected_token(self, token_id: int) -> GenerationAppendResult:
        return self.append_tokens([token_id], source="corrected")

    def append_target_bonus_token(self, token_id: int) -> GenerationAppendResult:
        return self.append_tokens([token_id], source="bonus")

    def append_acceptance_result(self, acceptance: Any) -> list[GenerationAppendResult]:
        results: list[GenerationAppendResult] = []
        accepted = list(getattr(acceptance, "accepted_token_ids", []))
        corrected_token_id = getattr(acceptance, "corrected_token_id", None)
        bonus_token_id = getattr(acceptance, "bonus_token_id", None)

        if accepted:
            results.append(self.append_accepted_tokens(accepted))
        if not self.is_finished and corrected_token_id is not None:
            results.append(self.append_corrected_token(corrected_token_id))
        if not self.is_finished and corrected_token_id is None and bonus_token_id is not None:
            results.append(self.append_target_bonus_token(bonus_token_id))
        return results

    def append_tokens(self, token_ids: Sequence[int], *, source: str = "generated") -> GenerationAppendResult:
        requested = list(token_ids)
        _validate_token_ids(requested, "token_ids")
        if self.is_finished:
            raise ValueError(f"cannot append tokens after generation finished: {self.stop_reason}")

        appended: list[int] = []
        truncated: list[int] = []

        for index, token_id in enumerate(requested):
            if self.generated_length >= self.max_new_tokens:
                self.stop_reason = STOP_MAX_NEW_TOKENS
                truncated.extend(requested[index:])
                break

            self.generated_token_ids.append(token_id)
            appended.append(token_id)
            is_eos = self.eos_token_id is not None and token_id == self.eos_token_id
            self.steps.append(
                GenerationStep(
                    step_index=len(self.steps),
                    source=source,
                    token_id=token_id,
                    position_id=self.current_length - 1,
                    generated_length=self.generated_length,
                    current_length=self.current_length,
                    is_eos=is_eos,
                )
            )

            if is_eos:
                self.stop_reason = STOP_EOS
                truncated.extend(requested[index + 1 :])
                break
            if self.generated_length >= self.max_new_tokens:
                self.stop_reason = STOP_MAX_NEW_TOKENS
                truncated.extend(requested[index + 1 :])
                break

        if not requested and self.generated_length >= self.max_new_tokens:
            self.stop_reason = STOP_MAX_NEW_TOKENS

        return GenerationAppendResult(
            source=source,
            requested_token_ids=requested,
            appended_token_ids=appended,
            truncated_token_ids=truncated,
            stop_reason=self.stop_reason,
            is_finished=self.is_finished,
        )

    def snapshot(self) -> GenerationSnapshot:
        return GenerationSnapshot(
            prompt_token_ids=list(self.prompt_token_ids),
            generated_token_ids=list(self.generated_token_ids),
            all_token_ids=self.all_token_ids,
            prompt_length=self.prompt_length,
            generated_length=self.generated_length,
            current_length=self.current_length,
            remaining_new_tokens=self.remaining_new_tokens,
            position_ids=self.position_ids,
            attention_mask=self.attention_mask,
            eos_token_id=self.eos_token_id,
            max_new_tokens=self.max_new_tokens,
            stop_reason=self.stop_reason,
            is_finished=self.is_finished,
            steps=list(self.steps),
        )

    def to_debug_dict(self) -> dict[str, Any]:
        return self.snapshot().to_dict()


def _validate_token_ids(token_ids: Sequence[int], name: str) -> None:
    if any(not isinstance(token_id, int) for token_id in token_ids):
        raise TypeError(f"{name} must contain int token ids")
    if any(token_id < 0 for token_id in token_ids):
        raise ValueError(f"{name} must contain non-negative token ids")

