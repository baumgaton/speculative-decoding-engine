from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TokenizerSummary:
    name_or_path: str
    vocab_size: int | None
    length: int
    eos_token_id: int | None
    pad_token_id: int | None
    bos_token_id: int | None
    has_chat_template: bool


@dataclass(frozen=True)
class PromptEncoding:
    prompt: str
    formatted_text: str
    input_ids: list[int]
    attention_mask: list[int]


@dataclass(frozen=True)
class TokenizerAlignmentReport:
    special_tokens_equal: bool
    vocab_equal: bool
    chat_template_equal: bool
    prompt_text_equal: bool
    input_ids_equal: bool
    draft_encoding: PromptEncoding
    target_encoding: PromptEncoding
    reasons: tuple[str, ...]

    @property
    def is_aligned(self) -> bool:
        return (
            self.special_tokens_equal
            and self.vocab_equal
            and self.chat_template_equal
            and self.prompt_text_equal
            and self.input_ids_equal
        )


def summarize_tokenizer(tokenizer: Any) -> TokenizerSummary:
    return TokenizerSummary(
        name_or_path=str(getattr(tokenizer, "name_or_path", "")),
        vocab_size=getattr(tokenizer, "vocab_size", None),
        length=len(tokenizer),
        eos_token_id=getattr(tokenizer, "eos_token_id", None),
        pad_token_id=getattr(tokenizer, "pad_token_id", None),
        bos_token_id=getattr(tokenizer, "bos_token_id", None),
        has_chat_template=bool(getattr(tokenizer, "chat_template", None)),
    )


def build_messages(prompt: str, system_prompt: str | None = None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def format_prompt(
    tokenizer: Any,
    prompt: str,
    *,
    use_chat_template: bool = True,
    add_generation_prompt: bool = True,
    enable_thinking: bool | None = None,
    system_prompt: str | None = None,
) -> str:
    if not use_chat_template or not getattr(tokenizer, "chat_template", None):
        return prompt

    messages = build_messages(prompt, system_prompt=system_prompt)
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking

    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def encode_prompt(
    tokenizer: Any,
    prompt: str,
    *,
    use_chat_template: bool = True,
    add_generation_prompt: bool = True,
    add_special_tokens: bool = False,
    enable_thinking: bool | None = None,
    system_prompt: str | None = None,
) -> PromptEncoding:
    formatted_text = format_prompt(
        tokenizer,
        prompt,
        use_chat_template=use_chat_template,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
        system_prompt=system_prompt,
    )
    encoded = tokenizer(
        formatted_text,
        add_special_tokens=add_special_tokens,
        return_attention_mask=True,
    )
    return PromptEncoding(
        prompt=prompt,
        formatted_text=formatted_text,
        input_ids=list(encoded["input_ids"]),
        attention_mask=list(encoded["attention_mask"]),
    )


def compare_tokenizers_for_prompt(
    draft_tokenizer: Any,
    target_tokenizer: Any,
    prompt: str,
    *,
    use_chat_template: bool = True,
    add_generation_prompt: bool = True,
    add_special_tokens: bool = False,
    enable_thinking: bool | None = None,
    system_prompt: str | None = None,
) -> TokenizerAlignmentReport:
    draft_summary = summarize_tokenizer(draft_tokenizer)
    target_summary = summarize_tokenizer(target_tokenizer)
    draft_encoding = encode_prompt(
        draft_tokenizer,
        prompt,
        use_chat_template=use_chat_template,
        add_generation_prompt=add_generation_prompt,
        add_special_tokens=add_special_tokens,
        enable_thinking=enable_thinking,
        system_prompt=system_prompt,
    )
    target_encoding = encode_prompt(
        target_tokenizer,
        prompt,
        use_chat_template=use_chat_template,
        add_generation_prompt=add_generation_prompt,
        add_special_tokens=add_special_tokens,
        enable_thinking=enable_thinking,
        system_prompt=system_prompt,
    )

    special_tokens_equal = (
        draft_summary.eos_token_id == target_summary.eos_token_id
        and draft_summary.pad_token_id == target_summary.pad_token_id
        and draft_summary.bos_token_id == target_summary.bos_token_id
    )
    vocab_equal = draft_summary.vocab_size == target_summary.vocab_size and draft_summary.length == target_summary.length
    chat_template_equal = getattr(draft_tokenizer, "chat_template", None) == getattr(target_tokenizer, "chat_template", None)
    prompt_text_equal = draft_encoding.formatted_text == target_encoding.formatted_text
    input_ids_equal = draft_encoding.input_ids == target_encoding.input_ids

    reasons: list[str] = []
    if not special_tokens_equal:
        reasons.append("special token ids differ")
    if not vocab_equal:
        reasons.append("vocab size or tokenizer length differs")
    if not chat_template_equal:
        reasons.append("chat templates differ")
    if not prompt_text_equal:
        reasons.append("formatted prompt text differs")
    if not input_ids_equal:
        reasons.append("prompt input_ids differ")

    return TokenizerAlignmentReport(
        special_tokens_equal=special_tokens_equal,
        vocab_equal=vocab_equal,
        chat_template_equal=chat_template_equal,
        prompt_text_equal=prompt_text_equal,
        input_ids_equal=input_ids_equal,
        draft_encoding=draft_encoding,
        target_encoding=target_encoding,
        reasons=tuple(reasons),
    )

