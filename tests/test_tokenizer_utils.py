from __future__ import annotations

from spec_decode.tokenizer_utils import compare_tokenizers_for_prompt, encode_prompt, summarize_tokenizer


class FakeTokenizer:
    vocab_size = 100
    eos_token_id = 2
    pad_token_id = 0
    bos_token_id = 1
    chat_template = "fake-template"
    name_or_path = "fake-tokenizer"

    def __init__(self, offset: int = 0) -> None:
        self.offset = offset

    def __len__(self) -> int:
        return 101

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        del tokenize, kwargs
        body = "\n".join(f"{message['role']}:{message['content']}" for message in messages)
        if add_generation_prompt:
            body += "\nassistant:"
        return body

    def __call__(self, text, add_special_tokens=False, return_attention_mask=True):
        del add_special_tokens, return_attention_mask
        input_ids = [self.offset + ord(char) % 97 for char in text]
        return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}


def test_summarize_tokenizer() -> None:
    summary = summarize_tokenizer(FakeTokenizer())

    assert summary.vocab_size == 100
    assert summary.length == 101
    assert summary.has_chat_template is True


def test_encode_prompt_uses_chat_template() -> None:
    encoded = encode_prompt(FakeTokenizer(), "hello", system_prompt="system")

    assert encoded.prompt == "hello"
    assert "system:system" in encoded.formatted_text
    assert "assistant:" in encoded.formatted_text
    assert len(encoded.input_ids) == len(encoded.attention_mask)


def test_compare_tokenizers_for_prompt_aligned() -> None:
    report = compare_tokenizers_for_prompt(FakeTokenizer(), FakeTokenizer(), "hello")

    assert report.is_aligned is True
    assert report.input_ids_equal is True
    assert report.reasons == ()


def test_compare_tokenizers_for_prompt_detects_input_id_mismatch() -> None:
    report = compare_tokenizers_for_prompt(FakeTokenizer(), FakeTokenizer(offset=1), "hello")

    assert report.is_aligned is False
    assert report.input_ids_equal is False
    assert "prompt input_ids differ" in report.reasons

