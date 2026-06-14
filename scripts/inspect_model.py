#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from spec_decode.config import (  # noqa: E402
    ModelPairConfig,
    PromptConfig,
    load_model_config,
    load_model_pair_config,
    model_pair_from_paths,
    with_pair_overrides,
)
from spec_decode.model_loader import (  # noqa: E402
    first_parameter_dtype_and_device,
    load_causal_lm,
    load_hf_config,
    load_tokenizer,
    summarize_safetensors_parameters,
)
from spec_decode.tokenizer_utils import (  # noqa: E402
    compare_tokenizers_for_prompt,
    summarize_tokenizer,
)


DEFAULT_PROMPT = "Hello, introduce yourself in one sentence."


def print_section(title: str) -> None:
    print()
    print(f"== {title} ==")


def print_kv(key: str, value: Any) -> None:
    print(f"{key:30} {value}")


def format_param_count(value: int) -> str:
    return f"{value:,} ({value / 1_000_000_000:.3f}B)"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect local model config, tokenizer, and prompt encoding.")
    parser.add_argument("--config", type=Path, help="Pair config file with models.draft and models.target.")
    parser.add_argument("--draft-config", type=Path, help="Single-model config for the Draft model.")
    parser.add_argument("--target-config", type=Path, help="Single-model config for the Target model.")
    parser.add_argument("--draft-model-path", type=Path, help="Draft model directory.")
    parser.add_argument("--target-model-path", type=Path, help="Target model directory.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt used to check tokenizer alignment.")
    parser.add_argument("--system-prompt", default=None, help="Optional system prompt for chat templates.")
    parser.add_argument("--dtype", default=None, help="Override configured dtype, for example bf16/fp16/fp32.")
    parser.add_argument("--device", default=None, help="Override configured device, for example cuda/cpu.")
    parser.add_argument("--load-model", action="store_true", help="Actually load model weights. Default only reads metadata.")
    parser.add_argument(
        "--check-tokenizer-alignment",
        action="store_true",
        help="Exit with status 1 when Draft and Target tokenizer data path is not aligned.",
    )
    parser.add_argument("--print-input-ids", action="store_true", help="Print prompt input_ids.")
    parser.add_argument("--max-input-ids", type=int, default=80, help="Maximum input ids to print.")

    local_group = parser.add_mutually_exclusive_group()
    local_group.add_argument("--local-files-only", dest="local_files_only", action="store_true", default=None)
    local_group.add_argument("--allow-download", dest="local_files_only", action="store_false")

    trust_group = parser.add_mutually_exclusive_group()
    trust_group.add_argument("--trust-remote-code", dest="trust_remote_code", action="store_true", default=None)
    trust_group.add_argument("--no-trust-remote-code", dest="trust_remote_code", action="store_false")

    chat_group = parser.add_mutually_exclusive_group()
    chat_group.add_argument("--chat-template", dest="use_chat_template", action="store_true", default=None)
    chat_group.add_argument("--no-chat-template", dest="use_chat_template", action="store_false")

    generation_group = parser.add_mutually_exclusive_group()
    generation_group.add_argument("--add-generation-prompt", dest="add_generation_prompt", action="store_true", default=None)
    generation_group.add_argument("--no-generation-prompt", dest="add_generation_prompt", action="store_false")

    special_group = parser.add_mutually_exclusive_group()
    special_group.add_argument("--add-special-tokens", dest="add_special_tokens", action="store_true", default=None)
    special_group.add_argument("--no-add-special-tokens", dest="add_special_tokens", action="store_false")

    thinking_group = parser.add_mutually_exclusive_group()
    thinking_group.add_argument("--enable-thinking", dest="enable_thinking", action="store_true", default=None)
    thinking_group.add_argument("--disable-thinking", dest="enable_thinking", action="store_false")
    return parser


def prompt_with_overrides(base: PromptConfig, args: argparse.Namespace) -> PromptConfig:
    return replace(
        base,
        use_chat_template=base.use_chat_template if args.use_chat_template is None else args.use_chat_template,
        add_generation_prompt=(
            base.add_generation_prompt if args.add_generation_prompt is None else args.add_generation_prompt
        ),
        add_special_tokens=base.add_special_tokens if args.add_special_tokens is None else args.add_special_tokens,
        enable_thinking=base.enable_thinking if args.enable_thinking is None else args.enable_thinking,
        system_prompt=base.system_prompt if args.system_prompt is None else args.system_prompt,
    )


def resolve_pair(args: argparse.Namespace, parser: argparse.ArgumentParser) -> ModelPairConfig:
    config_sources = [bool(args.config), bool(args.draft_config or args.target_config), bool(args.draft_model_path or args.target_model_path)]
    if sum(config_sources) > 1:
        parser.error("use only one model source style: --config, --draft-config/--target-config, or model paths")

    if args.config:
        pair = load_model_pair_config(args.config)
    elif args.draft_config or args.target_config:
        if not args.draft_config or not args.target_config:
            parser.error("--draft-config and --target-config must be used together")
        pair = ModelPairConfig(
            name="config_pair",
            draft=load_model_config(args.draft_config, role="draft"),
            target=load_model_config(args.target_config, role="target"),
        )
    else:
        pair = model_pair_from_paths(
            args.draft_model_path,
            args.target_model_path,
            dtype=args.dtype or "bf16",
            device=args.device or "cuda",
            trust_remote_code=True if args.trust_remote_code is None else args.trust_remote_code,
            local_files_only=True if args.local_files_only is None else args.local_files_only,
        )

    return with_pair_overrides(
        pair,
        dtype=args.dtype,
        device=args.device,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
        prompt=prompt_with_overrides(pair.prompt, args),
    )


def inspect_one_model(role: str, model_config: Any, *, load_model: bool) -> Any:
    print_section(f"{role}: {model_config.name}")
    print_kv("path", model_config.path)
    print_kv("path exists", model_config.path.exists())
    print_kv("configured dtype", model_config.dtype)
    print_kv("configured device", model_config.device)
    print_kv("local_files_only", model_config.local_files_only)

    hf_config = load_hf_config(model_config)
    print_kv("model_type", getattr(hf_config, "model_type", None))
    print_kv("architectures", getattr(hf_config, "architectures", None))
    print_kv("config vocab_size", getattr(hf_config, "vocab_size", None))
    print_kv("hidden_size", getattr(hf_config, "hidden_size", None))
    print_kv("num_hidden_layers", getattr(hf_config, "num_hidden_layers", None))
    print_kv("num_attention_heads", getattr(hf_config, "num_attention_heads", None))
    print_kv("num_key_value_heads", getattr(hf_config, "num_key_value_heads", None))
    print_kv("max_position_embeddings", getattr(hf_config, "max_position_embeddings", None))

    stats = summarize_safetensors_parameters(model_config.path)
    print_kv("safetensors files", len(stats.files))
    print_kv("tensor count", stats.tensor_count)
    print_kv("parameter count", format_param_count(stats.parameter_count))
    print_kv("parameter storage", f"{stats.storage_gib:.2f} GiB")

    tokenizer = load_tokenizer(model_config)
    summary = summarize_tokenizer(tokenizer)
    print_kv("tokenizer path", summary.name_or_path)
    print_kv("tokenizer vocab_size", summary.vocab_size)
    print_kv("tokenizer length", summary.length)
    print_kv("eos_token_id", summary.eos_token_id)
    print_kv("pad_token_id", summary.pad_token_id)
    print_kv("bos_token_id", summary.bos_token_id)
    print_kv("has chat_template", summary.has_chat_template)

    if load_model:
        loaded = load_causal_lm(model_config)
        dtype, device = first_parameter_dtype_and_device(loaded)
        print_kv("loaded parameter dtype", dtype)
        print_kv("loaded parameter device", device)

    return tokenizer


def print_alignment(pair: ModelPairConfig, draft_tokenizer: Any, target_tokenizer: Any, args: argparse.Namespace) -> bool:
    print_section("Prompt Encoding")
    print_kv("prompt", args.prompt)
    print_kv("use_chat_template", pair.prompt.use_chat_template)
    print_kv("add_generation_prompt", pair.prompt.add_generation_prompt)
    print_kv("add_special_tokens", pair.prompt.add_special_tokens)
    print_kv("enable_thinking", pair.prompt.enable_thinking)

    report = compare_tokenizers_for_prompt(
        draft_tokenizer,
        target_tokenizer,
        args.prompt,
        use_chat_template=pair.prompt.use_chat_template,
        add_generation_prompt=pair.prompt.add_generation_prompt,
        add_special_tokens=pair.prompt.add_special_tokens,
        enable_thinking=pair.prompt.enable_thinking,
        system_prompt=pair.prompt.system_prompt,
    )

    print_kv("special_tokens_equal", report.special_tokens_equal)
    print_kv("vocab_equal", report.vocab_equal)
    print_kv("chat_template_equal", report.chat_template_equal)
    print_kv("prompt_text_equal", report.prompt_text_equal)
    print_kv("input_ids_equal", report.input_ids_equal)
    print_kv("draft input length", len(report.draft_encoding.input_ids))
    print_kv("target input length", len(report.target_encoding.input_ids))
    print_kv("aligned", report.is_aligned)

    if args.print_input_ids:
        print_kv("draft input_ids", report.draft_encoding.input_ids[: args.max_input_ids])
        print_kv("target input_ids", report.target_encoding.input_ids[: args.max_input_ids])
    if report.reasons:
        print_kv("reasons", "; ".join(report.reasons))

    return report.is_aligned


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    pair = resolve_pair(args, parser)

    print_section("Model Pair")
    print_kv("name", pair.name)
    print_kv("draft", pair.draft.name)
    print_kv("target", pair.target.name)

    draft_tokenizer = inspect_one_model("Draft", pair.draft, load_model=args.load_model)
    target_tokenizer = inspect_one_model("Target", pair.target, load_model=args.load_model)
    aligned = print_alignment(pair, draft_tokenizer, target_tokenizer, args)

    print_section("Summary")
    if args.check_tokenizer_alignment and not aligned:
        print("status: FAIL")
        return 1

    print("status: OK" if aligned else "status: WARN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

