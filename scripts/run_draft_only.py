#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from spec_decode.config import (  # noqa: E402
    DEFAULT_DRAFT_MODEL,
    ModelConfig,
    PromptConfig,
    expand_path,
    load_model_config,
    load_model_pair_config,
    load_prompt_config,
    load_yaml_file,
    with_model_overrides,
)
from spec_decode.draft_generator import DraftDecodeConfig, DraftGenerator  # noqa: E402
from spec_decode.model_loader import load_causal_lm, load_tokenizer  # noqa: E402


def print_kv(key: str, value: Any) -> None:
    print(f"{key:24} {value}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def load_decode_config(path: Path | None, *, draft_length: int | None, stop_on_eos: bool | None) -> DraftDecodeConfig:
    values: dict[str, Any] = {}
    if path is not None:
        raw = load_yaml_file(path)
        decode = raw.get("decode", raw)
        if not isinstance(decode, dict):
            raise ValueError(f"decode config must be a mapping: {path}")
        values.update(decode)

    return DraftDecodeConfig(
        draft_length=int(draft_length if draft_length is not None else values.get("draft_length", 4)),
        mode=str(values.get("mode", "greedy")),
        stop_on_eos=bool(stop_on_eos if stop_on_eos is not None else values.get("stop_on_eos", True)),
        eos_token_id=values.get("eos_token_id"),
        temperature=float(values.get("temperature", 0.0)),
        top_p=values.get("top_p"),
        top_k=values.get("top_k"),
    )


def resolve_draft_model(args: argparse.Namespace, parser: argparse.ArgumentParser) -> tuple[ModelConfig, PromptConfig]:
    sources = [bool(args.config), bool(args.model_config), bool(args.draft_model_path)]
    if sum(sources) > 1:
        parser.error("use only one model source: --config, --model-config, or --draft-model-path")

    if args.config:
        pair = load_model_pair_config(args.config)
        model = pair.draft
        prompt = pair.prompt
    elif args.model_config:
        model = load_model_config(args.model_config, role="draft")
        prompt = load_prompt_config(args.model_config)
    else:
        path = expand_path(args.draft_model_path or DEFAULT_DRAFT_MODEL)
        model = ModelConfig(
            role="draft",
            name=path.name,
            path=path,
            dtype=args.dtype or "bf16",
            device=args.device or "cuda",
            trust_remote_code=True,
            local_files_only=True,
            use_fast=True,
        )
        prompt = PromptConfig()

    model = with_model_overrides(
        model,
        dtype=args.dtype,
        device=args.device,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    prompt = replace(
        prompt,
        use_chat_template=prompt.use_chat_template if args.use_chat_template is None else args.use_chat_template,
        add_generation_prompt=(
            prompt.add_generation_prompt if args.add_generation_prompt is None else args.add_generation_prompt
        ),
        add_special_tokens=prompt.add_special_tokens if args.add_special_tokens is None else args.add_special_tokens,
        enable_thinking=prompt.enable_thinking if args.enable_thinking is None else args.enable_thinking,
        system_prompt=prompt.system_prompt if args.system_prompt is None else args.system_prompt,
    )
    return model, prompt


def write_outputs(output_dir: Path, result: Any, *, save_metrics: bool, save_trace: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    result_dict = result.to_dict()
    (output_dir / "candidates.txt").write_text(result.candidate_text, encoding="utf-8")
    (output_dir / "full_text.txt").write_text(result.full_text, encoding="utf-8")
    (output_dir / "result.json").write_text(
        json.dumps(result_dict, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if save_metrics:
        (output_dir / "metrics.json").write_text(
            json.dumps(result_dict["metrics"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if save_trace:
        (output_dir / "draft_trace.json").write_text(
            json.dumps(result_dict["steps"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Draft-only greedy candidate generation.")
    parser.add_argument("--config", type=Path, help="Model pair config; the draft model will be used.")
    parser.add_argument("--model-config", type=Path, help="Single draft model config.")
    parser.add_argument("--decode-config", type=Path, help="Decode config YAML.")
    parser.add_argument("--draft-model-path", type=Path, help="Draft model directory.")
    parser.add_argument("--prompt", required=True, help="Prompt to generate candidates from.")
    parser.add_argument("--system-prompt", default=None, help="Optional system prompt for chat templates.")
    parser.add_argument("--draft-length", type=int, default=None, help="Override draft_length.")
    parser.add_argument("--dtype", default=None, help="Override model dtype.")
    parser.add_argument("--device", default=None, help="Override model device.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/draft_only/latest"))
    parser.add_argument("--save-metrics", action="store_true", help="Write metrics.json in addition to result.json.")
    parser.add_argument("--save-trace", action="store_true", help="Write draft_trace.json with per-step token info.")

    eos_group = parser.add_mutually_exclusive_group()
    eos_group.add_argument("--stop-on-eos", dest="stop_on_eos", action="store_true", default=None)
    eos_group.add_argument("--no-stop-on-eos", dest="stop_on_eos", action="store_false")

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


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    set_seed(args.seed)

    draft_config, prompt_config = resolve_draft_model(args, parser)
    decode_config = load_decode_config(
        args.decode_config,
        draft_length=args.draft_length,
        stop_on_eos=args.stop_on_eos,
    )

    print("== Draft Config ==")
    print_kv("draft", draft_config.name)
    print_kv("path", draft_config.path)
    print_kv("dtype", draft_config.dtype)
    print_kv("device", draft_config.device)
    print_kv("mode", decode_config.mode)
    print_kv("draft_length", decode_config.draft_length)
    print_kv("stop_on_eos", decode_config.stop_on_eos)
    print_kv("output_dir", args.output_dir)

    tokenizer = load_tokenizer(draft_config)
    model = load_causal_lm(draft_config)
    generator = DraftGenerator(model, tokenizer, prompt_config=prompt_config, decode_config=decode_config)
    result = generator.generate_candidates(args.prompt)
    write_outputs(args.output_dir, result, save_metrics=args.save_metrics, save_trace=args.save_trace)

    print()
    print("== Candidates ==")
    print(result.candidate_text)
    print()
    print("== Candidate Token IDs ==")
    print(result.candidate_token_ids)
    print()
    print("== Metrics ==")
    metrics = result.metrics
    print_kv("prompt_tokens", metrics.prompt_tokens)
    print_kv("candidate_tokens", metrics.candidate_tokens)
    print_kv("draft_forward_count", metrics.draft_forward_count)
    print_kv("ttft_s", metrics.ttft_s)
    print_kv("tpot_s", metrics.tpot_s)
    print_kv("tokens_per_second", metrics.tokens_per_second)
    print_kv("total_latency_s", metrics.total_latency_s)
    print_kv("peak_memory_bytes", metrics.peak_memory_bytes)
    print_kv("stop_reason", metrics.stop_reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

