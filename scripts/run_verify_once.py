#!/usr/bin/env python
from __future__ import annotations

import argparse
import gc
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
    DEFAULT_TARGET_MODEL,
    ModelConfig,
    ModelPairConfig,
    PromptConfig,
    expand_path,
    load_model_config,
    load_model_pair_config,
    load_prompt_config,
    with_model_overrides,
)
from spec_decode.acceptance import greedy_acceptance_from_verify_result  # noqa: E402
from spec_decode.draft_generator import DraftDecodeConfig, DraftGenerator  # noqa: E402
from spec_decode.model_loader import load_causal_lm, load_tokenizer  # noqa: E402
from spec_decode.target_verifier import TargetVerifier  # noqa: E402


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


def parse_token_ids(value: str | None) -> list[int] | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return []
    return [int(part.strip()) for part in stripped.split(",") if part.strip()]


def free_cuda_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def prompt_with_overrides(prompt: PromptConfig, args: argparse.Namespace) -> PromptConfig:
    return replace(
        prompt,
        use_chat_template=prompt.use_chat_template if args.use_chat_template is None else args.use_chat_template,
        add_generation_prompt=(
            prompt.add_generation_prompt if args.add_generation_prompt is None else args.add_generation_prompt
        ),
        add_special_tokens=prompt.add_special_tokens if args.add_special_tokens is None else args.add_special_tokens,
        enable_thinking=prompt.enable_thinking if args.enable_thinking is None else args.enable_thinking,
        system_prompt=prompt.system_prompt if args.system_prompt is None else args.system_prompt,
    )


def default_pair(args: argparse.Namespace) -> ModelPairConfig:
    draft_path = expand_path(args.draft_model_path or DEFAULT_DRAFT_MODEL)
    target_path = expand_path(args.target_model_path or DEFAULT_TARGET_MODEL)
    return ModelPairConfig(
        name="path_pair",
        draft=ModelConfig(
            role="draft",
            name=draft_path.name,
            path=draft_path,
            dtype=args.dtype or "bf16",
            device=args.device or "cuda",
        ),
        target=ModelConfig(
            role="target",
            name=target_path.name,
            path=target_path,
            dtype=args.dtype or "bf16",
            device=args.device or "cuda",
        ),
    )


def resolve_configs(args: argparse.Namespace, parser: argparse.ArgumentParser) -> tuple[ModelConfig | None, ModelConfig, PromptConfig]:
    pair_sources = [bool(args.config), bool(args.draft_config or args.target_config), bool(args.draft_model_path or args.target_model_path)]
    if sum(pair_sources) > 1:
        parser.error("use only one model source style: --config, --draft-config/--target-config, or model paths")

    if args.config:
        pair = load_model_pair_config(args.config)
        draft = pair.draft
        target = pair.target
        prompt = pair.prompt
    elif args.draft_config or args.target_config:
        if not args.target_config:
            parser.error("--target-config is required when using single-model config files")
        draft = load_model_config(args.draft_config, role="draft") if args.draft_config else None
        target = load_model_config(args.target_config, role="target")
        prompt = load_prompt_config(args.target_config)
    else:
        pair = default_pair(args)
        draft = pair.draft
        target = pair.target
        prompt = pair.prompt

    if args.draft_token_ids is None and draft is None:
        parser.error("draft model config/path is required when --draft-token-ids is not provided")

    if draft is not None:
        draft = with_model_overrides(
            draft,
            dtype=args.dtype,
            device=args.device,
            local_files_only=args.local_files_only,
            trust_remote_code=args.trust_remote_code,
        )
    target = with_model_overrides(
        target,
        dtype=args.dtype,
        device=args.device,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    return draft, target, prompt_with_overrides(prompt, args)


def generate_draft_tokens(
    draft_config: ModelConfig,
    prompt_config: PromptConfig,
    prompt: str,
    *,
    draft_length: int,
) -> tuple[list[int], dict[str, Any]]:
    tokenizer = load_tokenizer(draft_config)
    model = load_causal_lm(draft_config)
    generator = DraftGenerator(
        model,
        tokenizer,
        prompt_config=prompt_config,
        decode_config=DraftDecodeConfig(draft_length=draft_length),
    )
    result = generator.generate_candidates(prompt)
    result_dict = result.to_dict()
    del model
    free_cuda_memory()
    return result.candidate_token_ids, result_dict


def write_outputs(
    output_dir: Path,
    result: Any,
    *,
    acceptance: Any,
    draft_generation: dict[str, Any] | None,
    save_metrics: bool,
    save_trace: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    result_dict = result.to_dict()
    result_dict["acceptance"] = acceptance.to_dict()
    if draft_generation is not None:
        result_dict["draft_generation"] = draft_generation
    (output_dir / "result.json").write_text(
        json.dumps(result_dict, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "draft_tokens.txt").write_text(
        ",".join(str(token_id) for token_id in result.draft_token_ids),
        encoding="utf-8",
    )
    (output_dir / "target_tokens.txt").write_text(
        ",".join(str(token_id) for token_id in result.target_token_ids),
        encoding="utf-8",
    )
    if save_metrics:
        (output_dir / "metrics.json").write_text(
            json.dumps(result_dict["metrics"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if save_trace:
        (output_dir / "verify_trace.json").write_text(
            json.dumps(result_dict["positions"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (output_dir / "acceptance.json").write_text(
            json.dumps(result_dict["acceptance"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one Target parallel verification pass for draft tokens.")
    parser.add_argument("--config", type=Path, help="Model pair config.")
    parser.add_argument("--draft-config", type=Path, help="Single draft model config.")
    parser.add_argument("--target-config", type=Path, help="Single target model config.")
    parser.add_argument("--draft-model-path", type=Path, help="Draft model directory.")
    parser.add_argument("--target-model-path", type=Path, help="Target model directory.")
    parser.add_argument("--prompt", required=True, help="Prompt used to build the verification context.")
    parser.add_argument("--system-prompt", default=None, help="Optional system prompt for chat templates.")
    parser.add_argument("--draft-token-ids", default=None, help="Comma-separated token ids. If omitted, run Draft first.")
    parser.add_argument("--draft-length", type=int, default=4, help="Draft length used when generating candidates.")
    parser.add_argument("--top-k", type=int, default=5, help="Top logits to store for each candidate position.")
    parser.add_argument("--dtype", default=None, help="Override model dtype.")
    parser.add_argument("--device", default=None, help="Override model device.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/verify_once/latest"))
    parser.add_argument("--save-metrics", action="store_true", help="Write metrics.json in addition to result.json.")
    parser.add_argument("--save-trace", action="store_true", help="Write verify_trace.json with per-position info.")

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

    manual_draft_tokens = parse_token_ids(args.draft_token_ids)
    draft_config, target_config, prompt_config = resolve_configs(args, parser)

    draft_generation = None
    if manual_draft_tokens is None:
        assert draft_config is not None
        draft_token_ids, draft_generation = generate_draft_tokens(
            draft_config,
            prompt_config,
            args.prompt,
            draft_length=args.draft_length,
        )
    else:
        draft_token_ids = manual_draft_tokens

    print("== Verify Config ==")
    print_kv("target", target_config.name)
    print_kv("target_path", target_config.path)
    print_kv("dtype", target_config.dtype)
    print_kv("device", target_config.device)
    print_kv("draft_tokens", draft_token_ids)
    print_kv("top_k", args.top_k)
    print_kv("output_dir", args.output_dir)

    tokenizer = load_tokenizer(target_config)
    model = load_causal_lm(target_config)
    verifier = TargetVerifier(model, tokenizer, prompt_config=prompt_config, top_k=args.top_k)
    result = verifier.verify(args.prompt, draft_token_ids)
    acceptance = greedy_acceptance_from_verify_result(result)
    write_outputs(
        args.output_dir,
        result,
        acceptance=acceptance,
        draft_generation=draft_generation,
        save_metrics=args.save_metrics,
        save_trace=args.save_trace,
    )

    print()
    print("== Draft Tokens ==")
    print(result.draft_token_ids)
    print(result.draft_text)
    print()
    print("== Target Greedy Tokens ==")
    print(result.target_token_ids)
    print(result.target_text)
    print()
    print("== Next Token After Draft ==")
    print(result.next_token_id, result.next_token_text)
    print()
    print("== Verify Positions ==")
    for position in result.positions:
        print(
            f"i={position.candidate_index} "
            f"logit_pos={position.logit_position} "
            f"draft={position.draft_token_id}:{position.draft_token_text!r} "
            f"target={position.target_token_id}:{position.target_token_text!r} "
            f"match={position.is_match}"
        )
    print()
    print("== Greedy Acceptance ==")
    print_kv("accepted_prefix_len", acceptance.accepted_prefix_len)
    print_kv("reject_position", acceptance.reject_position)
    print_kv("corrected_token_id", acceptance.corrected_token_id)
    print_kv("bonus_token_id", acceptance.bonus_token_id)
    print_kv("is_all_accepted", acceptance.is_all_accepted)
    print_kv("acceptance_rate", acceptance.acceptance_rate)
    print_kv("output_token_ids", acceptance.output_token_ids)
    print()
    print("== Metrics ==")
    print_kv("prompt_tokens", result.metrics.prompt_tokens)
    print_kv("draft_tokens", result.metrics.draft_tokens)
    print_kv("verify_input_tokens", result.metrics.verify_input_tokens)
    print_kv("target_forward_count", result.metrics.target_forward_count)
    print_kv("verify_latency_s", result.metrics.verify_latency_s)
    print_kv("peak_memory_bytes", result.metrics.peak_memory_bytes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
