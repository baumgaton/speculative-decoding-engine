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
    DEFAULT_TARGET_MODEL,
    ModelConfig,
    ModelPairConfig,
    PromptConfig,
    expand_path,
    load_model_config,
    load_model_pair_config,
    load_prompt_config,
    load_yaml_file,
    with_model_overrides,
)
from spec_decode.experiment import output_dir_for_run, resolve_run_id, write_env_info, write_resolved_config  # noqa: E402
from spec_decode.model_loader import load_causal_lm, load_tokenizer  # noqa: E402
from spec_decode.speculative_engine import SpeculativeDecodeConfig, SpeculativeEngine  # noqa: E402


def print_kv(key: str, value: Any) -> None:
    print(f"{key:26} {value}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def load_decode_config(
    path: Path | None,
    *,
    draft_length: int | None,
    max_new_tokens: int | None,
    stop_on_eos: bool | None,
    mode: str | None,
    temperature: float | None,
    top_p: float | None,
    top_k: int | None,
) -> SpeculativeDecodeConfig:
    values: dict[str, Any] = {}
    if path is not None:
        raw = load_yaml_file(path)
        decode = raw.get("decode", raw)
        if not isinstance(decode, dict):
            raise ValueError(f"decode config must be a mapping: {path}")
        values.update(decode)

    return SpeculativeDecodeConfig(
        draft_length=int(draft_length if draft_length is not None else values.get("draft_length", 4)),
        max_new_tokens=int(max_new_tokens if max_new_tokens is not None else values.get("max_new_tokens", 128)),
        mode=str(mode if mode is not None else values.get("mode", "greedy")),
        stop_on_eos=bool(stop_on_eos if stop_on_eos is not None else values.get("stop_on_eos", True)),
        eos_token_id=values.get("eos_token_id"),
        temperature=float(temperature if temperature is not None else values.get("temperature", 1.0)),
        top_p=top_p if top_p is not None else values.get("top_p"),
        top_k=top_k if top_k is not None else values.get("top_k"),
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


def resolve_configs(args: argparse.Namespace, parser: argparse.ArgumentParser) -> tuple[ModelConfig, ModelConfig, PromptConfig]:
    sources = [bool(args.config), bool(args.draft_config or args.target_config), bool(args.draft_model_path or args.target_model_path)]
    if sum(sources) > 1:
        parser.error("use only one model source style: --config, --draft-config/--target-config, or model paths")

    if args.config:
        pair = load_model_pair_config(args.config)
        draft = pair.draft
        target = pair.target
        prompt = pair.prompt
    elif args.draft_config or args.target_config:
        if not args.draft_config or not args.target_config:
            parser.error("--draft-config and --target-config must be used together")
        draft = load_model_config(args.draft_config, role="draft")
        target = load_model_config(args.target_config, role="target")
        prompt = load_prompt_config(args.target_config)
    else:
        pair = default_pair(args)
        draft = pair.draft
        target = pair.target
        prompt = pair.prompt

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


def write_outputs(output_dir: Path, result: Any, *, save_metrics: bool, save_trace: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    result_dict = result.to_dict()
    (output_dir / "generation.txt").write_text(result.generated_text, encoding="utf-8")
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
        (output_dir / "spec_trace.json").write_text(
            json.dumps(result_dict["steps"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (output_dir / "final_state.json").write_text(
            json.dumps(result_dict["final_state"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run speculative decoding for a single prompt.")
    parser.add_argument("--config", type=Path, help="Model pair config.")
    parser.add_argument("--draft-config", type=Path, help="Single draft model config.")
    parser.add_argument("--target-config", type=Path, help="Single target model config.")
    parser.add_argument("--draft-model-path", type=Path, help="Draft model directory.")
    parser.add_argument("--target-model-path", type=Path, help="Target model directory.")
    parser.add_argument("--decode-config", type=Path, help="Decode config YAML.")
    parser.add_argument("--prompt", required=True, help="Prompt to generate from.")
    parser.add_argument("--system-prompt", default=None, help="Optional system prompt for chat templates.")
    parser.add_argument("--mode", choices=["greedy", "sampling"], default=None, help="Override speculative decode mode.")
    parser.add_argument("--draft-length", type=int, default=None, help="Override draft_length.")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override max_new_tokens.")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=None, help="Nucleus sampling probability.")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k sampling cutoff.")
    parser.add_argument("--dtype", default=None, help="Override model dtype.")
    parser.add_argument("--device", default=None, help="Override model device.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-id", default=None, help="Stable experiment identifier saved to resolved_config.json.")
    parser.add_argument("--run-id-as-subdir", action="store_true", help="Write outputs under output_dir/run_id.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/spec_decode/latest"))
    parser.add_argument("--no-env-info", action="store_true", help="Do not write env_info.json.")
    parser.add_argument("--save-metrics", action="store_true", help="Write metrics.json in addition to result.json.")
    parser.add_argument("--save-trace", action="store_true", help="Write spec_trace.json and final_state.json.")
    parser.add_argument("--print-step-trace", action="store_true", help="Print per-step acceptance trace.")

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
    run_id = resolve_run_id(args.run_id, prefix="spec_decode")
    args.output_dir = output_dir_for_run(args.output_dir, run_id=run_id, use_run_id_subdir=args.run_id_as_subdir)

    draft_config, target_config, prompt_config = resolve_configs(args, parser)
    decode_config = load_decode_config(
        args.decode_config,
        draft_length=args.draft_length,
        max_new_tokens=args.max_new_tokens,
        stop_on_eos=args.stop_on_eos,
        mode=args.mode,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )

    print("== Speculative Config ==")
    print_kv("draft", draft_config.name)
    print_kv("draft_path", draft_config.path)
    print_kv("target", target_config.name)
    print_kv("target_path", target_config.path)
    print_kv("dtype", target_config.dtype)
    print_kv("device", target_config.device)
    print_kv("mode", decode_config.mode)
    print_kv("draft_length", decode_config.draft_length)
    print_kv("max_new_tokens", decode_config.max_new_tokens)
    print_kv("temperature", decode_config.temperature)
    print_kv("top_p", decode_config.top_p)
    print_kv("top_k", decode_config.top_k)
    print_kv("run_id", run_id)
    print_kv("output_dir", args.output_dir)

    tokenizer = load_tokenizer(target_config)
    draft_model = load_causal_lm(draft_config)
    target_model = load_causal_lm(target_config)
    engine = SpeculativeEngine(
        draft_model,
        target_model,
        tokenizer,
        prompt_config=prompt_config,
        decode_config=decode_config,
    )
    result = engine.generate(args.prompt)
    write_outputs(args.output_dir, result, save_metrics=args.save_metrics, save_trace=args.save_trace)
    write_resolved_config(
        args.output_dir,
        {
            "run_id": run_id,
            "script": "run_spec_decode.py",
            "inputs": {
                "config": args.config,
                "draft_config": args.draft_config,
                "target_config": args.target_config,
                "draft_model_path": args.draft_model_path,
                "target_model_path": args.target_model_path,
                "decode_config": args.decode_config,
                "prompt": args.prompt,
            },
            "draft": draft_config,
            "target": target_config,
            "prompt": prompt_config,
            "decode": decode_config,
            "seed": args.seed,
            "output_dir": args.output_dir,
        },
    )
    if not args.no_env_info:
        write_env_info(args.output_dir, project_root=PROJECT_ROOT)

    print()
    print("== Generation ==")
    print(result.generated_text)
    if args.print_step_trace:
        print()
        print("== Step Trace ==")
        for step in result.steps:
            print(
                f"step={step.step_index} "
                f"context={step.context_length} "
                f"draft={step.draft_token_ids} "
                f"target={step.target_token_ids} "
                f"accepted={step.accepted_prefix_len} "
                f"reject={step.reject_position} "
                f"out={step.output_token_ids}"
            )

    print()
    print("== Metrics ==")
    metrics = result.metrics
    print_kv("prompt_tokens", metrics.prompt_tokens)
    print_kv("generated_tokens", metrics.generated_tokens)
    print_kv("draft_forward_count", metrics.draft_forward_count)
    print_kv("target_forward_count", metrics.target_forward_count)
    print_kv("proposed_tokens", metrics.proposed_tokens)
    print_kv("accepted_tokens", metrics.accepted_tokens)
    print_kv("acceptance_rate", metrics.acceptance_rate)
    print_kv("tokens_per_target_forward", metrics.tokens_per_target_forward)
    print_kv("tokens_per_second", metrics.tokens_per_second)
    print_kv("total_latency_s", metrics.total_latency_s)
    print_kv("draft_latency_s", metrics.draft_latency_s)
    print_kv("target_verify_latency_s", metrics.target_verify_latency_s)
    print_kv("peak_memory_bytes", metrics.peak_memory_bytes)
    print_kv("stop_reason", metrics.stop_reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
