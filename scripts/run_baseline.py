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

from spec_decode.baseline_engine import BaselineDecodeConfig, BaselineEngine  # noqa: E402
from spec_decode.config import (  # noqa: E402
    DEFAULT_TARGET_MODEL,
    ModelConfig,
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


def load_decode_config(path: Path | None, *, max_new_tokens: int | None, stop_on_eos: bool | None) -> BaselineDecodeConfig:
    values: dict[str, Any] = {}
    if path is not None:
        raw = load_yaml_file(path)
        decode = raw.get("decode", raw)
        if not isinstance(decode, dict):
            raise ValueError(f"decode config must be a mapping: {path}")
        values.update(decode)

    return BaselineDecodeConfig(
        max_new_tokens=int(max_new_tokens if max_new_tokens is not None else values.get("max_new_tokens", 128)),
        stop_on_eos=bool(stop_on_eos if stop_on_eos is not None else values.get("stop_on_eos", True)),
        eos_token_id=values.get("eos_token_id"),
    )


def resolve_target_model(args: argparse.Namespace, parser: argparse.ArgumentParser) -> tuple[ModelConfig, PromptConfig]:
    sources = [bool(args.config), bool(args.model_config), bool(args.target_model_path)]
    if sum(sources) > 1:
        parser.error("use only one model source: --config, --model-config, or --target-model-path")

    if args.config:
        pair = load_model_pair_config(args.config)
        model = pair.target
        prompt = pair.prompt
    elif args.model_config:
        model = load_model_config(args.model_config, role="target")
        prompt = load_prompt_config(args.model_config)
    else:
        path = expand_path(args.target_model_path or DEFAULT_TARGET_MODEL)
        model = ModelConfig(
            role="target",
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


def write_outputs(output_dir: Path, result: Any, *, save_metrics: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "generation.txt").write_text(result.generated_text, encoding="utf-8")
    (output_dir / "full_text.txt").write_text(result.full_text, encoding="utf-8")
    (output_dir / "result.json").write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if save_metrics:
        (output_dir / "metrics.json").write_text(
            json.dumps(result.to_dict()["metrics"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Target-only greedy autoregressive baseline.")
    parser.add_argument("--config", type=Path, help="Model pair config; the target model will be used.")
    parser.add_argument("--model-config", type=Path, help="Single target model config.")
    parser.add_argument("--decode-config", type=Path, help="Decode config YAML.")
    parser.add_argument("--target-model-path", type=Path, help="Target model directory.")
    parser.add_argument("--prompt", required=True, help="Prompt to generate from.")
    parser.add_argument("--system-prompt", default=None, help="Optional system prompt for chat templates.")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override max_new_tokens.")
    parser.add_argument("--dtype", default=None, help="Override model dtype.")
    parser.add_argument("--device", default=None, help="Override model device.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-id", default=None, help="Stable experiment identifier saved to resolved_config.json.")
    parser.add_argument("--run-id-as-subdir", action="store_true", help="Write outputs under output_dir/run_id.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/baseline/latest"))
    parser.add_argument("--no-env-info", action="store_true", help="Do not write env_info.json.")
    parser.add_argument("--save-metrics", action="store_true", help="Write metrics.json in addition to result.json.")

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
    run_id = resolve_run_id(args.run_id, prefix="baseline")
    args.output_dir = output_dir_for_run(args.output_dir, run_id=run_id, use_run_id_subdir=args.run_id_as_subdir)

    target_config, prompt_config = resolve_target_model(args, parser)
    decode_config = load_decode_config(
        args.decode_config,
        max_new_tokens=args.max_new_tokens,
        stop_on_eos=args.stop_on_eos,
    )

    print("== Baseline Config ==")
    print_kv("target", target_config.name)
    print_kv("path", target_config.path)
    print_kv("dtype", target_config.dtype)
    print_kv("device", target_config.device)
    print_kv("max_new_tokens", decode_config.max_new_tokens)
    print_kv("stop_on_eos", decode_config.stop_on_eos)
    print_kv("run_id", run_id)
    print_kv("output_dir", args.output_dir)

    tokenizer = load_tokenizer(target_config)
    model = load_causal_lm(target_config)
    engine = BaselineEngine(model, tokenizer, prompt_config=prompt_config, decode_config=decode_config)
    result = engine.generate(args.prompt)
    write_outputs(args.output_dir, result, save_metrics=args.save_metrics)
    write_resolved_config(
        args.output_dir,
        {
            "run_id": run_id,
            "script": "run_baseline.py",
            "inputs": {
                "config": args.config,
                "model_config": args.model_config,
                "target_model_path": args.target_model_path,
                "decode_config": args.decode_config,
                "prompt": args.prompt,
            },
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
    print()
    print("== Metrics ==")
    metrics = result.metrics
    print_kv("prompt_tokens", metrics.prompt_tokens)
    print_kv("generated_tokens", metrics.generated_tokens)
    print_kv("target_forward_count", metrics.target_forward_count)
    print_kv("ttft_s", metrics.ttft_s)
    print_kv("tpot_s", metrics.tpot_s)
    print_kv("tokens_per_second", metrics.tokens_per_second)
    print_kv("total_latency_s", metrics.total_latency_s)
    print_kv("peak_memory_bytes", metrics.peak_memory_bytes)
    print_kv("stop_reason", metrics.stop_reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
