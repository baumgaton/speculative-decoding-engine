#!/usr/bin/env python
from __future__ import annotations

import argparse
import random
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from spec_decode.baseline_engine import BaselineDecodeConfig, BaselineEngine  # noqa: E402
from spec_decode.benchmark import (  # noqa: E402
    BenchmarkConfig,
    merge_benchmark_results,
    run_baseline_benchmark,
    run_speculative_benchmark,
    write_benchmark_outputs,
)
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
from spec_decode.experiment import (  # noqa: E402
    output_dir_for_run,
    resolve_run_id,
    should_skip_output,
    write_env_info,
    write_resolved_config,
)
from spec_decode.model_loader import load_causal_lm, load_tokenizer  # noqa: E402
from spec_decode.speculative_engine import SpeculativeDecodeConfig, SpeculativeEngine  # noqa: E402


def print_kv(key: str, value: Any) -> None:
    print(f"{key:28} {value}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def load_decode_configs(
    path: Path | None,
    *,
    draft_length: int | None,
    max_new_tokens: int | None,
    stop_on_eos: bool | None,
    spec_mode: str | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
) -> tuple[BaselineDecodeConfig, SpeculativeDecodeConfig]:
    values: dict[str, Any] = {}
    if path is not None:
        raw = load_yaml_file(path)
        decode = raw.get("decode", raw)
        if not isinstance(decode, dict):
            raise ValueError(f"decode config must be a mapping: {path}")
        values.update(decode)

    resolved_max_new_tokens = int(max_new_tokens if max_new_tokens is not None else values.get("max_new_tokens", 128))
    resolved_stop_on_eos = bool(stop_on_eos if stop_on_eos is not None else values.get("stop_on_eos", True))
    eos_token_id = values.get("eos_token_id")

    baseline = BaselineDecodeConfig(
        max_new_tokens=resolved_max_new_tokens,
        stop_on_eos=resolved_stop_on_eos,
        eos_token_id=eos_token_id,
    )
    speculative = SpeculativeDecodeConfig(
        draft_length=int(draft_length if draft_length is not None else values.get("draft_length", 4)),
        max_new_tokens=resolved_max_new_tokens,
        mode=str(spec_mode if spec_mode is not None else values.get("mode", "greedy")),
        stop_on_eos=resolved_stop_on_eos,
        eos_token_id=eos_token_id,
        temperature=float(temperature if temperature is not None else values.get("temperature", 1.0)),
        top_p=top_p if top_p is not None else values.get("top_p"),
        top_k=top_k if top_k is not None else values.get("top_k"),
    )
    return baseline, speculative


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


def resolve_configs(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> tuple[ModelConfig | None, ModelConfig, PromptConfig]:
    sources = [
        bool(args.config),
        bool(args.model_config or args.draft_config or args.target_config),
        bool(args.draft_model_path or args.target_model_path),
    ]
    if sum(sources) > 1:
        parser.error("use only one model source style: --config, config files, or model paths")

    if args.config:
        pair = load_model_pair_config(args.config)
        draft: ModelConfig | None = pair.draft
        target = pair.target
        prompt = pair.prompt
    elif args.model_config:
        if args.mode != "baseline":
            parser.error("--model-config is target-only and can only be used with --mode baseline")
        draft = None
        target = load_model_config(args.model_config, role="target")
        prompt = load_prompt_config(args.model_config)
    elif args.draft_config or args.target_config:
        if not args.target_config:
            parser.error("--target-config is required when using config-file model sources")
        if args.mode in {"speculative", "all"} and not args.draft_config:
            parser.error("--draft-config is required for speculative benchmark")
        draft = load_model_config(args.draft_config, role="draft") if args.draft_config else None
        target = load_model_config(args.target_config, role="target")
        prompt = load_prompt_config(args.target_config)
    else:
        pair = default_pair(args)
        draft = pair.draft
        target = pair.target
        prompt = pair.prompt

    if args.mode in {"speculative", "all"} and draft is None:
        parser.error("speculative benchmark requires a draft model")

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


def read_prompts(args: argparse.Namespace, parser: argparse.ArgumentParser) -> list[str]:
    prompts = list(args.prompt or [])
    if args.prompt_file is not None:
        lines = args.prompt_file.read_text(encoding="utf-8").splitlines()
        prompts.extend(line.strip() for line in lines if line.strip())
    if not prompts:
        parser.error("at least one --prompt or --prompt-file is required")
    return prompts


def config_to_dict(model: ModelConfig | None) -> dict[str, Any] | None:
    if model is None:
        return None
    data = asdict(model)
    data["path"] = str(model.path)
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark baseline and speculative decoding.")
    parser.add_argument("--mode", choices=["baseline", "speculative", "all"], default="all")
    parser.add_argument("--config", type=Path, help="Model pair config.")
    parser.add_argument("--model-config", type=Path, help="Single target model config; baseline mode only.")
    parser.add_argument("--draft-config", type=Path, help="Single draft model config.")
    parser.add_argument("--target-config", type=Path, help="Single target model config.")
    parser.add_argument("--draft-model-path", type=Path, help="Draft model directory.")
    parser.add_argument("--target-model-path", type=Path, help="Target model directory.")
    parser.add_argument("--decode-config", type=Path, help="Decode config YAML.")
    parser.add_argument("--prompt", action="append", help="Prompt to benchmark; can be repeated.")
    parser.add_argument("--prompt-file", type=Path, help="Text file with one prompt per non-empty line.")
    parser.add_argument("--system-prompt", default=None, help="Optional system prompt for chat templates.")
    parser.add_argument("--spec-mode", choices=["greedy", "sampling"], default=None, help="Override speculative decode mode.")
    parser.add_argument("--draft-length", type=int, default=None, help="Override draft_length.")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override max_new_tokens.")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature for speculative mode.")
    parser.add_argument("--top-p", type=float, default=None, help="Nucleus sampling probability for speculative mode.")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k sampling cutoff for speculative mode.")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--dtype", default=None, help="Override model dtype.")
    parser.add_argument("--device", default=None, help="Override model device.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-id", default=None, help="Stable experiment identifier saved to resolved_config.json.")
    parser.add_argument("--run-id-as-subdir", action="store_true", help="Write outputs under output_dir/run_id.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/benchmark/latest"))
    parser.add_argument("--skip-existing", action="store_true", help="Skip if benchmark output files already exist.")
    parser.add_argument("--no-env-info", action="store_true", help="Do not write env_info.json.")
    parser.add_argument("--no-cuda-events", action="store_true", help="Disable CUDA event timing.")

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
    run_id = resolve_run_id(args.run_id, prefix="benchmark")
    args.output_dir = output_dir_for_run(args.output_dir, run_id=run_id, use_run_id_subdir=args.run_id_as_subdir)
    if args.skip_existing and should_skip_output(
        args.output_dir,
        ["metrics.jsonl", "summary.json", "generation_trace.json", "resolved_config.json"],
    ):
        print(f"Skipping existing benchmark output: {args.output_dir}")
        return 0

    prompts = read_prompts(args, parser)
    draft_config, target_config, prompt_config = resolve_configs(args, parser)
    baseline_decode_config, spec_decode_config = load_decode_configs(
        args.decode_config,
        draft_length=args.draft_length,
        max_new_tokens=args.max_new_tokens,
        stop_on_eos=args.stop_on_eos,
        spec_mode=args.spec_mode,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )
    benchmark_config = BenchmarkConfig(
        prompts=tuple(prompts),
        max_new_tokens=baseline_decode_config.max_new_tokens,
        warmup=args.warmup,
        repeat=args.repeat,
        draft_length=spec_decode_config.draft_length,
        use_cuda_events=not args.no_cuda_events,
    )

    print("== Benchmark Config ==")
    print_kv("mode", args.mode)
    print_kv("target", target_config.name)
    print_kv("target_path", target_config.path)
    print_kv("draft", None if draft_config is None else draft_config.name)
    print_kv("draft_path", None if draft_config is None else draft_config.path)
    print_kv("dtype", target_config.dtype)
    print_kv("device", target_config.device)
    print_kv("prompt_count", len(prompts))
    print_kv("max_new_tokens", benchmark_config.max_new_tokens)
    print_kv("spec_mode", spec_decode_config.mode)
    print_kv("draft_length", benchmark_config.draft_length)
    print_kv("temperature", spec_decode_config.temperature)
    print_kv("top_p", spec_decode_config.top_p)
    print_kv("top_k", spec_decode_config.top_k)
    print_kv("warmup", benchmark_config.warmup)
    print_kv("repeat", benchmark_config.repeat)
    print_kv("cuda_events", benchmark_config.use_cuda_events)
    print_kv("run_id", run_id)
    print_kv("output_dir", args.output_dir)

    tokenizer = load_tokenizer(target_config)
    target_model = None
    results = []

    if args.mode in {"baseline", "all"}:
        print("\n== Running Baseline ==")
        target_model = load_causal_lm(target_config)
        baseline_engine = BaselineEngine(
            target_model,
            tokenizer,
            prompt_config=prompt_config,
            decode_config=baseline_decode_config,
        )
        results.append(run_baseline_benchmark(baseline_engine, benchmark_config))

    if args.mode in {"speculative", "all"}:
        print("\n== Running Speculative ==")
        if draft_config is None:
            raise RuntimeError("draft config was not resolved")
        if target_model is None:
            target_model = load_causal_lm(target_config)
        draft_model = load_causal_lm(draft_config)
        speculative_engine = SpeculativeEngine(
            draft_model,
            target_model,
            tokenizer,
            prompt_config=prompt_config,
            decode_config=spec_decode_config,
        )
        results.append(run_speculative_benchmark(speculative_engine, benchmark_config))

    merged = merge_benchmark_results(results)
    write_benchmark_outputs(args.output_dir, merged)
    write_resolved_config(
        args.output_dir,
        {
            "run_id": run_id,
            "script": "benchmark_decode.py",
            "mode": args.mode,
            "inputs": {
                "config": args.config,
                "model_config": args.model_config,
                "draft_config": args.draft_config,
                "target_config": args.target_config,
                "draft_model_path": args.draft_model_path,
                "target_model_path": args.target_model_path,
                "decode_config": args.decode_config,
                "prompt_file": args.prompt_file,
                "prompt": args.prompt,
            },
            "draft": config_to_dict(draft_config),
            "target": config_to_dict(target_config),
            "prompt": asdict(prompt_config),
            "decode": {
                "baseline": asdict(baseline_decode_config),
                "speculative": asdict(spec_decode_config),
            },
            "benchmark": asdict(benchmark_config),
            "seed": args.seed,
            "output_dir": args.output_dir,
        },
    )
    if not args.no_env_info:
        write_env_info(args.output_dir, project_root=PROJECT_ROOT)

    print("\n== Summary ==")
    for mode, mode_summary in merged.summary["modes"].items():
        print_kv(f"{mode}.wall_latency_s_avg", mode_summary["wall_latency_s_avg"])
        print_kv(f"{mode}.tokens_per_second_avg", mode_summary["tokens_per_second_avg"])
        print_kv(f"{mode}.target_forward_count_avg", mode_summary["target_forward_count_avg"])
        if mode_summary["acceptance_rate_avg"] is not None:
            print_kv(f"{mode}.acceptance_rate_avg", mode_summary["acceptance_rate_avg"])
    comparison = merged.summary["comparison"]
    print_kv("speedup", comparison["speedup"])
    print_kv("target_forward_reduction", comparison["target_forward_reduction"])
    print_kv("memory_overhead_bytes", comparison["memory_overhead_bytes"])
    print(f"\nWrote benchmark outputs to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
