#!/usr/bin/env python
from __future__ import annotations

import argparse
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

import torch

import benchmark_decode as benchmark_cli  # noqa: E402
from spec_decode.baseline_engine import BaselineEngine  # noqa: E402
from spec_decode.experiment import (  # noqa: E402
    output_dir_for_run,
    resolve_run_id,
    should_skip_output,
    write_env_info,
    write_resolved_config,
)
from spec_decode.metrics import record_from_baseline, record_from_speculative, write_json  # noqa: E402
from spec_decode.model_loader import load_causal_lm, load_tokenizer  # noqa: E402
from spec_decode.profiler import (  # noqa: E402
    build_profile_summary,
    markdown_profile_report,
    summarize_profiler_events,
)
from spec_decode.speculative_engine import SpeculativeEngine  # noqa: E402


def print_kv(key: str, value: Any) -> None:
    print(f"{key:30} {value}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_profiler_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    raw = benchmark_cli.load_yaml_file(path)
    profiler = raw.get("profiler", raw)
    if not isinstance(profiler, dict):
        raise ValueError(f"profiler config must be a mapping: {path}")
    return profiler


def read_prompt(args: argparse.Namespace, parser: argparse.ArgumentParser) -> str:
    if args.prompt:
        return args.prompt
    if args.prompt_file:
        prompts = [line.strip() for line in args.prompt_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not prompts:
            parser.error(f"prompt file is empty: {args.prompt_file}")
        return prompts[0]
    parser.error("provide --prompt or --prompt-file")
    raise AssertionError("unreachable")


def profiler_settings(args: argparse.Namespace) -> dict[str, Any]:
    raw = read_profiler_config(args.profiler_config)
    return {
        "record_shapes": bool(args.record_shapes if args.record_shapes is not None else raw.get("record_shapes", False)),
        "profile_memory": bool(args.profile_memory if args.profile_memory is not None else raw.get("profile_memory", True)),
        "with_stack": bool(args.with_stack if args.with_stack is not None else raw.get("with_stack", False)),
        "export_chrome_trace": bool(
            args.export_chrome_trace if args.export_chrome_trace is not None else raw.get("export_chrome_trace", True)
        ),
        "top_ops": int(args.top_ops if args.top_ops is not None else raw.get("top_ops", 20)),
    }


def profile_generation(
    *,
    name: str,
    engine: Any,
    call,
    output_dir: Path,
    settings: dict[str, Any],
) -> tuple[Any, float, list[dict[str, Any]], str | None]:
    activities = [torch.profiler.ProfilerActivity.CPU]
    device = _engine_device(engine)
    if device.type == "cuda" and torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)
        torch.cuda.synchronize(device)

    with torch.profiler.profile(
        activities=activities,
        record_shapes=settings["record_shapes"],
        profile_memory=settings["profile_memory"],
        with_stack=settings["with_stack"],
    ) as profiler:
        start = time.perf_counter()
        result = call()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_latency_s = time.perf_counter() - start

    top_ops = summarize_profiler_events(profiler.key_averages(), limit=settings["top_ops"])
    trace_path = None
    if settings["export_chrome_trace"]:
        trace_path = str(output_dir / f"{name}_trace.json")
        profiler.export_chrome_trace(trace_path)
    return result, wall_latency_s, top_ops, trace_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Profile baseline and speculative decoding with torch.profiler.")
    parser.add_argument("--profiler-config", type=Path, default=Path("configs/profiler/torch_profiler.yaml"))
    parser.add_argument("--config", type=Path, help="Model pair config.")
    parser.add_argument("--draft-config", type=Path, help="Single draft model config.")
    parser.add_argument("--target-config", type=Path, help="Single target model config.")
    parser.add_argument("--draft-model-path", type=Path, help="Draft model directory.")
    parser.add_argument("--target-model-path", type=Path, help="Target model directory.")
    parser.add_argument("--decode-config", type=Path, help="Decode config YAML.")
    parser.add_argument("--prompt", help="Prompt to profile.")
    parser.add_argument("--prompt-file", type=Path, help="Use the first non-empty prompt from this file.")
    parser.add_argument("--system-prompt", default=None, help="Optional system prompt for chat templates.")
    parser.add_argument("--draft-length", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-id", default=None, help="Stable experiment identifier saved to resolved_config.json.")
    parser.add_argument("--run-id-as-subdir", action="store_true", help="Write outputs under output_dir/run_id.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/profiler/latest"))
    parser.add_argument("--skip-existing", action="store_true", help="Skip if profiler output files already exist.")
    parser.add_argument("--no-env-info", action="store_true", help="Do not write env_info.json.")
    parser.add_argument("--top-ops", type=int, default=None)

    trace_group = parser.add_mutually_exclusive_group()
    trace_group.add_argument("--export-chrome-trace", dest="export_chrome_trace", action="store_true", default=None)
    trace_group.add_argument("--no-export-chrome-trace", dest="export_chrome_trace", action="store_false")

    shapes_group = parser.add_mutually_exclusive_group()
    shapes_group.add_argument("--record-shapes", dest="record_shapes", action="store_true", default=None)
    shapes_group.add_argument("--no-record-shapes", dest="record_shapes", action="store_false")

    memory_group = parser.add_mutually_exclusive_group()
    memory_group.add_argument("--profile-memory", dest="profile_memory", action="store_true", default=None)
    memory_group.add_argument("--no-profile-memory", dest="profile_memory", action="store_false")

    stack_group = parser.add_mutually_exclusive_group()
    stack_group.add_argument("--with-stack", dest="with_stack", action="store_true", default=None)
    stack_group.add_argument("--no-with-stack", dest="with_stack", action="store_false")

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
    args.mode = "all"
    args.model_config = None
    set_seed(args.seed)
    run_id = resolve_run_id(args.run_id, prefix="profiler")
    args.output_dir = output_dir_for_run(args.output_dir, run_id=run_id, use_run_id_subdir=args.run_id_as_subdir)
    if args.skip_existing and should_skip_output(
        args.output_dir,
        ["profile_summary.json", "profile_report.md", "resolved_config.json"],
    ):
        print(f"Skipping existing profiler output: {args.output_dir}")
        return 0

    prompt = read_prompt(args, parser)
    settings = profiler_settings(args)
    baseline_decode_config, spec_decode_config = benchmark_cli.load_decode_configs(
        args.decode_config,
        draft_length=args.draft_length,
        max_new_tokens=args.max_new_tokens,
        stop_on_eos=args.stop_on_eos,
    )
    draft_config, target_config, prompt_config = benchmark_cli.resolve_configs(args, parser)
    if draft_config is None:
        parser.error("profiling speculative decoding requires a draft model")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("== Profiler Config ==")
    print_kv("target", target_config.name)
    print_kv("draft", draft_config.name)
    print_kv("max_new_tokens", baseline_decode_config.max_new_tokens)
    print_kv("draft_length", spec_decode_config.draft_length)
    print_kv("warmup", args.warmup)
    print_kv("run_id", run_id)
    print_kv("output_dir", args.output_dir)

    tokenizer = load_tokenizer(target_config)
    target_model = load_causal_lm(target_config)
    baseline_engine = BaselineEngine(
        target_model,
        tokenizer,
        prompt_config=prompt_config,
        decode_config=baseline_decode_config,
    )
    for _ in range(args.warmup):
        baseline_engine.generate(prompt, max_new_tokens=baseline_decode_config.max_new_tokens)

    baseline_result, baseline_wall, baseline_top_ops, baseline_trace_path = profile_generation(
        name="baseline",
        engine=baseline_engine,
        call=lambda: baseline_engine.generate(prompt, max_new_tokens=baseline_decode_config.max_new_tokens),
        output_dir=args.output_dir,
        settings=settings,
    )
    baseline_record = record_from_baseline(
        baseline_result,
        prompt_index=0,
        repeat_index=0,
        max_new_tokens=baseline_decode_config.max_new_tokens,
        wall_latency_s=baseline_wall,
        cuda_latency_s=None,
    )

    draft_model = load_causal_lm(draft_config)
    speculative_engine = SpeculativeEngine(
        draft_model,
        target_model,
        tokenizer,
        prompt_config=prompt_config,
        decode_config=spec_decode_config,
    )
    for _ in range(args.warmup):
        speculative_engine.generate(
            prompt,
            max_new_tokens=spec_decode_config.max_new_tokens,
            draft_length=spec_decode_config.draft_length,
        )

    speculative_result, speculative_wall, speculative_top_ops, speculative_trace_path = profile_generation(
        name="speculative",
        engine=speculative_engine,
        call=lambda: speculative_engine.generate(
            prompt,
            max_new_tokens=spec_decode_config.max_new_tokens,
            draft_length=spec_decode_config.draft_length,
        ),
        output_dir=args.output_dir,
        settings=settings,
    )
    speculative_record = record_from_speculative(
        speculative_result,
        prompt_index=0,
        repeat_index=0,
        max_new_tokens=spec_decode_config.max_new_tokens,
        draft_length=spec_decode_config.draft_length,
        wall_latency_s=speculative_wall,
        cuda_latency_s=None,
    )

    summary = build_profile_summary(
        baseline_record=baseline_record,
        speculative_record=speculative_record,
        baseline_top_ops=baseline_top_ops,
        speculative_top_ops=speculative_top_ops,
        baseline_result=baseline_result,
        speculative_result=speculative_result,
        baseline_trace_path=baseline_trace_path,
        speculative_trace_path=speculative_trace_path,
    )

    write_json(args.output_dir / "baseline_result.json", baseline_result.to_dict())
    write_json(args.output_dir / "speculative_result.json", speculative_result.to_dict())
    write_json(args.output_dir / "baseline_top_ops.json", baseline_top_ops)
    write_json(args.output_dir / "speculative_top_ops.json", speculative_top_ops)
    write_json(args.output_dir / "profile_summary.json", summary)
    (args.output_dir / "profile_report.md").write_text(markdown_profile_report(summary), encoding="utf-8")
    write_resolved_config(
        args.output_dir,
        {
            "run_id": run_id,
            "script": "run_torch_profiler.py",
            "inputs": {
                "profiler_config": args.profiler_config,
                "config": args.config,
                "draft_config": args.draft_config,
                "target_config": args.target_config,
                "decode_config": args.decode_config,
                "prompt": args.prompt,
                "prompt_file": args.prompt_file,
            },
            "draft": benchmark_cli.config_to_dict(draft_config),
            "target": benchmark_cli.config_to_dict(target_config),
            "prompt": asdict(prompt_config),
            "decode": {
                "baseline": asdict(baseline_decode_config),
                "speculative": asdict(spec_decode_config),
            },
            "profiler": settings,
            "seed": args.seed,
            "output_dir": args.output_dir,
        },
    )
    if not args.no_env_info:
        write_env_info(args.output_dir, project_root=PROJECT_ROOT)

    print("\n== Profile Summary ==")
    print_kv("speedup", summary["comparison"]["speedup"])
    print_kv("acceptance_rate", summary["comparison"]["acceptance_rate"])
    print_kv("draft_share", summary["speculative_breakdown"]["draft_latency_share"])
    print_kv("target_verify_share", summary["speculative_breakdown"]["target_verify_latency_share"])
    print_kv("python_overhead_share", summary["speculative_breakdown"]["python_control_overhead_share"])
    print_kv("report", args.output_dir / "profile_report.md")
    return 0


def _engine_device(engine: Any) -> torch.device:
    for attr in ("target_model", "model", "draft_model"):
        model = getattr(engine, attr, None)
        if model is None:
            continue
        try:
            parameter = next(model.parameters())
        except StopIteration:
            continue
        return parameter.device
    return torch.device("cpu")


if __name__ == "__main__":
    raise SystemExit(main())
