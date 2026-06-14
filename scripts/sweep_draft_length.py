#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

import benchmark_decode as benchmark_cli  # noqa: E402
from spec_decode.baseline_engine import BaselineEngine  # noqa: E402
from spec_decode.benchmark import (  # noqa: E402
    BenchmarkConfig,
    merge_benchmark_results,
    run_baseline_benchmark,
    run_speculative_benchmark,
    write_benchmark_outputs,
)
from spec_decode.config import load_yaml_file  # noqa: E402
from spec_decode.experiment import (  # noqa: E402
    output_dir_for_run,
    resolve_run_id,
    should_skip_output,
    write_env_info,
    write_resolved_config,
)
from spec_decode.metrics import write_json  # noqa: E402
from spec_decode.model_loader import load_causal_lm, load_tokenizer  # noqa: E402
from spec_decode.speculative_engine import SpeculativeEngine  # noqa: E402
from spec_decode.sweep import (  # noqa: E402
    SweepRun,
    parse_float_list,
    parse_int_list,
    write_sweep_outputs,
)


def print_kv(key: str, value: Any) -> None:
    print(f"{key:30} {value}")


def load_sweep_config(path: Path) -> dict[str, Any]:
    raw = load_yaml_file(path)
    if not isinstance(raw.get("prompt_sets", []), list):
        raise ValueError("sweep config prompt_sets must be a list")
    return raw


def resolve_prompt_sets(raw: dict[str, Any], selected: list[str] | None) -> list[dict[str, Any]]:
    prompt_sets = list(raw.get("prompt_sets", []))
    if not prompt_sets:
        raise ValueError("sweep config must include at least one prompt set")
    if selected:
        wanted = set(selected)
        prompt_sets = [item for item in prompt_sets if item.get("name") in wanted]
    if not prompt_sets:
        raise ValueError("no prompt sets matched --prompt-set")

    resolved = []
    for item in prompt_sets:
        if not isinstance(item, dict):
            raise ValueError("each prompt set must be a mapping")
        name = str(item.get("name") or "")
        prompt_type = str(item.get("type") or item.get("prompt_type") or name)
        prompt_file = item.get("path") or item.get("prompt_file")
        if not name or prompt_file is None:
            raise ValueError("prompt set requires name and path")
        resolved.append(
            {
                "name": name,
                "type": prompt_type,
                "path": _project_path(prompt_file),
            }
        )
    return resolved


def read_prompt_file(path: Path) -> list[str]:
    prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not prompts:
        raise ValueError(f"prompt file is empty: {path}")
    return prompts


def resolve_draft_lengths(args: argparse.Namespace, raw: dict[str, Any]) -> list[int]:
    if args.draft_lengths is not None:
        return parse_int_list(args.draft_lengths)
    sweep = raw.get("sweep") or {}
    values = sweep.get("draft_lengths", [2, 4, 8])
    return [int(value) for value in values]


def resolve_temperatures(args: argparse.Namespace, raw: dict[str, Any]) -> list[float]:
    if args.temperatures is not None:
        return parse_float_list(args.temperatures)
    sweep = raw.get("sweep") or {}
    return [float(value) for value in sweep.get("temperatures", [0.0])]


def resolve_benchmark_value(args_value: Any, raw: dict[str, Any], key: str, default: Any) -> Any:
    if args_value is not None:
        return args_value
    benchmark = raw.get("benchmark") or {}
    return benchmark.get(key, default)


def _project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sweep draft_length and prompt types for speculative decoding.")
    parser.add_argument("--sweep-config", type=Path, default=Path("configs/benchmark/draft_length_sweep.yaml"))
    parser.add_argument("--prompt-set", action="append", help="Prompt set name to run; can be repeated.")
    parser.add_argument("--draft-lengths", help="Comma-separated draft lengths, e.g. 2,4,8.")
    parser.add_argument("--temperatures", help="Comma-separated temperatures, e.g. 0.0,0.7.")

    parser.add_argument("--config", type=Path, help="Model pair config.")
    parser.add_argument("--model-config", type=Path, help="Single target model config; not valid for sweep.")
    parser.add_argument("--draft-config", type=Path, help="Single draft model config.")
    parser.add_argument("--target-config", type=Path, help="Single target model config.")
    parser.add_argument("--draft-model-path", type=Path, help="Draft model directory.")
    parser.add_argument("--target-model-path", type=Path, help="Target model directory.")
    parser.add_argument("--decode-config", type=Path, help="Decode config YAML.")
    parser.add_argument("--system-prompt", default=None, help="Optional system prompt for chat templates.")
    parser.add_argument("--spec-mode", choices=["greedy", "sampling"], default=None, help="Override speculative decode mode.")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override max_new_tokens.")
    parser.add_argument("--top-p", type=float, default=None, help="Nucleus sampling probability for sampling sweep.")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k sampling cutoff for sampling sweep.")
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--repeat", type=int, default=None)
    parser.add_argument("--dtype", default=None, help="Override model dtype.")
    parser.add_argument("--device", default=None, help="Override model device.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-id", default=None, help="Stable experiment identifier saved to resolved_config.json.")
    parser.add_argument("--run-id-as-subdir", action="store_true", help="Write outputs under output_dir/run_id.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sweep/draft_length"))
    parser.add_argument("--skip-existing", action="store_true", help="Skip if sweep output files already exist.")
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
    args.mode = "all"
    run_id = resolve_run_id(args.run_id, prefix="sweep")
    args.output_dir = output_dir_for_run(args.output_dir, run_id=run_id, use_run_id_subdir=args.run_id_as_subdir)
    if args.skip_existing and should_skip_output(
        args.output_dir,
        ["sweep_runs.json", "sweep_summary.json", "sweep_report.md"],
    ):
        print(f"Skipping existing sweep output: {args.output_dir}")
        return 0

    raw_sweep = load_sweep_config(args.sweep_config)
    prompt_sets = resolve_prompt_sets(raw_sweep, args.prompt_set)
    draft_lengths = resolve_draft_lengths(args, raw_sweep)
    temperatures = resolve_temperatures(args, raw_sweep)
    max_new_tokens = int(resolve_benchmark_value(args.max_new_tokens, raw_sweep, "max_new_tokens", 128))
    warmup = int(resolve_benchmark_value(args.warmup, raw_sweep, "warmup", 1))
    repeat = int(resolve_benchmark_value(args.repeat, raw_sweep, "repeat", 3))
    use_cuda_events = bool((raw_sweep.get("benchmark") or {}).get("use_cuda_events", True)) and not args.no_cuda_events

    benchmark_cli.set_seed(args.seed)
    draft_config, target_config, prompt_config = benchmark_cli.resolve_configs(args, parser)
    baseline_decode_config, spec_decode_config = benchmark_cli.load_decode_configs(
        args.decode_config,
        draft_length=draft_lengths[0],
        max_new_tokens=max_new_tokens,
        stop_on_eos=args.stop_on_eos,
        spec_mode=args.spec_mode,
        top_p=args.top_p,
        top_k=args.top_k,
    )

    print("== Sweep Config ==")
    print_kv("sweep_config", args.sweep_config)
    print_kv("target", target_config.name)
    print_kv("draft", None if draft_config is None else draft_config.name)
    print_kv("prompt_sets", ", ".join(item["name"] for item in prompt_sets))
    print_kv("draft_lengths", draft_lengths)
    print_kv("temperatures", temperatures)
    print_kv("max_new_tokens", max_new_tokens)
    print_kv("warmup", warmup)
    print_kv("repeat", repeat)
    print_kv("run_id", run_id)
    print_kv("output_dir", args.output_dir)

    if draft_config is None:
        raise RuntimeError("sweep requires a draft model")

    tokenizer = load_tokenizer(target_config)
    target_model = load_causal_lm(target_config)
    baseline_engine = BaselineEngine(
        target_model,
        tokenizer,
        prompt_config=prompt_config,
        decode_config=baseline_decode_config,
    )

    prompt_cache: dict[str, tuple[dict[str, Any], list[str]]] = {}
    baseline_results: dict[str, Any] = {}
    for prompt_set in prompt_sets:
        prompts = read_prompt_file(prompt_set["path"])
        prompt_cache[prompt_set["name"]] = (prompt_set, prompts)
        print(f"\n== Prompt Set: {prompt_set['name']} ==")
        baseline_config = BenchmarkConfig(
            prompts=tuple(prompts),
            max_new_tokens=max_new_tokens,
            warmup=warmup,
            repeat=repeat,
            draft_length=None,
            use_cuda_events=use_cuda_events,
        )
        baseline_results[prompt_set["name"]] = run_baseline_benchmark(baseline_engine, baseline_config)

    draft_model = load_causal_lm(draft_config)
    sweep_runs: list[SweepRun] = []
    for prompt_set_name, (prompt_set, prompts) in prompt_cache.items():
        baseline_result = baseline_results[prompt_set_name]
        for temperature in temperatures:
            for draft_length in draft_lengths:
                experiment_run_id = f"{prompt_set['name']}_k{draft_length}_t{_temperature_id(temperature)}"
                print(f"running {experiment_run_id}")
                run_decode_config = replace(
                    spec_decode_config,
                    draft_length=draft_length,
                    mode=args.spec_mode or ("sampling" if temperature > 0.0 else spec_decode_config.mode),
                    temperature=temperature,
                )
                speculative_engine = SpeculativeEngine(
                    draft_model,
                    target_model,
                    tokenizer,
                    prompt_config=prompt_config,
                    decode_config=run_decode_config,
                )
                spec_config = BenchmarkConfig(
                    prompts=tuple(prompts),
                    max_new_tokens=max_new_tokens,
                    warmup=warmup,
                    repeat=repeat,
                    draft_length=draft_length,
                    use_cuda_events=use_cuda_events,
                )
                spec_result = run_speculative_benchmark(speculative_engine, spec_config)
                merged = merge_benchmark_results([baseline_result, spec_result])
                run_output_dir = args.output_dir / prompt_set["name"] / f"k{draft_length}" / f"t{_temperature_id(temperature)}"
                write_benchmark_outputs(run_output_dir, merged)
                write_json(
                    run_output_dir / "resolved_config.json",
                    {
                        "run_id": experiment_run_id,
                        "sweep_run_id": run_id,
                        "prompt_set": {
                            "name": prompt_set["name"],
                            "type": prompt_set["type"],
                            "path": str(prompt_set["path"]),
                        },
                        "draft_length": draft_length,
                        "temperature": temperature,
                        "draft": benchmark_cli.config_to_dict(draft_config),
                        "target": benchmark_cli.config_to_dict(target_config),
                        "prompt": asdict(prompt_config),
                        "decode": {
                            "baseline": asdict(baseline_decode_config),
                            "speculative": asdict(run_decode_config),
                        },
                        "benchmark": asdict(spec_config),
                    },
                )
                sweep_runs.append(
                    SweepRun(
                        run_id=experiment_run_id,
                        prompt_set=prompt_set["name"],
                        prompt_type=prompt_set["type"],
                        draft_length=draft_length,
                        temperature=temperature,
                        output_dir=str(run_output_dir),
                        summary=merged.summary,
                        decode_mode=run_decode_config.mode,
                        top_p=run_decode_config.top_p,
                        top_k=run_decode_config.top_k,
                    )
                )

    summary = write_sweep_outputs(args.output_dir, sweep_runs)
    write_resolved_config(
        args.output_dir,
        {
            "run_id": run_id,
            "script": "sweep_draft_length.py",
            "inputs": {
                "sweep_config": args.sweep_config,
                "prompt_set": args.prompt_set,
                "draft_lengths": args.draft_lengths,
                "temperatures": args.temperatures,
                "config": args.config,
                "draft_config": args.draft_config,
                "target_config": args.target_config,
                "decode_config": args.decode_config,
            },
            "prompt_sets": prompt_sets,
            "draft_lengths": draft_lengths,
            "temperatures": temperatures,
            "draft": benchmark_cli.config_to_dict(draft_config),
            "target": benchmark_cli.config_to_dict(target_config),
            "prompt": asdict(prompt_config),
            "decode": {
                "baseline": asdict(baseline_decode_config),
                "speculative": asdict(spec_decode_config),
            },
            "benchmark": {
                "max_new_tokens": max_new_tokens,
                "warmup": warmup,
                "repeat": repeat,
                "use_cuda_events": use_cuda_events,
            },
            "seed": args.seed,
            "output_dir": args.output_dir,
        },
    )
    if not args.no_env_info:
        write_env_info(args.output_dir, project_root=PROJECT_ROOT)
    print("\n== Sweep Summary ==")
    print_kv("runs", summary["run_count"])
    print_kv("average_speedup", summary["insights"]["average_speedup"])
    best = summary["insights"]["best_speedup_case"]
    print_kv("best_speedup_case", None if best is None else best["run_id"])
    print_kv("failure_case_count", summary["insights"]["failure_case_count"])
    print_kv("report", args.output_dir / "sweep_report.md")
    return 0


def _temperature_id(value: float) -> str:
    return str(value).replace(".", "p").replace("-", "m")


if __name__ == "__main__":
    raise SystemExit(main())
