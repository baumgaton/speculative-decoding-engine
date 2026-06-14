from __future__ import annotations

import time
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from spec_decode.metrics import (
    BenchmarkRecord,
    record_from_baseline,
    record_from_speculative,
    summarize_records,
    write_json,
    write_jsonl,
)


@dataclass(frozen=True)
class BenchmarkConfig:
    prompts: tuple[str, ...]
    max_new_tokens: int
    warmup: int = 1
    repeat: int = 3
    draft_length: int | None = None
    use_cuda_events: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "prompts", tuple(self.prompts))
        if not self.prompts:
            raise ValueError("prompts must not be empty")
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if self.warmup < 0:
            raise ValueError("warmup must be non-negative")
        if self.repeat <= 0:
            raise ValueError("repeat must be positive")
        if self.draft_length is not None and self.draft_length <= 0:
            raise ValueError("draft_length must be positive")


@dataclass(frozen=True)
class TimedGeneration:
    result: Any
    wall_latency_s: float
    cuda_latency_s: float | None


@dataclass(frozen=True)
class BenchmarkRunResult:
    records: list[BenchmarkRecord]
    generation_trace: list[dict[str, Any]]
    summary: dict[str, Any]


def run_baseline_benchmark(engine: Any, config: BenchmarkConfig) -> BenchmarkRunResult:
    _run_warmup(
        lambda prompt: engine.generate(prompt, max_new_tokens=config.max_new_tokens),
        config,
    )

    records: list[BenchmarkRecord] = []
    trace: list[dict[str, Any]] = []
    for repeat_index in range(config.repeat):
        for prompt_index, prompt in enumerate(config.prompts):
            timed = timed_generation(
                lambda prompt=prompt: engine.generate(prompt, max_new_tokens=config.max_new_tokens),
                engine=engine,
                use_cuda_events=config.use_cuda_events,
            )
            record = record_from_baseline(
                timed.result,
                prompt_index=prompt_index,
                repeat_index=repeat_index,
                max_new_tokens=config.max_new_tokens,
                wall_latency_s=timed.wall_latency_s,
                cuda_latency_s=timed.cuda_latency_s,
            )
            records.append(record)
            trace.append(_generation_trace_entry(record, timed.result))
    return build_run_result(records, trace)


def run_speculative_benchmark(engine: Any, config: BenchmarkConfig) -> BenchmarkRunResult:
    if config.draft_length is None:
        raise ValueError("draft_length is required for speculative benchmark")

    _run_warmup(
        lambda prompt: engine.generate(
            prompt,
            max_new_tokens=config.max_new_tokens,
            draft_length=config.draft_length,
        ),
        config,
    )

    records: list[BenchmarkRecord] = []
    trace: list[dict[str, Any]] = []
    for repeat_index in range(config.repeat):
        for prompt_index, prompt in enumerate(config.prompts):
            timed = timed_generation(
                lambda prompt=prompt: engine.generate(
                    prompt,
                    max_new_tokens=config.max_new_tokens,
                    draft_length=config.draft_length,
                ),
                engine=engine,
                use_cuda_events=config.use_cuda_events,
            )
            record = record_from_speculative(
                timed.result,
                prompt_index=prompt_index,
                repeat_index=repeat_index,
                max_new_tokens=config.max_new_tokens,
                draft_length=config.draft_length,
                wall_latency_s=timed.wall_latency_s,
                cuda_latency_s=timed.cuda_latency_s,
            )
            records.append(record)
            trace.append(_generation_trace_entry(record, timed.result))
    return build_run_result(records, trace)


def build_run_result(
    records: list[BenchmarkRecord],
    generation_trace: list[dict[str, Any]],
) -> BenchmarkRunResult:
    return BenchmarkRunResult(
        records=records,
        generation_trace=generation_trace,
        summary=summarize_records(records),
    )


def merge_benchmark_results(results: list[BenchmarkRunResult]) -> BenchmarkRunResult:
    records: list[BenchmarkRecord] = []
    trace: list[dict[str, Any]] = []
    for result in results:
        records.extend(result.records)
        trace.extend(result.generation_trace)
    return build_run_result(records, trace)


def write_benchmark_outputs(output_dir: str | Path, result: BenchmarkRunResult) -> None:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    write_jsonl(path / "metrics.jsonl", result.records)
    write_json(path / "summary.json", result.summary)
    write_json(path / "generation_trace.json", result.generation_trace)


def timed_generation(
    call: Callable[[], Any],
    *,
    engine: Any,
    use_cuda_events: bool = True,
) -> TimedGeneration:
    device = _engine_device(engine)
    use_events = use_cuda_events and device.type == "cuda" and torch.cuda.is_available()

    if use_events:
        torch.cuda.synchronize(device)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        with torch.cuda.device(device):
            start_event.record()
            wall_start = time.perf_counter()
            result = call()
            end_event.record()
        torch.cuda.synchronize(device)
        return TimedGeneration(
            result=result,
            wall_latency_s=time.perf_counter() - wall_start,
            cuda_latency_s=float(start_event.elapsed_time(end_event) / 1000.0),
        )

    wall_start = time.perf_counter()
    result = call()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return TimedGeneration(
        result=result,
        wall_latency_s=time.perf_counter() - wall_start,
        cuda_latency_s=None,
    )


def _run_warmup(generate: Callable[[str], Any], config: BenchmarkConfig) -> None:
    for _ in range(config.warmup):
        for prompt in config.prompts:
            generate(prompt)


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


def _generation_trace_entry(record: BenchmarkRecord, result: Any) -> dict[str, Any]:
    result_dict = _result_to_dict(result)
    entry = {
        "mode": record.mode,
        "prompt_index": record.prompt_index,
        "repeat_index": record.repeat_index,
        "prompt": record.prompt,
        "generated_text": getattr(result, "generated_text", result_dict.get("generated_text", "")),
        "full_text": getattr(result, "full_text", result_dict.get("full_text", "")),
        "generated_token_ids": getattr(
            result,
            "generated_token_ids",
            result_dict.get("generated_token_ids", []),
        ),
        "metrics": result_dict.get("metrics", {}),
    }
    if "steps" in result_dict:
        entry["steps"] = result_dict["steps"]
    return entry


def _result_to_dict(result: Any) -> dict[str, Any]:
    if hasattr(result, "to_dict"):
        return result.to_dict()
    if is_dataclass(result):
        return asdict(result)
    data: dict[str, Any] = {}
    for name in ("generated_text", "full_text", "generated_token_ids", "steps"):
        if hasattr(result, name):
            data[name] = getattr(result, name)
    if hasattr(result, "metrics"):
        metrics = getattr(result, "metrics")
        data["metrics"] = asdict(metrics) if is_dataclass(metrics) else vars(metrics)
    return data
