from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class BenchmarkRecord:
    mode: str
    prompt_index: int
    repeat_index: int
    prompt: str
    max_new_tokens: int
    draft_length: int | None
    prompt_tokens: int
    generated_tokens: int
    total_tokens: int
    target_forward_count: int
    draft_forward_count: int
    proposed_tokens: int
    accepted_tokens: int
    accepted_tokens_per_step: list[int]
    acceptance_rate: float | None
    accepted_tokens_per_step_mean: float | None
    tokens_per_target_forward: float | None
    ttft_s: float | None
    tpot_s: float | None
    tokens_per_second: float
    total_latency_s: float
    wall_latency_s: float
    cuda_latency_s: float | None
    draft_latency_s: float | None
    target_verify_latency_s: float | None
    peak_memory_bytes: int | None
    stop_reason: str | None
    model_forward_latency_s: float | None = None
    python_control_overhead_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BenchmarkRecord":
        names = {field.name for field in fields(cls)}
        filtered = {key: value for key, value in data.items() if key in names}
        return cls(**filtered)


def record_from_baseline(
    result: Any,
    *,
    prompt_index: int,
    repeat_index: int,
    max_new_tokens: int,
    wall_latency_s: float,
    cuda_latency_s: float | None = None,
) -> BenchmarkRecord:
    metrics = result.metrics
    forward_latencies = list(getattr(metrics, "forward_latencies_s", []))
    model_forward_latency = sum(forward_latencies) if forward_latencies else None
    control_overhead = (
        float(metrics.total_latency_s) - model_forward_latency
        if model_forward_latency is not None
        else None
    )
    return BenchmarkRecord(
        mode="baseline",
        prompt_index=prompt_index,
        repeat_index=repeat_index,
        prompt=result.prompt,
        max_new_tokens=max_new_tokens,
        draft_length=None,
        prompt_tokens=int(metrics.prompt_tokens),
        generated_tokens=int(metrics.generated_tokens),
        total_tokens=int(metrics.total_tokens),
        target_forward_count=int(metrics.target_forward_count),
        draft_forward_count=0,
        proposed_tokens=0,
        accepted_tokens=0,
        accepted_tokens_per_step=[],
        acceptance_rate=None,
        accepted_tokens_per_step_mean=None,
        tokens_per_target_forward=None,
        ttft_s=metrics.ttft_s,
        tpot_s=metrics.tpot_s,
        tokens_per_second=float(metrics.tokens_per_second),
        total_latency_s=float(metrics.total_latency_s),
        wall_latency_s=wall_latency_s,
        cuda_latency_s=cuda_latency_s,
        draft_latency_s=None,
        target_verify_latency_s=None,
        peak_memory_bytes=metrics.peak_memory_bytes,
        stop_reason=metrics.stop_reason,
        model_forward_latency_s=model_forward_latency,
        python_control_overhead_s=control_overhead,
    )


def record_from_speculative(
    result: Any,
    *,
    prompt_index: int,
    repeat_index: int,
    max_new_tokens: int,
    draft_length: int,
    wall_latency_s: float,
    cuda_latency_s: float | None = None,
) -> BenchmarkRecord:
    metrics = result.metrics
    accepted_steps = list(metrics.accepted_tokens_per_step)
    model_forward_latency = float(metrics.draft_latency_s) + float(metrics.target_verify_latency_s)
    ttft_s = _speculative_ttft_s(result)
    generated_tokens = int(metrics.generated_tokens)
    tpot_s = (
        (float(metrics.total_latency_s) - ttft_s) / (generated_tokens - 1)
        if ttft_s is not None and generated_tokens > 1
        else None
    )
    return BenchmarkRecord(
        mode="speculative",
        prompt_index=prompt_index,
        repeat_index=repeat_index,
        prompt=result.prompt,
        max_new_tokens=max_new_tokens,
        draft_length=draft_length,
        prompt_tokens=int(metrics.prompt_tokens),
        generated_tokens=generated_tokens,
        total_tokens=int(metrics.total_tokens),
        target_forward_count=int(metrics.target_forward_count),
        draft_forward_count=int(metrics.draft_forward_count),
        proposed_tokens=int(metrics.proposed_tokens),
        accepted_tokens=int(metrics.accepted_tokens),
        accepted_tokens_per_step=accepted_steps,
        acceptance_rate=float(metrics.acceptance_rate),
        accepted_tokens_per_step_mean=_mean(accepted_steps),
        tokens_per_target_forward=float(metrics.tokens_per_target_forward),
        ttft_s=ttft_s,
        tpot_s=tpot_s,
        tokens_per_second=float(metrics.tokens_per_second),
        total_latency_s=float(metrics.total_latency_s),
        wall_latency_s=wall_latency_s,
        cuda_latency_s=cuda_latency_s,
        draft_latency_s=float(metrics.draft_latency_s),
        target_verify_latency_s=float(metrics.target_verify_latency_s),
        peak_memory_bytes=metrics.peak_memory_bytes,
        stop_reason=metrics.stop_reason,
        model_forward_latency_s=model_forward_latency,
        python_control_overhead_s=float(metrics.total_latency_s) - model_forward_latency,
    )


def summarize_records(records: Iterable[BenchmarkRecord]) -> dict[str, Any]:
    grouped: dict[str, list[BenchmarkRecord]] = {}
    for record in records:
        grouped.setdefault(record.mode, []).append(record)

    by_mode = {mode: _summarize_mode(mode_records) for mode, mode_records in sorted(grouped.items())}
    summary: dict[str, Any] = {
        "record_count": sum(mode_summary["count"] for mode_summary in by_mode.values()),
        "modes": by_mode,
        "comparison": _compare_modes(by_mode),
    }
    return summary


def write_jsonl(path: str | Path, records: Iterable[BenchmarkRecord]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[BenchmarkRecord]:
    records: list[BenchmarkRecord] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(BenchmarkRecord.from_dict(json.loads(stripped)))
    return records


def write_json(path: str | Path, data: Any) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _summarize_mode(records: list[BenchmarkRecord]) -> dict[str, Any]:
    prompt_indices = sorted({record.prompt_index for record in records})
    draft_lengths = sorted(
        {record.draft_length for record in records if record.draft_length is not None}
    )
    summary = {
        "count": len(records),
        "prompt_count": len(prompt_indices),
        "repeat_count": len({record.repeat_index for record in records}),
        "draft_lengths": draft_lengths,
        "prompt_tokens_avg": _mean(record.prompt_tokens for record in records),
        "generated_tokens_avg": _mean(record.generated_tokens for record in records),
        "target_forward_count_avg": _mean(record.target_forward_count for record in records),
        "draft_forward_count_avg": _mean(record.draft_forward_count for record in records),
        "total_latency_s_avg": _mean(record.total_latency_s for record in records),
        "wall_latency_s_avg": _mean(record.wall_latency_s for record in records),
        "cuda_latency_s_avg": _mean_optional(record.cuda_latency_s for record in records),
        "ttft_s_avg": _mean_optional(record.ttft_s for record in records),
        "tpot_s_avg": _mean_optional(record.tpot_s for record in records),
        "tokens_per_second_avg": _mean(record.tokens_per_second for record in records),
        "tokens_per_target_forward_avg": _mean_optional(
            record.tokens_per_target_forward for record in records
        ),
        "acceptance_rate_avg": _mean_optional(record.acceptance_rate for record in records),
        "accepted_tokens_per_step_avg": _mean_optional(
            record.accepted_tokens_per_step_mean for record in records
        ),
        "proposed_tokens_avg": _mean(record.proposed_tokens for record in records),
        "accepted_tokens_avg": _mean(record.accepted_tokens for record in records),
        "draft_latency_s_avg": _mean_optional(record.draft_latency_s for record in records),
        "target_verify_latency_s_avg": _mean_optional(
            record.target_verify_latency_s for record in records
        ),
        "model_forward_latency_s_avg": _mean_optional(
            record.model_forward_latency_s for record in records
        ),
        "python_control_overhead_s_avg": _mean_optional(
            record.python_control_overhead_s for record in records
        ),
        "peak_memory_bytes_avg": _mean_optional(record.peak_memory_bytes for record in records),
        "peak_memory_bytes_max": _max_optional(record.peak_memory_bytes for record in records),
    }
    return summary


def _compare_modes(by_mode: dict[str, dict[str, Any]]) -> dict[str, Any]:
    baseline = by_mode.get("baseline")
    speculative = by_mode.get("speculative")
    comparison: dict[str, Any] = {
        "speedup": None,
        "tokens_per_second_speedup": None,
        "target_forward_reduction": None,
        "memory_overhead_bytes": None,
        "memory_overhead_ratio": None,
        "acceptance_rate": None,
    }
    if not baseline or not speculative:
        return comparison

    baseline_latency = baseline["wall_latency_s_avg"]
    speculative_latency = speculative["wall_latency_s_avg"]
    baseline_tps = baseline["tokens_per_second_avg"]
    speculative_tps = speculative["tokens_per_second_avg"]
    baseline_target_forwards = baseline["target_forward_count_avg"]
    speculative_target_forwards = speculative["target_forward_count_avg"]
    baseline_memory = baseline["peak_memory_bytes_avg"]
    speculative_memory = speculative["peak_memory_bytes_avg"]

    comparison["speedup"] = _ratio(baseline_latency, speculative_latency)
    comparison["tokens_per_second_speedup"] = _ratio(speculative_tps, baseline_tps)
    comparison["target_forward_reduction"] = (
        1.0 - (speculative_target_forwards / baseline_target_forwards)
        if baseline_target_forwards
        else None
    )
    comparison["acceptance_rate"] = speculative["acceptance_rate_avg"]
    if baseline_memory is not None and speculative_memory is not None:
        comparison["memory_overhead_bytes"] = speculative_memory - baseline_memory
        comparison["memory_overhead_ratio"] = (
            (speculative_memory / baseline_memory) - 1.0 if baseline_memory else None
        )
    return comparison


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator in {None, 0}:
        return None
    return numerator / denominator


def _mean(values: Iterable[float | int]) -> float:
    materialized = [float(value) for value in values]
    if not materialized:
        return 0.0
    return statistics.fmean(materialized)


def _mean_optional(values: Iterable[float | int | None]) -> float | None:
    materialized = [float(value) for value in values if value is not None]
    if not materialized:
        return None
    return statistics.fmean(materialized)


def _max_optional(values: Iterable[float | int | None]) -> float | int | None:
    materialized = [value for value in values if value is not None]
    if not materialized:
        return None
    return max(materialized)


def _speculative_ttft_s(result: Any) -> float | None:
    steps = list(getattr(result, "steps", []))
    if not steps:
        return None
    first_step = steps[0]
    draft_latency = _field_or_key(first_step, "draft_latency_s")
    target_latency = _field_or_key(first_step, "target_verify_latency_s")
    if draft_latency is None or target_latency is None:
        return None
    return float(draft_latency) + float(target_latency)


def _field_or_key(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)
