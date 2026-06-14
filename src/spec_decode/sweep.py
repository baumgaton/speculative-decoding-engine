from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from spec_decode.metrics import write_json


@dataclass(frozen=True)
class SweepRun:
    run_id: str
    prompt_set: str
    prompt_type: str
    draft_length: int
    temperature: float
    output_dir: str
    summary: dict[str, Any]
    decode_mode: str = "greedy"
    top_p: float | None = None
    top_k: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_sweep_summary(runs: Iterable[SweepRun]) -> dict[str, Any]:
    materialized = list(runs)
    experiment_rows = [_experiment_row(run) for run in materialized]
    draft_length_table = _group_rows(experiment_rows, key="draft_length")
    prompt_type_table = _group_rows(experiment_rows, key="prompt_type")
    temperature_table = _group_rows(experiment_rows, key="temperature")
    speedups = [row["speedup"] for row in experiment_rows if row["speedup"] is not None]
    acceptance_and_speedup = [
        (row["acceptance_rate"], row["speedup"])
        for row in experiment_rows
        if row["acceptance_rate"] is not None and row["speedup"] is not None
    ]
    failure_cases = [
        row
        for row in experiment_rows
        if row["speedup"] is not None and row["speedup"] < 1.0
    ]
    low_acceptance_cases = [
        row
        for row in experiment_rows
        if row["acceptance_rate"] is not None and row["acceptance_rate"] < 0.3
    ]

    return {
        "run_count": len(experiment_rows),
        "experiment_table": experiment_rows,
        "draft_length_table": draft_length_table,
        "prompt_type_table": prompt_type_table,
        "temperature_table": temperature_table,
        "correlation": {
            "acceptance_rate_vs_speedup": _pearson(acceptance_and_speedup),
        },
        "insights": {
            "best_speedup_case": _max_by(experiment_rows, "speedup"),
            "average_speedup": statistics.fmean(speedups) if speedups else None,
            "failure_case_count": len(failure_cases),
            "failure_cases": failure_cases,
            "low_acceptance_case_count": len(low_acceptance_cases),
            "low_acceptance_cases": low_acceptance_cases,
        },
    }


def write_sweep_outputs(output_dir: str | Path, runs: list[SweepRun]) -> dict[str, Any]:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    summary = build_sweep_summary(runs)
    write_json(path / "sweep_runs.json", [run.to_dict() for run in runs])
    write_json(path / "sweep_summary.json", summary)
    (path / "sweep_report.md").write_text(markdown_sweep_report(summary), encoding="utf-8")
    return summary


def markdown_sweep_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Sweep Report",
        "",
        "## Draft Length Vs Acceptance",
        "",
        _markdown_table(
            summary["draft_length_table"],
            columns=[
                "draft_length",
                "run_count",
                "speedup_avg",
                "acceptance_rate_avg",
                "target_forward_reduction_avg",
                "memory_overhead_bytes_avg",
            ],
        ),
        "",
        "## Draft Length Vs Speedup",
        "",
        _markdown_table(
            summary["draft_length_table"],
            columns=[
                "draft_length",
                "speedup_avg",
                "speedup_max",
                "speedup_min",
                "tokens_per_second_speedup_avg",
            ],
        ),
        "",
        "## Prompt Type Vs Speedup",
        "",
        _markdown_table(
            summary["prompt_type_table"],
            columns=[
                "prompt_type",
                "run_count",
                "speedup_avg",
                "acceptance_rate_avg",
                "target_forward_reduction_avg",
                "memory_overhead_ratio_avg",
            ],
        ),
        "",
        "## Temperature Vs Speedup",
        "",
        _markdown_table(
            summary["temperature_table"],
            columns=[
                "temperature",
                "run_count",
                "speedup_avg",
                "acceptance_rate_avg",
                "target_forward_reduction_avg",
            ],
        ),
        "",
        "## Experiment Rows",
        "",
        _markdown_table(
            summary["experiment_table"],
            columns=[
                "run_id",
                "decode_mode",
                "prompt_type",
                "draft_length",
                "temperature",
                "speedup",
                "acceptance_rate",
                "target_forward_reduction",
                "memory_overhead_bytes",
            ],
        ),
        "",
        "## Notes",
        "",
        f"- average_speedup: {_fmt(summary['insights']['average_speedup'])}",
        f"- best_speedup_case: {_fmt_run(summary['insights']['best_speedup_case'])}",
        f"- failure_case_count: {summary['insights']['failure_case_count']}",
        f"- low_acceptance_case_count: {summary['insights']['low_acceptance_case_count']}",
        f"- acceptance_rate_vs_speedup_correlation: {_fmt(summary['correlation']['acceptance_rate_vs_speedup'])}",
        "",
    ]
    return "\n".join(lines)


def parse_int_list(value: str) -> list[int]:
    parsed = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not parsed:
        raise ValueError("expected at least one integer")
    if any(item <= 0 for item in parsed):
        raise ValueError("draft lengths must be positive")
    return parsed


def parse_float_list(value: str) -> list[float]:
    parsed = [float(part.strip()) for part in value.split(",") if part.strip()]
    if not parsed:
        raise ValueError("expected at least one float")
    return parsed


def _experiment_row(run: SweepRun) -> dict[str, Any]:
    comparison = run.summary.get("comparison", {})
    modes = run.summary.get("modes", {})
    baseline = modes.get("baseline", {})
    speculative = modes.get("speculative", {})
    return {
        "run_id": run.run_id,
        "prompt_set": run.prompt_set,
        "prompt_type": run.prompt_type,
        "draft_length": run.draft_length,
        "temperature": run.temperature,
        "decode_mode": run.decode_mode,
        "top_p": run.top_p,
        "top_k": run.top_k,
        "output_dir": run.output_dir,
        "speedup": comparison.get("speedup"),
        "tokens_per_second_speedup": comparison.get("tokens_per_second_speedup"),
        "target_forward_reduction": comparison.get("target_forward_reduction"),
        "memory_overhead_bytes": comparison.get("memory_overhead_bytes"),
        "memory_overhead_ratio": comparison.get("memory_overhead_ratio"),
        "acceptance_rate": comparison.get("acceptance_rate"),
        "baseline_latency_s": baseline.get("wall_latency_s_avg"),
        "speculative_latency_s": speculative.get("wall_latency_s_avg"),
        "baseline_tokens_per_second": baseline.get("tokens_per_second_avg"),
        "speculative_tokens_per_second": speculative.get("tokens_per_second_avg"),
        "accepted_tokens_per_step": speculative.get("accepted_tokens_per_step_avg"),
        "baseline_peak_memory_bytes": baseline.get("peak_memory_bytes_max"),
        "speculative_peak_memory_bytes": speculative.get("peak_memory_bytes_max"),
    }


def _group_rows(rows: list[dict[str, Any]], *, key: str) -> list[dict[str, Any]]:
    grouped: dict[Any, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row[key], []).append(row)

    table: list[dict[str, Any]] = []
    for group_value, group_rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        table.append(
            {
                key: group_value,
                "run_count": len(group_rows),
                "speedup_avg": _mean_optional(row["speedup"] for row in group_rows),
                "speedup_max": _max_optional(row["speedup"] for row in group_rows),
                "speedup_min": _min_optional(row["speedup"] for row in group_rows),
                "tokens_per_second_speedup_avg": _mean_optional(
                    row["tokens_per_second_speedup"] for row in group_rows
                ),
                "acceptance_rate_avg": _mean_optional(row["acceptance_rate"] for row in group_rows),
                "target_forward_reduction_avg": _mean_optional(
                    row["target_forward_reduction"] for row in group_rows
                ),
                "memory_overhead_bytes_avg": _mean_optional(
                    row["memory_overhead_bytes"] for row in group_rows
                ),
                "memory_overhead_ratio_avg": _mean_optional(
                    row["memory_overhead_ratio"] for row in group_rows
                ),
            }
        )
    return table


def _pearson(pairs: list[tuple[float, float]]) -> float | None:
    if len(pairs) < 2:
        return None
    xs = [pair[0] for pair in pairs]
    ys = [pair[1] for pair in pairs]
    x_mean = statistics.fmean(xs)
    y_mean = statistics.fmean(ys)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in pairs)
    x_variance = sum((x - x_mean) ** 2 for x in xs)
    y_variance = sum((y - y_mean) ** 2 for y in ys)
    denominator = math.sqrt(x_variance * y_variance)
    if denominator == 0:
        return None
    return numerator / denominator


def _markdown_table(rows: list[dict[str, Any]], *, columns: list[str]) -> str:
    if not rows:
        return "_No rows._"
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(_fmt(row.get(column)) for column in columns) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _fmt_run(row: dict[str, Any] | None) -> str:
    if row is None:
        return "n/a"
    compact = {
        "run_id": row["run_id"],
        "draft_length": row["draft_length"],
        "prompt_type": row["prompt_type"],
        "speedup": row["speedup"],
    }
    return json.dumps(compact, ensure_ascii=False)


def _max_by(rows: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    valid = [row for row in rows if row.get(key) is not None]
    if not valid:
        return None
    return max(valid, key=lambda row: row[key])


def _mean_optional(values: Iterable[float | int | None]) -> float | None:
    materialized = [float(value) for value in values if value is not None]
    if not materialized:
        return None
    return statistics.fmean(materialized)


def _max_optional(values: Iterable[float | int | None]) -> float | None:
    materialized = [float(value) for value in values if value is not None]
    if not materialized:
        return None
    return max(materialized)


def _min_optional(values: Iterable[float | int | None]) -> float | None:
    materialized = [float(value) for value in values if value is not None]
    if not materialized:
        return None
    return min(materialized)
