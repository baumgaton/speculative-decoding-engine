from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any, Iterable


def summarize_profiler_events(events: Iterable[Any], *, limit: int = 20) -> list[dict[str, Any]]:
    rows = [_event_to_row(event) for event in events]
    rows.sort(
        key=lambda row: (
            row["cuda_time_total_us"],
            row["cpu_time_total_us"],
        ),
        reverse=True,
    )
    return rows[:limit]


def build_profile_summary(
    *,
    baseline_record: Any,
    speculative_record: Any,
    baseline_top_ops: list[dict[str, Any]],
    speculative_top_ops: list[dict[str, Any]],
    baseline_result: Any | None = None,
    speculative_result: Any | None = None,
    baseline_trace_path: str | None = None,
    speculative_trace_path: str | None = None,
) -> dict[str, Any]:
    baseline = _to_dict(baseline_record)
    speculative = _to_dict(speculative_record)
    comparison = _comparison(baseline, speculative)
    breakdown = _speculative_breakdown(speculative)
    kv_cache = _kv_cache_proxy(speculative_result)
    conclusions = _conclusions(comparison, breakdown, kv_cache)

    return {
        "baseline": baseline,
        "speculative": speculative,
        "comparison": comparison,
        "speculative_breakdown": breakdown,
        "kv_cache_proxy": kv_cache,
        "profiler": {
            "baseline_trace_path": baseline_trace_path,
            "speculative_trace_path": speculative_trace_path,
            "baseline_top_ops": baseline_top_ops,
            "speculative_top_ops": speculative_top_ops,
        },
        "conclusions": conclusions,
        "generated_text": {
            "baseline": getattr(baseline_result, "generated_text", None),
            "speculative": getattr(speculative_result, "generated_text", None),
        },
    }


def markdown_profile_report(summary: dict[str, Any]) -> str:
    comparison = summary["comparison"]
    breakdown = summary["speculative_breakdown"]
    conclusions = summary["conclusions"]
    kv_cache = summary["kv_cache_proxy"]

    lines = [
        "# Profiling Report",
        "",
        "## Summary",
        "",
        "| metric | value |",
        "| --- | ---: |",
        f"| speedup | {_fmt(comparison['speedup'])} |",
        f"| tokens_per_second_speedup | {_fmt(comparison['tokens_per_second_speedup'])} |",
        f"| target_forward_reduction | {_fmt(comparison['target_forward_reduction'])} |",
        f"| acceptance_rate | {_fmt(comparison['acceptance_rate'])} |",
        f"| memory_overhead_bytes | {_fmt(comparison['memory_overhead_bytes'])} |",
        f"| memory_overhead_ratio | {_fmt(comparison['memory_overhead_ratio'])} |",
        "",
        "## Speculative Breakdown",
        "",
        "| component | seconds | share_of_total |",
        "| --- | ---: | ---: |",
        f"| draft | {_fmt(breakdown['draft_latency_s'])} | {_fmt(breakdown['draft_latency_share'])} |",
        f"| target_verify | {_fmt(breakdown['target_verify_latency_s'])} | {_fmt(breakdown['target_verify_latency_share'])} |",
        f"| python_control | {_fmt(breakdown['python_control_overhead_s'])} | {_fmt(breakdown['python_control_overhead_share'])} |",
        "",
        "## KV Cache Proxy",
        "",
        "| metric | value |",
        "| --- | ---: |",
        f"| step_count | {_fmt(kv_cache['step_count'])} |",
        f"| target_verify_token_work | {_fmt(kv_cache['target_verify_token_work'])} |",
        f"| average_context_length | {_fmt(kv_cache['average_context_length'])} |",
        f"| average_requested_draft_length | {_fmt(kv_cache['average_requested_draft_length'])} |",
        "",
        "## Questions",
        "",
        f"1. Target forward savings: {conclusions['target_forward_savings']}",
        f"2. Draft overhead: {conclusions['draft_overhead']}",
        f"3. Acceptance sensitivity: {conclusions['acceptance_sensitivity']}",
        f"4. Python overhead: {conclusions['python_overhead']}",
        f"5. Next optimization: {conclusions['next_optimization']}",
        "",
        "## Top Baseline Ops",
        "",
        _ops_table(summary["profiler"]["baseline_top_ops"]),
        "",
        "## Top Speculative Ops",
        "",
        _ops_table(summary["profiler"]["speculative_top_ops"]),
        "",
    ]
    return "\n".join(lines)


def _event_to_row(event: Any) -> dict[str, Any]:
    return {
        "key": str(_event_value(event, "key", default="unknown")),
        "count": int(_event_value(event, "count", default=0) or 0),
        "cpu_time_total_us": float(_event_value(event, "cpu_time_total", default=0.0) or 0.0),
        "self_cpu_time_total_us": float(_event_value(event, "self_cpu_time_total", default=0.0) or 0.0),
        "cuda_time_total_us": float(
            _event_value(event, "cuda_time_total", "device_time_total", default=0.0) or 0.0
        ),
        "self_cuda_time_total_us": float(
            _event_value(event, "self_cuda_time_total", "self_device_time_total", default=0.0) or 0.0
        ),
        "cpu_memory_usage": int(_event_value(event, "cpu_memory_usage", default=0) or 0),
        "cuda_memory_usage": int(
            _event_value(event, "cuda_memory_usage", "device_memory_usage", default=0) or 0
        ),
    }


def _comparison(baseline: dict[str, Any], speculative: dict[str, Any]) -> dict[str, Any]:
    baseline_latency = baseline.get("wall_latency_s")
    speculative_latency = speculative.get("wall_latency_s")
    baseline_tps = baseline.get("tokens_per_second")
    speculative_tps = speculative.get("tokens_per_second")
    baseline_forwards = baseline.get("target_forward_count")
    speculative_forwards = speculative.get("target_forward_count")
    baseline_memory = baseline.get("peak_memory_bytes")
    speculative_memory = speculative.get("peak_memory_bytes")

    memory_overhead = None
    memory_overhead_ratio = None
    if baseline_memory is not None and speculative_memory is not None:
        memory_overhead = speculative_memory - baseline_memory
        memory_overhead_ratio = memory_overhead / baseline_memory if baseline_memory else None

    return {
        "speedup": _ratio(baseline_latency, speculative_latency),
        "tokens_per_second_speedup": _ratio(speculative_tps, baseline_tps),
        "target_forward_reduction": (
            1.0 - speculative_forwards / baseline_forwards if baseline_forwards else None
        ),
        "target_forward_saved": (
            baseline_forwards - speculative_forwards
            if baseline_forwards is not None and speculative_forwards is not None
            else None
        ),
        "acceptance_rate": speculative.get("acceptance_rate"),
        "accepted_tokens_per_step": speculative.get("accepted_tokens_per_step_mean"),
        "memory_overhead_bytes": memory_overhead,
        "memory_overhead_ratio": memory_overhead_ratio,
    }


def _speculative_breakdown(speculative: dict[str, Any]) -> dict[str, Any]:
    total = speculative.get("total_latency_s") or speculative.get("wall_latency_s")
    draft = speculative.get("draft_latency_s")
    target_verify = speculative.get("target_verify_latency_s")
    python_overhead = speculative.get("python_control_overhead_s")
    model_forward = speculative.get("model_forward_latency_s")

    return {
        "total_latency_s": total,
        "model_forward_latency_s": model_forward,
        "model_forward_latency_share": _ratio(model_forward, total),
        "draft_latency_s": draft,
        "draft_latency_share": _ratio(draft, total),
        "target_verify_latency_s": target_verify,
        "target_verify_latency_share": _ratio(target_verify, total),
        "python_control_overhead_s": python_overhead,
        "python_control_overhead_share": _ratio(python_overhead, total),
    }


def _kv_cache_proxy(result: Any | None) -> dict[str, Any]:
    if result is None:
        return _empty_kv_cache_proxy()
    steps = list(getattr(result, "steps", []))
    if not steps and isinstance(result, dict):
        steps = list(result.get("steps", []))
    if not steps:
        return _empty_kv_cache_proxy()

    context_lengths = [_step_value(step, "context_length") for step in steps]
    requested_draft_lengths = [_step_value(step, "requested_draft_length") for step in steps]
    target_cache_lengths = [_step_value(step, "target_cache_length") for step in steps]
    draft_cache_lengths = [_step_value(step, "draft_cache_length") for step in steps]
    return {
        "step_count": len(steps),
        "target_verify_token_work": sum(value or 0 for value in target_cache_lengths),
        "draft_cache_token_work": sum(value or 0 for value in draft_cache_lengths),
        "average_context_length": _mean_optional(context_lengths),
        "average_requested_draft_length": _mean_optional(requested_draft_lengths),
        "average_target_cache_length": _mean_optional(target_cache_lengths),
        "average_draft_cache_length": _mean_optional(draft_cache_lengths),
        "note": (
            "Current engine verifies context + draft blocks in a correctness-first "
            "rebuild-style path; token work grows with context length."
        ),
    }


def _empty_kv_cache_proxy() -> dict[str, Any]:
    return {
        "step_count": 0,
        "target_verify_token_work": None,
        "draft_cache_token_work": None,
        "average_context_length": None,
        "average_requested_draft_length": None,
        "average_target_cache_length": None,
        "average_draft_cache_length": None,
        "note": "No speculative step trace was provided.",
    }


def _conclusions(
    comparison: dict[str, Any],
    breakdown: dict[str, Any],
    kv_cache: dict[str, Any],
) -> dict[str, str]:
    speedup = comparison.get("speedup")
    target_reduction = comparison.get("target_forward_reduction")
    acceptance = comparison.get("acceptance_rate")
    draft_share = breakdown.get("draft_latency_share")
    target_share = breakdown.get("target_verify_latency_share")
    python_share = breakdown.get("python_control_overhead_share")

    target_answer = "Target forward count was reduced, but wall-clock speedup is not guaranteed."
    if speedup is not None and target_reduction is not None:
        if speedup > 1.0:
            target_answer = (
                f"Speedup is {_fmt(speedup)} with target forward reduction {_fmt(target_reduction)}; "
                "the reduced target calls are contributing useful latency savings."
            )
        else:
            target_answer = (
                f"Target forward reduction is {_fmt(target_reduction)}, but speedup is {_fmt(speedup)}; "
                "the saved target calls are outweighed by draft/verify/control overhead."
            )

    draft_answer = "Draft overhead is unavailable."
    if draft_share is not None:
        draft_answer = f"Draft accounts for {_fmt(draft_share)} of speculative latency."

    acceptance_answer = "Acceptance sensitivity is unavailable."
    if acceptance is not None:
        if acceptance < 0.5:
            acceptance_answer = (
                f"Acceptance rate is low ({_fmt(acceptance)}), so larger draft blocks likely waste work."
            )
        else:
            acceptance_answer = (
                f"Acceptance rate is {_fmt(acceptance)}; the main question is whether draft cost stays below saved target work."
            )

    python_answer = "Python overhead is unavailable."
    if python_share is not None:
        if python_share > 0.1:
            python_answer = f"Python/control overhead is notable at {_fmt(python_share)}."
        else:
            python_answer = f"Python/control overhead is small at {_fmt(python_share)}."

    next_optimization = "Collect a longer profile before changing algorithm parameters."
    if acceptance is not None and acceptance < 0.5:
        next_optimization = "Reduce or adapt draft_length before investing in lower-level optimization."
    elif draft_share is not None and target_share is not None and draft_share > target_share:
        next_optimization = "Try a faster or smaller Draft model, or adaptive draft_length."
    elif python_share is not None and python_share > 0.1:
        next_optimization = "Reduce Python control overhead and avoid rebuild-style cache work."
    elif kv_cache.get("step_count"):
        next_optimization = "Optimize target verify/cache reuse after validating more prompts."

    return {
        "target_forward_savings": target_answer,
        "draft_overhead": draft_answer,
        "acceptance_sensitivity": acceptance_answer,
        "python_overhead": python_answer,
        "next_optimization": next_optimization,
    }


def _ops_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No profiler rows._"
    lines = [
        "| op | count | cuda_total_us | cpu_total_us | cuda_mem |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows[:10]:
        lines.append(
            "| {op} | {count} | {cuda} | {cpu} | {mem} |".format(
                op=str(row["key"]).replace("|", "\\|"),
                count=row["count"],
                cuda=_fmt(row["cuda_time_total_us"]),
                cpu=_fmt(row["cpu_time_total_us"]),
                mem=row["cuda_memory_usage"],
            )
        )
    return "\n".join(lines)


def _event_value(event: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(event, dict) and name in event:
            return event[name]
        if hasattr(event, name):
            value = getattr(event, name)
            return value() if callable(value) else value
    return default


def _step_value(step: Any, name: str) -> Any:
    if isinstance(step, dict):
        return step.get(name)
    return getattr(step, name, None)


def _to_dict(value: Any) -> dict[str, Any]:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return dict(value)
    return dict(vars(value))


def _ratio(numerator: float | int | None, denominator: float | int | None) -> float | None:
    if numerator is None or denominator in {None, 0}:
        return None
    return float(numerator) / float(denominator)


def _mean_optional(values: Iterable[float | int | None]) -> float | None:
    materialized = [float(value) for value in values if value is not None]
    if not materialized:
        return None
    return sum(materialized) / len(materialized)


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)
