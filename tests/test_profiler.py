from __future__ import annotations

from types import SimpleNamespace

import pytest

from spec_decode.metrics import BenchmarkRecord
from spec_decode.profiler import build_profile_summary, markdown_profile_report, summarize_profiler_events


def make_record(
    *,
    mode: str,
    wall_latency_s: float,
    target_forward_count: int,
    draft_latency_s: float | None = None,
    target_verify_latency_s: float | None = None,
    acceptance_rate: float | None = None,
) -> BenchmarkRecord:
    return BenchmarkRecord(
        mode=mode,
        prompt_index=0,
        repeat_index=0,
        prompt="hello",
        max_new_tokens=8,
        draft_length=4 if mode == "speculative" else None,
        prompt_tokens=2,
        generated_tokens=8,
        total_tokens=10,
        target_forward_count=target_forward_count,
        draft_forward_count=8 if mode == "speculative" else 0,
        proposed_tokens=12 if mode == "speculative" else 0,
        accepted_tokens=6 if mode == "speculative" else 0,
        accepted_tokens_per_step=[2, 4] if mode == "speculative" else [],
        acceptance_rate=acceptance_rate,
        accepted_tokens_per_step_mean=3.0 if mode == "speculative" else None,
        tokens_per_target_forward=4.0 if mode == "speculative" else None,
        ttft_s=0.1,
        tpot_s=0.02,
        tokens_per_second=8 / wall_latency_s,
        total_latency_s=wall_latency_s,
        wall_latency_s=wall_latency_s,
        cuda_latency_s=None,
        draft_latency_s=draft_latency_s,
        target_verify_latency_s=target_verify_latency_s,
        peak_memory_bytes=100 if mode == "baseline" else 130,
        stop_reason="max_new_tokens",
        model_forward_latency_s=0.9 if mode == "baseline" else 0.8,
        python_control_overhead_s=0.1 if mode == "baseline" else 0.2,
    )


def test_summarize_profiler_events_sorts_by_cuda_time() -> None:
    events = [
        SimpleNamespace(key="cpu-heavy", count=1, cpu_time_total=100, device_time_total=1),
        SimpleNamespace(key="cuda-heavy", count=2, cpu_time_total=20, device_time_total=200),
    ]

    rows = summarize_profiler_events(events, limit=1)

    assert rows[0]["key"] == "cuda-heavy"
    assert rows[0]["count"] == 2
    assert rows[0]["cuda_time_total_us"] == 200


def test_build_profile_summary_answers_bottleneck_questions() -> None:
    baseline = make_record(mode="baseline", wall_latency_s=1.0, target_forward_count=8)
    speculative = make_record(
        mode="speculative",
        wall_latency_s=0.8,
        target_forward_count=4,
        draft_latency_s=0.5,
        target_verify_latency_s=0.1,
        acceptance_rate=0.75,
    )
    speculative_result = SimpleNamespace(
        generated_text="ok",
        steps=[
            SimpleNamespace(
                context_length=10,
                requested_draft_length=4,
                target_cache_length=14,
                draft_cache_length=13,
            )
        ],
    )

    summary = build_profile_summary(
        baseline_record=baseline,
        speculative_record=speculative,
        baseline_top_ops=[],
        speculative_top_ops=[],
        speculative_result=speculative_result,
    )

    assert summary["comparison"]["speedup"] == pytest.approx(1.25)
    assert summary["comparison"]["target_forward_reduction"] == pytest.approx(0.5)
    assert summary["speculative_breakdown"]["draft_latency_share"] == pytest.approx(0.625)
    assert summary["kv_cache_proxy"]["target_verify_token_work"] == 14
    assert "faster or smaller Draft" in summary["conclusions"]["next_optimization"]


def test_markdown_profile_report_contains_required_sections() -> None:
    baseline = make_record(mode="baseline", wall_latency_s=1.0, target_forward_count=8)
    speculative = make_record(
        mode="speculative",
        wall_latency_s=1.2,
        target_forward_count=4,
        draft_latency_s=0.4,
        target_verify_latency_s=0.6,
        acceptance_rate=0.25,
    )
    summary = build_profile_summary(
        baseline_record=baseline,
        speculative_record=speculative,
        baseline_top_ops=[{"key": "aten::mm", "count": 1, "cuda_time_total_us": 2, "cpu_time_total_us": 1, "cuda_memory_usage": 0}],
        speculative_top_ops=[],
    )

    report = markdown_profile_report(summary)

    assert "Target forward savings" in report
    assert "Draft overhead" in report
    assert "Acceptance sensitivity" in report
    assert "Python overhead" in report
    assert "Next optimization" in report
