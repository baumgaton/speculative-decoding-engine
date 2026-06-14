from __future__ import annotations

import pytest

from spec_decode.metrics import BenchmarkRecord, read_jsonl, summarize_records, write_jsonl


def make_record(
    *,
    mode: str,
    wall_latency_s: float,
    tokens_per_second: float,
    target_forward_count: int,
    peak_memory_bytes: int,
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
        draft_forward_count=4 if mode == "speculative" else 0,
        proposed_tokens=8 if mode == "speculative" else 0,
        accepted_tokens=6 if mode == "speculative" else 0,
        accepted_tokens_per_step=[3, 3] if mode == "speculative" else [],
        acceptance_rate=acceptance_rate,
        accepted_tokens_per_step_mean=3.0 if mode == "speculative" else None,
        tokens_per_target_forward=4.0 if mode == "speculative" else None,
        ttft_s=0.1 if mode == "baseline" else None,
        tpot_s=0.02 if mode == "baseline" else None,
        tokens_per_second=tokens_per_second,
        total_latency_s=wall_latency_s,
        wall_latency_s=wall_latency_s,
        cuda_latency_s=None,
        draft_latency_s=0.05 if mode == "speculative" else None,
        target_verify_latency_s=0.1 if mode == "speculative" else None,
        peak_memory_bytes=peak_memory_bytes,
        stop_reason="max_new_tokens",
    )


def test_summarize_records_computes_speedup_and_memory_overhead() -> None:
    records = [
        make_record(
            mode="baseline",
            wall_latency_s=2.0,
            tokens_per_second=4.0,
            target_forward_count=8,
            peak_memory_bytes=100,
        ),
        make_record(
            mode="speculative",
            wall_latency_s=1.0,
            tokens_per_second=8.0,
            target_forward_count=4,
            peak_memory_bytes=130,
            acceptance_rate=0.75,
        ),
    ]

    summary = summarize_records(records)

    assert summary["record_count"] == 2
    assert summary["modes"]["baseline"]["ttft_s_avg"] == 0.1
    assert summary["modes"]["speculative"]["acceptance_rate_avg"] == 0.75
    assert summary["comparison"]["speedup"] == pytest.approx(2.0)
    assert summary["comparison"]["tokens_per_second_speedup"] == pytest.approx(2.0)
    assert summary["comparison"]["target_forward_reduction"] == pytest.approx(0.5)
    assert summary["comparison"]["memory_overhead_bytes"] == pytest.approx(30)
    assert summary["comparison"]["memory_overhead_ratio"] == pytest.approx(0.3)
    assert summary["comparison"]["acceptance_rate"] == pytest.approx(0.75)


def test_jsonl_round_trip(tmp_path) -> None:
    records = [
        make_record(
            mode="baseline",
            wall_latency_s=2.0,
            tokens_per_second=4.0,
            target_forward_count=8,
            peak_memory_bytes=100,
        )
    ]
    path = tmp_path / "metrics.jsonl"

    write_jsonl(path, records)
    loaded = read_jsonl(path)

    assert loaded == records
