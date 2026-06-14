from __future__ import annotations

import pytest

from spec_decode.sweep import SweepRun, build_sweep_summary, markdown_sweep_report, parse_float_list, parse_int_list


def make_summary(*, speedup: float, acceptance: float, memory_overhead: float) -> dict:
    return {
        "modes": {
            "baseline": {
                "wall_latency_s_avg": 2.0,
                "tokens_per_second_avg": 4.0,
                "peak_memory_bytes_max": 100,
            },
            "speculative": {
                "wall_latency_s_avg": 2.0 / speedup,
                "tokens_per_second_avg": 4.0 * speedup,
                "accepted_tokens_per_step_avg": 2.0,
                "peak_memory_bytes_max": 100 + memory_overhead,
            },
        },
        "comparison": {
            "speedup": speedup,
            "tokens_per_second_speedup": speedup,
            "target_forward_reduction": 0.5,
            "memory_overhead_bytes": memory_overhead,
            "memory_overhead_ratio": memory_overhead / 100,
            "acceptance_rate": acceptance,
        },
    }


def test_build_sweep_summary_groups_by_draft_length_and_prompt_type() -> None:
    runs = [
        SweepRun(
            run_id="code_k2",
            prompt_set="code_generation",
            prompt_type="code",
            draft_length=2,
            temperature=0.0,
            output_dir="out/code/k2",
            summary=make_summary(speedup=1.5, acceptance=0.5, memory_overhead=20),
            decode_mode="greedy",
        ),
        SweepRun(
            run_id="code_k4",
            prompt_set="code_generation",
            prompt_type="code",
            draft_length=4,
            temperature=0.7,
            output_dir="out/code/k4",
            summary=make_summary(speedup=2.5, acceptance=0.8, memory_overhead=25),
            decode_mode="sampling",
            top_p=0.9,
        ),
        SweepRun(
            run_id="qa_k4",
            prompt_set="deterministic_qa",
            prompt_type="deterministic_qa",
            draft_length=4,
            temperature=0.0,
            output_dir="out/qa/k4",
            summary=make_summary(speedup=0.8, acceptance=0.2, memory_overhead=30),
        ),
    ]

    summary = build_sweep_summary(runs)

    assert summary["run_count"] == 3
    assert summary["insights"]["average_speedup"] == pytest.approx(1.6)
    assert summary["insights"]["best_speedup_case"]["run_id"] == "code_k4"
    assert summary["insights"]["failure_case_count"] == 1
    assert summary["insights"]["low_acceptance_case_count"] == 1

    by_length = {row["draft_length"]: row for row in summary["draft_length_table"]}
    assert by_length[2]["acceptance_rate_avg"] == pytest.approx(0.5)
    assert by_length[4]["speedup_avg"] == pytest.approx(1.65)

    by_type = {row["prompt_type"]: row for row in summary["prompt_type_table"]}
    assert by_type["code"]["run_count"] == 2
    assert by_type["deterministic_qa"]["speedup_avg"] == pytest.approx(0.8)
    by_temperature = {row["temperature"]: row for row in summary["temperature_table"]}
    assert by_temperature[0.7]["speedup_avg"] == pytest.approx(2.5)
    assert summary["experiment_table"][1]["decode_mode"] == "sampling"
    assert summary["correlation"]["acceptance_rate_vs_speedup"] > 0.0


def test_markdown_sweep_report_contains_required_tables() -> None:
    summary = build_sweep_summary(
        [
            SweepRun(
                run_id="code_k2",
                prompt_set="code_generation",
                prompt_type="code",
                draft_length=2,
                temperature=0.0,
                output_dir="out/code/k2",
                summary=make_summary(speedup=1.5, acceptance=0.5, memory_overhead=20),
            )
        ]
    )

    report = markdown_sweep_report(summary)

    assert "Draft Length Vs Acceptance" in report
    assert "Draft Length Vs Speedup" in report
    assert "Temperature Vs Speedup" in report
    assert "Prompt Type Vs Speedup" in report
    assert "code_k2" in report


def test_parse_list_helpers() -> None:
    assert parse_int_list("2,4,8") == [2, 4, 8]
    assert parse_float_list("0.0,0.7") == [0.0, 0.7]
    with pytest.raises(ValueError):
        parse_int_list("0")
