#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from spec_decode.metrics import read_jsonl, summarize_records, write_json  # noqa: E402


def print_kv(key: str, value: Any) -> None:
    print(f"{key:28} {value}")


def markdown_summary(summary: dict[str, Any]) -> str:
    lines = [
        "# Benchmark Summary",
        "",
        "| mode | count | wall latency avg (s) | tokens/s avg | target forwards avg | acceptance rate | peak memory max (bytes) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, mode_summary in summary["modes"].items():
        lines.append(
            "| {mode} | {count} | {latency} | {tps} | {target_forwards} | {acceptance} | {memory} |".format(
                mode=mode,
                count=mode_summary["count"],
                latency=_fmt(mode_summary["wall_latency_s_avg"]),
                tps=_fmt(mode_summary["tokens_per_second_avg"]),
                target_forwards=_fmt(mode_summary["target_forward_count_avg"]),
                acceptance=_fmt(mode_summary["acceptance_rate_avg"]),
                memory=_fmt(mode_summary["peak_memory_bytes_max"]),
            )
        )

    comparison = summary["comparison"]
    lines.extend(
        [
            "",
            "## Comparison",
            "",
            f"- speedup: {_fmt(comparison['speedup'])}",
            f"- tokens_per_second_speedup: {_fmt(comparison['tokens_per_second_speedup'])}",
            f"- target_forward_reduction: {_fmt(comparison['target_forward_reduction'])}",
            f"- acceptance_rate: {_fmt(comparison['acceptance_rate'])}",
            f"- memory_overhead_bytes: {_fmt(comparison['memory_overhead_bytes'])}",
            f"- memory_overhead_ratio: {_fmt(comparison['memory_overhead_ratio'])}",
            "",
        ]
    )
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize benchmark metrics.jsonl.")
    parser.add_argument("--input-dir", type=Path, help="Directory containing metrics.jsonl.")
    parser.add_argument("--metrics-jsonl", type=Path, help="Explicit metrics JSONL path.")
    parser.add_argument("--output-json", type=Path, help="Where to write summary JSON.")
    parser.add_argument("--output-markdown", type=Path, help="Optional markdown report path.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.metrics_jsonl is None and args.input_dir is None:
        parser.error("provide --input-dir or --metrics-jsonl")

    metrics_path = args.metrics_jsonl or args.input_dir / "metrics.jsonl"
    output_json = args.output_json or (args.input_dir / "summary.json" if args.input_dir else metrics_path.with_name("summary.json"))

    records = read_jsonl(metrics_path)
    summary = summarize_records(records)
    write_json(output_json, summary)

    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(markdown_summary(summary), encoding="utf-8")

    print("== Summary ==")
    print_kv("records", summary["record_count"])
    print_kv("modes", ", ".join(summary["modes"].keys()))
    print_kv("speedup", summary["comparison"]["speedup"])
    print_kv("acceptance_rate", summary["comparison"]["acceptance_rate"])
    print_kv("memory_overhead_bytes", summary["comparison"]["memory_overhead_bytes"])
    print_kv("summary_json", output_json)
    if args.output_markdown is not None:
        print_kv("summary_markdown", args.output_markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
