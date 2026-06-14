from __future__ import annotations

from types import SimpleNamespace

from spec_decode.benchmark import BenchmarkConfig, run_baseline_benchmark, run_speculative_benchmark


class FakeBaselineEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def generate(self, prompt: str, *, max_new_tokens: int):
        self.calls.append((prompt, max_new_tokens))
        return FakeResult(
            prompt=prompt,
            generated_token_ids=list(range(max_new_tokens)),
            metrics=SimpleNamespace(
                prompt_tokens=2,
                generated_tokens=max_new_tokens,
                total_tokens=2 + max_new_tokens,
                target_forward_count=max_new_tokens,
                ttft_s=0.1,
                tpot_s=0.02,
                tokens_per_second=10.0,
                total_latency_s=0.2,
                peak_memory_bytes=100,
                stop_reason="max_new_tokens",
            ),
        )


class FakeSpeculativeEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    def generate(self, prompt: str, *, max_new_tokens: int, draft_length: int):
        self.calls.append((prompt, max_new_tokens, draft_length))
        return FakeResult(
            prompt=prompt,
            generated_token_ids=list(range(max_new_tokens)),
            steps=[{"accepted_prefix_len": draft_length}],
            metrics=SimpleNamespace(
                prompt_tokens=2,
                generated_tokens=max_new_tokens,
                total_tokens=2 + max_new_tokens,
                draft_forward_count=draft_length,
                target_forward_count=1,
                proposed_tokens=draft_length,
                accepted_tokens=draft_length - 1,
                accepted_tokens_per_step=[draft_length - 1],
                acceptance_rate=(draft_length - 1) / draft_length,
                tokens_per_target_forward=float(max_new_tokens),
                tokens_per_second=20.0,
                total_latency_s=0.1,
                draft_latency_s=0.03,
                target_verify_latency_s=0.04,
                peak_memory_bytes=120,
                stop_reason="max_new_tokens",
            ),
        )


class FakeResult:
    def __init__(self, *, prompt: str, generated_token_ids: list[int], metrics, steps=None) -> None:
        self.prompt = prompt
        self.generated_token_ids = generated_token_ids
        self.generated_text = " ".join(str(token) for token in generated_token_ids)
        self.full_text = f"{prompt} {self.generated_text}".strip()
        self.metrics = metrics
        self.steps = steps

    def to_dict(self):
        data = {
            "prompt": self.prompt,
            "generated_token_ids": self.generated_token_ids,
            "generated_text": self.generated_text,
            "full_text": self.full_text,
            "metrics": vars(self.metrics),
        }
        if self.steps is not None:
            data["steps"] = self.steps
        return data


def test_run_baseline_benchmark_honors_warmup_repeat_and_prompts() -> None:
    engine = FakeBaselineEngine()
    config = BenchmarkConfig(
        prompts=("a", "b"),
        max_new_tokens=3,
        warmup=1,
        repeat=2,
        use_cuda_events=False,
    )

    result = run_baseline_benchmark(engine, config)

    assert len(engine.calls) == 6
    assert len(result.records) == 4
    assert len(result.generation_trace) == 4
    assert {record.mode for record in result.records} == {"baseline"}
    assert {record.prompt_index for record in result.records} == {0, 1}
    assert {record.repeat_index for record in result.records} == {0, 1}
    assert result.summary["modes"]["baseline"]["count"] == 4


def test_run_speculative_benchmark_records_acceptance_metrics() -> None:
    engine = FakeSpeculativeEngine()
    config = BenchmarkConfig(
        prompts=("a",),
        max_new_tokens=3,
        draft_length=4,
        warmup=0,
        repeat=1,
        use_cuda_events=False,
    )

    result = run_speculative_benchmark(engine, config)

    assert engine.calls == [("a", 3, 4)]
    assert len(result.records) == 1
    record = result.records[0]
    assert record.mode == "speculative"
    assert record.draft_length == 4
    assert record.acceptance_rate == 0.75
    assert record.accepted_tokens_per_step == [3]
    assert result.generation_trace[0]["steps"] == [{"accepted_prefix_len": 4}]
