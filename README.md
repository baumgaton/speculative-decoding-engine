# speculative_decoding_engine

A PyTorch / Transformers implementation of Speculative Decoding with Draft-Target dual models, covering:

1. Draft-Target dual model speculative decoding control loop
2. Target parallel verification with accept / reject
3. Draft / Target generation state, attention mask, and KV Cache rollback management
4. Autoregressive baseline vs speculative decoding reproducible benchmarks

## Usage

This project provides two paths:

1. **Baseline** — Standard autoregressive decode using the Target model, for correctness, latency, throughput, and memory baselines.
2. **Speculative Decoding** — Draft / Target dual model speculative decoding engine, covering candidate generation, parallel verification, state rollback, and metrics.

This project does not reimplement a full inference framework or write CUDA kernels from scratch. It focuses on advanced decoding acceleration strategies on a PyTorch / Transformers inference backend.

## Environment Setup

See `README_SETUP_AND_TESTS.md` for environment configuration, model paths, and GPU setup.

## Quick Start

Set environment variables before each experiment:

```bash
cd /path/to/speculative-decoding-engine

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export MODEL_CACHE_DIR="$HOME/model_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
```

Run a small debug smoke test:

```bash
python scripts/benchmark_decode.py \
  --mode all \
  --config configs/model/small_debug_pair.yaml \
  --decode-config configs/decode/spec_greedy_k4.yaml \
  --prompt-file data/prompts/code_generation.txt \
  --max-new-tokens 4 \
  --draft-length 2 \
  --warmup 0 \
  --repeat 1 \
  --dtype bf16 \
  --device cuda \
  --seed 0 \
  --run-id smoke_test \
  --run-id-as-subdir \
  --output-dir outputs/benchmark/smoke
```

## Directory Structure

```text
speculative-decoding-engine/
├── README.md
├── README_SETUP_AND_TESTS.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── configs/
│   ├── model/
│   │   ├── qwen3_1_7b_draft.yaml
│   │   ├── qwen3_4b_draft.yaml
│   │   ├── qwen3_14b_target.yaml
│   │   ├── qwen3_32b_target.yaml
│   │   └── small_debug_pair.yaml
│   ├── decode/
│   │   ├── baseline_greedy.yaml
│   │   ├── spec_greedy_k2.yaml
│   │   ├── spec_greedy_k4.yaml
│   │   ├── spec_greedy_k8.yaml
│   │   └── spec_sampling.yaml
│   ├── benchmark/
│   │   ├── code_generation.yaml
│   │   ├── deterministic_qa.yaml
│   │   ├── open_qa.yaml
│   │   └── draft_length_sweep.yaml
│   └── profiler/
│       └── torch_profiler.yaml
├── scripts/
│   ├── check_env.py
│   ├── inspect_model.py
│   ├── run_baseline.py
│   ├── run_draft_only.py
│   ├── run_verify_once.py
│   ├── run_spec_decode.py
│   ├── benchmark_decode.py
│   ├── sweep_draft_length.py
│   ├── run_torch_profiler.py
│   └── summarize_results.py
├── src/
│   └── spec_decode/
│       ├── __init__.py
│       ├── config.py
│       ├── model_loader.py
│       ├── tokenizer_utils.py
│       ├── generation_state.py
│       ├── draft_generator.py
│       ├── target_verifier.py
│       ├── acceptance.py
│       ├── kv_cache.py
│       ├── speculative_engine.py
│       ├── baseline_engine.py
│       ├── metrics.py
│       ├── benchmark.py
│       ├── experiment.py
│       ├── profiler.py
│       └── sweep.py
├── tests/
│   ├── test_acceptance.py
│   ├── test_baseline_engine.py
│   ├── test_benchmark.py
│   ├── test_config.py
│   ├── test_draft_generator.py
│   ├── test_experiment.py
│   ├── test_generation_state.py
│   ├── test_kv_cache_rollback.py
│   ├── test_metrics.py
│   ├── test_package.py
│   ├── test_profiler.py
│   ├── test_speculative_engine_smoke.py
│   ├── test_sweep.py
│   ├── test_target_verifier.py
│   └── test_tokenizer_utils.py
├── data/
│   ├── examples/
│   ├── prompts/
│   └── eval/
├── outputs/
│   ├── logs/
│   ├── metrics/
│   ├── profiler/
│   └── reports/
└── docs/
    ├── algorithm_notes.md
    └── benchmark_report.md
```

## Running Tests

```bash
pytest
```
