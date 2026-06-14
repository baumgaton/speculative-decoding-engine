# Environment Setup

This document covers environment configuration, model paths, GPU setup, and basic environment checks for the `speculative_decoding_engine` project.

## 1. GPU Setup

This project is designed to run on a single GPU. All commands should explicitly set:

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
```

When `CUDA_VISIBLE_DEVICES=0` is set, the code should reference `cuda` or `cuda:0`.

## 2. Python Environment

Create and activate a Python environment (conda example):

```bash
conda create -n spec_decode python=3.10
conda activate spec_decode
pip install -r requirements.txt
```

Verify:

```bash
which python
python --version
```

## 3. Model Paths

Download Qwen models to a local cache directory. The project defaults to:

```bash
export MODEL_CACHE_DIR="$HOME/model_cache"
export DRAFT_MODEL_PATH="$MODEL_CACHE_DIR/Qwen3-1.7B"
export TARGET_MODEL_PATH="$MODEL_CACHE_DIR/Qwen3-14B"
```

Draft / Target roles:

| Role | Recommended Model | Purpose |
| --- | --- | --- |
| Draft | Qwen3-1.7B | Fast multi-token candidate generation |
| Target | Qwen3-14B | Parallel verification of draft candidates |

Verify model directories:

```bash
ls -lah "$DRAFT_MODEL_PATH"
ls -lah "$TARGET_MODEL_PATH"
```

## 4. Recommended Environment Variables

Before each session:

```bash
cd /path/to/speculative-decoding-engine

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

export MODEL_CACHE_DIR="$HOME/model_cache"
export DRAFT_MODEL_PATH="$MODEL_CACHE_DIR/Qwen3-1.7B"
export TARGET_MODEL_PATH="$MODEL_CACHE_DIR/Qwen3-14B"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

export PYTHONPATH="$PWD/src:${PYTHONPATH}"
```

Notes:

1. `CUDA_VISIBLE_DEVICES=0` ensures the project uses a single designated GPU.
2. `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` force local model loading, avoiding HF Hub access at runtime.
3. `PYTHONPATH="$PWD/src:${PYTHONPATH}"` enables importing `src/spec_decode` without installing the package.
4. `TOKENIZERS_PARALLELISM=false` avoids tokenizer multiprocessing warnings.

## 5. GPU Visibility Check

Check GPU state from the shell:

```bash
nvidia-smi
```

Confirm the process sees one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python - <<'PY'
import torch

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("visible gpu count:", torch.cuda.device_count())

if torch.cuda.is_available():
    print("current device:", torch.cuda.current_device())
    print("device name:", torch.cuda.get_device_name(0))
    free, total = torch.cuda.mem_get_info(0)
    print(f"memory free: {free / 1024**3:.2f} GiB")
    print(f"memory total: {total / 1024**3:.2f} GiB")
PY
```

Expected:

```text
cuda available: True
visible gpu count: 1
current device: 0
```

## 6. Python Dependency Check

```bash
python - <<'PY'
import torch
import transformers

print("python ok")
print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("transformers:", transformers.__version__)
print("bf16 supported:", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)
PY
```

## 7. Offline Model Loading Smoke Test

Verify tokenizer and model config can be loaded from local directories:

```bash
CUDA_VISIBLE_DEVICES=0 python - <<'PY'
import os
from transformers import AutoConfig, AutoTokenizer

draft_path = os.environ["DRAFT_MODEL_PATH"]
target_path = os.environ["TARGET_MODEL_PATH"]

for name, path in [("draft", draft_path), ("target", target_path)]:
    print(f"[{name}] {path}")
    config = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    print("  model_type:", config.model_type)
    print("  vocab_size:", config.vocab_size)
    print("  eos_token_id:", tokenizer.eos_token_id)
    print("  pad_token_id:", tokenizer.pad_token_id)
PY
```

This loads only configs/tokenizers, not model weights, so it won't consume significant GPU memory.

## 8. Basic Verification Commands

```bash
python scripts/check_env.py
python -c "import spec_decode; print(spec_decode.__name__)"
pytest
```

`scripts/check_env.py` should output at minimum:

1. Python path and version
2. PyTorch version
3. CUDA runtime version
4. Transformers version
5. Current `CUDA_VISIBLE_DEVICES`
6. Visible GPU count, name, and memory
7. BF16 / FP16 support
8. `DRAFT_MODEL_PATH` / `TARGET_MODEL_PATH` existence

## 9. FAQ

### The program uses the wrong GPU

Ensure `CUDA_VISIBLE_DEVICES` is set before launching the Python process.

### Should I hardcode a specific GPU index in code?

No. Set `CUDA_VISIBLE_DEVICES` in the shell and use `cuda` or `cuda:0` in code.

### Transformers still tries to access the network

Ensure these are set:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

And use `local_files_only=True` when loading models.

### Target model doesn't fit in GPU memory

Check:

1. Only one GPU is visible.
2. GPU memory is free.
3. Model loads with `torch_dtype=torch.bfloat16` or `torch.float16`.
4. Use `model.eval()` and `torch.inference_mode()` during inference.
5. Start with shorter prompts, smaller `max_new_tokens`, and smaller draft length.
