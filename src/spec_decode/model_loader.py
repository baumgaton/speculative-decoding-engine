from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from spec_decode.config import ModelConfig


SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "I32": 4,
    "U32": 4,
    "I64": 8,
    "U64": 8,
    "F16": 2,
    "BF16": 2,
    "F32": 4,
    "F64": 8,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
}


@dataclass(frozen=True)
class ParameterStats:
    parameter_count: int
    tensor_count: int
    storage_bytes: int
    files: tuple[Path, ...]

    @property
    def parameter_count_billion(self) -> float:
        return self.parameter_count / 1_000_000_000

    @property
    def storage_gib(self) -> float:
        return self.storage_bytes / 1024**3


def resolve_torch_dtype(dtype: str) -> Any:
    import torch

    normalized = dtype.lower()
    if normalized in {"auto"}:
        return "auto"
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"unsupported dtype: {dtype}")


def load_hf_config(model: ModelConfig) -> Any:
    return AutoConfig.from_pretrained(
        model.path,
        trust_remote_code=model.trust_remote_code,
        local_files_only=model.local_files_only,
    )


def load_tokenizer(model: ModelConfig) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(
        model.path,
        trust_remote_code=model.trust_remote_code,
        local_files_only=model.local_files_only,
        use_fast=model.use_fast,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_causal_lm(model: ModelConfig) -> Any:
    torch_dtype = resolve_torch_dtype(model.dtype)
    kwargs: dict[str, Any] = {
        "trust_remote_code": model.trust_remote_code,
        "local_files_only": model.local_files_only,
        "dtype": torch_dtype,
        "low_cpu_mem_usage": model.low_cpu_mem_usage,
    }
    if model.device_map is not None:
        kwargs["device_map"] = model.device_map

    loaded = AutoModelForCausalLM.from_pretrained(model.path, **kwargs)
    loaded.eval()
    if model.device_map is None and model.device not in {"", "cpu", "auto"}:
        loaded.to(model.device)
    return loaded


def safetensors_files(model_path: str | Path) -> tuple[Path, ...]:
    path = Path(model_path)
    index_path = path / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as file:
            index = json.load(file)
        weight_map = index.get("weight_map", {})
        if not isinstance(weight_map, dict):
            raise ValueError(f"invalid safetensors index: {index_path}")
        return tuple(sorted({path / file_name for file_name in weight_map.values()}))

    return tuple(sorted(path.glob("*.safetensors")))


def summarize_safetensors_parameters(model_path: str | Path) -> ParameterStats:
    files = safetensors_files(model_path)
    if not files:
        raise FileNotFoundError(f"no safetensors files found in {model_path}")

    parameter_count = 0
    tensor_count = 0
    storage_bytes = 0

    for file_path in files:
        with safe_open(file_path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                tensor_slice = handle.get_slice(key)
                shape = tensor_slice.get_shape()
                dtype = tensor_slice.get_dtype()
                numel = math.prod(shape)
                parameter_count += numel
                tensor_count += 1
                storage_bytes += numel * SAFETENSORS_DTYPE_BYTES.get(dtype, 0)

    return ParameterStats(
        parameter_count=parameter_count,
        tensor_count=tensor_count,
        storage_bytes=storage_bytes,
        files=files,
    )


def first_parameter_dtype_and_device(model: Any) -> tuple[str, str]:
    try:
        param = next(model.parameters())
    except StopIteration:
        return "unknown", "unknown"
    return str(param.dtype), str(param.device)
