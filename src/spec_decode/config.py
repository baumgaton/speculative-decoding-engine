from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml


DEFAULT_DTYPE = "bf16"
DEFAULT_DEVICE = "cuda"
DEFAULT_DRAFT_MODEL = Path.home() / "model_cache" / "Qwen3-1.7B"
DEFAULT_TARGET_MODEL = Path.home() / "model_cache" / "Qwen3-14B"


@dataclass(frozen=True)
class ModelConfig:
    role: str
    name: str
    path: Path
    dtype: str = DEFAULT_DTYPE
    device: str = DEFAULT_DEVICE
    trust_remote_code: bool = True
    local_files_only: bool = True
    use_fast: bool = True
    low_cpu_mem_usage: bool = True
    device_map: str | None = None


@dataclass(frozen=True)
class PromptConfig:
    use_chat_template: bool = True
    add_generation_prompt: bool = True
    add_special_tokens: bool = False
    enable_thinking: bool | None = None
    system_prompt: str | None = None


@dataclass(frozen=True)
class ModelPairConfig:
    name: str
    draft: ModelConfig
    target: ModelConfig
    prompt: PromptConfig = PromptConfig()


def expand_path(value: str | Path) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    return Path(expanded).resolve()


def load_yaml_file(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"expected a mapping in config file: {path}")
    return data


def _merged_defaults(raw: dict[str, Any]) -> dict[str, Any]:
    runtime = raw.get("runtime") or {}
    tokenizer = raw.get("tokenizer") or {}
    if not isinstance(runtime, dict) or not isinstance(tokenizer, dict):
        raise ValueError("runtime and tokenizer config sections must be mappings")

    defaults: dict[str, Any] = {
        "dtype": runtime.get("dtype", DEFAULT_DTYPE),
        "device": runtime.get("device", DEFAULT_DEVICE),
        "trust_remote_code": tokenizer.get("trust_remote_code", True),
        "local_files_only": tokenizer.get("local_files_only", True),
        "use_fast": tokenizer.get("use_fast", True),
        "low_cpu_mem_usage": runtime.get("low_cpu_mem_usage", True),
        "device_map": runtime.get("device_map"),
    }
    return defaults


def _model_from_mapping(role: str, data: dict[str, Any], defaults: dict[str, Any] | None = None) -> ModelConfig:
    defaults = defaults or {}
    if not isinstance(data, dict):
        raise ValueError(f"{role} model config must be a mapping")

    path = data.get("path") or data.get("model_path")
    if path is None:
        raise ValueError(f"{role} model config is missing `path`")

    return ModelConfig(
        role=str(data.get("role", role)),
        name=str(data.get("name") or Path(str(path)).name),
        path=expand_path(path),
        dtype=str(data.get("dtype", defaults.get("dtype", DEFAULT_DTYPE))).lower(),
        device=str(data.get("device", defaults.get("device", DEFAULT_DEVICE))),
        trust_remote_code=bool(data.get("trust_remote_code", defaults.get("trust_remote_code", True))),
        local_files_only=bool(data.get("local_files_only", defaults.get("local_files_only", True))),
        use_fast=bool(data.get("use_fast", defaults.get("use_fast", True))),
        low_cpu_mem_usage=bool(data.get("low_cpu_mem_usage", defaults.get("low_cpu_mem_usage", True))),
        device_map=data.get("device_map", defaults.get("device_map")),
    )


def _prompt_from_mapping(raw: dict[str, Any]) -> PromptConfig:
    tokenizer = raw.get("tokenizer") or {}
    prompt = raw.get("prompt") or {}
    if not isinstance(tokenizer, dict) or not isinstance(prompt, dict):
        raise ValueError("tokenizer and prompt config sections must be mappings")

    enable_thinking = tokenizer.get("enable_thinking", prompt.get("enable_thinking"))
    return PromptConfig(
        use_chat_template=bool(tokenizer.get("use_chat_template", prompt.get("use_chat_template", True))),
        add_generation_prompt=bool(
            tokenizer.get("add_generation_prompt", prompt.get("add_generation_prompt", True))
        ),
        add_special_tokens=bool(tokenizer.get("add_special_tokens", prompt.get("add_special_tokens", False))),
        enable_thinking=None if enable_thinking is None else bool(enable_thinking),
        system_prompt=prompt.get("system_prompt"),
    )


def load_model_config(path: str | Path, role: str | None = None) -> ModelConfig:
    raw = load_yaml_file(path)
    defaults = _merged_defaults(raw)
    model_data = raw.get("model", raw)
    if not isinstance(model_data, dict):
        raise ValueError(f"model config must be a mapping: {path}")
    resolved_role = role or str(model_data.get("role", "model"))
    return _model_from_mapping(resolved_role, model_data, defaults)


def load_prompt_config(path: str | Path) -> PromptConfig:
    return _prompt_from_mapping(load_yaml_file(path))


def load_model_pair_config(path: str | Path) -> ModelPairConfig:
    raw = load_yaml_file(path)
    defaults = _merged_defaults(raw)
    models = raw.get("models")
    if not isinstance(models, dict):
        raise ValueError(f"pair config must contain a `models` mapping: {path}")

    draft_data = models.get("draft")
    target_data = models.get("target")
    if not isinstance(draft_data, dict) or not isinstance(target_data, dict):
        raise ValueError("pair config must contain `models.draft` and `models.target` mappings")

    return ModelPairConfig(
        name=str(raw.get("name") or Path(path).stem),
        draft=_model_from_mapping("draft", draft_data, defaults),
        target=_model_from_mapping("target", target_data, defaults),
        prompt=_prompt_from_mapping(raw),
    )


def model_pair_from_paths(
    draft_path: str | Path | None = None,
    target_path: str | Path | None = None,
    *,
    dtype: str = DEFAULT_DTYPE,
    device: str = DEFAULT_DEVICE,
    trust_remote_code: bool = True,
    local_files_only: bool = True,
    use_fast: bool = True,
) -> ModelPairConfig:
    draft = expand_path(draft_path or os.environ.get("DRAFT_MODEL_PATH", DEFAULT_DRAFT_MODEL))
    target = expand_path(target_path or os.environ.get("TARGET_MODEL_PATH", DEFAULT_TARGET_MODEL))
    return ModelPairConfig(
        name="path_pair",
        draft=ModelConfig(
            role="draft",
            name=draft.name,
            path=draft,
            dtype=dtype,
            device=device,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
            use_fast=use_fast,
        ),
        target=ModelConfig(
            role="target",
            name=target.name,
            path=target,
            dtype=dtype,
            device=device,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
            use_fast=use_fast,
        ),
    )


def with_model_overrides(
    model: ModelConfig,
    *,
    dtype: str | None = None,
    device: str | None = None,
    local_files_only: bool | None = None,
    trust_remote_code: bool | None = None,
) -> ModelConfig:
    return replace(
        model,
        dtype=model.dtype if dtype is None else dtype,
        device=model.device if device is None else device,
        local_files_only=model.local_files_only if local_files_only is None else local_files_only,
        trust_remote_code=model.trust_remote_code if trust_remote_code is None else trust_remote_code,
    )


def with_pair_overrides(
    pair: ModelPairConfig,
    *,
    dtype: str | None = None,
    device: str | None = None,
    local_files_only: bool | None = None,
    trust_remote_code: bool | None = None,
    prompt: PromptConfig | None = None,
) -> ModelPairConfig:
    return replace(
        pair,
        draft=with_model_overrides(
            pair.draft,
            dtype=dtype,
            device=device,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        ),
        target=with_model_overrides(
            pair.target,
            dtype=dtype,
            device=device,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        ),
        prompt=pair.prompt if prompt is None else prompt,
    )
