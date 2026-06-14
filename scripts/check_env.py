#!/usr/bin/env python
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import os
import platform
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRAFT_MODEL = Path.home() / "model_cache" / "Qwen3-1.7B"
DEFAULT_TARGET_MODEL = Path.home() / "model_cache" / "Qwen3-14B"


def package_version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def resolve_path_from_env(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser().resolve()


def print_section(title: str) -> None:
    print()
    print(f"== {title} ==")


def print_kv(key: str, value: Any) -> None:
    print(f"{key:28} {value}")


def check_basic() -> list[str]:
    warnings: list[str] = []

    print_section("Python")
    print_kv("executable", sys.executable)
    print_kv("version", sys.version.split()[0])
    print_kv("platform", platform.platform())
    print_kv("project_root", PROJECT_ROOT)

    print_section("Packages")
    for package in [
        "torch",
        "transformers",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "PyYAML",
        "pytest",
        "tqdm",
    ]:
        version = package_version(package)
        print_kv(package, version)
        if version == "not installed":
            warnings.append(f"missing package: {package}")

    return warnings


def check_cuda() -> list[str]:
    warnings: list[str] = []

    print_section("CUDA / GPU")
    print_kv("CUDA_DEVICE_ORDER", os.environ.get("CUDA_DEVICE_ORDER", "<unset>"))
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
    print_kv("CUDA_VISIBLE_DEVICES", cuda_visible_devices)
    if cuda_visible_devices == "<unset>":
        warnings.append("CUDA_VISIBLE_DEVICES is not set; recommend setting it to a single GPU")

    try:
        import torch
    except Exception as exc:  # pragma: no cover - environment dependent.
        warnings.append(f"failed to import torch: {exc}")
        print_kv("torch import", f"failed: {exc}")
        return warnings

    print_kv("torch.__version__", torch.__version__)
    print_kv("torch.version.cuda", torch.version.cuda)
    print_kv("cuda available", torch.cuda.is_available())

    if not torch.cuda.is_available():
        warnings.append("torch cannot access CUDA in this process")
        print_kv("visible gpu count", 0)
        return warnings

    device_count = torch.cuda.device_count()
    print_kv("visible gpu count", device_count)
    if device_count != 1:
        warnings.append("expected exactly one visible GPU")

    for device_idx in range(device_count):
        props = torch.cuda.get_device_properties(device_idx)
        print_kv(f"gpu[{device_idx}] name", props.name)
        print_kv(f"gpu[{device_idx}] total", f"{props.total_memory / 1024**3:.2f} GiB")
        try:
            free, total = torch.cuda.mem_get_info(device_idx)
            print_kv(f"gpu[{device_idx}] free", f"{free / 1024**3:.2f} GiB")
            print_kv(f"gpu[{device_idx}] mem total", f"{total / 1024**3:.2f} GiB")
        except Exception as exc:  # pragma: no cover - driver/runtime dependent.
            warnings.append(f"failed to query memory for gpu[{device_idx}]: {exc}")

    print_kv("current device", torch.cuda.current_device())
    print_kv("bf16 supported", torch.cuda.is_bf16_supported())
    print_kv("fp16 supported", True)
    return warnings


def check_models() -> list[str]:
    warnings: list[str] = []

    print_section("Models")
    model_paths = {
        "DRAFT_MODEL_PATH": resolve_path_from_env("DRAFT_MODEL_PATH", DEFAULT_DRAFT_MODEL),
        "TARGET_MODEL_PATH": resolve_path_from_env("TARGET_MODEL_PATH", DEFAULT_TARGET_MODEL),
    }

    for env_name, path in model_paths.items():
        print_kv(env_name, path)
        print_kv(f"{env_name} exists", path.exists())
        if not path.exists():
            warnings.append(f"missing model path: {env_name}={path}")
            continue
        for file_name in ["config.json", "tokenizer_config.json"]:
            file_path = path / file_name
            print_kv(f"{path.name}/{file_name}", file_path.exists())
            if not file_path.exists():
                warnings.append(f"missing {file_name} in {path}")

    return warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="Check local environment for speculative decoding experiments.")
    parser.add_argument("--strict", action="store_true", help="Exit with status 1 if any warning is reported.")
    args = parser.parse_args()

    warnings: list[str] = []
    warnings.extend(check_basic())
    warnings.extend(check_cuda())
    warnings.extend(check_models())

    print_section("Summary")
    if warnings:
        print("status: WARN")
        for warning in warnings:
            print(f"- {warning}")
        return 1 if args.strict else 0

    print("status: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

