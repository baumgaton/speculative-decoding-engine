from __future__ import annotations

import importlib.metadata as metadata
import os
import platform
import re
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from spec_decode.metrics import write_json


_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def make_run_id(prefix: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}"


def resolve_run_id(run_id: str | None, *, prefix: str) -> str:
    resolved = run_id or make_run_id(prefix)
    if not _RUN_ID_RE.match(resolved):
        raise ValueError(
            "run_id must start with an alphanumeric character and contain only letters, digits, '.', '_' or '-'"
        )
    return resolved


def output_dir_for_run(output_dir: Path, *, run_id: str, use_run_id_subdir: bool) -> Path:
    return output_dir / run_id if use_run_id_subdir else output_dir


def should_skip_output(output_dir: Path, required_files: Iterable[str]) -> bool:
    return all((output_dir / name).exists() for name in required_files)


def to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return to_jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def write_resolved_config(output_dir: Path, data: dict[str, Any]) -> None:
    write_json(output_dir / "resolved_config.json", to_jsonable(data))


def write_env_info(output_dir: Path, *, project_root: Path | None = None) -> None:
    write_json(output_dir / "env_info.json", collect_env_info(project_root=project_root))


def collect_env_info(*, project_root: Path | None = None) -> dict[str, Any]:
    root = project_root or Path.cwd()
    info: dict[str, Any] = {
        "python": {
            "version": sys.version,
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "cwd": str(Path.cwd()),
        "env": _selected_env(),
        "packages": _package_versions(["torch", "transformers", "accelerate", "vllm", "pytest"]),
        "git": {
            "commit": _git_output(root, "rev-parse", "HEAD"),
            "branch": _git_output(root, "rev-parse", "--abbrev-ref", "HEAD"),
            "status_short": _git_output(root, "status", "--short"),
        },
        "cuda": _cuda_info(),
    }
    return info


def _selected_env() -> dict[str, str | None]:
    keys = [
        "CONDA_DEFAULT_ENV",
        "CUDA_DEVICE_ORDER",
        "CUDA_VISIBLE_DEVICES",
        "MODEL_CACHE_DIR",
        "DRAFT_MODEL_PATH",
        "TARGET_MODEL_PATH",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "TOKENIZERS_PARALLELISM",
        "PYTHONPATH",
    ]
    return {key: os.environ.get(key) for key in keys}


def _package_versions(packages: Iterable[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _git_output(cwd: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _cuda_info() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - depends on local environment.
        return {"torch_import_error": str(exc)}

    info: dict[str, Any] = {
        "torch_cuda": getattr(torch.version, "cuda", None),
        "is_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    }
    if torch.cuda.is_available():
        info["current_device"] = int(torch.cuda.current_device())
        info["devices"] = [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "capability": list(torch.cuda.get_device_capability(index)),
                "total_memory_bytes": int(torch.cuda.get_device_properties(index).total_memory),
            }
            for index in range(torch.cuda.device_count())
        ]
    return info
