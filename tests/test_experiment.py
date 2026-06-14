from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from spec_decode.experiment import (
    collect_env_info,
    output_dir_for_run,
    resolve_run_id,
    should_skip_output,
    to_jsonable,
)


@dataclass(frozen=True)
class ExampleConfig:
    path: Path
    values: tuple[int, ...]


def test_resolve_run_id_accepts_explicit_value() -> None:
    assert resolve_run_id("test_run-1", prefix="benchmark") == "test_run-1"


def test_resolve_run_id_rejects_spaces() -> None:
    with pytest.raises(ValueError):
        resolve_run_id("bad run id", prefix="benchmark")


def test_output_dir_for_run_uses_optional_subdir(tmp_path: Path) -> None:
    assert output_dir_for_run(tmp_path, run_id="abc", use_run_id_subdir=False) == tmp_path
    assert output_dir_for_run(tmp_path, run_id="abc", use_run_id_subdir=True) == tmp_path / "abc"


def test_to_jsonable_converts_dataclasses_and_paths(tmp_path: Path) -> None:
    data = to_jsonable({"config": ExampleConfig(path=tmp_path / "model", values=(1, 2))})

    assert data == {"config": {"path": str(tmp_path / "model"), "values": [1, 2]}}


def test_should_skip_output_requires_all_files(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text("{}", encoding="utf-8")

    assert should_skip_output(tmp_path, ["summary.json"])
    assert not should_skip_output(tmp_path, ["summary.json", "metrics.jsonl"])


def test_collect_env_info_contains_reproducibility_sections() -> None:
    info = collect_env_info()

    assert "python" in info
    assert "env" in info
    assert "packages" in info
    assert "git" in info
    assert "cuda" in info
