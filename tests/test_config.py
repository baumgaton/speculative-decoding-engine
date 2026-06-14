from __future__ import annotations

from pathlib import Path

from spec_decode.config import expand_path, load_model_pair_config, model_pair_from_paths


def test_expand_path_expands_environment(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_ROOT", "/tmp/models")

    assert expand_path("${MODEL_ROOT}/Qwen").as_posix() == "/tmp/models/Qwen"


def test_load_model_pair_config(tmp_path: Path) -> None:
    config_path = tmp_path / "pair.yaml"
    draft_path = tmp_path / "draft"
    target_path = tmp_path / "target"
    config_path.write_text(
        f"""
name: test_pair
runtime:
  dtype: fp16
  device: cpu
tokenizer:
  local_files_only: true
  trust_remote_code: true
  use_chat_template: false
models:
  draft:
    name: draft-test
    path: {draft_path}
  target:
    name: target-test
    path: {target_path}
""",
        encoding="utf-8",
    )

    pair = load_model_pair_config(config_path)

    assert pair.name == "test_pair"
    assert pair.draft.role == "draft"
    assert pair.target.role == "target"
    assert pair.draft.dtype == "fp16"
    assert pair.target.device == "cpu"
    assert pair.prompt.use_chat_template is False


def test_model_pair_from_paths(tmp_path: Path) -> None:
    pair = model_pair_from_paths(tmp_path / "draft", tmp_path / "target", dtype="bf16", device="cpu")

    assert pair.draft.path == tmp_path / "draft"
    assert pair.target.path == tmp_path / "target"
    assert pair.draft.dtype == "bf16"
    assert pair.target.device == "cpu"

