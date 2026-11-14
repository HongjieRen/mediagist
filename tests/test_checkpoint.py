from __future__ import annotations

from pathlib import Path

import pytest

from mediagist import checkpoint
from mediagist.config import Config
from mediagist.fingerprint import sha256_content, source_info, stage_fingerprint


def test_content_hash_changes_with_content(tmp_path: Path) -> None:
    first = tmp_path / "a.bin"
    second = tmp_path / "b.bin"
    first.write_bytes(b"one" * 1000)
    second.write_bytes(b"two" * 1000)
    assert sha256_content(first) != sha256_content(second)


def test_stage_fingerprint_sensitive_to_config_and_source(synthetic_video: Path) -> None:
    source = source_info(synthetic_video)
    one = stage_fingerprint(source=source, stage_config={"threshold": 0.3})
    two = stage_fingerprint(source=source, stage_config={"threshold": 0.4})
    assert one != two


def test_checkpoint_invalidates_when_output_disappears(synthetic_video: Path, tmp_path: Path) -> None:
    source = source_info(synthetic_video)
    cfg = Config()
    root = tmp_path / "project"
    root.mkdir()
    state = checkpoint.open_run(root, source, cfg.model_dump())

    output = root / "artifact.txt"
    output.write_text("payload", encoding="utf-8")
    fingerprint = stage_fingerprint(source=source, stage_config={"x": 1})
    checkpoint.begin(root, state, "demo", fingerprint)
    checkpoint.complete(root, state, "demo", fingerprint, [output])

    assert checkpoint.is_complete(root, state, "demo", fingerprint)
    output.unlink()
    assert not checkpoint.is_complete(root, state, "demo", fingerprint)
    assert not checkpoint.is_complete(root, state, "demo", "different")


def test_open_run_refuses_other_source_unless_forced(
    synthetic_video: Path, tmp_path: Path
) -> None:
    source = source_info(synthetic_video)
    cfg = Config()
    root = tmp_path / "project"
    root.mkdir()
    checkpoint.open_run(root, source, cfg.model_dump())

    changed = source.model_copy(update={"content_hash": "f" * 64})
    with pytest.raises(checkpoint.ProjectConflictError):
        checkpoint.open_run(root, changed, cfg.model_dump())

    state = checkpoint.open_run(root, changed, cfg.model_dump(), force=True)
    assert state.source.content_hash == changed.content_hash
    assert (root / "run.previous.json").is_file()


def test_open_run_refuses_legacy_directory(tmp_path: Path, synthetic_video: Path) -> None:
    source = source_info(synthetic_video)
    root = tmp_path / "legacy"
    root.mkdir()
    (root / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(checkpoint.ProjectConflictError):
        checkpoint.open_run(root, source, Config().model_dump())
