from __future__ import annotations

from pathlib import Path

import pytest

from mediagist import knowledge, project, verify as verify_mod
from mediagist.knowledge import _safe_range
from mediagist.config import Config
from mediagist.models import Transcript


def test_knowledge_groups_slides_without_transcript(
    synthetic_video: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    project.process(synthetic_video, out, Config())
    package = knowledge.build(out, force=True)
    assert len(package.chapters) == 1
    assert len(package.units) == 3
    assert package.mode == "skeleton"
    assert all(unit.evidence for unit in package.units)


def test_knowledge_refuses_foreign_transcript(
    synthetic_video: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    project.process(synthetic_video, out, Config())
    transcript = Transcript(
        source_hash="0" * 64,
        provider="test",
        model="test",
        segments=[],
    )
    path = out / "transcript" / "transcript.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(transcript.model_dump_json(), encoding="utf-8")
    with pytest.raises(knowledge.KnowledgeError):
        knowledge.build(out, force=True)


def test_verify_detects_missing_slide(synthetic_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    evidence = project.process(synthetic_video, out, Config())
    (out / evidence.slides[0].file).unlink()
    report = verify_mod.verify(out)
    assert not report.ok
    assert any("slide image missing" in error for error in report.errors)


def test_safe_range_clamps_last_frame() -> None:
    start, end = _safe_range(180_160, 180_080, 180_080)
    assert 0 <= start < end <= 180_080
    assert end - start >= 1
