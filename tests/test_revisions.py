from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mediagist import cli, knowledge, revisions, verify
from mediagist.models import Transcript


def _transcript(root: Path) -> Transcript:
    return Transcript.model_validate_json(
        (root / "transcript/transcript.json").read_text(encoding="utf-8")
    )


def _source_hash(root: Path) -> str:
    return json.loads((root / "manifest.json").read_text())["source"]["content_hash"]


def _segment_key(root: Path) -> str:
    transcript = _transcript(root)
    segment = transcript.segments[0]
    return revisions.transcript_key(
        transcript.source_hash, segment.start_ms, segment.end_ms
    )


def test_transcript_revision_applied_and_original_kept(evidence_project: Path) -> None:
    root = evidence_project
    revisions.add_edit(
        root,
        kind="transcript",
        key=_segment_key(root),
        field="text",
        value="路演项目",
        note="纠正专有名词",
    )
    package = knowledge.build(root)
    assert "路演项目" in package.units[0].summary
    effective, issues = revisions.apply_transcript(
        _transcript(root), revisions.load(root)
    )
    assert effective.segments[0].text == "路演项目"
    assert effective.segments[0].original_text == "原始转写"
    assert not issues
    assert verify.verify(root).ok


def test_revision_store_hash_changes_with_edit(evidence_project: Path) -> None:
    root = evidence_project
    empty = revisions.hash_of(revisions.load(root))
    revisions.add_edit(
        root, kind="transcript", key=_segment_key(root), field="text", value="改正"
    )
    assert revisions.hash_of(revisions.load(root)) != empty


def test_transcript_revision_orphaned_when_timing_changes(evidence_project: Path) -> None:
    root = evidence_project
    revisions.add_edit(
        root, kind="transcript", key=_segment_key(root), field="text", value="改正"
    )
    payload = json.loads((root / "transcript/transcript.json").read_text())
    payload["segments"][0]["start_ms"] = 1000
    payload["segments"][0]["end_ms"] = 6000
    (root / "transcript/transcript.json").write_text(json.dumps(payload))
    package = knowledge.build(root, force=True)
    assert any(issue.code == "revision_orphaned" for issue in package.quality)
    assert not verify.verify(root).ok
    assert any(
        "no longer matches" in error for error in verify.verify(root).errors
    )


def test_unit_revision_survives_rebuild(evidence_project: Path) -> None:
    root = evidence_project
    package = knowledge.build(root)
    unit = package.units[0]
    key = revisions.unit_identity(package.source_hash, unit)
    revisions.add_edit(
        root, kind="unit", key=key, field="title", value="人工标题", note="修正"
    )
    rebuilt = knowledge.build(root, force=True)
    assert rebuilt.units[0].title == "人工标题"
    assert rebuilt.units[0].user_edited
    assert rebuilt.units[0].origin == "user"
    assert not revisions.uncovered_edits(rebuilt, revisions.load(root))

    transcript = json.loads((root / "transcript/transcript.json").read_text())
    transcript["segments"][0]["text"] = "识别修正"
    (root / "transcript/transcript.json").write_text(json.dumps(transcript))
    again = knowledge.build(root)
    assert again.units[0].title == "人工标题"
    assert verify.verify(root).ok

    revision = revisions.load(root).revisions[0]
    assert revisions.delete_edit(root, revision.id)
    restored = knowledge.build(root, force=True)
    assert restored.units[0].title == unit.title


def test_revision_chapter_title_survives_rebuild(evidence_project: Path) -> None:
    root = evidence_project
    package = knowledge.build(root)
    chapter = package.chapters[0]
    key = revisions.chapter_identity(package.source_hash, chapter)
    revisions.add_edit(
        root, kind="chapter", key=key, field="title", value="人工章节", note=None
    )
    rebuilt = knowledge.build(root, force=True)
    assert rebuilt.chapters[0].title == "人工章节"
    assert rebuilt.chapters[0].title_origin == "user"
    assert verify.verify(root).ok


def test_unknown_target_is_rejected(evidence_project: Path) -> None:
    with pytest.raises(KeyError):
        revisions.add_edit(
            evidence_project,
            kind="unit",
            key="missing",
            field="title",
            value="不会写入",
        )


def test_unit_revision_survives_quote_narrowing(evidence_project: Path) -> None:
    from tests.test_enrich import FakeProvider, _cfg

    root = evidence_project
    first = knowledge.build(root, provider=FakeProvider(quote=""), cfg=_cfg())
    unit = first.units[0]
    key = revisions.unit_identity(first.source_hash, unit)
    revisions.add_edit(
        root, kind="unit", key=key, field="title", value="人工标题", note="缩窄证据"
    )
    rebuilt = knowledge.build(
        root, force=True, provider=FakeProvider(quote="原始转写"), cfg=_cfg()
    )
    assert rebuilt.units[0].title == "人工标题"
    assert rebuilt.units[0].key == key
    assert verify.verify(root).ok


def test_revision_store_of_another_source_is_reported(evidence_project: Path) -> None:
    root = evidence_project
    store = revisions.RevisionStore(source_hash="f" * 64)
    revisions.upsert(
        store,
        kind="transcript",
        key="x",
        field="text",
        value="other",
        original_value="original",
    )
    revisions.save(root, store)
    package = knowledge.build(root)
    _, issues = revisions.apply_package(package, store)
    assert any(issue.code == "revision_source_mismatch" for issue in issues)


def test_revisions_cli_roundtrip(evidence_project: Path) -> None:
    root = evidence_project
    key = _segment_key(root)
    runner = CliRunner()
    added = runner.invoke(
        cli.app,
        [
            "revisions", "add", str(root),
            "--kind", "transcript", "--key", key, "--field", "text", "--value", "改正",
            "--note", "测试",
        ],
    )
    assert added.exit_code == 0, added.output
    listed = runner.invoke(cli.app, ["revisions", "list", str(root)])
    assert listed.exit_code == 0
    assert "改正" in listed.output
    store = revisions.load(root)
    deleted = runner.invoke(
        cli.app, ["revisions", "delete", str(root), "--id", store.revisions[0].id]
    )
    assert deleted.exit_code == 0
    assert not revisions.load(root).revisions
