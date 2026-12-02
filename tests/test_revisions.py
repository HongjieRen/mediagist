from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from mediagist import cli, knowledge, revisions, verify
from mediagist.models import Transcript, TranscriptSegment


def _transcript(root: Path) -> Transcript:
    return Transcript.model_validate_json(
        (root / "transcript/transcript.json").read_text(encoding="utf-8")
    )


def _source_hash(root: Path) -> str:
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))["source"]["content_hash"]


def _segment_key(root: Path) -> str:
    transcript = _transcript(root)
    segment = transcript.segments[0]
    return revisions.transcript_key(
        transcript.source_hash, segment.start_ms, segment.end_ms
    )


def _rewrite_segment_text(root: Path, text: str) -> None:
    """Simulate a re-import: same time key, new recognized text."""
    payload = json.loads((root / "transcript/transcript.json").read_text(encoding="utf-8"))
    payload["segments"][0]["text"] = text
    (root / "transcript/transcript.json").write_text(json.dumps(payload), encoding="utf-8")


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
    payload = json.loads((root / "transcript/transcript.json").read_text(encoding="utf-8"))
    payload["segments"][0]["start_ms"] = 1000
    payload["segments"][0]["end_ms"] = 6000
    (root / "transcript/transcript.json").write_text(json.dumps(payload), encoding="utf-8")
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

    transcript = json.loads((root / "transcript/transcript.json").read_text(encoding="utf-8"))
    transcript["segments"][0]["text"] = "识别修正"
    (root / "transcript/transcript.json").write_text(json.dumps(transcript), encoding="utf-8")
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


def test_revision_record_without_original_value_is_invalid() -> None:
    with pytest.raises(ValidationError):
        revisions.RevisionStore.model_validate(
            {
                "source_hash": "f" * 64,
                "revisions": [
                    {
                        "id": "rev_1",
                        "target": {"kind": "transcript", "key": "k", "field": "text"},
                        "value": "改正",
                    }
                ],
            }
        )


def test_stale_revision_is_reported_but_not_applied(evidence_project: Path) -> None:
    root = evidence_project
    key = _segment_key(root)
    revision = revisions.add_edit(
        root, kind="transcript", key=key, field="text", value="修订B"
    )
    assert revision.original_value == "原始转写"
    _rewrite_segment_text(root, "新识别C")

    effective, issues = revisions.apply_transcript(
        _transcript(root), revisions.load(root)
    )
    assert effective.segments[0].text == "新识别C"
    assert effective.segments[0].original_text is None
    stale = [issue for issue in issues if issue.code == "revision_stale"]
    assert len(stale) == 1
    assert stale[0].severity == "warning"
    assert stale[0].ref == revision.id
    assert not any(issue.code == "revision_orphaned" for issue in issues)

    store = revisions.load(root)
    assert [item.id for item in store.revisions] == [revision.id]
    items = revisions.statuses(store, _transcript(root), None)
    assert len(items) == 1
    item = items[0]
    assert item.status == "stale"
    assert item.target_key == key
    assert item.current_base == "新识别C"
    assert item.original_value == "原始转写"

    report = verify.verify(root)
    assert report.ok
    assert any(revision.id in warning for warning in report.warnings)
    assert not any(revision.id in error for error in report.errors)


def test_stale_revision_requires_expected_base_to_reconfirm(
    evidence_project: Path,
) -> None:
    root = evidence_project
    key = _segment_key(root)
    first = revisions.add_edit(
        root, kind="transcript", key=key, field="text", value="修订B"
    )
    _rewrite_segment_text(root, "新识别C")

    with pytest.raises(ValueError):
        revisions.add_edit(
            root, kind="transcript", key=key, field="text", value="修订D"
        )
    with pytest.raises(ValueError):
        revisions.add_edit(
            root, kind="transcript", key=key, field="text",
            value="修订D", expected_base="旧文本A",
        )
    store = revisions.load(root)
    assert [item.id for item in store.revisions] == [first.id]
    assert store.revisions[0].value == "修订B"

    second = revisions.add_edit(
        root, kind="transcript", key=key, field="text",
        value="修订D", expected_base="新识别C",
    )
    assert second.original_value == "新识别C"
    store = revisions.load(root)
    assert [item.id for item in store.revisions] == [second.id]
    assert store.revisions[0].value == "修订D"

    assert revisions.delete_edit(root, second.id)
    effective, issues = revisions.apply_transcript(
        _transcript(root), revisions.load(root)
    )
    assert effective.segments[0].text == "新识别C"
    assert not issues


def test_active_revision_preserves_first_original_value(evidence_project: Path) -> None:
    root = evidence_project
    key = _segment_key(root)
    first = revisions.add_edit(
        root, kind="transcript", key=key, field="text", value="修订B"
    )
    assert first.original_value == "原始转写"
    second = revisions.add_edit(
        root, kind="transcript", key=key, field="text", value="修订E"
    )
    assert second.original_value == "原始转写"
    third = revisions.add_edit(
        root, kind="transcript", key=key, field="text",
        value="修订F", expected_base="原始转写",
    )
    assert third.original_value == "原始转写"
    effective, issues = revisions.apply_transcript(
        _transcript(root), revisions.load(root)
    )
    assert effective.segments[0].text == "修订F"
    assert not issues


def test_duplicate_time_key_is_never_resolved_arbitrarily(evidence_project: Path) -> None:
    root = evidence_project
    key = _segment_key(root)
    revision = revisions.add_edit(
        root, kind="transcript", key=key, field="text", value="修订B"
    )
    payload = json.loads((root / "transcript/transcript.json").read_text(encoding="utf-8"))
    duplicate = dict(payload["segments"][0])
    duplicate["id"] = "seg_2"
    payload["segments"].append(duplicate)
    (root / "transcript/transcript.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        revisions.add_edit(
            root, kind="transcript", key=key, field="text", value="修订C"
        )
    store = revisions.load(root)
    assert [item.id for item in store.revisions] == [revision.id]

    items = revisions.statuses(store, _transcript(root), None)
    assert len(items) == 1
    assert items[0].status == "stale"
    assert items[0].target_key == key
    assert items[0].current_base is None
    assert items[0].original_value == "原始转写"

    effective, issues = revisions.apply_transcript(_transcript(root), store)
    assert [segment.text for segment in effective.segments] == ["原始转写", "原始转写"]
    stale = [issue for issue in issues if issue.code == "revision_stale"]
    assert len(stale) == 1
    assert stale[0].ref == revision.id
    assert not any(issue.code == "revision_orphaned" for issue in issues)


def test_expected_base_is_rejected_for_unit_targets(evidence_project: Path) -> None:
    root = evidence_project
    package = knowledge.build(root)
    key = revisions.unit_identity(package.source_hash, package.units[0])
    with pytest.raises(ValueError):
        revisions.add_edit(
            root, kind="unit", key=key, field="title",
            value="人工标题", expected_base="任意",
        )
    assert not revisions.load(root).revisions


def test_batch_transcript_replace_preview_apply_and_undo_batch(evidence_project: Path) -> None:
    root = evidence_project
    tr_path = root / "transcript" / "transcript.json"
    tr = Transcript.model_validate_json(tr_path.read_text(encoding="utf-8"))
    tr.segments = [
        TranscriptSegment(id="seg_1", start_ms=0, end_ms=2000, text="我们在滑东地区"),
        TranscriptSegment(id="seg_2", start_ms=2000, end_ms=4000, text="滑东很重要"),
        TranscriptSegment(id="seg_3", start_ms=4000, end_ms=6000, text="无关句子"),
    ]
    tr_path.write_text(tr.model_dump_json(), encoding="utf-8")
    raw_before = tr_path.read_bytes()

    preview = revisions.preview_transcript_replace(root, "滑东", "华东")
    assert preview["count"] == 2
    assert [m["after"] for m in preview["matches"]] == ["我们在华东地区", "华东很重要"]

    applied = revisions.apply_transcript_replace(root, "滑东", "华东")
    assert applied["applied"] == 2
    assert applied["batch_id"].startswith("batch_")
    assert tr_path.read_bytes() == raw_before

    effective, issues = revisions.apply_transcript(_transcript(root), revisions.load(root))
    assert not issues
    assert [s.text for s in effective.segments] == ["我们在华东地区", "华东很重要", "无关句子"]

    removed = revisions.delete_batch(root, applied["batch_id"])
    assert removed == 2
    reverted, _ = revisions.apply_transcript(_transcript(root), revisions.load(root))
    assert [s.text for s in reverted.segments] == ["我们在滑东地区", "滑东很重要", "无关句子"]


def test_bookmark_survives_rebuild_and_attaches_to_reading(evidence_project: Path) -> None:
    from mediagist import reading

    root = evidence_project
    key = _segment_key(root)
    bm = revisions.add_edit(
        root, kind="bookmark", key=key, field="note", value="重要定义"
    )
    assert bm.target.kind == "bookmark"
    assert bm.original_value == ""

    pkg = knowledge.build(root)
    assert not [i for i in pkg.quality if i.code == "revision_orphaned"]
    items = revisions.statuses(revisions.load(root), _transcript(root), pkg)
    assert len(items) == 1 and items[0].status == "active" and items[0].kind == "bookmark"

    doc = reading.build(root)
    member = doc.sections[0].paragraphs[0].segments[0]
    assert member.starred is True
    assert member.bookmark_note == "重要定义"
    assert member.bookmark_id == bm.id

    assert revisions.delete_edit(root, bm.id)
    doc2 = reading.build(root)
    assert doc2.sections[0].paragraphs[0].segments[0].starred is False
