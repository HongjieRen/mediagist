"""Tests for reading-view Markdown (YAML frontmatter) and interactive HTML exports."""

from __future__ import annotations

import json
from pathlib import Path

from mediagist import checkpoint, export, export_reading, knowledge, reading
from mediagist.models import Transcript, TranscriptSegment


def test_reading_markdown_has_obsidian_yaml_frontmatter(evidence_project: Path) -> None:
    root = evidence_project
    tr_path = root / "transcript" / "transcript.json"
    tr = Transcript.model_validate_json(tr_path.read_text(encoding="utf-8"))
    tr.request_config = {
        "title": '课程: "AI" & 架构',
        "author": "张老师",
        "origin_url": "https://example.com/watch?v=1",
    }
    tr.segments = [
        TranscriptSegment(id="seg_1", start_ms=0, end_ms=3000, text="第一段讲解"),
    ]
    checkpoint.atomic_write_json(tr_path, tr.model_dump(mode="json"))

    paths = export_reading.export_reading(root)
    md_path = Path(paths["reading_markdown"])
    html_path = Path(paths["reading_html"])
    assert md_path.is_file()
    assert html_path.is_file()

    md_text = md_path.read_text(encoding="utf-8")
    assert md_text.startswith("---\n")
    frontmatter, body = md_text.split("\n---\n", 1)
    expected_title = json.dumps('课程: "AI" & 架构', ensure_ascii=False)
    assert f"title: {expected_title}" in frontmatter
    assert 'author: "张老师"' in frontmatter
    assert 'origin_url: "https://example.com/watch?v=1"' in frontmatter
    assert "duration_ms: 6000" in frontmatter
    assert "  - mediagist\n  - video-notes" in frontmatter
    assert '# 课程: "AI" & 架构' in body

    html_text = html_path.read_text(encoding="utf-8")
    assert 'id="reading-search"' in html_text
    assert 'id="reading-search-count"' in html_text
    assert 'id="follow-play"' in html_text
    assert 'data-rate="1.5"' in html_text
    assert "event.metaKey || event.ctrlKey || event.altKey" in html_text
    assert "data-start='0' data-end='3000'" in html_text


def test_export_all_returns_all_four_paths(evidence_project: Path) -> None:
    root = evidence_project
    knowledge.build(root)
    reading.build(root)
    paths = export.export_all(root)
    assert set(paths.keys()) == {"markdown", "html", "reading_markdown", "reading_html"}
    for path_str in paths.values():
        assert Path(path_str).is_file()


def test_reading_exports_include_bookmarks_summary_and_filter(evidence_project: Path) -> None:
    from mediagist import revisions

    root = evidence_project
    tr = Transcript.model_validate_json((root / "transcript/transcript.json").read_text(encoding="utf-8"))
    seg = tr.segments[0]
    key = revisions.transcript_key(tr.source_hash, seg.start_ms, seg.end_ms)
    revisions.add_edit(root, kind="bookmark", key=key, field="note", value="重点公式")

    paths = export_reading.export_reading(root)
    md_text = Path(paths["reading_markdown"]).read_text(encoding="utf-8")
    html_text = Path(paths["reading_html"]).read_text(encoding="utf-8")

    assert "## 重点书签" in md_text
    assert "重点公式" in md_text
    assert "★ " in md_text
    assert 'id="starred-only"' in html_text
    assert "data-starred='1'" in html_text
    assert "重点公式" in html_text
