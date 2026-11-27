"""External transcripts: save_external_transcript and course2md note import."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from mediagist import checkpoint
from mediagist import verify as verify_mod
from mediagist.config import Config
from mediagist.fingerprint import file_hash, sha256_content
from mediagist.importers.course2md import _origin_url, import_course2md
from mediagist.models import EvidenceManifest, SourceInfo, Transcript, TranscriptSegment
from mediagist.checkpoint import ProjectConflictError
from mediagist.transcribe import TranscriptError, save_external_transcript


def _make_project(root: Path, *, run_state: bool = True) -> Path:
    """Minimal processed project: manifest plus run state, no audio required."""
    root.mkdir(parents=True, exist_ok=True)
    source_file = root / "source.fixture"
    source_file.write_bytes(b"source media fixture")
    source = SourceInfo(
        path=str(source_file),
        size_bytes=source_file.stat().st_size,
        mtime_ns=source_file.stat().st_mtime_ns,
        content_hash=sha256_content(source_file),
        duration_ms=6000,
    )
    if run_state:
        checkpoint.open_run(root, source, Config().model_dump())
    checkpoint.atomic_write_json(
        root / "manifest.json",
        EvidenceManifest(source=source, config=Config().model_dump()).model_dump(mode="json"),
    )
    return root


def _source_hash(root: Path) -> str:
    payload = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return payload["source"]["content_hash"]


def _external_transcript(
    source_hash: str,
    text: str = "外部原始句",
    *,
    start: int = 0,
    end: int = 2000,
) -> Transcript:
    return Transcript(
        source_hash=source_hash,
        provider="course2md",
        model="原始时间线",
        request_config={"upstream_schema": 2, "upstream_task_id": "task-1"},
        segments=[TranscriptSegment(id="seg_00001", start_ms=start, end_ms=end, text=text)],
    )


def test_save_external_transcript_writes_files_and_checkpoint(tmp_path: Path) -> None:
    root = _make_project(tmp_path / "project")
    saved = save_external_transcript(
        root, _external_transcript(_source_hash(root)), input_sha256="a" * 64
    )
    assert saved.segments[0].text == "外部原始句"

    payload = json.loads((root / "transcript/transcript.json").read_text(encoding="utf-8"))
    assert payload["provider"] == "course2md"
    assert payload["model"] == "原始时间线"
    assert payload["segments"][0]["text"] == "外部原始句"
    plain = (root / "transcript/transcript.txt").read_text(encoding="utf-8")
    assert plain == "[00:00:00 - 00:00:02] 外部原始句\n"

    state = checkpoint.load(root)
    assert state is not None
    stage = state.stages["transcribe"]
    assert stage.status == "complete"
    assert {artifact.path for artifact in stage.outputs} == {
        "transcript/transcript.json",
        "transcript/transcript.txt",
    }
    report = verify_mod.verify(root)
    assert not report.errors


def test_save_external_transcript_identical_reimport_keeps_bytes_and_mtime(
    tmp_path: Path,
) -> None:
    root = _make_project(tmp_path / "project")
    transcript = _external_transcript(_source_hash(root))
    save_external_transcript(root, transcript, input_sha256="b" * 64)
    path = root / "transcript/transcript.json"
    before = path.read_bytes()
    frozen_ns = 1_600_000_000_000_000_000
    os.utime(path, ns=(frozen_ns, frozen_ns))

    again = save_external_transcript(root, transcript, input_sha256="b" * 64)
    assert again.segments[0].text == "外部原始句"
    assert path.read_bytes() == before
    assert path.stat().st_mtime_ns == frozen_ns


def test_save_external_transcript_changed_input_replaces(tmp_path: Path) -> None:
    root = _make_project(tmp_path / "project")
    source_hash = _source_hash(root)
    save_external_transcript(
        root, _external_transcript(source_hash, "第一版"), input_sha256="c" * 64
    )
    replaced = save_external_transcript(
        root,
        _external_transcript(source_hash, "第二版", start=100, end=2500),
        input_sha256="d" * 64,
    )
    assert replaced.segments[0].text == "第二版"
    payload = json.loads((root / "transcript/transcript.json").read_text(encoding="utf-8"))
    assert payload["segments"][0]["text"] == "第二版"
    assert payload["segments"][0]["start_ms"] == 100


def test_save_external_transcript_refuses_unsaved_manual_edits(tmp_path: Path) -> None:
    root = _make_project(tmp_path / "project")
    source_hash = _source_hash(root)
    save_external_transcript(
        root, _external_transcript(source_hash), input_sha256="e" * 64
    )
    path = root / "transcript/transcript.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["segments"][0]["original_text"] = "外部原始句"
    payload["segments"][0]["text"] = "手工改过的句子"
    edited = json.dumps(payload, ensure_ascii=False, indent=2)
    path.write_text(edited, encoding="utf-8")

    with pytest.raises(TranscriptError, match="manual edits"):
        save_external_transcript(
            root, _external_transcript(source_hash, "导入新版"), input_sha256="f" * 64
        )
    assert path.read_text(encoding="utf-8") == edited

    replaced = save_external_transcript(
        root,
        _external_transcript(source_hash, "导入新版"),
        input_sha256="f" * 64,
        force=True,
    )
    assert replaced.segments[0].text == "导入新版"
    backups = list((root / "backups").glob("transcript-*.json"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == edited


def test_save_external_transcript_rejects_wrong_source_hash(tmp_path: Path) -> None:
    root = _make_project(tmp_path / "project")
    with pytest.raises(TranscriptError, match="source hash"):
        save_external_transcript(root, _external_transcript("0" * 64), input_sha256="a" * 64)
    assert not (root / "transcript/transcript.json").exists()


def test_save_external_transcript_requires_run_state(tmp_path: Path) -> None:
    root = _make_project(tmp_path / "project", run_state=False)
    with pytest.raises(TranscriptError, match="run state missing"):
        save_external_transcript(
            root, _external_transcript(_source_hash(root)), input_sha256="a" * 64
        )
    assert not (root / "transcript/transcript.json").exists()


def test_save_external_transcript_rejects_empty_segments(tmp_path: Path) -> None:
    root = _make_project(tmp_path / "project")
    empty = Transcript(source_hash=_source_hash(root), provider="course2md", model="原始时间线")
    with pytest.raises(TranscriptError, match="no segments"):
        save_external_transcript(root, empty, input_sha256="a" * 64)
    assert not (root / "transcript/transcript.json").exists()


def test_save_external_transcript_keeps_asr_chunk_cache(tmp_path: Path) -> None:
    root = _make_project(tmp_path / "project")
    chunk = root / "transcript/chunks/chunk_0000.json"
    chunk.parent.mkdir(parents=True)
    chunk.write_bytes(b'{"asr": "chunk"}')
    save_external_transcript(
        root, _external_transcript(_source_hash(root)), input_sha256="a" * 64
    )
    assert chunk.read_bytes() == b'{"asr": "chunk"}'


def _write_note(
    note_dir: Path,
    *,
    task_id: str = "task-1",
    schema: int = 2,
    duration: float = 6.0,
    events: list[dict] | None = None,
    webpage_url: str = "https://www.youtube.com/watch?v=abc123",
) -> Path:
    note_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"schema": schema, "title": "demo note"}
    if task_id:
        manifest["task_id"] = task_id
    (note_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    meta = {
        "title": "Demo Lecture",
        "uploader": "MIT OCW",
        "duration": duration,
        "webpage_url": webpage_url,
        "extractor": "youtube",
        "id": "abc123",
    }
    (note_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if events is None:
        events = [
            {"type": "speech", "start": 0.4, "end": 2.2, "text": "原始句 one", "raw": "润色 decoy"},
            {"type": "frame", "t": 1.0, "image": "frames/slide_0001.jpg"},
            {"type": "speech", "start": 2.2, "end": 4.8, "text": "第二句 3.5% -5°C"},
        ]
    (note_dir / "timeline.jsonl").write_text(
        "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events),
        encoding="utf-8",
    )
    (note_dir / "document.json").write_text(
        json.dumps({"paragraphs": ["这是润色后的完全不同文本，绝不应被导入。"]}, ensure_ascii=False),
        encoding="utf-8",
    )
    return note_dir


def _write_receipt(
    task_dir: Path,
    *,
    task_id: str = "task-1",
    success: bool = True,
    transcript_source: str | None = "subtitle",
    media: Path | None = None,
    marker: str | None = None,
) -> Path:
    task_dir.mkdir(parents=True, exist_ok=True)
    payload: dict = {"success": success, "task_id": task_id}
    if transcript_source is not None:
        payload["transcript_source"] = transcript_source
    (task_dir / "run.json").write_text(json.dumps(payload), encoding="utf-8")
    if marker is None and media is not None:
        marker = file_hash(media)
    if marker is not None:
        (task_dir / "media.sha256").write_text(marker, encoding="utf-8")
    return task_dir / "run.json"


def test_import_course2md_happy_path(synthetic_video: Path, tmp_path: Path) -> None:
    note = _write_note(tmp_path / "note")
    out = tmp_path / "project"
    transcript = import_course2md(note, synthetic_video, out, Config())

    assert transcript.provider == "course2md"
    assert transcript.model == "原始时间线"
    assert transcript.language is None
    assert [(s.id, s.start_ms, s.end_ms, s.text) for s in transcript.segments] == [
        ("seg_00001", 400, 2200, "原始句 one"),
        ("seg_00002", 2200, 4800, "第二句 3.5% -5°C"),
    ]
    config = transcript.request_config
    assert config["upstream_schema"] == 2
    assert config["upstream_task_id"] == "task-1"
    assert config["attribution"] == "course2md 原始时间线（媒体由用户指定）"
    for key in ("origin_url", "transcript_source", "media_verified"):
        assert key not in config

    on_disk = json.loads((out / "transcript/transcript.json").read_text(encoding="utf-8"))
    assert [seg["text"] for seg in on_disk["segments"]] == ["原始句 one", "第二句 3.5% -5°C"]
    state = checkpoint.load(out)
    assert state is not None
    assert state.stages["transcribe"].status == "complete"

    # An identical re-import is a checkpoint hit: bytes and mtime stay frozen.
    path = out / "transcript/transcript.json"
    before = path.read_bytes()
    frozen_ns = 1_600_000_000_000_000_000
    os.utime(path, ns=(frozen_ns, frozen_ns))
    again = import_course2md(note, synthetic_video, out, Config())
    assert again.segments[0].text == "原始句 one"
    assert path.read_bytes() == before
    assert path.stat().st_mtime_ns == frozen_ns


def test_import_course2md_verified_receipt(synthetic_video: Path, tmp_path: Path) -> None:
    note = _write_note(tmp_path / "note")
    receipt = _write_receipt(tmp_path / "task", media=synthetic_video)
    out = tmp_path / "project"
    transcript = import_course2md(note, synthetic_video, out, Config(), receipt=receipt)

    config = transcript.request_config
    assert config["media_verified"] is True
    assert config["transcript_source"] == "subtitle"
    assert config["origin_url"] == "https://www.youtube.com/watch?v=abc123"
    assert config["title"] == "Demo Lecture"
    assert config["author"] == "MIT OCW"
    assert config["platform_id"] == "abc123"
    assert config["extractor"] == "youtube"
    assert "attribution" not in config

    # A source URL carrying credentials is never stored.
    meta_path = note / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["webpage_url"] = "https://user:pw@www.youtube.com/watch?v=abc123"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    stripped = import_course2md(note, synthetic_video, out, Config(), receipt=receipt)
    assert "origin_url" not in stripped.request_config


@pytest.fixture()
def marker_project(tmp_path: Path) -> tuple[Path, Path, bytes]:
    """A project holding an imported transcript that failed imports must keep."""
    root = _make_project(tmp_path / "marker")
    save_external_transcript(
        root, _external_transcript(_source_hash(root), "既有导入"), input_sha256="0" * 64
    )
    path = root / "transcript/transcript.json"
    return root, path, path.read_bytes()


def _assert_untouched(root: Path, path: Path, before: bytes) -> None:
    assert path.read_bytes() == before
    assert not (root / "audio").exists()  # project.process never ran


def test_import_rejects_schema_mismatch(
    marker_project: tuple[Path, Path, bytes], synthetic_video: Path, tmp_path: Path
) -> None:
    root, path, before = marker_project
    note = _write_note(tmp_path / "note", schema=3)
    with pytest.raises(TranscriptError, match="schema"):
        import_course2md(note, synthetic_video, root, Config())
    _assert_untouched(root, path, before)


def test_import_rejects_missing_task_id(
    marker_project: tuple[Path, Path, bytes], synthetic_video: Path, tmp_path: Path
) -> None:
    root, path, before = marker_project
    note = _write_note(tmp_path / "note", task_id="")
    with pytest.raises(TranscriptError, match="task_id"):
        import_course2md(note, synthetic_video, root, Config())
    _assert_untouched(root, path, before)


def test_import_rejects_empty_speech_list(
    marker_project: tuple[Path, Path, bytes], synthetic_video: Path, tmp_path: Path
) -> None:
    root, path, before = marker_project
    note = _write_note(
        tmp_path / "note", events=[{"type": "frame", "t": 1.0, "image": "frames/x.jpg"}]
    )
    with pytest.raises(TranscriptError, match="no speech events"):
        import_course2md(note, synthetic_video, root, Config())
    _assert_untouched(root, path, before)


def test_import_rejects_meta_duration_mismatch(
    marker_project: tuple[Path, Path, bytes], synthetic_video: Path, tmp_path: Path
) -> None:
    root, path, before = marker_project
    note = _write_note(tmp_path / "note", duration=30.0)
    with pytest.raises(TranscriptError, match="duration"):
        import_course2md(note, synthetic_video, root, Config())
    _assert_untouched(root, path, before)


def test_import_rejects_unsuccessful_receipt(
    marker_project: tuple[Path, Path, bytes], synthetic_video: Path, tmp_path: Path
) -> None:
    root, path, before = marker_project
    note = _write_note(tmp_path / "note")
    receipt = _write_receipt(tmp_path / "task", success=False, media=synthetic_video)
    with pytest.raises(TranscriptError, match="success"):
        import_course2md(note, synthetic_video, root, Config(), receipt=receipt)
    _assert_untouched(root, path, before)


def test_import_rejects_receipt_task_id_mismatch(
    marker_project: tuple[Path, Path, bytes], synthetic_video: Path, tmp_path: Path
) -> None:
    root, path, before = marker_project
    note = _write_note(tmp_path / "note")
    receipt = _write_receipt(tmp_path / "task", task_id="other-task", media=synthetic_video)
    with pytest.raises(TranscriptError, match="task_id"):
        import_course2md(note, synthetic_video, root, Config(), receipt=receipt)
    _assert_untouched(root, path, before)


def test_import_rejects_receipt_without_media_marker(
    marker_project: tuple[Path, Path, bytes], synthetic_video: Path, tmp_path: Path
) -> None:
    root, path, before = marker_project
    note = _write_note(tmp_path / "note")
    receipt = _write_receipt(tmp_path / "task")
    with pytest.raises(TranscriptError, match="media marker"):
        import_course2md(note, synthetic_video, root, Config(), receipt=receipt)
    _assert_untouched(root, path, before)


def test_import_rejects_receipt_media_marker_mismatch(
    marker_project: tuple[Path, Path, bytes], synthetic_video: Path, tmp_path: Path
) -> None:
    root, path, before = marker_project
    note = _write_note(tmp_path / "note")
    receipt = _write_receipt(tmp_path / "task", marker="1" * 64)
    with pytest.raises(TranscriptError, match="does not match"):
        import_course2md(note, synthetic_video, root, Config(), receipt=receipt)
    _assert_untouched(root, path, before)


def test_import_rejects_unreadable_receipt(
    marker_project: tuple[Path, Path, bytes], synthetic_video: Path, tmp_path: Path
) -> None:
    root, path, before = marker_project
    note = _write_note(tmp_path / "note")
    with pytest.raises(TranscriptError, match="receipt"):
        import_course2md(note, synthetic_video, root, Config(), receipt=tmp_path / "missing/run.json")
    _assert_untouched(root, path, before)


def test_import_rejects_event_starting_beyond_media(
    synthetic_video: Path, tmp_path: Path
) -> None:
    note = _write_note(tmp_path / "note")
    out = tmp_path / "project"
    import_course2md(note, synthetic_video, out, Config())
    path = out / "transcript/transcript.json"
    before = path.read_bytes()

    bad = _write_note(
        tmp_path / "bad-note",
        events=[{"type": "speech", "start": 10.0, "end": 12.0, "text": "超出媒体范围"}],
    )
    with pytest.raises(TranscriptError, match="beyond the media duration"):
        import_course2md(bad, synthetic_video, out, Config())
    assert path.read_bytes() == before


def test_invalid_timeline_does_not_create_project(synthetic_video: Path, tmp_path: Path) -> None:
    note = _write_note(
        tmp_path / "note",
        events=[{"type": "speech", "start": 0.1, "end": 100.0, "text": "异常拖尾"}],
    )
    out = tmp_path / "project"
    with pytest.raises(TranscriptError, match="ends beyond the media duration"):
        import_course2md(note, synthetic_video, out, Config())
    assert not out.exists()


def test_import_clamps_tail_drift(synthetic_video: Path, tmp_path: Path) -> None:
    note = _write_note(
        tmp_path / "note",
        events=[
            {"type": "speech", "start": 0.4, "end": 2.2, "text": "正常句"},
            {"type": "speech", "start": 5.5, "end": 6.9, "text": "拖尾句"},
        ],
    )
    out = tmp_path / "project"
    transcript = import_course2md(note, synthetic_video, out, Config())

    duration_ms = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["source"][
        "duration_ms"
    ]
    assert [(s.start_ms, s.end_ms, s.text) for s in transcript.segments] == [
        (400, 2200, "正常句"),
        (5500, duration_ms, "拖尾句"),
    ]
    issues = [q for q in transcript.quality if q.code == "course2md_tail_clamp"]
    assert len(issues) == 1
    assert issues[0].severity == "warning"
    assert "1 clamped" in issues[0].message


def test_import_refuses_project_from_another_source(
    synthetic_video: Path, tmp_path: Path
) -> None:
    other = _make_project(tmp_path / "other")
    note = _write_note(tmp_path / "note")
    with pytest.raises(ProjectConflictError):
        import_course2md(note, synthetic_video, other, Config())


def test_list_notes_scans_library_and_skips_hidden_or_escaping_symlinks(
    tmp_path: Path,
) -> None:
    from mediagist.importers.course2md import list_notes

    lib = tmp_path / "library"
    note1 = _write_note(lib / "local" / "lesson1")
    # Hidden directory should be skipped.
    _write_note(lib / ".course2md" / "work" / "ignored")
    # Symlink escaping library_root should be skipped.
    outside = _write_note(tmp_path / "outside_note")
    escape_link = lib / "local" / "escape"
    escape_link.symlink_to(outside, target_is_directory=True)

    notes = list_notes(lib)
    assert len(notes) == 1
    assert notes[0]["note_dir"] == str(note1.resolve())
    assert notes[0]["speech_count"] == 2
    assert notes[0]["title"] == "Demo Lecture"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.youtube.com/watch?v=abc", "https://www.youtube.com/watch?v=abc"),
        ("http://example.com/lecture", "http://example.com/lecture"),
        ("https://user:pw@www.youtube.com/watch?v=abc", None),
        ("https://user@example.com/x", None),
        ("/Users/kevin/lecture.mp4", None),
        ("file:///tmp/lecture.mp4", None),
        ("ftp://example.com/x", None),
        ("not a url", None),
        (None, None),
        (123, None),
    ],
)
def test_origin_url_rules(url: object, expected: str | None) -> None:
    assert _origin_url(url) == expected
