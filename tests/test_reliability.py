from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from mediagist import audio, checkpoint, export, knowledge, ocr, project, transcribe, verify
from mediagist.cli import _project_config
from mediagist.config import Config
from mediagist.fingerprint import sha256_content, source_info
from mediagist.models import (
    AudioInfo, EvidenceRef, SourceInfo,
)


def slide_refs(package):
    return [ref for unit in package.units for ref in unit.evidence if ref.kind == "slide"]


@pytest.mark.parametrize("with_transcript", [True, False])
def test_repeated_slides_follow_all_occurrences(evidence_project: Path, with_transcript: bool) -> None:
    if not with_transcript:
        (evidence_project / "transcript/transcript.json").unlink()
    package = knowledge.build(evidence_project)
    assert [(r.ref_id, r.start_ms, r.end_ms) for r in slide_refs(package)] == [
        ("slide_0001", 0, 2000), ("slide_0002", 2000, 4000),
        ("slide_0001", 4000, 6000),
    ]
    html = export.export_html(evidence_project).read_text(encoding="utf-8")
    assert 'data-ms="4000"' in html
    assert "00:00:04</figcaption>" in html


def test_persistent_slide_carried_into_next_chapter(evidence_project: Path) -> None:
    root = evidence_project
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    manifest["source"]["duration_ms"] = 480000
    manifest["slides"] = manifest["slides"][:1]
    manifest["slides"][0]["occurrences"] = [{"ts_ms": 0, "thumbnail": "slide_0001.png"}]
    checkpoint.atomic_write_json(root / "manifest.json", manifest)
    transcript = json.loads((root / "transcript/transcript.json").read_text(encoding="utf-8"))
    transcript["segments"] = [
        {"id": f"seg_{i}", "start_ms": i * 60000, "end_ms": (i + 1) * 60000, "text": "讲解"}
        for i in range(8)
    ]
    checkpoint.atomic_write_json(root / "transcript/transcript.json", transcript)
    package = knowledge.build(root)
    assert len(package.chapters) > 1
    assert all(any(r.kind == "slide" for r in u.evidence) for u in package.units)


def test_knowledge_cache_tracks_manifest_and_profile(evidence_project: Path) -> None:
    root = evidence_project
    knowledge.build(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    manifest["slides"][1]["ts_ms"] = 3000
    manifest["slides"][1]["occurrences"][0]["ts_ms"] = 3000
    manifest["config"]["profile"] = "talk"
    checkpoint.atomic_write_json(root / "manifest.json", manifest)
    package = knowledge.build(root)
    assert slide_refs(package)[1].start_ms == 3000


def test_manual_knowledge_edits_require_force_and_are_backed_up(evidence_project: Path) -> None:
    root = evidence_project
    package = knowledge.build(root)
    package.units[0].title = "MY MANUAL CORRECTION"
    package.units[0].user_edited = True
    path = root / "knowledge/knowledge.json"
    checkpoint.atomic_write_json(path, package.model_dump(mode="json"))
    before = path.read_bytes()
    transcript = json.loads((root / "transcript/transcript.json").read_text(encoding="utf-8"))
    transcript["segments"][0]["text"] = "识别修正"
    checkpoint.atomic_write_json(root / "transcript/transcript.json", transcript)
    with pytest.raises(knowledge.KnowledgeError, match="(?i)(edit|修订)"):
        knowledge.build(root)
    assert path.read_bytes() == before
    knowledge.build(root, force=True)
    assert any(p.read_bytes() == before for p in (root / "backups").glob("knowledge-*.json"))


class ColorOcr:
    name = "color-fixture"

    def __init__(self):
        self.calls = 0

    def read(self, path):
        self.calls += 1
        with Image.open(path) as image:
            color = image.getpixel((0, 0))
        return [{"text": str(color), "score": 1, "box": None}]


def test_ocr_recomputes_when_same_id_image_changes(evidence_project: Path) -> None:
    root = evidence_project
    provider = ColorOcr()
    ocr.ocr_project(root, Config(), provider=provider)
    before = provider.calls
    Image.new("RGB", (80, 60), "green").save(root / "slide_0002.png")
    ocr.ocr_project(root, Config(), provider=provider)
    assert provider.calls > before
    assert "128" in json.loads((root / "ocr/slide_0002.json").read_text(encoding="utf-8"))["text"]


def test_knowledge_does_not_load_stale_ocr(evidence_project: Path) -> None:
    root = evidence_project
    ocr.ocr_project(root, Config(), provider=ColorOcr())
    Image.new("RGB", (80, 60), "green").save(root / "slide_0002.png")
    package = knowledge.build(root)
    assert any(issue.code == "ocr_image_mismatch" for issue in package.quality)
    assert all("(0, 0, 255)" not in (unit.detail or "") for unit in package.units)


@pytest.mark.parametrize("broken", ["range", "relation", "transcript_range", "slide_range", "source_span", "user_note"])
def test_verify_rejects_invalid_evidence(evidence_project: Path, broken: str) -> None:
    root = evidence_project
    package = knowledge.build(root)
    if broken == "range":
        package.units[0].evidence[0].start_ms = 600000
        package.units[0].evidence[0].end_ms = 601000
    elif broken == "relation":
        package.relations[0].evidence = [EvidenceRef(kind="transcript", ref_id="absent", start_ms=0, end_ms=1)]
    elif broken == "transcript_range":
        package.units[0].evidence.append(EvidenceRef(kind="transcript", ref_id="seg_1", start_ms=5999, end_ms=7000))
    elif broken == "slide_range":
        package.units[0].evidence[0].end_ms = 3000
    elif broken == "source_span":
        package.units[0].evidence.append(EvidenceRef(kind="source_span", ref_id="wrong-source", start_ms=0, end_ms=1))
    else:
        package.units[0].evidence.append(EvidenceRef(kind="user_note", ref_id="missing-note"))
    checkpoint.atomic_write_json(root / "knowledge/knowledge.json", package.model_dump(mode="json"))
    assert not verify.verify(root).ok


def test_dedup_cache_tracks_image_content(evidence_project: Path) -> None:
    root = evidence_project
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    source = SourceInfo.model_validate(manifest["source"])
    Image.new("RGB", (80, 60), "red").save(root / "slide_0002.png")
    candidates = [{"ts_ms": ts, "thumbnail": name} for ts, name in [(0, "slide_0001.png"), (2000, "slide_0002.png")]]
    state = checkpoint.load(root)
    first, _ = project._dedup_stage(root, Config(), source, candidates, state, resume=True)
    assert len(first) == 1
    Image.new("RGB", (80, 60), "blue").save(root / "slide_0002.png")
    second, _ = project._dedup_stage(root, Config(), source, candidates, state, resume=True)
    assert len(second) == 2


def test_skip_does_not_import_foreign_audio(evidence_project: Path, monkeypatch) -> None:
    root = evidence_project
    info = AudioInfo(file="audio/full.mp3", duration_ms=6000, sample_rate=16000, bitrate="64k")
    checkpoint.atomic_write_json(root / "audio/info.json", info.model_dump(mode="json"))
    (root / info.file).write_bytes(b"OLD AUDIO")
    new_file = root / "new-source.fixture"
    new_file.write_bytes(b"new source")
    source = SourceInfo(path=str(new_file), size_bytes=10, mtime_ns=0, content_hash=sha256_content(new_file), duration_ms=6000)
    monkeypatch.setattr(project, "source_info", lambda _: source)
    result = project.process(new_file, root, Config(), force=True, skip_audio=True, skip_slides=True)
    assert result.audio is None
    assert result.slides == []


def test_checkpoint_rejects_modified_nonempty_artifact(evidence_project: Path) -> None:
    root = evidence_project
    state = checkpoint.load(root)
    path = root / "artifact.txt"
    path.write_text("original", encoding="utf-8")
    checkpoint.complete(root, state, "test", "fingerprint", [path])
    path.write_text("modified", encoding="utf-8")
    assert not checkpoint.is_complete(root, state, "test", "fingerprint")


def test_toml_profile_is_applied_before_explicit_overrides(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('profile="talk"\n[scenes]\nperiodic_sec=30\n', encoding="utf-8")
    cfg = Config.load(path)
    assert cfg.scenes.periodic_sec == 30
    assert cfg.scenes.threshold == 0.45
    assert cfg.ocr.max_slides == 120


def test_cli_inherits_audio_config(evidence_project: Path) -> None:
    root = evidence_project
    payload = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    payload["config"]["audio"]["chunk_minutes"] = 30
    checkpoint.atomic_write_json(root / "manifest.json", payload)
    assert _project_config(root, None).audio.chunk_minutes == 30


def test_delayed_audio_preserves_source_playback_time(tmp_path: Path, ffmpeg_available: bool) -> None:
    if not ffmpeg_available:
        pytest.skip("ffmpeg required")
    video = tmp_path / "delayed.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
        "color=c=red:s=160x120:r=25:d=6", "-itsoffset", "3", "-f", "lavfi", "-i",
        "sine=frequency=440:sample_rate=16000:duration=3", "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-t", "6", str(video),
    ], check=True, capture_output=True)
    info = audio.extract(video, tmp_path / "out", Config().audio, source_info(video))
    assert abs(info.duration_ms - 6000) < 200
    assert 2800 < info.speech_intervals[0].start_ms < 3200


def test_transcript_corrections_not_silently_overwritten(evidence_project: Path, monkeypatch) -> None:
    root = evidence_project
    payload = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    payload["audio"] = AudioInfo(file="audio/full.mp3", duration_ms=6000, sample_rate=16000, bitrate="64k").model_dump()
    checkpoint.atomic_write_json(root / "manifest.json", payload)
    (root / "audio").mkdir()
    (root / "audio/full.mp3").write_bytes(b"audio fixture")
    transcript_path = root / "transcript/transcript.json"
    data = json.loads(transcript_path.read_text(encoding="utf-8"))
    data["segments"][0]["original_text"] = "错字"
    data["segments"][0]["revision_note"] = "人工纠正"
    checkpoint.atomic_write_json(transcript_path, data)
    before = transcript_path.read_bytes()
    with pytest.raises(transcribe.TranscriptError, match="(?i)(edit|修订)"):
        transcribe.transcribe_project(root, Config())
    assert transcript_path.read_bytes() == before


def test_force_transcript_keeps_correction_backup(evidence_project: Path, monkeypatch) -> None:
    root = evidence_project
    payload = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    payload["audio"] = AudioInfo(file="audio/full.mp3", duration_ms=6000, sample_rate=16000, bitrate="64k").model_dump()
    checkpoint.atomic_write_json(root / "manifest.json", payload)
    (root / "audio").mkdir()
    (root / "audio/full.mp3").write_bytes(b"audio fixture")
    before = (root / "transcript/transcript.json").read_bytes()
    monkeypatch.setattr(audio, "make_chunks", lambda *a, **kw: [{"file": "audio/full.mp3", "start_ms": 0, "end_ms": 6000}])
    class Asr:
        name = model = "fixture"
        def transcribe(self, path, language):
            return [{"start_ms": 0, "end_ms": 1000, "text": "new"}], "zh"
    transcribe.transcribe_project(root, Config(), provider=Asr(), force=True)
    assert any(p.read_bytes() == before for p in (root / "backups").glob("transcript-*.json"))


def test_export_refuses_invalid_evidence(evidence_project: Path) -> None:
    root = evidence_project
    package = knowledge.build(root)
    package.units[0].evidence[0].end_ms = 8000
    checkpoint.atomic_write_json(root / "knowledge/knowledge.json", package.model_dump(mode="json"))
    with pytest.raises(knowledge.KnowledgeError):
        export.export_all(root)


def test_repeated_sampling_does_not_duplicate_units(evidence_project: Path) -> None:
    root = evidence_project
    payload = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    payload["slides"] = payload["slides"][:1]
    payload["slides"][0]["occurrences"] = [
        {"ts_ms": t, "thumbnail": "slide_0001.png"} for t in (0, 1000, 2000, 4000)
    ]
    checkpoint.atomic_write_json(root / "manifest.json", payload)
    assert len(knowledge.build(root).units) == 1


def test_ocr_corrections_require_force_and_backup(evidence_project: Path) -> None:
    root = evidence_project
    ocr.ocr_project(root, Config(), provider=ColorOcr())
    path = root / "ocr/slide_0001.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["text"] = "人工校正"
    data["user_edited"] = True
    checkpoint.atomic_write_json(path, data)
    before = path.read_bytes()
    with pytest.raises(ocr.OcrError, match="(?i)(edit|修订)"):
        ocr.ocr_project(root, Config(), provider=ColorOcr())
    assert path.read_bytes() == before
    ocr.ocr_project(root, Config(), provider=ColorOcr(), force=True)
    assert any(p.read_bytes() == before for p in (root / "backups").glob("ocr-slide_0001-*.json"))


def test_verify_detects_stale_knowledge_after_transcript_edit(evidence_project: Path) -> None:
    root = evidence_project
    knowledge.build(root)
    path = root / "transcript/transcript.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["segments"][0]["text"] = "更正后的原文"
    checkpoint.atomic_write_json(path, data)
    assert not verify.verify(root).ok


def test_verify_detects_missing_ocr_page(evidence_project: Path) -> None:
    root = evidence_project
    ocr.ocr_project(root, Config(), provider=ColorOcr())
    (root / "ocr/slide_0001.json").unlink()
    assert not verify.verify(root).ok


def test_profile_change_invalidates_titles(evidence_project: Path) -> None:
    root = evidence_project
    ocr.ocr_project(root, Config(), provider=ColorOcr())
    first = knowledge.build(root)
    assert first.chapters[0].title_origin == "slide_ocr"
    path = root / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["config"]["profile"] = "talk"
    checkpoint.atomic_write_json(path, data)
    assert knowledge.build(root).chapters[0].title_origin == "time_range"


def test_unknown_toml_profile_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('profile="typo"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown profile"):
        Config.load(path)


def test_audio_chunk_cache_rejects_corruption(synthetic_video: Path, tmp_path: Path) -> None:
    root = tmp_path / "out"
    evidence = project.process(synthetic_video, root, Config())
    chunks = audio.make_chunks(root, evidence.audio, Config().audio)
    path = root / chunks[0]["file"]
    path.write_bytes(b"corrupt but nonempty")
    audio.make_chunks(root, evidence.audio, Config().audio)
    assert path.read_bytes() != b"corrupt but nonempty"


def test_skip_slides_does_not_import_foreign_candidates(evidence_project: Path, monkeypatch) -> None:
    root = evidence_project
    checkpoint.atomic_write_json(root / "slides/candidates.json", [{"ts_ms": 0, "thumbnail": "slide_0001.png"}])
    new_file = root / "different-source.fixture"
    new_file.write_bytes(b"different source")
    source = SourceInfo(path=str(new_file), size_bytes=16, mtime_ns=0, content_hash=sha256_content(new_file), duration_ms=6000)
    monkeypatch.setattr(project, "source_info", lambda _: source)
    result = project.process(new_file, root, Config(), force=True, skip_audio=True, skip_slides=True)
    assert result.slides == []


def test_knowledge_cache_tracks_occurrences_only(evidence_project: Path) -> None:
    root = evidence_project
    knowledge.build(root)
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    data["slides"][0]["occurrences"][-1]["ts_ms"] = 5000
    checkpoint.atomic_write_json(root / "manifest.json", data)
    assert slide_refs(knowledge.build(root))[-1].start_ms == 5000


def test_resume_preserves_quality_warnings(synthetic_video: Path, tmp_path: Path) -> None:
    root = tmp_path / "out"
    first = project.process(synthetic_video, root, Config())
    second = project.process(synthetic_video, root, Config())
    assert first.quality
    assert first.quality == second.quality


def test_cached_frame_fallback_keeps_missing_status(evidence_project: Path, monkeypatch) -> None:
    from mediagist import scenes
    root = evidence_project
    source = SourceInfo.model_validate(json.loads((root / "manifest.json").read_text(encoding="utf-8"))["source"])
    state = checkpoint.load(root)
    monkeypatch.setattr(scenes, "extract_frame", lambda *a, **kw: False)
    def slides():
        return [{"slide_id": "slide_0001", "ts_ms": 0, "thumbnail": "slide_0001.png", "occurrences": []}]
    first, first_warnings = project._representative_stage(root, Path(source.path), source, slides(), state, resume=True)
    second, second_warnings = project._representative_stage(root, Path(source.path), source, slides(), state, resume=True)
    assert first[0]["status"] == second[0]["status"] == "missing"
    assert first_warnings == second_warnings
