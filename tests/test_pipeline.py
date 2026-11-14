from __future__ import annotations

from pathlib import Path


from mediagist import audio as audio_mod
from mediagist import checkpoint, export, knowledge, ocr as ocr_mod, project, transcribe as transcribe_mod
from mediagist import verify as verify_mod
from mediagist.config import Config


class FakeAsr:
    name = "fake-asr"
    model = "fake-1"

    def transcribe(self, path: Path, language: str | None):
        duration = audio_mod.probe_duration_ms(path)
        return (
            [
                {
                    "start_ms": 0,
                    "end_ms": max(1, duration - 100),
                    "text": f"转写片段 {path.stem}。",
                }
            ],
            "zh",
        )


class FakeOcr:
    name = "fake-ocr"

    def read(self, path: Path):
        return [{"text": f"画面文字 {path.stem}", "score": 0.99, "box": None}]


def _configure() -> Config:
    cfg = Config()
    cfg.audio.chunk_minutes = 0.05  # 3 seconds, so the synthetic video has 2 chunks
    return cfg


def test_pipeline_timeline_and_resume(synthetic_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    cfg = _configure()
    evidence = project.process(synthetic_video, out, cfg, resume=True)

    assert evidence.audio is not None
    assert abs(evidence.audio.duration_ms - 6000) < 600
    assert 0.15 <= evidence.audio.speech_ratio <= 0.55
    assert evidence.audio.speech_intervals
    assert evidence.audio.speech_intervals[0].start_ms <= 100

    timestamps = [slide.ts_ms for slide in evidence.slides]
    assert len(timestamps) == 3, timestamps
    assert timestamps[0] == 0
    assert any(abs(value - 2000) < 150 for value in timestamps), timestamps
    assert any(abs(value - 4000) < 150 for value in timestamps), timestamps

    for slide in evidence.slides:
        assert (out / slide.file).is_file()
        assert slide.occurrences

    state_before = checkpoint.load(out)
    assert state_before is not None
    audio_finished = state_before.stages["audio"].finished_at

    project.process(synthetic_video, out, cfg, resume=True)
    state_after = checkpoint.load(out)
    assert state_after is not None
    assert state_after.stages["audio"].finished_at == audio_finished


def test_chunks_prefer_silence_and_keep_offsets(synthetic_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    cfg = _configure()
    evidence = project.process(synthetic_video, out, cfg)
    assert evidence.audio is not None

    chunks = audio_mod.make_chunks(out, evidence.audio, cfg.audio, force=True)
    assert len(chunks) == 2
    assert chunks[0]["start_ms"] == 0
    assert abs(chunks[0]["end_ms"] - 4000) < 150, chunks
    assert chunks[1]["start_ms"] == chunks[0]["end_ms"]
    assert chunks[1]["end_ms"] == evidence.audio.duration_ms
    for chunk in chunks:
        assert (out / chunk["file"]).is_file()


def test_transcript_knowledge_export_verify(synthetic_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    cfg = _configure()
    evidence = project.process(synthetic_video, out, cfg)

    transcript = transcribe_mod.transcribe_project(
        out, cfg, provider=FakeAsr(), force=True
    )
    assert transcript.source_hash == evidence.source.content_hash
    assert len(transcript.segments) == 2
    assert transcript.segments[0].start_ms == 0
    chunks = audio_mod.make_chunks(out, evidence.audio, cfg.audio)
    assert transcript.segments[1].start_ms == chunks[1]["start_ms"]

    ocr_mod.ocr_project(out, cfg, provider=FakeOcr(), force=True)
    package = knowledge.build(out, force=True)
    assert package.mode == "skeleton"
    assert len(package.chapters) == 1
    assert len(package.units) == 3
    assert all(unit.evidence for unit in package.units)
    assert any("semantic_extraction_not_run" == issue.code for issue in package.quality)

    paths = export.export_all(out)
    html = Path(paths["html"]).read_text(encoding="utf-8")
    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
    assert "证据整理版" in html
    assert "data-ms" in html
    assert "演讲原文" in markdown
    assert "画面文字" in markdown

    report = verify_mod.verify(out)
    assert report.ok, report.errors
    assert not report.errors
