from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import quote


from mediagist import audio as audio_mod
from mediagist import checkpoint, export, knowledge, ocr as ocr_mod, project, transcribe as transcribe_mod
from mediagist import reading as reading_mod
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

    md_cards = [card.split("\n", 1)[1] for card in markdown.split("\n### ")[1:]]
    html_cards = re.findall(r'<article class="unit" [^>]*>(.*?)</article>', html, re.DOTALL)
    slides = {slide.slide_id: slide for slide in evidence.slides}
    for unit in package.units:
        slide = slides[next(ref.ref_id for ref in unit.evidence if ref.kind == "slide")]
        image_url = quote(f"../{slide.file}")
        ocr_text = f"画面文字 {Path(slide.file).stem}"
        expected_segments = {ref.ref_id for ref in unit.evidence if ref.kind == "transcript"}
        md_image, html_image = f"![]({image_url})", f"src='{image_url}'"
        md_card, = [card for card in md_cards if md_image in card]
        html_card, = [card for card in html_cards if html_image in card]
        for card, image in (
            (md_card, md_image),
            (html_card.split("</header>", 1)[1], html_image),
        ):
            assert card.count(ocr_text) == 1
            assert card.index(image) < card.index("画面文字（OCR）") < card.index(f"<pre>{ocr_text}</pre>")
            assert "原文证据" not in card

            details = re.search(
                r"<details>\s*<summary>(?:<span[^>]*>)?"
                + re.escape(reading_mod.source_label(transcript))
                + r"(?:</span>)?</summary>\s*<pre>(.*?)</pre>\s*</details>",
                card, re.DOTALL,
            )
            assert bool(details) == bool(expected_segments)
            if details:
                assert card.count("<details") == 1
                assert card.index(f"<pre>{ocr_text}</pre>") < details.start()
                outside = card[:details.start()] + card[details.end():]
                asr = details[1]
            else:
                assert "<details" not in card
                outside, asr = card, ""
            for segment in transcript.segments:
                assert segment.text not in outside
                assert (segment.text in asr) == (segment.id in expected_segments)

    report = verify_mod.verify(out)
    assert report.ok, report.errors
    assert not report.errors


def test_export_keeps_status_on_image_only_card(evidence_project: Path) -> None:
    (evidence_project / "transcript/transcript.json").unlink()
    knowledge.build(evidence_project)
    paths = export.export_all(evidence_project)

    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
    html = Path(paths["html"]).read_text(encoding="utf-8")
    md_cards = markdown.split("\n### ")[1:]
    html_cards = re.findall(r'<article class="unit" [^>]*>(.*?)</article>', html, re.DOTALL)
    assert md_cards and html_cards
    for card in md_cards:
        assert card.index("**待核对**") < card.index("![](")
        assert "画面文字（OCR）" not in card and "<details" not in card
    for card in html_cards:
        assert card.index("待核对") < card.index("<img")
        assert "画面文字（OCR）" not in card and "<details" not in card
