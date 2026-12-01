"""`mediagist run` and the workspace import share one pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from mediagist import cli, ocr as ocr_mod, pipeline, transcribe as transcribe_mod
from mediagist.config import Config
from tests.test_pipeline import FakeAsr, FakeOcr


class CountingAsr(FakeAsr):
    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, path: Path, language):
        self.calls += 1
        return super().transcribe(path, language)


def _cfg() -> Config:
    cfg = Config()
    cfg.audio.chunk_minutes = 0.05  # two chunks on the 6 s synthetic video
    return cfg


@pytest.fixture()
def engines(monkeypatch):
    asr = CountingAsr()
    monkeypatch.setattr(
        transcribe_mod, "choose_provider", lambda cfg, *a, **kw: (asr, None)
    )
    monkeypatch.setattr(ocr_mod, "resolve_provider", lambda cfg: FakeOcr())
    return asr


def test_full_run_writes_verified_reading_view_and_resumes(
    synthetic_video: Path, tmp_path: Path, engines
) -> None:
    out = tmp_path / "out"
    stages: list[str] = []
    result = pipeline.run_pipeline(
        synthetic_video, out, _cfg(), pipeline.PipelineOptions(), progress=stages.append
    )
    assert Path(result.exports["reading_html"]).is_file()
    assert (out / "transcript" / "transcript.json").is_file()
    assert (out / "ocr" / "index.json").is_file()
    for stage in ("extracting evidence", "transcribing audio", "reading slides",
                  "organizing knowledge", "writing exports", "verifying"):
        assert stage in stages
    first = engines.calls
    assert first == 2

    pipeline.run_pipeline(synthetic_video, out, _cfg(), pipeline.PipelineOptions())
    assert engines.calls == first  # every stage resumed


def test_subtitles_replace_asr(synthetic_video: Path, tmp_path: Path, engines) -> None:
    vtt = tmp_path / "captions.vtt"
    vtt.write_text("WEBVTT\n\n00:00.000 --> 00:02.000\n第一句字幕\n", encoding="utf-8")
    out = tmp_path / "out"
    pipeline.run_pipeline(
        synthetic_video, out, _cfg(),
        pipeline.PipelineOptions(asr="none", subtitles=vtt, ocr=False),
    )
    assert engines.calls == 0
    assert "第一句字幕" in (out / "transcript" / "transcript.txt").read_text(encoding="utf-8")
    assert not (out / "ocr" / "index.json").exists()


def test_missing_ocr_engine_is_a_warning_unless_ocr_was_asked_for(
    synthetic_video: Path, tmp_path: Path, monkeypatch
) -> None:
    def no_engine(cfg):
        raise ocr_mod.OcrError("no OCR engine installed")

    monkeypatch.setattr(ocr_mod, "resolve_provider", no_engine)
    result = pipeline.run_pipeline(
        synthetic_video, tmp_path / "a", _cfg(), pipeline.PipelineOptions(asr="none")
    )
    assert any("no OCR engine" in warning for warning in result.warnings)
    with pytest.raises(ocr_mod.OcrError):
        pipeline.run_pipeline(
            synthetic_video, tmp_path / "b", _cfg(), pipeline.PipelineOptions(asr="none", ocr=True)
        )
    with pytest.raises(ocr_mod.OcrError):
        pipeline.run_pipeline(
            synthetic_video, tmp_path / "c", _cfg(),
            pipeline.PipelineOptions(asr="none", ocr_provider="invalid"),
        )


def test_cancel_after_extraction_stops_before_exports(
    synthetic_video: Path, tmp_path: Path, engines
) -> None:
    out = tmp_path / "out"
    with pytest.raises(pipeline.PipelineCancelled):
        pipeline.run_pipeline(
            synthetic_video, out, _cfg(), pipeline.PipelineOptions(), cancelled=lambda: True
        )
    assert (out / "manifest.json").is_file()
    assert not (out / "knowledge" / "reading.html").exists()


def test_refresh_reading_only_after_a_first_build(tmp_path: Path) -> None:
    assert pipeline.refresh_reading(tmp_path) is None


def test_cli_run_maps_options(monkeypatch, tmp_path: Path) -> None:
    seen: dict = {}

    def fake_run(video, out, cfg, options, **kwargs):
        seen.update(video=video, out=out, options=options, enrich=kwargs["enrich_provider"])
        raise RuntimeError("stop here")

    monkeypatch.setattr(pipeline, "run_pipeline", fake_run)
    video = tmp_path / "lecture.mp4"
    runner = CliRunner()
    result = runner.invoke(cli.app, [
        "run", str(video), "--asr", "course2md", "--language", "zh", "--no-ocr",
        "--profile", "talk",
    ])
    assert result.exit_code == 1 and "stop here" in result.output
    options = seen["options"]
    assert (options.asr, options.language, options.ocr, options.profile) == (
        "course2md", "zh", False, "talk"
    )
    assert seen["out"] == tmp_path / "lecture_mediagist" and seen["enrich"] is None

    runner.invoke(cli.app, ["run", str(video)])
    assert seen["options"].ocr is None and seen["options"].asr == "auto"

    clash = runner.invoke(cli.app, ["run", str(video), "--subtitles", "a.vtt", "--asr", "whisper"])
    assert clash.exit_code == 1 and "--subtitles replaces ASR" in clash.output
