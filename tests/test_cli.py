from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from mediagist import cli, knowledge, ocr, transcribe
from mediagist.config import Config
from mediagist.models import Transcript, TranscriptSegment


runner = CliRunner()


def test_cli_process_and_info(synthetic_video: Path, tmp_path: Path) -> None:
    root = tmp_path / "out"
    result = runner.invoke(cli.app, ["process", str(synthetic_video), "-o", str(root), "--profile", "talk"])
    assert result.exit_code == 0, result.output
    assert (root / "manifest.json").is_file()
    assert runner.invoke(cli.app, ["info", str(synthetic_video)]).exit_code == 0
    assert runner.invoke(cli.app, ["verify", str(root)]).exit_code == 0
    assert runner.invoke(cli.app, ["knowledge", str(root)]).exit_code == 0
    assert runner.invoke(cli.app, ["export", str(root)]).exit_code == 0
    assert runner.invoke(cli.app, ["process", str(synthetic_video), "--profile", "typo"]).exit_code == 1


@pytest.mark.parametrize("command", ["info", "process", "knowledge", "export", "transcribe", "ocr", "verify"])
def test_cli_missing_input_exits_nonzero(command: str, tmp_path: Path) -> None:
    result = runner.invoke(cli.app, [command, str(tmp_path / "absent")])
    assert result.exit_code == 1, result.output


def test_cli_transcribe_persists_choices_and_ocr_options(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path
    calls = []
    transcript = Transcript(
        source_hash="f" * 64, provider="fixture", model="custom-model", language="zh",
        request_config={"provider": "mlx-whisper", "model": "custom-model", "language": "zh"},
        segments=[TranscriptSegment(id="s", start_ms=0, end_ms=1, text="speech")],
    )
    path = root / "transcript/transcript.json"
    path.parent.mkdir()
    path.write_text(transcript.model_dump_json())
    def fake_transcribe(project, cfg, **kwargs):
        calls.append(cfg.transcribe.model_dump())
        return transcript
    monkeypatch.setattr(transcribe, "transcribe_project", fake_transcribe)
    assert runner.invoke(cli.app, ["transcribe", str(root)]).exit_code == 0
    assert calls[-1]["model"] == "custom-model"
    assert runner.invoke(cli.app, ["transcribe", str(root), "--provider", "auto", "--model", "override", "--language", "en"]).exit_code == 0
    assert calls[-1] == {"provider": "auto", "model": "override", "language": "en"}
    def fake_ocr(project, cfg, **kwargs):
        assert cfg.ocr.max_slides == 2
        return {"slides": 2, "warnings": [{"message": "limited"}]}
    monkeypatch.setattr(ocr, "ocr_project", fake_ocr)
    assert runner.invoke(cli.app, ["ocr", str(root), "--max-slides", "2", "--provider", "paddleocr"]).exit_code == 0
    path.write_text("invalid json")
    assert runner.invoke(cli.app, ["transcribe", str(root)]).exit_code == 0


def test_cli_explicit_config_wins(tmp_path: Path) -> None:
    path = tmp_path / "custom.toml"
    path.write_text('[audio]\nchunk_minutes=25\n')
    assert cli._project_config(tmp_path, path).audio.chunk_minutes == 25


def test_provider_wrappers_without_model_download(monkeypatch, tmp_path: Path) -> None:
    import sys
    monkeypatch.setitem(sys.modules, "mlx_whisper", SimpleNamespace(transcribe=lambda *a, **kw: {
        "segments": [{"start": 0.25, "end": 1, "text": "text"}, {"text": " "}], "language": "en",
    }))
    cfg = Config()
    cfg.transcribe.language = "en"
    result, lang = transcribe.resolve_provider(cfg).transcribe(tmp_path / "audio", "en")
    assert result == [{"start_ms": 250, "end_ms": 1000, "text": "text"}]
    assert lang == "en"
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=lambda **kw: SimpleNamespace(
        predict=lambda path: [{"res": {"rec_texts": ["heading"], "rec_scores": [0.9], "rec_polys": []}}]
    )))
    assert ocr.resolve_provider(cfg).read(tmp_path / "image")[0]["text"] == "heading"
    cfg.transcribe.provider = cfg.ocr.provider = "unsupported"
    with pytest.raises(transcribe.TranscriptError):
        transcribe.resolve_provider(cfg)
    with pytest.raises(ocr.OcrError):
        ocr.resolve_provider(cfg)


def test_cli_doctor_does_not_load_real_models(monkeypatch) -> None:
    import sys
    for name in ("mlx_whisper", "paddleocr", "paddle"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(__version__="fixture"))
    result = runner.invoke(cli.app, ["doctor"])
    assert result.exit_code == 0, result.output


def test_cli_knowledge_surfaces_edit_conflict(tmp_path: Path, monkeypatch) -> None:
    def conflict(*args, **kwargs):
        raise knowledge.KnowledgeError("knowledge contains user edits")
    monkeypatch.setattr(knowledge, "build", conflict)
    result = runner.invoke(cli.app, ["knowledge", str(tmp_path)])
    assert result.exit_code == 1
    assert "user edits" in result.output
