from __future__ import annotations

import json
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
        source_hash="f" * 64, provider="mlx-whisper", model="custom-model", language="zh",
        request_config={"provider": "mlx-whisper", "model": "custom-model", "language": "zh"},
        segments=[TranscriptSegment(id="s", start_ms=0, end_ms=1, text="speech")],
    )
    path = root / "transcript/transcript.json"
    path.parent.mkdir()
    path.write_text(transcript.model_dump_json(), encoding="utf-8")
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
    path.write_text("invalid json", encoding="utf-8")
    assert runner.invoke(cli.app, ["transcribe", str(root)]).exit_code == 0


def test_cli_explicit_config_wins(tmp_path: Path) -> None:
    path = tmp_path / "custom.toml"
    path.write_text('[audio]\nchunk_minutes=25\n', encoding="utf-8")
    assert cli._project_config(tmp_path, path).audio.chunk_minutes == 25


def test_cli_export_reading_only_without_knowledge(synthetic_video: Path, tmp_path: Path) -> None:
    root = tmp_path / "out"
    assert runner.invoke(cli.app, ["process", str(synthetic_video), "-o", str(root)]).exit_code == 0
    result = runner.invoke(cli.app, ["export", str(root), "--reading-only"])
    assert result.exit_code == 0, result.output
    assert (root / "knowledge" / "reading.html").is_file()
    assert (root / "knowledge" / "reading.md").is_file()
    assert not (root / "knowledge" / "knowledge.json").exists()

    assert runner.invoke(cli.app, ["knowledge", str(root)]).exit_code == 0
    assert runner.invoke(cli.app, ["export", str(root)]).exit_code == 0
    for name in ("notes.md", "index.html", "reading.md", "reading.html"):
        assert (root / "knowledge" / name).is_file()


def test_cli_transcribe_from_subtitles(synthetic_video: Path, tmp_path: Path) -> None:
    root = tmp_path / "out"
    assert runner.invoke(cli.app, ["process", str(synthetic_video), "-o", str(root)]).exit_code == 0
    subtitles = tmp_path / "captions.vtt"
    subtitles.write_text(
        "WEBVTT\n\n00:00:00.200 --> 00:00:01.200\n第一句 3.5%\n\n"
        "00:00:01.200 --> 00:00:02.000\n第二句 keeps spaces\n",
        encoding="utf-8",
    )
    conflict = runner.invoke(
        cli.app, ["transcribe", str(root), "--from-subtitles", str(subtitles), "--model", "x"]
    )
    assert conflict.exit_code == 1
    result = runner.invoke(cli.app, ["transcribe", str(root), "--from-subtitles", str(subtitles)])
    assert result.exit_code == 0, result.output
    transcript = Transcript.model_validate_json(
        (root / "transcript" / "transcript.json").read_text(encoding="utf-8")
    )
    assert transcript.provider == "subtitle"
    assert transcript.model == "本地字幕"
    assert transcript.language is None
    assert [segment.text for segment in transcript.segments] == ["第一句 3.5%", "第二句 keeps spaces"]
    assert transcript.request_config["subtitle_file"] == "captions.vtt"
    assert len(transcript.request_config["subtitle_sha256"]) == 64
    assert str(subtitles) not in json.dumps(transcript.request_config)


def test_cli_transcribe_rolling_vtt(synthetic_video: Path, tmp_path: Path) -> None:
    from mediagist.fingerprint import file_hash

    root = tmp_path / "out"
    assert runner.invoke(cli.app, ["process", str(synthetic_video), "-o", str(root)]).exit_code == 0
    subtitles = tmp_path / "rolling.vtt"
    subtitles.write_text(
        "WEBVTT\n\n"
        "00:00:00.200 --> 00:00:02.000\n"
        " \n"
        "<00:00:00.400>第一句 <00:00:01.000>3.5%\n"
        "\n"
        "00:00:02.000 --> 00:00:04.000\n"
        "第一句 3.5%\n"
        "<00:00:02.500>第二句 − 破折\n"
        "\n"
        "00:00:04.000 --> 00:00:05.000\n"
        "第二句 − 破折\n",
        encoding="utf-8",
    )
    sha_before = file_hash(subtitles)
    transcript_path = root / "transcript" / "transcript.json"

    plain = runner.invoke(cli.app, ["transcribe", str(root), "--from-subtitles", str(subtitles)])
    assert plain.exit_code == 0, plain.output
    plain_payload = json.loads(transcript_path.read_text(encoding="utf-8"))
    assert [s["text"] for s in plain_payload["segments"]] == [
        "第一句 3.5%",
        "第一句 3.5% 第二句 − 破折",
        "第二句 − 破折",
    ]
    assert "subtitle_rolling_vtt" not in plain_payload["request_config"]

    rolled = runner.invoke(
        cli.app, ["transcribe", str(root), "--from-subtitles", str(subtitles), "--rolling-vtt"]
    )
    assert rolled.exit_code == 0, rolled.output
    rolled_payload = json.loads(transcript_path.read_text(encoding="utf-8"))
    assert [s["text"] for s in rolled_payload["segments"]] == ["第一句 3.5%", "第二句 − 破折"]
    assert rolled_payload["request_config"]["subtitle_rolling_vtt"] is True
    assert rolled_payload["request_config"]["subtitle_sha256"] == sha_before
    assert file_hash(subtitles) == sha_before
    rolled_bytes = transcript_path.read_bytes()

    assert runner.invoke(cli.app, ["transcribe", str(root), "--rolling-vtt"]).exit_code == 1
    assert transcript_path.read_bytes() == rolled_bytes

    srt = tmp_path / "captions.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nHi\n", encoding="utf-8")
    misuse = runner.invoke(
        cli.app, ["transcribe", str(root), "--from-subtitles", str(srt), "--rolling-vtt"]
    )
    assert misuse.exit_code == 1
    assert transcript_path.read_bytes() == rolled_bytes

    conflict = tmp_path / "conflict.vtt"
    conflict.write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:02.000\nalpha\n\n"
        "00:00:01.000 --> 00:00:02.000\nbeta\n",
        encoding="utf-8",
    )
    bad = runner.invoke(
        cli.app, ["transcribe", str(root), "--from-subtitles", str(conflict), "--rolling-vtt"]
    )
    assert bad.exit_code == 1
    assert transcript_path.read_bytes() == rolled_bytes


def test_cli_transcribe_does_not_inherit_external_provider(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path
    calls = []
    transcript = Transcript(
        source_hash="f" * 64, provider="subtitle", model="本地字幕", language=None,
        request_config={"subtitle_file": "a.vtt", "subtitle_sha256": "ab" * 32},
        segments=[TranscriptSegment(id="s", start_ms=0, end_ms=1, text="speech")],
    )
    path = root / "transcript/transcript.json"
    path.parent.mkdir()
    path.write_text(transcript.model_dump_json(), encoding="utf-8")

    def fake_transcribe(project, cfg, **kwargs):
        calls.append(cfg.transcribe.model_dump())
        return transcript

    monkeypatch.setattr(transcribe, "transcribe_project", fake_transcribe)
    assert runner.invoke(cli.app, ["transcribe", str(root)]).exit_code == 0
    # An external import must not become the ASR default provider/model.
    assert calls[-1]["provider"] == "auto"
    assert calls[-1]["model"] == Config().transcribe.model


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
    cfg.downloads.allow_model_downloads = True  # the fake PaddleOCR downloads nothing
    assert ocr.resolve_provider(cfg).read(tmp_path / "image")[0]["text"] == "heading"
    cfg.transcribe.provider = cfg.ocr.provider = "unsupported"
    with pytest.raises(transcribe.TranscriptError):
        transcribe.resolve_provider(cfg)
    with pytest.raises(ocr.OcrError):
        ocr.resolve_provider(cfg)


def test_cli_doctor_does_not_load_real_models(monkeypatch) -> None:
    import importlib.metadata
    import importlib.util
    import sys

    for name in ("mlx_whisper", "faster_whisper", "paddleocr", "paddle"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "paddleocr" else None)
    monkeypatch.setattr(
        importlib.metadata, "version",
        lambda dist: "3.7.0-test" if dist == "paddleocr" else (_ for _ in ()).throw(
            importlib.metadata.PackageNotFoundError(dist)
        ),
    )
    result = runner.invoke(cli.app, ["doctor"], env={"COLUMNS": "300"})
    assert result.exit_code == 0, result.output
    assert "ok (3.7.0-test)" in result.output
    for name in ("mlx_whisper", "faster_whisper", "paddleocr", "paddle"):
        assert name not in sys.modules


def test_cli_knowledge_surfaces_edit_conflict(tmp_path: Path, monkeypatch) -> None:
    def conflict(*args, **kwargs):
        raise knowledge.KnowledgeError("knowledge contains user edits")
    monkeypatch.setattr(knowledge, "build", conflict)
    result = runner.invoke(cli.app, ["knowledge", str(tmp_path)])
    assert result.exit_code == 1
    assert "user edits" in result.output


def test_cli_prints_extras_and_config_tables_literally(monkeypatch) -> None:
    from mediagist import asr_course2md, doctor

    monkeypatch.setattr(doctor.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(transcribe, "whisper_backend", lambda: None)
    monkeypatch.setattr(asr_course2md, "status", lambda cfg: {
        "ready": False, "binary": None, "version": None,
        "error": "course2md not found (set [course2md].binary or add it to PATH)"})
    result = runner.invoke(cli.app, ["doctor"], env={"COLUMNS": "300"})
    assert result.exit_code == 0, result.output
    assert "mediagist[asr]" in result.output and "[course2md].binary" in result.output
    result = runner.invoke(cli.app, ["transcribe", "/no/such/project"], env={"COLUMNS": "300"})
    assert result.exit_code == 1


def test_cli_correction_rebuilds_evidence_notes(evidence_project: Path) -> None:
    root = evidence_project
    assert runner.invoke(cli.app, ["knowledge", str(root)]).exit_code == 0
    assert runner.invoke(cli.app, ["export", str(root)]).exit_code == 0
    word = Transcript.model_validate_json(
        (root / "transcript/transcript.json").read_text(encoding="utf-8")
    ).segments[0].text[:2]
    result = runner.invoke(cli.app, ["revisions", "replace", str(root), "--find", word, "--replace", "[改]"])
    assert result.exit_code == 0, result.output
    assert "notes and exports rebuilt" in result.output
    # Notes and exports are current again: export and verify need no extra step.
    assert runner.invoke(cli.app, ["export", str(root)]).exit_code == 0
    assert runner.invoke(cli.app, ["verify", str(root)]).exit_code == 0
    assert "[改]" in (root / "knowledge/reading.md").read_text(encoding="utf-8")
    listed = runner.invoke(cli.app, ["revisions", "list", str(root)], env={"COLUMNS": "300"})
    assert "[改]" in listed.output  # user text is printed literally, not as markup


def test_cli_revisions_prune_rebuilds_evidence_notes(evidence_project: Path) -> None:
    from mediagist import revisions

    root = evidence_project
    assert runner.invoke(cli.app, ["knowledge", str(root)]).exit_code == 0
    assert runner.invoke(cli.app, ["export", str(root)]).exit_code == 0
    store = revisions.load(root)
    store.revisions.append(revisions.Revision(
        id="rev_orphan",
        target=revisions.RevisionTarget(kind="transcript", key="missing@0", field="text"),
        value="orphaned correction",
        original_value="old",
    ))
    revisions.save(root, store)
    result = runner.invoke(cli.app, ["revisions", "prune", str(root), "--yes"])
    assert result.exit_code == 0, result.output
    assert "removed 1 orphaned corrections" in result.output
    assert runner.invoke(cli.app, ["export", str(root)]).exit_code == 0
    assert runner.invoke(cli.app, ["verify", str(root)]).exit_code == 0


def test_cli_ocr_requires_download_consent_unless_yes(evidence_project: Path, monkeypatch) -> None:
    from mediagist import downloads

    seen: list[bool] = []

    def fake_ocr(project_dir, cfg, **kwargs):
        seen.append(cfg.downloads.allow_model_downloads)
        if not cfg.downloads.allow_model_downloads:
            raise downloads.ModelDownloadRequired(
                "PaddleOCR", downloads.PADDLE_MODELS, "PaddleOCR's model hosts"
            )
        return {"slides": 2, "warnings": []}

    monkeypatch.setattr(ocr, "ocr_project", fake_ocr)
    declined = runner.invoke(cli.app, ["ocr", str(evidence_project)])
    assert declined.exit_code == 1 and "--yes" in declined.output
    accepted = runner.invoke(cli.app, ["ocr", str(evidence_project), "--yes"])
    assert accepted.exit_code == 0, accepted.output
    assert seen == [False, False, True]
