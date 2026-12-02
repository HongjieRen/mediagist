"""course2md (Qwen3-ASR) runs as a whole-file transcription provider.

A fake ``course2md`` executable stands in for the real binary: it answers
``--version``, writes a timeline in course2md's output layout, or fails the
way course2md does when the ASR model is missing.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
import time
from pathlib import Path

import pytest

from mediagist import asr_course2md, checkpoint, downloads, transcribe
from mediagist.config import Config
from mediagist.models import AudioInfo

pytestmark = pytest.mark.skipif(os.name == "nt", reason="fake executable uses a shebang")

FAKE = r'''
import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
mode = os.environ.get("FAKE_C2M_MODE", "ok")
if args == ["--version"]:
    print(os.environ.get("FAKE_C2M_VERSION", "course2md 3.0.2"))
    sys.exit(0)
with open(os.environ["FAKE_C2M_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps(args) + "\n")
if mode == "model_required":
    print(json.dumps({"type": "error", "code": "model_required",
                      "message": "Qwen3-ASR-1.7B is not downloaded"}))
    sys.exit(3)
if mode == "sleep":
    time.sleep(30)
    sys.exit(0)
if mode == "crash":
    print("panic: decoder exploded", file=sys.stderr)
    sys.exit(101)
out = Path(args[args.index("-o") + 1]) / "local" / "clip" / "abc123"
out.mkdir(parents=True)
events = [
    {"type": "speech", "start": 0.5, "end": 2.25, "text": "大家好"},
    {"type": "screenshot", "start": 1.0, "path": "a.jpg"},
    {"type": "speech", "start": 3.0, "end": 6.4, "text": "今天讲注意力机制"},
]
(out / "timeline.jsonl").write_text(
    "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")
(out / "a.jpg").write_bytes(b"jpg")
print(json.dumps({"type": "done"}))
'''


@pytest.fixture()
def fake_c2m(tmp_path: Path, monkeypatch) -> Path:
    tool = tmp_path / "bin" / "course2md"
    script = tool.with_suffix(".py")
    tool.parent.mkdir()
    script.write_text(FAKE, encoding="utf-8")
    # Wrapper via /bin/sh so paths with spaces in sys.executable work in shebangs.
    tool.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(script))} \"$@\"\n",
        encoding="utf-8",
    )
    tool.chmod(0o755)
    monkeypatch.setenv("FAKE_C2M_LOG", str(tmp_path / "calls.log"))
    return tool


@pytest.fixture()
def project(evidence_project: Path) -> Path:
    root = evidence_project
    payload = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    payload["audio"] = AudioInfo(
        file="audio/full.mp3", duration_ms=6000, sample_rate=16000, bitrate="64k",
    ).model_dump()
    checkpoint.atomic_write_json(root / "manifest.json", payload)
    (root / "audio").mkdir(exist_ok=True)
    (root / "audio/full.mp3").write_bytes(b"full audio fixture")
    # The fixture transcript is not an ASR run; start from none.
    (root / "transcript/transcript.json").unlink()
    return root


def _cfg(tool: Path, **course2md) -> Config:
    cfg = Config()
    cfg.transcribe.provider = "course2md"
    cfg.course2md.binary = str(tool)
    for key, value in course2md.items():
        setattr(cfg.course2md, key, value)
    return cfg


def _calls(tmp_path: Path) -> list[list[str]]:
    log = tmp_path / "calls.log"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def test_version_probe_accepts_3x_and_rejects_others(fake_c2m: Path, monkeypatch) -> None:
    assert asr_course2md.probe_version(fake_c2m) == "3.0.2"
    monkeypatch.setenv("FAKE_C2M_VERSION", "course2md 2.4.0")
    with pytest.raises(asr_course2md.Course2mdError, match="needs course2md 3.x"):
        asr_course2md.probe_version(fake_c2m)
    status = asr_course2md.status(_cfg(fake_c2m))
    assert status["ready"] is False and "2.4.0" in status["error"]


def test_missing_binary_is_reported_not_guessed(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path / "nope" / "course2md")
    assert asr_course2md.find_binary(cfg) is None
    assert asr_course2md.status(cfg)["ready"] is False
    with pytest.raises(transcribe.TranscriptError, match="course2md is not installed"):
        transcribe.resolve_provider(cfg)


def test_command_adds_backend_and_download_only_when_configured(fake_c2m: Path) -> None:
    plain = asr_course2md.Course2mdAsr(_cfg(fake_c2m)).command(Path("v.mp4"), Path("o"))
    assert plain[:4] == [str(fake_c2m), "v.mp4", "-o", "o"]
    assert {"--no-llm", "--json", "--no-resume"} <= set(plain)
    assert plain[plain.index("--asr-model") + 1] == "qwen3-1.7b"
    assert "--provider" not in plain and "--download-models" not in plain
    assert "--no-summarize" not in plain  # not a course2md 3.0.2 flag
    tuned = asr_course2md.Course2mdAsr(
        _cfg(fake_c2m, asr_model="qwen3-0.6b", asr_provider="cpu", download_models=True)
    ).command(Path("v.mp4"), Path("o"))
    assert tuned[tuned.index("--asr-model") + 1] == "qwen3-0.6b"
    assert tuned[tuned.index("--provider") + 1] == "cpu"
    assert "--download-models" in tuned
    with pytest.raises(asr_course2md.Course2mdError, match="unsupported"):
        asr_course2md.Course2mdAsr(_cfg(fake_c2m, asr_model="whisper"))


def test_transcribe_project_runs_course2md_once_on_the_original_video(
    project: Path, fake_c2m: Path, tmp_path: Path
) -> None:
    cfg = _cfg(fake_c2m)
    messages: list[str] = []
    transcript = transcribe.transcribe_project(project, cfg, progress=messages.append)

    assert transcript.provider == "course2md-asr" and transcript.model == "qwen3-1.7b"
    assert [(s.start_ms, s.end_ms, s.text) for s in transcript.segments] == [
        (500, 2250, "大家好"),
        (3000, 6000, "今天讲注意力机制"),  # 6.4 s clamped to the 6.0 s source
    ]
    assert [issue.code for issue in transcript.quality] == ["course2md_tail_clamp"]
    assert transcript.request_config["course2md_version"] == "3.0.2"
    assert transcript.request_config["provider"] == "course2md"

    calls = _calls(tmp_path)
    source = json.loads((project / "manifest.json").read_text(encoding="utf-8"))["source"]["path"]
    assert len(calls) == 1 and calls[0][0] == source
    kept = project / "transcript" / "course2md-timeline.jsonl"
    assert transcript.request_config["timeline_sha256"] and kept.is_file()
    leftovers = [
        p.name for p in (project / "transcript").iterdir()
        if p.is_dir() and p.name.startswith("course2md-")
    ]
    assert leftovers == []  # course2md's own output (screenshots, notes) is removed
    assert not (project / "transcript" / "chunks").exists()
    assert checkpoint.load(project).stages["transcribe"].status == "complete"
    assert any("course2md-asr" in m for m in messages)

    again = transcribe.transcribe_project(project, cfg)
    assert len(_calls(tmp_path)) == 1  # completed stage is reused
    assert again.segments == transcript.segments


def test_missing_model_asks_before_downloading(
    project: Path, fake_c2m: Path, monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FAKE_C2M_MODE", "model_required")
    with pytest.raises(downloads.ModelDownloadRequired) as caught:
        transcribe.transcribe_project(project, _cfg(fake_c2m))
    assert caught.value.as_dict()["model"] == "qwen3-1.7b"
    assert "--download-models" not in _calls(tmp_path)[-1]
    assert checkpoint.load(project).stages["transcribe"].status == "failed"
    assert not (project / "transcript" / "transcript.json").exists()

    cfg = _cfg(fake_c2m)
    cfg.downloads.allow_model_downloads = True  # the user said yes
    with pytest.raises(transcribe.TranscriptError, match="could not get the qwen3-1.7b model"):
        transcribe.transcribe_project(project, cfg)
    assert "--download-models" in _calls(tmp_path)[-1]


def test_crash_reports_stderr(project: Path, fake_c2m: Path, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_C2M_MODE", "crash")
    with pytest.raises(transcribe.TranscriptError, match="exited 101.*decoder exploded"):
        transcribe.transcribe_project(project, _cfg(fake_c2m))


def test_cancel_stops_the_subprocess(project: Path, fake_c2m: Path, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_C2M_MODE", "sleep")
    deadline = time.monotonic() + 1.0
    started = time.monotonic()
    with pytest.raises(transcribe.TranscriptCancelled):
        transcribe.transcribe_project(
            project, _cfg(fake_c2m), cancelled=lambda: time.monotonic() > deadline
        )
    assert time.monotonic() - started < 15


def test_moved_original_video_fails_clearly(project: Path, fake_c2m: Path) -> None:
    source = Path(json.loads((project / "manifest.json").read_text(encoding="utf-8"))["source"]["path"])
    source.unlink()
    with pytest.raises(transcribe.TranscriptError, match="original video not found"):
        transcribe.transcribe_project(project, _cfg(fake_c2m))
