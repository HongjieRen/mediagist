"""ASR resumes from saved chunks instead of re-recognizing the whole track."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mediagist import audio, checkpoint, transcribe
from mediagist.config import Config
from mediagist.models import AudioInfo

CHUNKS = [
    {"index": 0, "file": "audio/chunks/chunk_0000.mp3", "start_ms": 0, "end_ms": 3000},
    {"index": 1, "file": "audio/chunks/chunk_0001.mp3", "start_ms": 3000, "end_ms": 6000},
]


class Asr:
    name = "fixture-asr"

    def __init__(self, model: str = "fixture-1", fail_on: str | None = None) -> None:
        self.model = model
        self.fail_on = fail_on
        self.calls: list[str] = []

    def transcribe(self, path: Path, language):
        self.calls.append(path.stem)
        if path.stem == self.fail_on:
            raise RuntimeError("decoder crashed")
        return [{"start_ms": 100, "end_ms": 2500, "text": f" 识别 {path.stem} "}], "zh"


@pytest.fixture()
def asr_project(evidence_project: Path, monkeypatch) -> Path:
    root = evidence_project
    payload = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    payload["audio"] = AudioInfo(
        file="audio/full.mp3", duration_ms=6000, sample_rate=16000, bitrate="64k",
    ).model_dump()
    checkpoint.atomic_write_json(root / "manifest.json", payload)
    (root / "audio/chunks").mkdir(parents=True)
    (root / "audio/full.mp3").write_bytes(b"full audio fixture")
    for chunk in CHUNKS:
        (root / chunk["file"]).write_bytes(f"audio {chunk['index']}".encode())
    monkeypatch.setattr(audio, "make_chunks", lambda *a, **kw: [dict(c) for c in CHUNKS])
    return root


def _cache(root: Path, index: int) -> Path:
    return root / "transcript/chunks" / f"chunk_{index:04d}.json"


def _segments(transcript) -> list[tuple]:
    return [(s.id, s.start_ms, s.end_ms, s.text) for s in transcript.segments]


def test_failed_run_resumes_from_finished_chunks(asr_project: Path) -> None:
    root = asr_project
    with pytest.raises(transcribe.TranscriptError, match="chunk 1"):
        transcribe.transcribe_project(root, Config(), provider=Asr(fail_on="chunk_0001"))
    assert checkpoint.load(root).stages["transcribe"].status == "failed"
    assert _cache(root, 0).is_file() and not _cache(root, 1).exists()

    messages: list[str] = []
    asr = Asr()
    resumed = transcribe.transcribe_project(root, Config(), provider=asr, progress=messages.append)
    assert asr.calls == ["chunk_0001"]
    assert "reused 1/2 saved chunks" in messages
    assert checkpoint.load(root).stages["transcribe"].status == "complete"

    fresh = transcribe.transcribe_project(root, Config(), provider=Asr(), force=True)
    assert _segments(resumed) == _segments(fresh) == [
        ("seg_00001", 100, 2500, "识别 chunk_0000"),
        ("seg_00002", 3100, 5500, "识别 chunk_0001"),
    ]
    assert resumed.language == fresh.language == "zh"


@pytest.mark.parametrize("change", ["model", "language", "chunk_audio"])
def test_changed_inputs_are_recognized_again(asr_project: Path, change: str) -> None:
    root = asr_project
    with pytest.raises(transcribe.TranscriptError):
        transcribe.transcribe_project(root, Config(), provider=Asr(fail_on="chunk_0001"))
    cfg = Config()
    asr = Asr()
    if change == "model":
        asr = Asr(model="fixture-2")
        cfg.transcribe.model = "fixture-2"
    elif change == "language":
        cfg.transcribe.language = "en"
    else:
        (root / CHUNKS[0]["file"]).write_bytes(b"re-encoded audio 0")
    transcribe.transcribe_project(root, cfg, provider=asr)
    assert asr.calls == ["chunk_0000", "chunk_0001"]


@pytest.mark.parametrize("damage", ["edited_text", "invalid_json", "wrong_types", "empty"])
def test_untrustworthy_saved_chunk_is_recognized_again(asr_project: Path, damage: str) -> None:
    root = asr_project
    with pytest.raises(transcribe.TranscriptError):
        transcribe.transcribe_project(root, Config(), provider=Asr(fail_on="chunk_0001"))
    path = _cache(root, 0)
    if damage == "edited_text":
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["segments"][0]["text"] = "手改的识别"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    elif damage == "invalid_json":
        path.write_text("{not json", encoding="utf-8")
    elif damage == "wrong_types":
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["segments"][0]["start_ms"] = "100"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    else:
        path.write_text("", encoding="utf-8")
    asr = Asr()
    transcript = transcribe.transcribe_project(root, Config(), provider=asr)
    assert asr.calls == ["chunk_0000", "chunk_0001"]
    assert transcript.segments[0].text == "识别 chunk_0000"


@pytest.mark.parametrize("flags", [{"force": True}, {"resume": False}])
def test_force_and_no_resume_ignore_saved_chunks(asr_project: Path, flags: dict) -> None:
    root = asr_project
    with pytest.raises(transcribe.TranscriptError):
        transcribe.transcribe_project(root, Config(), provider=Asr(fail_on="chunk_0001"))
    asr = Asr()
    transcribe.transcribe_project(root, Config(), provider=asr, **flags)
    assert asr.calls == ["chunk_0000", "chunk_0001"]


def test_cancel_between_chunks_keeps_finished_work(asr_project: Path) -> None:
    root = asr_project
    asr = Asr()
    with pytest.raises(transcribe.TranscriptCancelled, match="before chunk 2/2"):
        transcribe.transcribe_project(
            root, Config(), provider=asr, cancelled=lambda: bool(asr.calls),
        )
    assert asr.calls == ["chunk_0000"]
    assert checkpoint.load(root).stages["transcribe"].status == "failed"
    resumed = Asr()
    transcribe.transcribe_project(root, Config(), provider=resumed)
    assert resumed.calls == ["chunk_0001"]


def test_saved_results_for_removed_chunks_are_pruned(asr_project: Path) -> None:
    root = asr_project
    stale = _cache(root, 7)
    stale.parent.mkdir(parents=True)
    stale.write_text("{}", encoding="utf-8")
    transcribe.transcribe_project(root, Config(), provider=Asr())
    assert not stale.exists()
    assert _cache(root, 0).is_file() and _cache(root, 1).is_file()


def test_completed_stage_is_still_reused_whole(asr_project: Path) -> None:
    root = asr_project
    transcribe.transcribe_project(root, Config(), provider=Asr())
    asr = Asr()
    transcribe.transcribe_project(root, Config(), provider=asr)
    assert asr.calls == []
