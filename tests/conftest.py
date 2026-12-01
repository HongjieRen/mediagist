from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


def _run(args: list[str]) -> None:
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-2000:])


@pytest.fixture(autouse=True)
def _isolated_user_state(tmp_path_factory, monkeypatch):
    """Keep the developer's saved API key, download host and model cache out of tests."""
    fake_home = tmp_path_factory.mktemp("user-home")
    config_home = tmp_path_factory.mktemp("user-config")
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    monkeypatch.setenv("APPDATA", str(config_home))
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    from mediagist import downloads, settings

    monkeypatch.setattr(settings, "_applied_endpoint", None)
    # Tests never download; treat every Whisper model as already cached.
    monkeypatch.setattr(downloads, "whisper_cached", lambda backend, model: True)


@pytest.fixture(scope="session")
def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@pytest.fixture()
def synthetic_video(tmp_path: Path, ffmpeg_available: bool) -> Path:
    if not ffmpeg_available:
        pytest.skip("ffmpeg is required")
    target = tmp_path / "synthetic.mp4"
    _run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=320x240:d=2:r=25",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=2:r=25",
            "-f",
            "lavfi",
            "-i",
            "color=c=green:s=320x240:d=2:r=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=2",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono:d=4",
            "-filter_complex",
            "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v];"
            "[3:a][4:a]concat=n=2:v=0:a=1[a]",
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-t",
            "6",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(target),
        ]
    )
    return target


def _build_evidence_project(tmp_path: Path) -> Path:

    from PIL import Image

    from mediagist import checkpoint
    from mediagist.config import Config
    from mediagist.fingerprint import sha256_content
    from mediagist.models import (
        EvidenceManifest,
        SlideInfo,
        SlideOccurrence,
        SourceInfo,
        Transcript,
        TranscriptSegment,
    )

    source_file = tmp_path / "source.fixture"
    source_file.write_bytes(b"source media fixture")
    source = SourceInfo(
        path=str(source_file), size_bytes=source_file.stat().st_size,
        mtime_ns=source_file.stat().st_mtime_ns,
        content_hash=sha256_content(source_file), duration_ms=6000,
    )
    checkpoint.open_run(tmp_path, source, Config().model_dump())
    slides = []
    for index, (ts, times, color) in enumerate(
        [(0, [0, 4000], "red"), (2000, [2000], "blue")], start=1
    ):
        file = f"slide_{index:04d}.png"
        Image.new("RGB", (80, 60), color).save(tmp_path / file)
        slides.append(SlideInfo(
            slide_id=f"slide_{index:04d}", file=file, ts_ms=ts,
            occurrences=[SlideOccurrence(ts_ms=t, thumbnail=file) for t in times],
        ))
    manifest = EvidenceManifest(source=source, slides=slides, config=Config().model_dump())
    checkpoint.atomic_write_json(tmp_path / "manifest.json", manifest.model_dump(mode="json"))
    transcript = Transcript(
        source_hash=source.content_hash, provider="fixture", model="fixture",
        segments=[TranscriptSegment(id="seg_1", start_ms=0, end_ms=6000, text="原始转写")],
    )
    checkpoint.atomic_write_json(tmp_path / "transcript/transcript.json", transcript.model_dump(mode="json"))
    return tmp_path


@pytest.fixture()
def evidence_project(tmp_path: Path) -> Path:
    return _build_evidence_project(tmp_path)
