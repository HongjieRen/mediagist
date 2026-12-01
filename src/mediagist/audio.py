"""Timeline-preserving audio extraction and speech interval detection.

The full audio track is kept.  Silence is *measured*, never removed in place, so
every transcript timestamp can be mapped back to the original video.  Compressed
chunks for speech recognition are derived artifacts with explicit offsets.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from . import checkpoint
from .config import AudioConfig
from .fingerprint import file_hash, stable_hash
from .models import AudioInfo, Interval, SourceInfo
from .timeutil import seconds_to_ms

_SILENCE_START = re.compile(r"silence_start:\s*(-?\d+(?:\.\d+)?)")
_SILENCE_END = re.compile(r"silence_end:\s*(-?\d+(?:\.\d+)?)")


class AudioError(RuntimeError):
    pass


def _ffmpeg(args: list[str], *, capture: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostdin", "-y", *args],
        capture_output=capture,
        text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode != 0:
        message = (result.stderr or "").strip().splitlines()[-5:]
        raise AudioError("ffmpeg failed: " + " | ".join(message))
    return result


def decode_mono_16k(path: Path) -> bytes:
    """Raw little-endian float32 samples, mono at 16 kHz, decoded by ffmpeg.

    faster-whisper's own decoder goes through PyAV, whose API changes break
    it (PyAV 15 removed an argument it passes); ffmpeg is already required.
    """
    result = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(path),
            "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1",
        ],
        capture_output=True,
    )
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", "replace").strip().splitlines()[-5:]
        raise AudioError("ffmpeg failed: " + " | ".join(message))
    return result.stdout


def probe_duration_ms(path: Path) -> int:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True, encoding="utf-8", errors="replace",
    )
    try:
        return seconds_to_ms(float(result.stdout.strip())) or 0
    except ValueError as exc:
        raise AudioError(f"cannot read duration of {path}") from exc


def _merge_intervals(intervals: list[Interval], gap_ms: int = 0) -> list[Interval]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda item: (item.start_ms, item.end_ms))
    merged = [ordered[0]]
    for current in ordered[1:]:
        previous = merged[-1]
        if current.start_ms <= previous.end_ms + gap_ms:
            merged[-1] = Interval(
                start_ms=previous.start_ms,
                end_ms=max(previous.end_ms, current.end_ms),
            )
        else:
            merged.append(current)
    return merged


def _silence_intervals(audio_path: Path, cfg: AudioConfig) -> list[Interval]:
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-i",
            str(audio_path),
            "-af",
            f"silencedetect=noise={cfg.silence_db}dB:d={cfg.min_silence_sec}",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode != 0:
        raise AudioError((result.stderr or "silencedetect failed").strip().splitlines()[-1])

    duration = probe_duration_ms(audio_path)
    intervals: list[Interval] = []
    current_start: int | None = None
    for line in result.stderr.splitlines():
        start_match = _SILENCE_START.search(line)
        if start_match:
            current_start = max(0, seconds_to_ms(float(start_match.group(1))) or 0)
            continue
        end_match = _SILENCE_END.search(line)
        if end_match and current_start is not None:
            end = min(duration, seconds_to_ms(float(end_match.group(1))) or duration)
            if end > current_start:
                intervals.append(Interval(start_ms=current_start, end_ms=end))
            current_start = None
    if current_start is not None and duration > current_start:
        intervals.append(Interval(start_ms=current_start, end_ms=duration))
    return _merge_intervals(intervals, gap_ms=200)


def _complement(duration_ms: int, silence: list[Interval]) -> list[Interval]:
    speech: list[Interval] = []
    cursor = 0
    for interval in silence:
        if interval.start_ms > cursor:
            speech.append(Interval(start_ms=cursor, end_ms=interval.start_ms))
        cursor = max(cursor, interval.end_ms)
    if cursor < duration_ms:
        speech.append(Interval(start_ms=cursor, end_ms=duration_ms))
    return _merge_intervals(speech, gap_ms=300)


def extract(
    video_path: Path,
    project_root: Path,
    cfg: AudioConfig,
    source: SourceInfo,
) -> AudioInfo:
    """Extract a continuous mono audio track and measure speech intervals."""
    if not source.has_audio:
        raise AudioError("source has no audio stream")

    audio_dir = project_root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    audio_path = audio_dir / "full.mp3"

    _ffmpeg(
        [
            "-copyts",
            "-i",
            str(video_path),
            "-map",
            "0:a:0",
            "-vn",
            "-af",
            (
                f"asetpts=PTS-({source.format_start_ms / 1000:.6f})/TB,"
                "aresample=async=1:first_pts=0,apad,"
                f"atrim=duration={source.duration_ms / 1000:.6f}"
            ),
            "-ac",
            "1",
            "-ar",
            str(cfg.sample_rate),
            "-c:a",
            "libmp3lame",
            "-b:a",
            cfg.bitrate,
            str(audio_path),
        ]
    )

    duration_ms = probe_duration_ms(audio_path)
    silence = _silence_intervals(audio_path, cfg)
    speech = _complement(duration_ms, silence)
    speech_ms = sum(item.end_ms - item.start_ms for item in speech)
    ratio = round(speech_ms / duration_ms, 4) if duration_ms else 0.0

    summary = {
        "method": "ffmpeg-silencedetect",
        "noise_db": cfg.silence_db,
        "min_silence_sec": cfg.min_silence_sec,
        "duration_ms": duration_ms,
        "speech_ratio": ratio,
        "speech_intervals": [item.model_dump() for item in speech],
        "silence_intervals": [item.model_dump() for item in silence],
    }
    checkpoint.atomic_write_json(audio_dir / "speech_intervals.json", summary)

    info = AudioInfo(
        file=audio_path.relative_to(project_root).as_posix(),
        duration_ms=duration_ms,
        sample_rate=cfg.sample_rate,
        bitrate=cfg.bitrate,
        speech_intervals=speech,
        silence_intervals=silence,
        speech_ratio=ratio,
    )
    checkpoint.atomic_write_json(audio_dir / "info.json", info.model_dump(mode="json"))
    return info


def _choose_boundary(
    start_ms: int,
    target_ms: int,
    duration_ms: int,
    silence: list[Interval],
    *,
    minimum_gap_ms: int = 60_000,
    search_window_ms: int = 90_000,
) -> int:
    """Pick a boundary inside silence near the target, else hard-cut."""
    if target_ms >= duration_ms - 1_000:
        return duration_ms
    best: int | None = None
    best_distance = search_window_ms + 1
    for interval in silence:
        midpoint = (interval.start_ms + interval.end_ms) // 2
        if midpoint <= start_ms + minimum_gap_ms:
            continue
        distance = abs(midpoint - target_ms)
        if distance <= search_window_ms and distance < best_distance:
            best = midpoint
            best_distance = distance
    return best if best is not None else min(target_ms, duration_ms)


def cut_sample(source: Path, dest: Path, start_sec: float, seconds: float) -> Path:
    """Write a short 16 kHz mono WAV excerpt of *source* (used for language detection)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    _ffmpeg([
        "-ss", f"{max(0.0, start_sec):.3f}", "-t", f"{seconds:.3f}",
        "-i", str(source), "-vn", "-ac", "1", "-ar", "16000", str(dest),
    ])
    return dest


def make_chunks(
    project_root: Path,
    audio: AudioInfo,
    cfg: AudioConfig,
    *,
    force: bool = False,
) -> list[dict]:
    """Create speech-recognition chunks with explicit source offsets.

    Chunk boundaries prefer the middle of a measured silence.  The returned
    timestamps are offsets into the full audio timeline.
    """
    audio_path = project_root / audio.file
    if not audio_path.is_file():
        raise AudioError(f"audio file missing: {audio_path}")

    chunk_dir = project_root / "audio" / "chunks"
    index_path = project_root / "audio" / "chunks.json"
    audio_hash = file_hash(audio_path)
    config_hash = stable_hash({"audio": audio.model_dump(mode="json"), "config": cfg.model_dump()})
    chunk_ms = max(1_000, int(cfg.chunk_minutes * 60_000))

    if not force and index_path.is_file():
        try:
            existing = json.loads(index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
        same_config = (
            existing.get("audio_hash") == audio_hash
            and existing.get("config_hash") == config_hash
            and existing.get("chunk_ms") == chunk_ms
            and existing.get("bitrate") == cfg.bitrate
        )
        cached_chunks = existing.get("chunks", [])
        if same_config and cached_chunks and all(
            (project_root / chunk["file"]).is_file()
            and chunk.get("content_hash") == file_hash(project_root / chunk["file"])
            for chunk in cached_chunks
        ):
            return existing["chunks"]

    if chunk_dir.exists():
        for old in chunk_dir.glob("chunk_*.mp3"):
            old.unlink()
    chunk_dir.mkdir(parents=True, exist_ok=True)

    boundaries: list[tuple[int, int]] = []
    start = 0
    while start < audio.duration_ms:
        target = start + chunk_ms
        end = _choose_boundary(
            start,
            target,
            audio.duration_ms,
            audio.silence_intervals,
            minimum_gap_ms=max(1_000, min(60_000, chunk_ms // 2)),
        )
        if end <= start:
            end = min(start + chunk_ms, audio.duration_ms)
        boundaries.append((start, end))
        start = end

    chunks: list[dict] = []
    for index, (start_ms, end_ms) in enumerate(boundaries):
        name = f"chunk_{index:04d}.mp3"
        destination = chunk_dir / name
        duration_sec = (end_ms - start_ms) / 1000
        _ffmpeg(
            [
                "-ss",
                f"{start_ms / 1000:.3f}",
                "-i",
                str(audio_path),
                "-t",
                f"{duration_sec:.3f}",
                "-ac",
                "1",
                "-ar",
                str(cfg.sample_rate),
                "-c:a",
                "libmp3lame",
                "-b:a",
                cfg.bitrate,
                str(destination),
            ]
        )
        chunks.append(
            {
                "index": index,
                "file": destination.relative_to(project_root).as_posix(),
                "start_ms": start_ms,
                "end_ms": end_ms,
                "content_hash": file_hash(destination),
            }
        )

    checkpoint.atomic_write_json(
        index_path,
        {
            "schema_version": 2,
            "audio_hash": audio_hash,
            "config_hash": config_hash,
            "chunk_ms": chunk_ms,
            "bitrate": cfg.bitrate,
            "chunks": chunks,
        },
    )
    return chunks
