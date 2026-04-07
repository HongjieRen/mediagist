"""Audio extraction and VAD processing.

Uses silero-vad with ONNX backend (no PyTorch required).
Cross-platform: macOS ARM, Windows x64, Linux.
"""

from __future__ import annotations
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Iterator

import numpy as np
import soundfile as sf
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from .config import AudioConfig


def _ffmpeg_extract_wav(video_path: Path, wav_path: Path, sample_rate: int) -> None:
    """Extract audio from video to 16kHz mono WAV."""
    subprocess.run([
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-f", "wav", str(wav_path),
    ], check=True, capture_output=True)


def _load_vad_model():
    """Load silero-vad using ONNX backend (no torch.hub, cross-platform)."""
    try:
        # silero-vad v5+ supports direct ONNX loading
        from silero_vad import load_silero_vad
        return load_silero_vad(onnx=True)
    except (ImportError, TypeError):
        # Fallback: torch.hub with trust_repo
        import torch
        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
        return model


def _get_speech_segments(
    wav_path: Path,
    model,
    config: AudioConfig,
) -> list[dict]:
    """Run VAD and return speech timestamp segments."""
    try:
        from silero_vad import get_speech_timestamps, read_audio
        wav = read_audio(str(wav_path), sampling_rate=config.sample_rate)
    except (ImportError, RuntimeError):
        # Fallback: soundfile + torch tensor
        import torch
        audio_data, _ = sf.read(str(wav_path), dtype="float32")
        wav = torch.from_numpy(audio_data)
        from silero_vad import get_speech_timestamps

    return get_speech_timestamps(
        wav, model,
        sampling_rate=config.sample_rate,
        threshold=config.vad_threshold,
        min_speech_duration_ms=500,
        min_silence_duration_ms=1000,
        speech_pad_ms=200,
    )


def _concat_segments(
    source_mp3: Path,
    segments: list[dict],
    output_path: Path,
    sample_rate: int,
    bitrate: str,
    tmp_dir: str,
) -> None:
    """Extract speech segments from source and concatenate."""
    seg_files = []
    for i, ts in enumerate(segments):
        start = ts["start"] / sample_rate
        end = ts["end"] / sample_rate
        seg_file = os.path.join(tmp_dir, f"seg_{i:05d}.mp3")
        subprocess.run([
            "ffmpeg", "-y", "-i", str(source_mp3),
            "-ss", str(start), "-to", str(end),
            "-c", "copy", seg_file,
        ], capture_output=True)
        seg_files.append(seg_file)

    concat_list = os.path.join(tmp_dir, "concat.txt")
    with open(concat_list, "w") as f:
        for sf_path in seg_files:
            f.write(f"file '{sf_path}'\n")

    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", concat_list, "-c", "copy", str(output_path),
    ], check=True, capture_output=True)


def _split_if_needed(audio_path: Path, max_mb: int, bitrate: str) -> list[Path]:
    """Split audio file if it exceeds max_mb. Returns list of output paths."""
    size_mb = audio_path.stat().st_size / 1024 / 1024
    if size_mb <= max_mb:
        return [audio_path]

    # Probe duration
    result = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path),
    ], capture_output=True, text=True, check=True)
    duration = float(result.stdout.strip())

    # Calculate segment duration to stay under max_mb
    n_parts = int(size_mb / max_mb) + 1
    seg_duration = duration / n_parts

    stem = audio_path.stem
    parent = audio_path.parent
    subprocess.run([
        "ffmpeg", "-y", "-i", str(audio_path),
        "-f", "segment", "-segment_time", str(int(seg_duration)),
        "-c", "copy", str(parent / f"{stem}_part%03d.mp3"),
    ], check=True, capture_output=True)

    # Remove original, return parts
    audio_path.unlink()
    return sorted(parent.glob(f"{stem}_part*.mp3"))


def process(
    video_path: Path,
    output_dir: Path,
    config: AudioConfig,
    console=None,
) -> dict:
    """
    Full audio pipeline: extract → remove silence → VAD speech-only → split if needed.
    Returns dict with output paths and stats.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:

        with tempfile.TemporaryDirectory() as tmp_dir:
            # Step 1: Extract + silence remove in one ffmpeg pass
            task = progress.add_task("Extracting audio + removing silence...", total=None)
            raw_mp3 = Path(tmp_dir) / "raw.mp3"
            subprocess.run([
                "ffmpeg", "-y", "-i", str(video_path),
                "-vn", "-ac", "1", "-ar", str(config.sample_rate),
                "-ab", config.bitrate,
                "-af", f"silenceremove=stop_periods=-1:stop_duration={config.silence_duration}:stop_threshold=-40dB",
                str(raw_mp3),
            ], check=True, capture_output=True)
            progress.update(task, completed=True)

            # Step 2: Convert to WAV for VAD
            task = progress.add_task("Running VAD (speech/music detection)...", total=None)
            wav_path = Path(tmp_dir) / "input.wav"
            _ffmpeg_extract_wav(raw_mp3, wav_path, config.sample_rate)

            # Step 3: Load VAD + detect speech
            model = _load_vad_model()
            segments = _get_speech_segments(wav_path, model, config)

            total_audio = wav_path.stat().st_size / (config.sample_rate * 2)  # approx
            total_speech_sec = sum(t["end"] - t["start"] for t in segments) / config.sample_rate
            progress.update(task, completed=True)

            # Step 4: Concatenate speech segments
            task = progress.add_task("Concatenating speech segments...", total=None)
            speech_mp3 = output_dir / f"{stem}_speech.mp3"
            _concat_segments(raw_mp3, segments, speech_mp3, config.sample_rate, config.bitrate, tmp_dir)
            progress.update(task, completed=True)

        # Step 5: Split if over size limit
        output_files = _split_if_needed(speech_mp3, config.max_file_mb, config.bitrate)

    size_mb = sum(f.stat().st_size for f in output_files) / 1024 / 1024

    return {
        "files": [str(f) for f in output_files],
        "size_mb": round(size_mb, 1),
        "speech_min": round(total_speech_sec / 60, 1),
        "segments": len(segments),
        "bitrate": config.bitrate,
    }
