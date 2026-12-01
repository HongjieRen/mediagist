"""Source identity and configuration fingerprints.

Fingerprints answer one question: *is this cached result still valid for this
exact input and configuration?*  They are not cryptographic proof of authorship.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from . import __version__
from .models import SourceInfo
from .timeutil import seconds_to_ms

HASH_WINDOW = 8 * 1024 * 1024


class MediaProbeError(RuntimeError):
    pass


def sha256_content(path: Path, window: int = HASH_WINDOW) -> str:
    """Hash the first and last window bytes plus the size.

    This is fast on multi-gigabyte videos while still changing when the file is
    replaced or edited at either end.  It is not a full-file digest.
    """
    size = path.stat().st_size
    digest = hashlib.sha256()
    digest.update(f"size:{size}\n".encode())
    with path.open("rb") as handle:
        if size <= window * 2:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
        else:
            digest.update(handle.read(window))
            handle.seek(-window, os.SEEK_END)
            digest.update(handle.read(window))
    return digest.hexdigest()


def file_hash(path: Path) -> str:
    """Full streaming digest for derived artifacts, not a sampled source identity."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def probe_media(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode != 0:
        raise MediaProbeError(result.stderr.strip() or f"ffprobe failed for {path}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MediaProbeError(f"invalid ffprobe output: {exc}") from exc


def _duration_ms(probe: dict[str, Any]) -> int:
    candidates: list[float] = []
    fmt_duration = probe.get("format", {}).get("duration")
    if fmt_duration not in (None, "N/A"):
        candidates.append(float(fmt_duration))
    for stream in probe.get("streams", []):
        value = stream.get("duration")
        if value not in (None, "N/A"):
            candidates.append(float(value))
    return seconds_to_ms(max(candidates)) or 0


def source_info(path: Path) -> SourceInfo:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    probe = probe_media(path)
    streams = probe.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    stat = path.stat()
    return SourceInfo(
        path=str(path),
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        content_hash=sha256_content(path),
        duration_ms=_duration_ms(probe),
        video_start_ms=seconds_to_ms(video.get("start_time")) if video else None,
        audio_start_ms=seconds_to_ms(audio.get("start_time")) if audio else None,
        format_start_ms=seconds_to_ms(probe.get("format", {}).get("start_time")) or 0,
        has_video=video is not None,
        has_audio=audio is not None,
    )


def source_matches(source: SourceInfo, path: Path) -> tuple[bool, str]:
    """Check that *path* still refers to the recorded source."""
    candidate = path.expanduser().resolve()
    if not candidate.is_file():
        return False, f"source file is missing: {candidate}"
    if candidate.stat().st_size != source.size_bytes:
        return False, "source file size changed"
    if sha256_content(candidate) != source.content_hash:
        return False, "source file content hash changed"
    return True, "ok"


def stable_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def stage_fingerprint(
    *,
    source: SourceInfo,
    stage_config: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> str:
    return stable_hash(
        {
            "schema": 2,
            "tool": __version__,
            "source": source.content_hash,
            "duration_ms": source.duration_ms,
            "config": stage_config,
            "extra": extra or {},
        }
    )
