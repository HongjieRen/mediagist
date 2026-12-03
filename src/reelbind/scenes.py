"""Scene-change detection with real timestamps and full-resolution extraction.

The detector uses FFmpeg's ``showinfo`` output, not filename guesses.  That gives
the actual presentation time of every emitted frame, including periodic safety
samples used for text-only slide changes.  Full-resolution images are extracted
only for representatives that survive deduplication.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from .config import SceneConfig
from .models import SourceInfo
from .timeutil import seconds_to_ms

_SHOWINFO_TIME = re.compile(r"pts_time:\s*(-?\d+(?:\.\d+)?)")


class SceneError(RuntimeError):
    pass


def _run(args: list[str]) -> subprocess.CompletedProcess:
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostdin", "-y", *args],
        capture_output=True,
        text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode != 0:
        detail = " | ".join((result.stderr or "").strip().splitlines()[-5:])
        raise SceneError(f"ffmpeg failed: {detail}")
    return result


def _parse_times(stderr: str) -> list[int]:
    times: list[int] = []
    for line in stderr.splitlines():
        if "Parsed_showinfo" not in line:
            continue
        match = _SHOWINFO_TIME.search(line)
        if match:
            value = seconds_to_ms(float(match.group(1)))
            if value is not None:
                times.append(max(0, value))
    return times


def _detection_pass(
    video_path: Path,
    work_root: Path,
    cfg: SceneConfig,
    *,
    periodic_sec: int = 0,
) -> tuple[list[tuple[int, Path]], bool]:
    work_root.mkdir(parents=True, exist_ok=True)
    if periodic_sec > 0:
        # Select the first frame, then the first frame at least N seconds after
        # the previous selected frame.  Unlike the fps filter, this keeps the
        # real presentation time and does not pick a later frame for the slot.
        video_filter = (
            "select='isnan(prev_selected_t)+"
            f"gte(t-prev_selected_t,{periodic_sec})'"
        )
    else:
        video_filter = f"select='gt(scene,{cfg.threshold})'"
    video_filter += f",scale={cfg.scale}:-1,showinfo"

    result = _run(
        [
            "-i",
            str(video_path),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-vf",
            video_filter,
            "-fps_mode",
            "vfr",
            "-frame_pts",
            "1",
            "-q:v",
            "3",
            "-pix_fmt",
            "yuvj420p",
            str(work_root / "%08d.jpg"),
        ]
    )
    times = _parse_times(result.stderr)
    files = sorted(work_root.glob("*.jpg"))
    mismatch = len(times) != len(files)
    count = min(len(times), len(files))
    return list(zip(times[:count], files[:count])), mismatch


def _replace_directory(new_dir: Path, target: Path) -> None:
    old_dir = target.with_name(target.name + ".old")
    if old_dir.exists():
        shutil.rmtree(old_dir)
    if target.exists():
        target.rename(old_dir)
    new_dir.rename(target)
    if old_dir.exists():
        shutil.rmtree(old_dir)


def _small_frame_at(video_path: Path, ts_ms: int, destination: Path, scale: int) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-y",
            "-ss",
            f"{ts_ms / 1000:.3f}",
            "-i",
            str(video_path),
            "-map",
            "0:v:0",
            "-frames:v",
            "1",
            "-vf",
            f"scale={scale}:-1",
            "-q:v",
            "3",
            "-pix_fmt",
            "yuvj420p",
            str(destination),
        ],
        capture_output=True,
        text=True, encoding="utf-8", errors="replace",
    )
    return result.returncode == 0 and destination.is_file() and destination.stat().st_size > 0


def extract_frame(
    video_path: Path,
    ts_ms: int,
    destination: Path,
    *,
    accurate: bool = True,
) -> bool:
    """Extract one full-resolution frame at the given playback time."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    args = ["ffmpeg", "-hide_banner", "-nostdin", "-y"]
    if accurate:
        args += ["-ss", f"{ts_ms / 1000:.3f}", "-i", str(video_path)]
    else:
        args += ["-i", str(video_path), "-ss", f"{ts_ms / 1000:.3f}"]
    args += [
        "-map",
        "0:v:0",
        "-frames:v",
        "1",
        "-q:v",
        "2",
        "-pix_fmt",
        "yuvj420p",
        str(destination),
    ]
    result = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return result.returncode == 0 and destination.is_file() and destination.stat().st_size > 0


def detect(
    video_path: Path,
    project_root: Path,
    cfg: SceneConfig,
    source: SourceInfo,
) -> tuple[list[dict], list[str]]:
    """Detect slide candidates and return ``[{ts_ms, thumbnail}]``.

    ``thumbnail`` is relative to *project_root*.  The function never deletes the
    previous ``slides/raw`` until a new pass has completed.
    """
    if not source.has_video:
        raise SceneError("source has no video stream")

    slides_dir = project_root / "slides"
    slides_dir.mkdir(parents=True, exist_ok=True)
    work = project_root / ".work" / "scenes"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    pairs, mismatch = _detection_pass(video_path, work / "raw", cfg)
    warnings: list[str] = []
    if mismatch:
        warnings.append(
            "scene timestamp/file count mismatch; kept only the unambiguous prefix"
        )

    candidates: list[dict] = []
    for ts_ms, path in pairs:
        candidates.append({"ts_ms": ts_ms, "source": path})

    if cfg.periodic_sec > 0:
        periodic, periodic_mismatch = _detection_pass(
            video_path, work / "periodic", cfg, periodic_sec=cfg.periodic_sec
        )
        if periodic_mismatch:
            warnings.append(
                "periodic sampling timestamp/file count mismatch; kept the unambiguous prefix"
            )
        for ts_ms, path in periodic:
            candidates.append({"ts_ms": ts_ms, "source": path})

    if cfg.include_start:
        start_path = work / "start.jpg"
        if _small_frame_at(video_path, 0, start_path, cfg.scale):
            candidates.append({"ts_ms": 0, "source": start_path})
        else:
            warnings.append("could not sample the first frame")

    candidates.sort(key=lambda item: (item["ts_ms"], str(item["source"])))
    unique: list[dict] = []
    for candidate in candidates:
        if unique and candidate["ts_ms"] - unique[-1]["ts_ms"] < cfg.min_gap_ms:
            continue
        unique.append(candidate)

    new_raw = slides_dir / "raw.new"
    if new_raw.exists():
        shutil.rmtree(new_raw)
    new_raw.mkdir(parents=True)
    for index, candidate in enumerate(unique):
        destination = new_raw / f"{candidate['ts_ms']:012d}_{index:04d}.jpg"
        shutil.copy2(candidate["source"], destination)
        candidate["thumbnail"] = destination.relative_to(project_root).as_posix()

    _replace_directory(new_raw, slides_dir / "raw")
    shutil.rmtree(work, ignore_errors=True)

    for candidate in unique:
        candidate["thumbnail"] = (
            (slides_dir / "raw" / Path(candidate["thumbnail"]).name).relative_to(project_root)
        ).as_posix()
        candidate.pop("source", None)

    if len(unique) == 0:
        warnings.append("no scene candidates detected")
    return unique, warnings
