"""Scene detection and frame extraction from video.

Uses ffmpeg with downscaled input for 5-8x speed improvement.
Outputs frames with timestamp in filename for alignment.
"""

from __future__ import annotations
import platform
import subprocess
from pathlib import Path

from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from .config import SceneConfig


def _get_hwaccel() -> list[str]:
    """Return hardware acceleration flags for current platform."""
    system = platform.system()
    if system == "Darwin":
        return ["-hwaccel", "videotoolbox"]
    if system == "Windows":
        return ["-hwaccel", "dxva2"]
    return []  # Linux CPU fallback


def process(
    video_path: Path,
    output_dir: Path,
    config: SceneConfig,
    console=None,
) -> dict:
    """
    Extract unique scene-change frames from video.
    Output filename: {timestamp_ms}_{index:04d}.jpg for easy sorting by time.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build ffmpeg filter: downscale → scene detect → limit fps
    vf = (
        f"scale={config.scale}:-1,"
        f"select='gt(scene\\,{config.threshold})',"
        f"fps={config.fps_limit}"
    )

    hwaccel = _get_hwaccel()

    cmd = [
        "ffmpeg", "-y",
        *hwaccel,
        "-i", str(video_path),
        "-vf", vf,
        "-vsync", "vfr",
        "-frame_pts", "1",
        "-q:v", "2",
        str(output_dir / "%08d.jpg"),
    ]

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task(
            f"Extracting frames (scale={config.scale}p, threshold={config.threshold})...",
            total=None,
        )
        subprocess.run(cmd, check=True, capture_output=True)
        progress.update(task, completed=True)

    frames = sorted(output_dir.glob("*.jpg"))
    return {
        "frame_dir": str(output_dir),
        "count": len(frames),
        "threshold": config.threshold,
        "scale": config.scale,
    }
