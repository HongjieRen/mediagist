"""Generate manifest.json summarizing all outputs with timestamps."""

from __future__ import annotations
import json
import subprocess
from pathlib import Path


def _get_video_duration(video_path: Path) -> float:
    result = subprocess.run([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ], capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


def generate(
    video_path: Path,
    output_dir: Path,
    audio_data: dict,
    scene_data: dict,
    dedup_data: dict,
    filter_data: dict,
) -> Path:
    """Generate manifest.json in output_dir."""
    duration = _get_video_duration(video_path)

    # Build slides list from final unique frames
    slides_dir = output_dir / "slides" / "unique"
    slides = []
    if slides_dir.exists():
        for i, img in enumerate(sorted(slides_dir.glob("*.jpg"))):
            # Filename is {frame_pts}_{index}.jpg or just {index}.jpg
            # Try to extract timestamp from ffmpeg frame_pts encoding
            slides.append({
                "index": i + 1,
                "file": img.name,
                "path": str(img),
            })

    manifest = {
        "input": str(video_path),
        "duration_sec": round(duration, 1),
        "audio": audio_data,
        "slides": slides,
        "stats": {
            "raw_frames": scene_data.get("count", 0),
            "after_dedup": dedup_data.get("kept", 0),
            "final_slides": filter_data.get("kept", 0),
            "removed_slides": filter_data.get("removed", 0),
        },
        "scene_params": {
            "threshold": scene_data.get("threshold"),
            "scale": scene_data.get("scale"),
            "phash_distance": dedup_data.get("distance"),
        },
    }

    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return manifest_path
