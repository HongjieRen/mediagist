"""Checkpoint management for resumable processing."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any


STAGES = [
    "audio_extract",
    "vad",
    "scene_detect",
    "dedup",
    "filter",
    "manifest",
]


def _checkpoint_path(output_dir: Path, video_stem: str) -> Path:
    return output_dir / f"{video_stem}.checkpoint.json"


def load(output_dir: Path, video_stem: str) -> dict[str, Any]:
    """Load existing checkpoint or return empty dict."""
    cp = _checkpoint_path(output_dir, video_stem)
    if cp.exists():
        with open(cp) as f:
            return json.load(f)
    return {}


def save(output_dir: Path, video_stem: str, stage: str, data: dict[str, Any]) -> None:
    """Save completed stage to checkpoint."""
    cp = _checkpoint_path(output_dir, video_stem)
    existing = load(output_dir, video_stem)
    existing[stage] = data
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(cp, "w") as f:
        json.dump(existing, f, indent=2)


def is_done(output_dir: Path, video_stem: str, stage: str) -> bool:
    """Check if a stage has already been completed."""
    return stage in load(output_dir, video_stem)


def get_stage_data(output_dir: Path, video_stem: str, stage: str) -> dict[str, Any]:
    """Get saved data for a completed stage."""
    return load(output_dir, video_stem).get(stage, {})
