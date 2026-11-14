"""Build and write the evidence manifest (schema version 2)."""

from __future__ import annotations

from pathlib import Path

from . import checkpoint
from .models import AudioInfo, EvidenceManifest, QualityIssue, SlideInfo, SlideOccurrence, SourceInfo


def build(
    project_root: Path,
    source: SourceInfo,
    audio: AudioInfo | None,
    slides: list[dict],
    *,
    stats: dict[str, int],
    quality: list[QualityIssue],
    config: dict,
) -> EvidenceManifest:
    slide_models: list[SlideInfo] = []
    for slide in slides:
        slide_models.append(
            SlideInfo(
                slide_id=slide["slide_id"],
                file=slide["file"],
                ts_ms=slide["ts_ms"],
                occurrences=[
                    SlideOccurrence(ts_ms=item["ts_ms"], thumbnail=item["thumbnail"])
                    for item in slide["occurrences"]
                ],
                ocr_file=slide.get("ocr_file"),
                status=slide.get("status", "ok"),
            )
        )

    manifest = EvidenceManifest(
        source=source,
        audio=audio,
        slides=slide_models,
        stats=stats,
        quality=quality,
        config=config,
    )
    checkpoint.atomic_write_json(
        project_root / "manifest.json", manifest.model_dump(mode="json")
    )
    return manifest


def load(project_root: Path) -> EvidenceManifest:
    path = project_root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    return EvidenceManifest.model_validate_json(path.read_text(encoding="utf-8"))
