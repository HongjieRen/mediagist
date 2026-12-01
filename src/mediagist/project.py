"""End-to-end evidence extraction pipeline with resumable stages."""

from __future__ import annotations

import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from . import audio as audio_mod
from . import checkpoint, dedup, filter as filter_mod, manifest, scenes
from .config import Config
from .fingerprint import file_hash, source_info, stable_hash, stage_fingerprint
from .models import AudioInfo, EvidenceManifest, QualityIssue, SourceInfo


class PipelineError(RuntimeError):
    pass


def _load_json(path: Path) -> Any:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def _audio_stage(
    video: Path,
    root: Path,
    cfg: Config,
    source: SourceInfo,
    state,
    *,
    resume: bool,
    skip: bool,
) -> tuple[AudioInfo | None, list[str]]:
    info_path = root / "audio" / "info.json"
    extraction_config = {
        key: value
        for key, value in cfg.section("audio").items()
        if key
        in {
            "bitrate",
            "sample_rate",
            "silence_db",
            "min_silence_sec",
        }
    }
    fingerprint = stage_fingerprint(source=source, stage_config=extraction_config)
    if skip:
        if not checkpoint.is_complete(root, state, "audio", fingerprint):
            checkpoint.skip(root, state, "audio", "audio skipped by user")
            return None, ["audio skipped; no matching, intact audio checkpoint available"]
        return AudioInfo.model_validate_json(info_path.read_text(encoding="utf-8")), state.stages["audio"].warnings

    if resume and checkpoint.is_complete(root, state, "audio", fingerprint):
        return AudioInfo.model_validate_json(info_path.read_text(encoding="utf-8")), state.stages["audio"].warnings

    checkpoint.begin(root, state, "audio", fingerprint)
    try:
        info = audio_mod.extract(video, root, cfg.audio, source)
        checkpoint.atomic_write_json(info_path, info.model_dump(mode="json"))
    except Exception as exc:
        checkpoint.fail(root, state, "audio", fingerprint, str(exc))
        raise
    warnings = []
    if info.speech_ratio < 0.02:
        warnings.append("almost no speech detected in the audio track")
    checkpoint.complete(
        root,
        state,
        "audio",
        fingerprint,
        [
            root / info.file,
            root / "audio" / "speech_intervals.json",
            info_path,
        ],
        warnings=warnings,
    )
    return info, warnings


def _scenes_stage(
    video: Path,
    root: Path,
    cfg: Config,
    source: SourceInfo,
    state,
    *,
    resume: bool,
    skip: bool,
) -> tuple[list[dict], list[str]]:
    candidates_path = root / "slides" / "candidates.json"
    fingerprint = stage_fingerprint(source=source, stage_config=cfg.section("scenes"))
    if skip:
        if not checkpoint.is_complete(root, state, "scenes", fingerprint):
            checkpoint.skip(root, state, "scenes", "slides skipped by user")
            return [], ["slides skipped; no matching, intact scene checkpoint available"]
        return _load_json(candidates_path), state.stages["scenes"].warnings

    if resume and checkpoint.is_complete(root, state, "scenes", fingerprint):
        return _load_json(candidates_path), state.stages["scenes"].warnings

    checkpoint.begin(root, state, "scenes", fingerprint)
    try:
        candidates, warnings = scenes.detect(video, root, cfg.scenes, source)
        checkpoint.atomic_write_json(candidates_path, candidates)
    except Exception as exc:
        checkpoint.fail(root, state, "scenes", fingerprint, str(exc))
        raise
    checkpoint.complete(
        root,
        state,
        "scenes",
        fingerprint,
        [root / "slides" / "raw", candidates_path],
        warnings=warnings,
    )
    return candidates, warnings


def _dedup_stage(
    root: Path,
    cfg: Config,
    source: SourceInfo,
    candidates: list[dict],
    state,
    *,
    resume: bool,
) -> tuple[list[dict], list[str]]:
    fingerprint = stage_fingerprint(
        source=source,
        stage_config=cfg.section("dedup"),
        extra={
            "candidates": stable_hash(candidates),
            "images": [file_hash(root / item["thumbnail"]) for item in candidates],
            "scenes": state.stages.get("scenes").fingerprint if "scenes" in state.stages else None,
        },
    )
    occurrences_path = root / "slides" / "deduped_occurrences.json"
    if resume and checkpoint.is_complete(root, state, "dedup", fingerprint):
        return _load_json(occurrences_path), state.stages["dedup"].warnings

    checkpoint.begin(root, state, "dedup", fingerprint)
    try:
        slides, warnings = dedup.cluster(candidates, root, cfg.dedup)
    except Exception as exc:
        checkpoint.fail(root, state, "dedup", fingerprint, str(exc))
        raise
    checkpoint.complete(
        root,
        state,
        "dedup",
        fingerprint,
        [
            root / "slides" / "deduped",
            root / "slides" / "deduped.json",
            occurrences_path,
        ],
        warnings=warnings,
    )
    return slides, warnings


def _filter_stage(
    root: Path,
    cfg: Config,
    source: SourceInfo,
    slides: list[dict],
    state,
    *,
    resume: bool,
) -> tuple[list[dict], list[str]]:
    fingerprint = stage_fingerprint(
        source=source,
        stage_config=cfg.section("filter"),
        extra={
            "slides": stable_hash(slides),
            "images": [file_hash(root / item["thumbnail"]) for item in slides],
        },
    )
    report_path = root / "slides" / "filter_report.json"
    kept_path = root / "slides" / "filtered.json"
    if resume and checkpoint.is_complete(root, state, "filter", fingerprint):
        return _load_json(kept_path), state.stages["filter"].warnings

    checkpoint.begin(root, state, "filter", fingerprint)
    try:
        kept, warnings = filter_mod.process(root, slides, cfg.filter)
    except Exception as exc:
        checkpoint.fail(root, state, "filter", fingerprint, str(exc))
        raise
    checkpoint.complete(
        root,
        state,
        "filter",
        fingerprint,
        [root / "slides" / "removed", report_path, kept_path],
        warnings=warnings,
    )
    return kept, warnings


def _representative_stage(
    root: Path,
    video: Path,
    source: SourceInfo,
    slides: list[dict],
    state,
    *,
    resume: bool,
) -> tuple[list[dict], list[str]]:
    fingerprint = stage_fingerprint(
        source=source,
        stage_config={"extractor": "ffmpeg-frame-v2"},
        extra={
            "slides": stable_hash(
                slides
            )
        },
    )
    unique_dir = root / "slides" / "unique"
    records_path = root / "slides" / "representatives.json"
    if resume and checkpoint.is_complete(root, state, "representatives", fingerprint):
        return _load_json(records_path), state.stages["representatives"].warnings

    checkpoint.begin(root, state, "representatives", fingerprint)
    unique_new = root / "slides" / "unique.new"
    if unique_new.exists():
        shutil.rmtree(unique_new)
    unique_new.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []
    failures: list[dict] = []

    def work(slide: dict) -> tuple[dict, bool]:
        destination = unique_new / f"{slide['slide_id']}_{slide['ts_ms']:012d}.jpg"
        ok = scenes.extract_frame(video, slide["ts_ms"], destination)
        if ok:
            slide["file"] = (unique_dir / destination.name).relative_to(root).as_posix()
            slide["status"] = "ok"
        return slide, ok

    workers = min(8, max(1, os.cpu_count() or 2))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, slide) for slide in slides]
        for future in as_completed(futures):
            slide, ok = future.result()
            if not ok:
                failures.append(slide)

    # Fall back to the downscaled representative so the slide is not silently lost.
    for slide in failures:
        fallback = root / slide["thumbnail"]
        if fallback.is_file():
            destination = unique_new / f"{slide['slide_id']}_{slide['ts_ms']:012d}.jpg"
            shutil.copy2(fallback, destination)
            slide["file"] = (unique_dir / destination.name).relative_to(root).as_posix()
            slide["status"] = "missing"
            warnings.append(
                f"full-resolution frame failed for {slide['slide_id']}; using low-resolution fallback"
            )
        else:
            slide["status"] = "missing"
            warnings.append(f"slide image missing for {slide['slide_id']}")

    old = root / "slides" / "unique.old"
    if old.exists():
        shutil.rmtree(old)
    if unique_dir.exists():
        unique_dir.rename(old)
    unique_new.rename(unique_dir)
    if old.exists():
        shutil.rmtree(old)

    checkpoint.atomic_write_json(records_path, slides)
    checkpoint.complete(
        root,
        state,
        "representatives",
        fingerprint,
        [unique_dir, records_path],
        warnings=warnings,
    )
    return slides, warnings


def process(
    video_path: Path,
    output_dir: Path,
    cfg: Config,
    *,
    resume: bool = True,
    force: bool = False,
    skip_audio: bool = False,
    skip_slides: bool = False,
    progress: Callable[[str], None] | None = None,
) -> EvidenceManifest:
    """Run extraction and return the evidence manifest."""
    video_path = video_path.expanduser().resolve()
    if not video_path.is_file():
        raise PipelineError(f"video not found: {video_path}")

    def notify(message: str) -> None:
        if progress is not None:
            progress(message)

    source = source_info(video_path)
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    state = checkpoint.open_run(output_dir, source, cfg.model_dump(), force=force)

    quality: list[QualityIssue] = []
    stats: dict[str, int] = {"duration_ms": source.duration_ms}

    notify("extracting continuous audio and speech intervals")
    audio_info, audio_warnings = _audio_stage(
        video_path, output_dir, cfg, source, state, resume=resume, skip=skip_audio
    )
    for message in audio_warnings:
        quality.append(QualityIssue(code="audio", message=message, severity="warning"))

    notify("detecting slide candidates")
    candidates, scene_warnings = _scenes_stage(
        video_path, output_dir, cfg, source, state, resume=resume, skip=skip_slides
    )
    for message in scene_warnings:
        quality.append(QualityIssue(code="scenes", message=message, severity="warning"))
    stats["raw_candidates"] = len(candidates)

    slides: list[dict] = []
    if candidates:
        notify(f"deduplicating {len(candidates)} candidate frames")
        slides, dedup_warnings = _dedup_stage(
            output_dir, cfg, source, candidates, state, resume=resume
        )
        for message in dedup_warnings:
            quality.append(QualityIssue(code="dedup", message=message, severity="warning"))
        notify(f"filtering blank frames from {len(slides)} unique slides")
        slides, filter_warnings = _filter_stage(
            output_dir, cfg, source, slides, state, resume=resume
        )
        for message in filter_warnings:
            quality.append(QualityIssue(code="filter", message=message, severity="warning"))
        filter_report_path = output_dir / "slides" / "filter_report.json"
        if filter_report_path.is_file():
            stats["filtered_slides"] = int(_load_json(filter_report_path).get("removed", 0))
        notify(f"extracting full-resolution frames for {len(slides)} slides")
        slides, frame_warnings = _representative_stage(
            output_dir, video_path, source, slides, state, resume=resume
        )
        for message in frame_warnings:
            quality.append(QualityIssue(code="frames", message=message, severity="warning"))

    stats["unique_slides"] = len(slides)

    if not slides:
        quality.append(
            QualityIssue(
                code="slides",
                message="no slides extracted; transcript-only learning is still possible",
                severity="warning",
            )
        )
    elif len(slides) > 800:
        quality.append(
            QualityIssue(
                code="slides_many",
                message=(
                    f"{len(slides)} unique slides detected; this may be camera video "
                    "rather than slides. Review before building knowledge."
                ),
                severity="warning",
            )
        )
    if source.duration_ms <= 0:
        quality.append(
            QualityIssue(code="duration", message="source duration is zero", severity="error")
        )

    manifest_path = output_dir / "manifest.json"
    fingerprint = stage_fingerprint(
        source=source,
        stage_config={"manifest": 2},
        extra={
            "slides": stable_hash(
                slides
            ),
            "audio": stable_hash(audio_info.model_dump()) if audio_info else None,
            "quality": stable_hash([issue.model_dump() for issue in quality]),
            "config": stable_hash(cfg.model_dump()),
        },
    )
    if resume and checkpoint.is_complete(output_dir, state, "manifest", fingerprint):
        return manifest.load(output_dir)

    checkpoint.begin(output_dir, state, "manifest", fingerprint)
    evidence = manifest.build(
        output_dir,
        source,
        audio_info,
        slides,
        stats=stats,
        quality=quality,
        config=cfg.model_dump(),
    )
    checkpoint.complete(
        output_dir, state, "manifest", fingerprint, [manifest_path]
    )
    return evidence
