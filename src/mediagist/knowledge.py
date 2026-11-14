"""Build a traceable knowledge skeleton from evidence.

This module deliberately does not invent concepts, summaries or causal links.
Without a configured language-model enrichment step it produces complete,
time-aligned *source sections*: every unit covers a concrete span of the video,
quotes what was said, and links to the exact slide and transcript segments.

The schema is ready for a later semantic pass (``mode="enriched"``), but a
skeleton package never pretends to be one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from . import checkpoint, manifest
from .fingerprint import stable_hash, stage_fingerprint
from .models import (
    Chapter,
    EvidenceManifest,
    EvidenceRef,
    KnowledgePackage,
    KnowledgeUnit,
    QualityIssue,
    Relation,
    SlideInfo,
    Transcript,
    TranscriptSegment,
)
from .timeutil import ms_to_hms

MAX_CHAPTER_MS = 6 * 60 * 1000
CHAPTER_GAP_MS = 120 * 1000


class KnowledgeError(RuntimeError):
    pass


def load_transcript(project_root: Path) -> Transcript | None:
    path = project_root / "transcript" / "transcript.json"
    if not path.is_file():
        return None
    return Transcript.model_validate_json(path.read_text(encoding="utf-8"))


def _load_ocr(
    project_root: Path, expected_source_hash: str
) -> tuple[dict[str, dict], list[QualityIssue]]:
    index_path = project_root / "ocr" / "index.json"
    if not index_path.is_file():
        return {}, []
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("source_hash") != expected_source_hash:
        return {}, [
            QualityIssue(
                code="ocr_source_mismatch",
                message="OCR results belong to another source; rerun `mediagist ocr`",
                severity="warning",
            )
        ]
    output: dict[str, dict] = {}
    for slide_id, relative in index.get("slides", {}).items():
        path = project_root / relative
        if path.is_file():
            output[slide_id] = json.loads(path.read_text(encoding="utf-8"))
    return output, []


def _split_chapters(segments: list[TranscriptSegment]) -> list[list[TranscriptSegment]]:
    if not segments:
        return []
    chapters: list[list[TranscriptSegment]] = [[segments[0]]]
    for segment in segments[1:]:
        current = chapters[-1]
        gap = segment.start_ms - current[-1].end_ms
        duration = segment.end_ms - current[0].start_ms
        if gap >= CHAPTER_GAP_MS or duration >= MAX_CHAPTER_MS:
            chapters.append([segment])
        else:
            current.append(segment)
    return chapters


_NON_TITLE = {
    "cmg",
    "cctv",
    "cctv1",
    "央视",
    "央视频",
    "中央广播电视总台",
    "中央广电",
    "赢在ai",
    "赢在ai+",
    "赢在a+",
    "大优须",
}


def _title_candidate(text: str, limit: int = 40) -> str:
    """Pick a plausible heading from OCR lines, rejecting station logos/labels."""
    for line in text.splitlines():
        cleaned = " ".join(line.split())
        if len(cleaned) < 4:
            continue
        normalized = cleaned.lower().replace(" ", "")
        if normalized in _NON_TITLE:
            continue
        if len(set(cleaned)) <= 2:
            continue
        return cleaned[:limit]
    return ""


def _quote(text: str, limit: int = 180) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + "…"


def _safe_range(start_ms: int, end_ms: int, duration_ms: int) -> tuple[int, int]:
    """Clamp a display/evidence range to the source, never returning an inverted range."""
    upper = max(1, duration_ms)
    start = min(max(0, start_ms), upper - 1)
    end = min(max(start + 1, end_ms), upper)
    if end <= start:
        end = min(upper, start + 1)
    return start, end


def _segments_within(
    segments: list[TranscriptSegment], start_ms: int, end_ms: int
) -> list[TranscriptSegment]:
    return [
        segment
        for segment in segments
        if segment.end_ms > start_ms and segment.start_ms < end_ms
    ]


def _transcript_refs(segments: list[TranscriptSegment]) -> list[EvidenceRef]:
    return [
        EvidenceRef(
            kind="transcript",
            ref_id=segment.id,
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
        )
        for segment in segments
    ]


def _build_with_transcript(
    evidence: EvidenceManifest,
    transcript: Transcript,
    ocr: dict[str, dict],
    *,
    use_ocr_titles: bool,
) -> tuple[list[Chapter], list[KnowledgeUnit], list[Relation], list[QualityIssue]]:
    chapters: list[Chapter] = []
    units: list[KnowledgeUnit] = []
    relations: list[Relation] = []
    quality: list[QualityIssue] = []
    segments = sorted(transcript.segments, key=lambda item: item.start_ms)
    grouped = _split_chapters(segments)

    slide_by_ts = sorted(evidence.slides, key=lambda slide: slide.ts_ms)

    for chapter_index, chapter_segments in enumerate(grouped, start=1):
        chapter_id = f"chapter_{chapter_index:04d}"
        chapter_start = chapter_segments[0].start_ms
        chapter_end = chapter_segments[-1].end_ms
        chapter_title = f"{ms_to_hms(chapter_start)}–{ms_to_hms(chapter_end)}"
        title_origin: Literal["time_range", "slide_ocr"] = "time_range"

        slides_in_chapter = [
            slide
            for slide in slide_by_ts
            if chapter_start <= slide.ts_ms < chapter_end
        ]
        chapter_unit_ids: list[str] = []

        boundaries: list[tuple[int, object | None]] = [(chapter_start, None)]
        for candidate_slide in slides_in_chapter:
            if candidate_slide.ts_ms > chapter_start + 500:
                boundaries.append((candidate_slide.ts_ms, candidate_slide))
            else:
                boundaries[0] = (chapter_start, candidate_slide)
        boundaries.sort(key=lambda item: item[0])

        for block_index, (block_start, boundary_slide) in enumerate(boundaries):
            block_end = (
                boundaries[block_index + 1][0]
                if block_index + 1 < len(boundaries)
                else chapter_end
            )
            if block_end <= block_start:
                continue
            block_segments = _segments_within(chapter_segments, block_start, block_end)
            text = "".join(segment.text for segment in block_segments).strip()
            unit_id = f"unit_{len(units) + 1:05d}"
            if isinstance(boundary_slide, SlideInfo):
                slide = boundary_slide
                slide_ocr = ocr.get(slide.slide_id, {})
                ocr_text = str(slide_ocr.get("text", "")).strip()
                ocr_title = _title_candidate(ocr_text) if use_ocr_titles else ""
                title = ocr_title or f"画面 {ms_to_hms(slide.ts_ms)}"
                if title_origin == "time_range" and ocr_title:
                    chapter_title = ocr_title
                    title_origin = "slide_ocr"
                references = [
                    EvidenceRef(
                        kind="slide",
                        ref_id=slide.slide_id,
                        start_ms=slide.ts_ms,
                        end_ms=block_end,
                    )
                ] + _transcript_refs(block_segments)
                summary = _quote(text) if text else _quote(ocr_text)
                detail_parts = []
                if text:
                    detail_parts.append(f"【演讲原文】\n{text}")
                if ocr_text:
                    detail_parts.append(f"【画面文字】\n{ocr_text}")
                unit = KnowledgeUnit(
                    id=unit_id,
                    chapter_id=chapter_id,
                    type="source_section",
                    title=title,
                    summary=summary or "（该时段没有可识别文字）",
                    detail="\n\n".join(detail_parts) or None,
                    evidence=references,
                    origin="source",
                    status="supported" if references else "uncertain",
                )
                if not text:
                    quality.append(
                        QualityIssue(
                            code="unit_without_transcript",
                            message=f"{unit_id} covers a slide span with no transcript",
                            severity="info",
                            ref=unit_id,
                        )
                    )
            else:
                references = _transcript_refs(block_segments)
                unit = KnowledgeUnit(
                    id=unit_id,
                    chapter_id=chapter_id,
                    type="source_section",
                    title=f"讲解 {ms_to_hms(block_start)}",
                    summary=_quote(text) or "（该时段没有可识别语音）",
                    detail=f"【演讲原文】\n{text}" if text else None,
                    evidence=references,
                    origin="source",
                    status="supported" if references else "uncertain",
                )
            units.append(unit)
            chapter_unit_ids.append(unit_id)
            relations.append(
                Relation(
                    id=f"rel_{len(relations) + 1:05d}",
                    source_id=unit_id,
                    target_id=chapter_id,
                    type="part_of",
                    origin="structure",
                    note="按时间顺序归类，不代表语义依赖",
                )
            )

        chapters.append(
            Chapter(
                id=chapter_id,
                title=chapter_title,
                start_ms=chapter_start,
                end_ms=chapter_end,
                unit_ids=chapter_unit_ids,
                title_origin=title_origin,
            )
        )

    return chapters, units, relations, quality


def _group_slides(slides: list[SlideInfo]) -> list[list[SlideInfo]]:
    groups: list[list[SlideInfo]] = []
    current: list[SlideInfo] = []
    for slide in slides:
        if not current:
            current = [slide]
            continue
        gap = slide.ts_ms - current[-1].ts_ms
        span = slide.ts_ms - current[0].ts_ms
        if gap >= CHAPTER_GAP_MS or span >= MAX_CHAPTER_MS:
            groups.append(current)
            current = [slide]
        else:
            current.append(slide)
    if current:
        groups.append(current)
    return groups


def _build_without_transcript(
    evidence: EvidenceManifest,
    ocr: dict[str, dict],
    *,
    use_ocr_titles: bool,
) -> tuple[list[Chapter], list[KnowledgeUnit], list[Relation], list[QualityIssue]]:
    quality = [
        QualityIssue(
            code="transcript_missing",
            message="没有转写；当前只按画面建立索引，不能替代语音内容",
            severity="warning",
        )
    ]
    chapters: list[Chapter] = []
    units: list[KnowledgeUnit] = []
    relations: list[Relation] = []
    slides = sorted(evidence.slides, key=lambda item: item.ts_ms)
    groups = _group_slides(slides)

    for chapter_index, group in enumerate(groups, start=1):
        chapter_id = f"chapter_{chapter_index:04d}"
        chapter_start_raw = group[0].ts_ms
        chapter_end_raw = (
            groups[chapter_index][0].ts_ms
            if chapter_index < len(groups)
            else evidence.duration_ms
        )
        chapter_start, chapter_end = _safe_range(
            chapter_start_raw, chapter_end_raw, evidence.duration_ms
        )

        first_ocr = str(ocr.get(group[0].slide_id, {}).get("text", "")).strip()
        first_title = _title_candidate(first_ocr) if use_ocr_titles else ""
        chapter_title = first_title or (
            f"{ms_to_hms(chapter_start)}–{ms_to_hms(chapter_end)}"
        )
        chapter_unit_ids: list[str] = []

        for slide_index, slide in enumerate(group):
            unit_id = f"unit_{len(units) + 1:05d}"
            unit_end_raw = (
                group[slide_index + 1].ts_ms
                if slide_index + 1 < len(group)
                else chapter_end
            )
            unit_start, unit_end = _safe_range(
                slide.ts_ms, unit_end_raw, evidence.duration_ms
            )
            ocr_payload = ocr.get(slide.slide_id, {})
            ocr_text = str(ocr_payload.get("text", "")).strip()
            title = (
                _title_candidate(ocr_text) if use_ocr_titles else ""
            ) or f"画面 {ms_to_hms(slide.ts_ms)}"
            unit = KnowledgeUnit(
                id=unit_id,
                chapter_id=chapter_id,
                type="source_section",
                title=title,
                summary=_quote(ocr_text) or "（没有识别到文字）",
                detail=f"【画面文字】\n{ocr_text}" if ocr_text else None,
                evidence=[
                    EvidenceRef(
                        kind="slide",
                        ref_id=slide.slide_id,
                        start_ms=unit_start,
                        end_ms=unit_end,
                    )
                ],
                origin="source",
                status="supported" if ocr_text else "uncertain",
            )
            units.append(unit)
            chapter_unit_ids.append(unit_id)
            relations.append(
                Relation(
                    id=f"rel_{len(relations) + 1:05d}",
                    source_id=unit_id,
                    target_id=chapter_id,
                    type="part_of",
                    origin="structure",
                    note="按画面顺序归类，不代表语义依赖",
                )
            )

        chapters.append(
            Chapter(
                id=chapter_id,
                title=chapter_title,
                start_ms=chapter_start,
                end_ms=chapter_end,
                unit_ids=chapter_unit_ids,
                title_origin="slide_ocr" if first_title else "time_range",
            )
        )
    return chapters, units, relations, quality


def build(project_root: Path, *, force: bool = False) -> KnowledgePackage:
    evidence = manifest.load(project_root)
    transcript = load_transcript(project_root)
    if transcript is not None and transcript.source_hash != evidence.source.content_hash:
        raise KnowledgeError(
            "transcript belongs to a different source; rerun `mediagist transcribe`"
        )
    ocr, ocr_quality = _load_ocr(project_root, evidence.source.content_hash)

    state = checkpoint.load(project_root)
    if state is None:
        raise KnowledgeError("run state missing; run `mediagist process` first")
    fingerprint = stage_fingerprint(
        source=evidence.source,
        stage_config={"knowledge": "skeleton-v1"},
        extra={
            "transcript": stable_hash(
                [segment.model_dump(mode="json") for segment in transcript.segments]
            )
            if transcript
            else None,
            "ocr": stable_hash(ocr),
        },
    )
    knowledge_path = project_root / "knowledge" / "knowledge.json"
    if (
        not force
        and checkpoint.is_complete(project_root, state, "knowledge", fingerprint)
        and knowledge_path.is_file()
    ):
        return KnowledgePackage.model_validate_json(
            knowledge_path.read_text(encoding="utf-8")
        )

    checkpoint.begin(project_root, state, "knowledge", fingerprint)
    try:
        use_ocr_titles = str(evidence.config.get("profile", "slides")) != "talk"
        if transcript and transcript.segments:
            chapters, units, relations, quality = _build_with_transcript(
                evidence, transcript, ocr, use_ocr_titles=use_ocr_titles
            )
        else:
            chapters, units, relations, quality = _build_without_transcript(
                evidence, ocr, use_ocr_titles=use_ocr_titles
            )
        quality = [*ocr_quality, *quality]

        quality.insert(
            0,
            QualityIssue(
                code="semantic_extraction_not_run",
                message=(
                    "当前为证据整理版：按时间和画面切分，未生成语义摘要、"
                    "概念关系或练习题。原文、时间定位和画面均可核对。"
                ),
                severity="info",
            ),
        )
        package = KnowledgePackage(
            source_hash=evidence.source.content_hash,
            mode="skeleton",
            chapters=chapters,
            units=units,
            relations=relations,
            quality=quality,
        )
        validate(package, evidence, transcript)
        checkpoint.atomic_write_json(
            knowledge_path, package.model_dump(mode="json")
        )
    except Exception as exc:
        checkpoint.fail(project_root, state, "knowledge", fingerprint, str(exc))
        raise

    checkpoint.complete(
        project_root,
        state,
        "knowledge",
        fingerprint,
        [knowledge_path],
        warnings=[issue.message for issue in quality],
    )
    return package


def load(project_root: Path) -> KnowledgePackage:
    path = project_root / "knowledge" / "knowledge.json"
    if not path.is_file():
        raise KnowledgeError(f"knowledge package not found: {path}")
    return KnowledgePackage.model_validate_json(path.read_text(encoding="utf-8"))


def validate(
    package: KnowledgePackage,
    evidence: EvidenceManifest,
    transcript: Transcript | None,
) -> None:
    """Fail closed when a published object points at missing evidence."""
    errors: list[str] = []
    duration = evidence.duration_ms
    segment_ids = {segment.id for segment in transcript.segments} if transcript else set()
    slide_ids = {slide.slide_id for slide in evidence.slides}
    unit_ids = {unit.id for unit in package.units}
    chapter_ids = {chapter.id for chapter in package.chapters}

    for chapter in package.chapters:
        if chapter.end_ms > duration + 1000:
            errors.append(f"{chapter.id} ends beyond source duration")
        for unit_id in chapter.unit_ids:
            if unit_id not in unit_ids:
                errors.append(f"{chapter.id} references missing unit {unit_id}")

    for unit in package.units:
        if unit.chapter_id not in chapter_ids:
            errors.append(f"{unit.id} references missing chapter {unit.chapter_id}")
        if not unit.evidence:
            errors.append(f"{unit.id} has no evidence")
        for ref in unit.evidence:
            if ref.kind == "transcript" and ref.ref_id not in segment_ids:
                errors.append(f"{unit.id} references missing transcript {ref.ref_id}")
            if ref.kind == "slide" and ref.ref_id not in slide_ids:
                errors.append(f"{unit.id} references missing slide {ref.ref_id}")

    for relation in package.relations:
        if relation.source_id not in unit_ids and relation.source_id not in chapter_ids:
            errors.append(f"{relation.id} has missing source {relation.source_id}")
        if relation.target_id not in unit_ids and relation.target_id not in chapter_ids:
            errors.append(f"{relation.id} has missing target {relation.target_id}")

    if errors:
        raise KnowledgeError("knowledge package failed validation: " + "; ".join(errors[:10]))
