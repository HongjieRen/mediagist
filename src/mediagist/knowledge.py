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
from typing import Callable, Literal

from . import checkpoint, manifest, revisions
from . import enrich as enrich_mod
from .config import BUILTIN_OCR_IGNORE_LINES, normalize_ocr_line
from .fingerprint import file_hash, stable_hash, stage_fingerprint
from .models import (
    Chapter,
    EvidenceManifest,
    EvidenceRef,
    KnowledgePackage,
    KnowledgeUnit,
    Overview,
    QualityIssue,
    Relation,
    SlideInfo,
    Transcript,
    TranscriptSegment,
    Visual,
)
from .i18n import material_language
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
    project_root: Path, evidence: EvidenceManifest
) -> tuple[dict[str, dict], list[QualityIssue]]:
    index_path = project_root / "ocr" / "index.json"
    if not index_path.is_file():
        return {}, []
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("source_hash") != evidence.source.content_hash:
        return {}, [
            QualityIssue(
                code="ocr_source_mismatch",
                message="OCR results belong to another source; rerun `mediagist ocr`",
                severity="warning",
            )
        ]
    output: dict[str, dict] = {}
    quality = [QualityIssue.model_validate(item) for item in index.get("warnings", [])]
    slides = {slide.slide_id: slide for slide in evidence.slides}
    for slide_id, relative in index.get("slides", {}).items():
        path = project_root / relative
        slide = slides.get(slide_id)
        if not path.is_file() or slide is None:
            quality.append(QualityIssue(
                code="ocr_artifact_missing", ref=slide_id,
                message=f"OCR page or slide missing for {slide_id}; rerun `mediagist ocr`",
            ))
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        image = project_root / slide.file
        if (
            payload.get("source_hash") != evidence.source.content_hash
            or payload.get("slide_id") != slide_id
            or payload.get("file") != slide.file
            or not image.is_file()
            or payload.get("image_hash") != file_hash(image)
        ):
            quality.append(QualityIssue(
                code="ocr_image_mismatch", ref=slide_id,
                message=f"OCR image identity changed for {slide_id}; rerun `mediagist ocr`",
                severity="warning",
            ))
            continue
        output[slide_id] = payload
    return output, quality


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


_NON_TITLE = frozenset(BUILTIN_OCR_IGNORE_LINES)


def _title_candidate(text: str, limit: int = 40, ignore: frozenset[str] = _NON_TITLE) -> str:
    """Pick a plausible heading from OCR lines, rejecting station logos/labels."""
    for line in text.splitlines():
        cleaned = " ".join(line.split())
        if len(cleaned) < 4:
            continue
        if normalize_ocr_line(cleaned) in ignore:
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


def slide_timeline(evidence: EvidenceManifest) -> list[SlideInfo]:
    """Expand all appearances, retaining changes and returns but not repeat samples."""
    events: dict[int, SlideInfo] = {}
    for slide in evidence.slides:
        if slide.status == "filtered":
            continue
        for ts in {slide.ts_ms, *(occ.ts_ms for occ in slide.occurrences)}:
            if evidence.duration_ms <= 0 or ts > evidence.duration_ms + 1000:
                continue
            ts = min(ts, evidence.duration_ms - 1)
            if ts in events and events[ts].slide_id != slide.slide_id:
                raise KnowledgeError(f"conflicting slide appearances at {ts} ms")
            events[ts] = slide.model_copy(update={"ts_ms": ts})
    timeline: list[SlideInfo] = []
    for ts in sorted(events):
        slide = events[ts]
        if not timeline or timeline[-1].slide_id != slide.slide_id:
            timeline.append(slide)
    return timeline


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


def material_language_of(transcript: Transcript | None, ocr: dict[str, dict]) -> str:
    """"zh" or "en" for generated labels: the speech, else the slide text."""
    if transcript is not None:
        return material_language(transcript.language, transcript.text)
    return material_language(None, "\n".join(str(page.get("text", "")) for page in ocr.values()))


def _frame_title(lang: str, ms: int) -> str:
    """Fallback title for a slide without a usable OCR title."""
    return f"{'Frame' if lang == 'en' else '画面'} {ms_to_hms(ms)}"


def _build_with_transcript(
    evidence: EvidenceManifest,
    transcript: Transcript,
    ocr: dict[str, dict],
    *,
    use_ocr_titles: bool,
    ignore: frozenset[str] = _NON_TITLE,
    lang: str = "zh",
) -> tuple[list[Chapter], list[KnowledgeUnit], list[Relation], list[QualityIssue]]:
    chapters: list[Chapter] = []
    units: list[KnowledgeUnit] = []
    relations: list[Relation] = []
    quality: list[QualityIssue] = []
    segments = sorted(transcript.segments, key=lambda item: item.start_ms)
    grouped = _split_chapters(segments)

    slide_by_ts = slide_timeline(evidence)

    for chapter_index, chapter_segments in enumerate(grouped, start=1):
        chapter_id = f"chapter_{chapter_index:04d}"
        chapter_start = chapter_segments[0].start_ms
        chapter_end = max(segment.end_ms for segment in chapter_segments)
        chapter_title = f"{ms_to_hms(chapter_start)}–{ms_to_hms(chapter_end)}"
        title_origin: Literal["time_range", "slide_ocr"] = "time_range"

        active = next((slide for slide in reversed(slide_by_ts) if slide.ts_ms <= chapter_start), None)
        chapter_unit_ids: list[str] = []

        boundaries: list[tuple[int, SlideInfo | None]] = [(chapter_start, active)]
        boundaries.extend(
            (slide.ts_ms, slide) for slide in slide_by_ts
            if chapter_start < slide.ts_ms < chapter_end
        )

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
                ocr_title = _title_candidate(ocr_text, ignore=ignore) if use_ocr_titles else ""
                title = ocr_title or _frame_title(lang, block_start)
                if title_origin == "time_range" and ocr_title:
                    chapter_title = ocr_title
                    title_origin = "slide_ocr"
                references = [
                    EvidenceRef(
                        kind="slide",
                        ref_id=slide.slide_id,
                        start_ms=block_start,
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


def _attach_units_to_chapters(
    chapters: list[Chapter],
    units: list[KnowledgeUnit],
    quality: list[QualityIssue],
) -> tuple[list[Chapter], list[Relation]]:
    """Attach quote-verified model units to skeleton chapters by evidence time."""
    for chapter in chapters:
        chapter.unit_ids = []
    for unit in units:
        starts = [
            ref.start_ms
            for ref in unit.evidence
            if ref.quote and ref.start_ms is not None
        ]
        point = min(starts) if starts else chapters[0].start_ms
        target = next(
            (item for item in chapters if item.start_ms <= point < item.end_ms),
            None,
        )
        if target is None:
            target = min(
                chapters,
                key=lambda item: min(
                    abs(point - item.start_ms), abs(point - item.end_ms)
                ),
            )
        unit.chapter_id = target.id
        target.unit_ids.append(unit.id)
    kept = [chapter for chapter in chapters if chapter.unit_ids]
    for chapter in chapters:
        if chapter.unit_ids:
            continue
        quality.append(
            QualityIssue(
                code="chapter_without_units",
                message=(
                    f"骨架章节 {chapter.title!r}（{ms_to_hms(chapter.start_ms)}）"
                    "没有通过引文核验的模型知识点，未纳入正文"
                ),
                severity="info",
            )
        )
    relations = [
        Relation(
            id=f"rel_{index:05d}",
            source_id=unit.id,
            target_id=unit.chapter_id,
            type="part_of",
            origin="structure",
            note="章节归类，不代表语义依赖",
        )
        for index, unit in enumerate(units, start=1)
    ]
    return kept, relations


def _overview_from_units(
    chapters: list[Chapter],
    units: list[KnowledgeUnit],
) -> Overview | None:
    """Excerpt effective, supported units and retain their actual evidence."""
    if not chapters:
        return None
    titles = [chapter.title for chapter in chapters]
    if len(titles) == 1:
        thesis = titles[0]
    else:
        thesis = "分段主题（按原片顺序）：\n" + "\n".join(
            f"{index}. {title}" for index, title in enumerate(titles, start=1)
        )
    ordered = sorted(units, key=lambda unit: min(
        (ref.start_ms for ref in unit.evidence if ref.quote and ref.start_ms is not None),
        default=0,
    ))
    supported = [unit for unit in ordered if unit.status == "supported"]
    takeaways = supported[:12]
    questions = [unit for unit in supported if unit.type == "question"][:8]
    # With only uncertain units, retain navigation, not certain conclusions.
    excerpted = [*takeaways, *questions] or ordered
    evidence: list[EvidenceRef] = []
    seen: set[tuple] = set()
    for unit in excerpted:
        # Nearby thumbnails are useful context, not the excerpt's quoted source.
        for ref in (r for r in unit.evidence if r.quote):
            key = (ref.kind, ref.ref_id, ref.start_ms, ref.end_ms, ref.quote, ref.note)
            if key not in seen:
                evidence.append(ref)
                seen.add(key)
    starts = [ref.start_ms for ref in evidence if ref.start_ms is not None]
    ends = [ref.end_ms for ref in evidence if ref.end_ms is not None]
    limits = [
        f"总览依据 {ms_to_hms(min(starts))}–{ms_to_hms(max(ends))} 的内容整理，仍需抽查原片确认",
        "总览摘录有效知识点，保留逐字引文核验结果与人工修订；模型整理不等于事实核验",
    ]
    pending = len(ordered) - len(supported)
    if pending:
        limits.append(
            f"{pending} 条知识点仍待核对或缺少支持，未列入主要结论；歧义与原文请在正文核对"
        )
    return Overview(
        thesis=thesis,
        key_questions=[unit.summary for unit in questions],
        takeaways=[unit.summary for unit in takeaways],
        limits=limits,
        evidence=evidence,
    )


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
    ignore: frozenset[str] = _NON_TITLE,
    lang: str = "zh",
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
    slides = slide_timeline(evidence)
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
        first_title = _title_candidate(first_ocr, ignore=ignore) if use_ocr_titles else ""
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
                _title_candidate(ocr_text, ignore=ignore) if use_ocr_titles else ""
            ) or _frame_title(lang, slide.ts_ms)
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


def input_fingerprint(
    evidence: EvidenceManifest,
    transcript: Transcript | None,
    ocr: dict[str, dict],
    ocr_quality: list[QualityIssue],
    revision_hash: str = "",
    generator: dict | None = None,
) -> str:
    return stage_fingerprint(
        source=evidence.source,
        stage_config={"knowledge": "skeleton-v4", "generator": generator or {}},
        extra={
            "transcript": stable_hash(
                [segment.model_dump(mode="json") for segment in transcript.segments]
            )
            if transcript
            else None,
            "ocr": stable_hash(ocr),
            "ocr_quality": [issue.model_dump(mode="json") for issue in ocr_quality],
            "slides": [slide.model_dump(mode="json") for slide in evidence.slides],
            "profile": evidence.config.get("profile", "slides"),
            "revisions": revision_hash,
        },
    )


def validate_current(
    project_root: Path, package: KnowledgePackage,
    evidence: EvidenceManifest, transcript: Transcript | None,
) -> None:
    """Publishing must check both references and freshness, not just object IDs."""
    validate(package, evidence, transcript)
    ocr, quality = _load_ocr(project_root, evidence)
    store = revisions.load(project_root, evidence.source.content_hash)
    effective = transcript
    if transcript is not None:
        effective, _ = revisions.apply_transcript(transcript, store)
    state = checkpoint.load(project_root)
    record = state.stages.get("knowledge") if state else None
    expected = input_fingerprint(
        evidence, effective, ocr, quality,
        revisions.hash_of(store), package.generator,
    )
    if (
        state is None or record is None or record.status != "complete"
        or record.fingerprint != expected
        or not checkpoint.is_complete(project_root, state, "knowledge", expected)
    ):
        raise KnowledgeError("knowledge is out of date; run `mediagist knowledge` before export")


def build(
    project_root: Path,
    *,
    force: bool = False,
    provider: enrich_mod.EnrichmentProvider | None = None,
    cfg=None,
    cancelled: Callable[[], bool] | None = None,
) -> KnowledgePackage:
    from .config import Config

    cfg = cfg or Config.load()
    enrich_mod.check_cancelled(cancelled)
    evidence = manifest.load(project_root)
    raw_transcript = load_transcript(project_root)
    if (
        raw_transcript is not None
        and raw_transcript.source_hash != evidence.source.content_hash
    ):
        raise KnowledgeError(
            "transcript belongs to a different source; rerun `mediagist transcribe`"
        )
    store = revisions.load(project_root, evidence.source.content_hash)
    transcript = raw_transcript
    revision_issues: list[QualityIssue] = []
    if raw_transcript is not None:
        transcript, revision_issues = revisions.apply_transcript(raw_transcript, store)
    ocr, ocr_quality = _load_ocr(project_root, evidence)
    state = checkpoint.load(project_root)
    if state is None:
        raise KnowledgeError("run state missing; run `mediagist process` first")

    generator = {
        "mode": "enriched" if provider is not None else "skeleton",
        "provider": getattr(provider, "name", "") if provider is not None else "",
        "model": getattr(provider, "model", "") if provider is not None else "",
        "prompt": enrich_mod.PROMPT_VERSION if provider is not None else "skeleton-v4",
    }
    ignore = cfg.ocr.ignored_lines()
    lang = material_language_of(transcript, ocr)
    if lang == "en":  # English fallback titles; Chinese projects keep their fingerprint
        generator["labels"] = "en"
    if cfg.ocr.ignore_lines:  # only custom lists change the fingerprint
        generator["ocr_ignore_lines"] = ", ".join(sorted(ignore - _NON_TITLE))
    if provider is not None:
        generator["matcher"] = enrich_mod.QUOTE_MATCHER
        generator["input_mode"] = cfg.enrich.input_mode
        generator["settings"] = stable_hash({
            "config": cfg.enrich.model_dump(),
            "base_url": getattr(provider, "base_url", ""),
            "capabilities": vars(provider.capabilities),
        })
    fingerprint = input_fingerprint(
        evidence, transcript, ocr, ocr_quality, revisions.hash_of(store), generator
    )
    knowledge_path = project_root / "knowledge" / "knowledge.json"
    if (
        not force
        and checkpoint.is_complete(project_root, state, "knowledge", fingerprint)
        and knowledge_path.is_file()
    ):
        cached = KnowledgePackage.model_validate_json(
            knowledge_path.read_text(encoding="utf-8")
        )
        validate(cached, evidence, transcript)
        return cached

    previous = load(project_root) if knowledge_path.is_file() else None
    if previous is not None:
        record = state.stages.get("knowledge")
        unchanged = record is not None and any(
            output.path == "knowledge/knowledge.json" and output.content_hash == file_hash(knowledge_path)
            for output in record.outputs
        )
        # A deleted revision is not a hand edit: the last generated file is still
        # byte-for-byte intact. Reuse the existing artifact hash, no second store.
        lost = [] if unchanged else [
            unit.id for unit in previous.units if unit.user_edited or unit.origin == "user"
        ] + [chapter.id for chapter in previous.chapters if chapter.title_origin == "user"]
        if lost and not force:
            raise KnowledgeError(
                "knowledge contains manual edits that are not stored as revisions "
                f"({', '.join(lost[:5])}); save them as revisions, or use --force "
                "to back up and replace them."
            )
        if force or previous.mode == "enriched":
            # Semantic notes cost a model call to make again: keep a copy whenever
            # they are replaced, including by an evidence-only rebuild.
            checkpoint.backup(project_root, knowledge_path, "knowledge")

        # Older packages lack generated_title; existing revision originals provide it.
        original_titles = {
            (edit.target.kind, edit.target.key): edit.original_value
            for edit in store.revisions if edit.target.field == "title"
        }
        for unit in previous.units:
            if unit.generated_title is None:
                unit.generated_title = original_titles.get(("unit", revisions.unit_identity(previous.source_hash, unit)), unit.title)
        for chapter in previous.chapters:
            if chapter.generated_title is None:
                chapter.generated_title = original_titles.get(("chapter", revisions.chapter_identity(previous.source_hash, chapter)), chapter.title)

    checkpoint.begin(project_root, state, "knowledge", fingerprint)
    try:
        use_ocr_titles = str(evidence.config.get("profile", "slides")) != "talk"
        quality: list[QualityIssue] = [*revision_issues]
        overview = None
        visuals: list[Visual] = []
        coverage: dict[str, int] = {}
        usage: dict[str, int] = {}
        if provider is not None:
            if transcript is None or not transcript.segments:
                raise KnowledgeError("semantic enrichment needs a transcript")
            result = enrich_mod.enrich(
                evidence,
                transcript,
                ocr,
                provider,
                cfg,
                root=project_root,
                timeline=slide_timeline(evidence),
                cancelled=cancelled,
            )
            units = result.units
            coverage = result.coverage
            usage = result.usage
            images_sent = usage.get("images_sent", 0)
            mode_note = (
                f"图文多模态，发送了 {images_sent} 张关键帧"
                if images_sent > 0
                else "纯文本：转写+OCR"
            )
            quality.extend(result.quality)
            quality.append(
                QualityIssue(
                    code="enrichment_model",
                    message=(
                        f"知识点归纳由模型整理（{generator['model']} · {mode_note}），"
                        "每条均可展开原文或原图核对；模型归纳不等于事实核验"
                    ),
                    severity="info",
                )
            )
            if coverage.get("blocks_used", 0) < coverage.get("blocks_total", 0):
                quality.append(
                    QualityIssue(
                        code="enrichment_partial",
                        message=(
                            f"正文仅引用了 {coverage.get('blocks_used', 0)}/"
                            f"{coverage.get('blocks_total', 0)} 个证据块，"
                            "未引用部分不在正文中；引用覆盖不等于重点完整率"
                        ),
                        severity="warning",
                    )
                )
            # Chapters come from the deterministic evidence skeleton; the model
            # only supplies quote-verified knowledge points, attached by time.
            skeleton_chapters, _sk_units, _sk_relations, _sk_quality = _build_with_transcript(
                evidence, transcript, ocr, use_ocr_titles=use_ocr_titles, ignore=ignore, lang=lang
            )
            chapters, relations = _attach_units_to_chapters(
                skeleton_chapters, units, quality
            )
        elif transcript and transcript.segments:
            chapters, units, relations, structural = _build_with_transcript(
                evidence, transcript, ocr, use_ocr_titles=use_ocr_titles, ignore=ignore, lang=lang
            )
            quality.extend(structural)
        else:
            chapters, units, relations, structural = _build_without_transcript(
                evidence, ocr, use_ocr_titles=use_ocr_titles, ignore=ignore, lang=lang
            )
            quality.extend(structural)
        quality = [*ocr_quality, *quality]

        if provider is None:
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
        units, chapters = revisions.carry_identities(
            evidence.source.content_hash,
            units,
            chapters,
            previous.units if previous is not None and previous.source_hash == evidence.source.content_hash else [],
            previous.chapters if previous is not None and previous.source_hash == evidence.source.content_hash else [],
        )
        package = KnowledgePackage(
            source_hash=evidence.source.content_hash,
            mode="enriched" if provider is not None else "skeleton",
            overview=overview,
            chapters=chapters,
            units=units,
            relations=relations,
            visuals=visuals,
            coverage=coverage,
            usage=usage,
            quality=quality,
            generator=generator,
        )
        package, overlay_issues = revisions.apply_package(package, store)
        package.quality = [*package.quality, *overlay_issues]
        if provider is not None:
            package.overview = _overview_from_units(package.chapters, package.units)
        validate(package, evidence, transcript)
        enrich_mod.check_cancelled(cancelled)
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
        warnings=[issue.message for issue in package.quality],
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
    segments = {segment.id: segment for segment in transcript.segments} if transcript else {}
    slides = {slide.slide_id: slide for slide in evidence.slides}
    unit_ids = {unit.id for unit in package.units}
    chapter_ids = {chapter.id for chapter in package.chapters}
    if package.source_hash != evidence.source.content_hash:
        errors.append("knowledge belongs to a different source")
    if transcript and transcript.source_hash != evidence.source.content_hash:
        errors.append("transcript belongs to a different source")
    timeline = slide_timeline(evidence)
    display_ranges: dict[str, list[tuple[int, int]]] = {}
    for index, slide in enumerate(timeline):
        end = timeline[index + 1].ts_ms if index + 1 < len(timeline) else duration
        display_ranges.setdefault(slide.slide_id, []).append((slide.ts_ms, end))

    def check_ref(owner: str, ref: EvidenceRef) -> None:
        start, end = ref.start_ms, ref.end_ms
        if start is None or end is None or not 0 <= start < end <= duration:
            errors.append(f"{owner} has missing or invalid evidence time range: {ref.ref_id}")
            return
        if ref.kind == "transcript":
            segment = segments.get(ref.ref_id)
            if segment is None:
                errors.append(f"{owner} references missing transcript {ref.ref_id}")
            elif not segment.start_ms <= start < end <= segment.end_ms:
                errors.append(f"{owner} range does not match transcript {ref.ref_id}")
        elif ref.kind == "slide":
            if ref.ref_id not in slides:
                errors.append(f"{owner} references missing slide {ref.ref_id}")
            elif not any(a <= start < end <= b for a, b in display_ranges.get(ref.ref_id, [])):
                errors.append(f"{owner} range does not match slide appearance {ref.ref_id}")
        elif ref.kind == "source_span":
            if ref.ref_id != evidence.source.content_hash:
                errors.append(f"{owner} source_span references a different source")
        else:
            errors.append(f"{owner} references unresolved user note {ref.ref_id}")

    unit_keys = [unit.key for unit in package.units if unit.key]
    if len(unit_keys) != len(set(unit_keys)):
        errors.append("duplicate unit identity keys")
    chapter_keys = [chapter.key for chapter in package.chapters if chapter.key]
    if len(chapter_keys) != len(set(chapter_keys)):
        errors.append("duplicate chapter identity keys")

    membership: dict[str, str] = {}
    for chapter in package.chapters:
        if not 0 <= chapter.start_ms < chapter.end_ms <= duration:
            errors.append(f"{chapter.id} has invalid chapter range")
        for unit_id in chapter.unit_ids:
            if unit_id not in unit_ids:
                errors.append(f"{chapter.id} references missing unit {unit_id}")
            if unit_id in membership:
                errors.append(f"{unit_id} belongs to multiple chapter entries")
            membership[unit_id] = chapter.id

    for unit in package.units:
        if unit.chapter_id not in chapter_ids:
            errors.append(f"{unit.id} references missing chapter {unit.chapter_id}")
        if membership.get(unit.id) != unit.chapter_id:
            errors.append(f"{unit.id} chapter membership is inconsistent")
        if not unit.evidence:
            errors.append(f"{unit.id} has no evidence")
        for ref in unit.evidence:
            check_ref(unit.id, ref)

    if package.overview is not None:
        if not package.overview.thesis.strip():
            errors.append("overview thesis is empty")
        if not package.overview.evidence:
            errors.append("overview has no evidence")
        for ref in package.overview.evidence:
            check_ref("overview", ref)
    elif package.mode == "enriched":
        errors.append("enriched material is missing its overview")

    for visual in package.visuals:
        if visual.chapter_id not in chapter_ids:
            errors.append(f"{visual.id} references missing chapter {visual.chapter_id}")
        for ref in visual.evidence:
            check_ref(visual.id, ref)

    for relation in package.relations:
        if relation.source_id not in unit_ids and relation.source_id not in chapter_ids:
            errors.append(f"{relation.id} has missing source {relation.source_id}")
        if relation.target_id not in unit_ids and relation.target_id not in chapter_ids:
            errors.append(f"{relation.id} has missing target {relation.target_id}")
        for ref in relation.evidence:
            check_ref(relation.id, ref)
        if relation.origin != "structure" and not relation.evidence:
            errors.append(f"{relation.id} has no evidence")

    if errors:
        raise KnowledgeError("knowledge package failed validation: " + "; ".join(errors[:10]))
