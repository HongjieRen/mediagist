"""Deterministic reading view: arrange measured evidence into ``knowledge/reading.json``.

The reading view never invents imagery: every rendered image is a real sampled
frame at its own measured time, the representative full-resolution frame is
usable only at ``slide.ts_ms``, and missing files are omitted (recorded as
fingerprint markers), never substituted with an earlier or other frame.
``knowledge/reading.json`` is a rebuildable derived cache; ``load_current``
only validates and never writes.  No model calls, no wall-clock timestamps.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pydantic import Field

from . import checkpoint, dedup, knowledge, manifest, revisions
from .fingerprint import file_hash, stable_hash
from .models import (
    EvidenceManifest,
    Model,
    QualityIssue,
    SlideInfo,
    Transcript,
    TranscriptSegment,
)

RULES_VERSION = "reading-2"
SCHEMA_VERSION = 1
READING_FILE = Path("knowledge") / "reading.json"

GLOBAL_DIFF_THRESHOLD = 32  # gray-level diff for a pixel to count as changed
TILE_EDGE = 32  # tile edge over the 160x90 signature (last tiles clipped)
# >=1% changed pixels in any tile => changed.  Calibrated on the frozen MIT
# OCW circle annotations: real hand-drawn marks reach 1.3-1.9% of a tile at
# signature scale while verified-unchanged frame pairs measure 0 pixels above
# the gray threshold, so 1% separates them with margin on both sides.
TILE_FRAC_THRESHOLD = 0.01
STABLE_MIN_SAMPLES = 2  # stable primary needs >=2 unchanged samples
STABLE_MIN_SPAN_MS = 800  # unchanged samples must span at least this
PAUSE_BREAK_MS = 3500  # paragraph break on a pause greater than this
PARAGRAPH_MAX_CHARS = 420  # Unicode code points per merged paragraph
OVERLAP_MIN_FRACTION = 0.5  # section must cover >=half the segment

_ROI_RE = re.compile(
    r"^(\d+(?:\.\d+)?)%,(\d+(?:\.\d+)?)%-(\d+(?:\.\d+)?)%,(\d+(?:\.\d+)?)%$"
)


class ReadingError(RuntimeError):
    pass


class ReadingImage(Model):
    slide_id: str
    file: str
    at_ms: int = Field(ge=0)
    ocr_text: str | None = None


class ReadingMember(Model):
    id: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    text: str
    original_text: str | None = None
    revision_note: str | None = None


class ReadingParagraph(Model):
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    segments: list[ReadingMember] = Field(default_factory=list)


class ReadingSection(Model):
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    primary: ReadingImage | None = None
    additional: list[ReadingImage] = Field(default_factory=list)
    paragraphs: list[ReadingParagraph] = Field(default_factory=list)


class ReadingDocument(Model):
    schema_version: int = SCHEMA_VERSION
    input_fingerprint: str
    source_hash: str
    title: str
    author: str | None = None
    origin_url: str | None = None
    duration_ms: int = Field(ge=0)
    transcript_label: str
    sections: list[ReadingSection] = Field(default_factory=list)


def source_label(transcript: Transcript | None) -> str:
    """Unified source label; never inferred from file names."""
    if transcript is None:
        return "还没有转写"
    provider = transcript.provider
    if provider == "subtitle":
        return "本地字幕"
    if provider == "course2md":
        attribution = transcript.request_config.get("attribution")
        if attribution:
            return str(attribution)
        confirmed = transcript.request_config.get("transcript_source")
        if confirmed:
            return f"course2md 原始时间线（{confirmed}）"
        return "course2md 原始时间线"
    if provider in {"auto", "mlx-whisper", "mlx_whisper"}:
        return "语音识别稿（ASR）"
    return f"转写（{provider}）"


@dataclass
class _Sample:
    slide_id: str
    file: str
    at_ms: int


@dataclass
class _Run:
    slide_id: str
    samples: list[_Sample]
    primary: _Sample | None = None
    alternates: list[_Sample] = field(default_factory=list)


@dataclass
class _Section:
    start_ms: int
    end_ms: int
    runs: list[_Run] = field(default_factory=list)

    @property
    def primary_run(self) -> _Run | None:
        for run in self.runs:
            if run.primary is not None:
                return run
        return None


def _parse_roi(raw: object) -> tuple[float, float, float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ReadingError(f"reading roi must be a string, got {type(raw).__name__}")
    match = _ROI_RE.match(raw.strip())
    if match is None:
        raise ReadingError(f"invalid reading roi {raw!r}; expected 'x1%,y1%-x2%,y2%'")
    x1, y1, x2, y2 = (float(group) for group in match.groups())
    if not (0 <= x1 < x2 <= 100 and 0 <= y1 < y2 <= 100):
        raise ReadingError(
            f"invalid reading roi {raw!r}; need 0 <= x1 < x2 <= 100 (same for y)"
        )
    return x1, y1, x2, y2


def _crop(sig: np.ndarray, roi: tuple[float, float, float, float] | None) -> np.ndarray:
    if roi is None:
        return sig
    x1, y1, x2, y2 = roi
    height, width = sig.shape
    xa = min(max(int(round(x1 / 100 * width)), 0), width - 1)
    xb = min(max(int(round(x2 / 100 * width)), xa + 1), width)
    ya = min(max(int(round(y1 / 100 * height)), 0), height - 1)
    yb = min(max(int(round(y2 / 100 * height)), ya + 1), height)
    return sig[ya:yb, xa:xb]


def _has_changed_tile(base: np.ndarray, sample: np.ndarray) -> bool:
    diff = np.abs(base.astype(np.int16) - sample.astype(np.int16)) > GLOBAL_DIFF_THRESHOLD
    height, width = diff.shape
    for y in range(0, height, TILE_EDGE):
        for x in range(0, width, TILE_EDGE):
            if float(diff[y : y + TILE_EDGE, x : x + TILE_EDGE].mean()) >= TILE_FRAC_THRESHOLD:
                return True
    return False


def _expand_candidates(
    root: Path, evidence: EvidenceManifest
) -> tuple[list[_Sample], dict[str, str]]:
    """Time-sorted measured samples plus a path->hash-or-missing report.

    An occurrence contributes its real thumbnail at its ``ts_ms``; the full
    representative ``file`` stands in only at exactly ``slide.ts_ms`` (same
    measured instant), never at any other time.
    """
    candidates: list[_Sample] = []
    images: dict[str, str] = {}
    seen: set[tuple[str, int]] = set()
    for slide in evidence.slides:
        if slide.status == "filtered":
            continue
        by_ts = {occ.ts_ms: occ for occ in slide.occurrences}
        for path in {occ.thumbnail for occ in slide.occurrences} | {slide.file}:
            if path not in images:
                full = root / path
                images[path] = file_hash(full) if full.is_file() else "missing"
        for ts_ms in sorted(set(by_ts) | {slide.ts_ms}):
            key = (slide.slide_id, ts_ms)
            if key in seen:
                continue
            occurrence = by_ts.get(ts_ms)
            chosen: str | None = None
            if occurrence is not None and (root / occurrence.thumbnail).is_file():
                chosen = occurrence.thumbnail
            elif ts_ms == slide.ts_ms and (root / slide.file).is_file():
                chosen = slide.file
            if chosen is None:
                continue
            seen.add(key)
            candidates.append(_Sample(slide.slide_id, chosen, ts_ms))
    candidates.sort(key=lambda item: (item.at_ms, item.slide_id))
    owner: dict[int, str] = {}
    for sample in candidates:
        other = owner.setdefault(sample.at_ms, sample.slide_id)
        if other != sample.slide_id:
            raise ReadingError(
                f"conflicting slides at {sample.at_ms}ms: {other} vs {sample.slide_id}"
            )
    return candidates, images


def _build_runs(
    root: Path,
    candidates: list[_Sample],
    *,
    changed_ratio: float,
    roi: tuple[float, float, float, float] | None,
) -> list[_Run]:
    """Adjacent same-slide samples form one run; A->B->A is three runs."""
    signatures: dict[str, np.ndarray | None] = {}

    def signature(sample: _Sample) -> np.ndarray | None:
        if sample.file not in signatures:
            raw = dedup.pixel_signature(root / sample.file)
            signatures[sample.file] = None if raw is None else _crop(raw, roi)
        return signatures[sample.file]

    usable = [sample for sample in candidates if signature(sample) is not None]
    runs: list[_Run] = []
    for sample in usable:
        if runs and runs[-1].slide_id == sample.slide_id:
            runs[-1].samples.append(sample)
        else:
            runs.append(_Run(slide_id=sample.slide_id, samples=[sample]))
    for run in runs:
        base = signature(run.samples[0])
        assert base is not None  # filtered above
        unchanged = [run.samples[0]]
        for sample in run.samples[1:]:
            current = signature(sample)
            assert current is not None
            ratio = dedup.changed_pixel_ratio(base, current)
            if ratio > changed_ratio or _has_changed_tile(base, current):
                run.alternates.append(sample)
            else:
                unchanged.append(sample)
        if (
            len(unchanged) >= STABLE_MIN_SAMPLES
            and unchanged[-1].at_ms - unchanged[0].at_ms >= STABLE_MIN_SPAN_MS
        ):
            run.primary = run.samples[0]
    return runs


def _build_sections(
    runs: list[_Run], *, duration_ms: int, periodic_ms: int
) -> list[_Section]:
    """One section per run with a stable primary; consecutive runs without one
    collapse into a single text section."""
    sections: list[_Section] = []
    for run in runs:
        if run.primary is not None:
            sections.append(_Section(run.samples[0].at_ms, 0, [run]))
        elif sections and sections[-1].primary_run is None:
            sections[-1].runs.append(run)
        else:
            sections.append(_Section(run.samples[0].at_ms, 0, [run]))
    for index, section in enumerate(sections):
        if index + 1 < len(sections):
            section.end_ms = sections[index + 1].start_ms
        else:
            last = section.runs[-1].samples[-1].at_ms
            section.end_ms = min(duration_ms, last + periodic_ms)
    return sections


def _group_paragraphs(segments: list[TranscriptSegment]) -> list[ReadingParagraph]:
    """Break on pause >3500ms or a merge beyond 420 Unicode chars; an overlong
    single segment stays whole.  Texts keep their own spacing and wording."""
    paragraphs: list[ReadingParagraph] = []
    for segment in segments:
        if paragraphs:
            previous = paragraphs[-1].segments[-1]
            merged = (
                sum(len(member.text) for member in paragraphs[-1].segments)
                + len(paragraphs[-1].segments)  # joining spaces
                + len(segment.text)
            )
            if (
                segment.start_ms - previous.end_ms <= PAUSE_BREAK_MS
                and merged <= PARAGRAPH_MAX_CHARS
            ):
                paragraphs[-1].segments.append(_member(segment))
                paragraphs[-1].end_ms = segment.end_ms
                continue
        paragraphs.append(
            ReadingParagraph(
                start_ms=segment.start_ms, end_ms=segment.end_ms, segments=[_member(segment)]
            )
        )
    return paragraphs


def _member(segment: TranscriptSegment) -> ReadingMember:
    return ReadingMember(
        id=segment.id,
        start_ms=segment.start_ms,
        end_ms=segment.end_ms,
        text=segment.text,
        original_text=segment.original_text,
        revision_note=segment.revision_note,
    )


def _image(
    root: Path, sample: _Sample, slides: dict[str, SlideInfo], ocr: dict[str, dict]
) -> ReadingImage:
    """OCR attaches only to the validated representative frame identity."""
    ocr_text = None
    slide = slides.get(sample.slide_id)
    if slide is not None and sample.file == slide.file and sample.slide_id in ocr:
        ocr_text = ocr[sample.slide_id].get("text")
    return ReadingImage(
        slide_id=sample.slide_id, file=sample.file, at_ms=sample.at_ms, ocr_text=ocr_text
    )


def _text_section(
    start_ms: int, end_ms: int, segments: list[TranscriptSegment]
) -> ReadingSection:
    return ReadingSection(
        start_ms=start_ms,
        end_ms=max(end_ms, start_ms),
        primary=None,
        additional=[],
        paragraphs=_group_paragraphs(segments),
    )


def _assemble_sections(
    root: Path,
    sections: list[_Section],
    segments: list[TranscriptSegment],
    *,
    slides: dict[str, SlideInfo],
    ocr: dict[str, dict],
) -> list[ReadingSection]:
    """Bind segments to run sections; segments a section cannot cover become
    pure-text sections (never split, never re-illustrated, never borrowed)."""
    output: list[ReadingSection] = []
    if not sections:
        if segments:
            output.append(_text_section(segments[0].start_ms, segments[-1].end_ms, segments))
        return output

    def emit_image_section(section: _Section, bound: list[TranscriptSegment]) -> None:
        primary_run = section.primary_run
        assert primary_run is not None and primary_run.primary is not None
        additional = [
            _image(root, sample, slides, ocr) for sample in primary_run.alternates
        ]
        output.append(
            ReadingSection(
                start_ms=section.start_ms,
                end_ms=section.end_ms,
                primary=_image(root, primary_run.primary, slides, ocr),
                additional=additional,
                paragraphs=_group_paragraphs(bound),
            )
        )

    def emit_text_runs(section: _Section, bound: list[TranscriptSegment]) -> None:
        additional = [
            _image(root, sample, slides, ocr)
            for run in section.runs
            for sample in [run.samples[0], *run.alternates]
        ]
        output.append(
            ReadingSection(
                start_ms=section.start_ms,
                end_ms=section.end_ms,
                primary=None,
                additional=additional,
                paragraphs=_group_paragraphs(bound),
            )
        )

    index = 0
    leading = [seg for seg in segments if seg.start_ms < sections[0].start_ms]
    if leading:
        output.append(_text_section(leading[0].start_ms, sections[0].start_ms, leading))
    trailing: list = []
    for section in sections:
        bound: list = []
        overflow: list = []
        while index < len(segments) and segments[index].start_ms < section.start_ms:
            index += 1  # consumed by an earlier overflow/leading section
        cursor = index
        while cursor < len(segments) and segments[cursor].start_ms < section.end_ms:
            segment = segments[cursor]
            cursor += 1
            if section.primary_run is None:
                bound.append(segment)
                continue
            duration = max(1, segment.end_ms - segment.start_ms)
            overlap = min(segment.end_ms, section.end_ms) - segment.start_ms
            if overlap < duration * OVERLAP_MIN_FRACTION:
                overflow.append(segment)
            else:
                bound.append(segment)
        index = cursor
        if section.primary_run is not None:
            emit_image_section(section, bound)
        else:
            emit_text_runs(section, bound)
        if overflow:
            output.append(
                _text_section(overflow[0].start_ms, section.end_ms, overflow)
            )
    while index < len(segments):
        trailing.append(segments[index])
        index += 1
    if trailing:
        output.append(
            _text_section(trailing[0].start_ms, trailing[-1].end_ms, trailing)
        )
    return output


def _fingerprint(
    evidence: EvidenceManifest,
    transcript: Transcript | None,
    revision_hash: str,
    ocr: dict[str, dict],
    ocr_warnings: list[QualityIssue],
    images: dict[str, str],
    roi_raw: object,
    changed_ratio: float,
    periodic_ms: int,
) -> str:
    return stable_hash(
        {
            "rules": RULES_VERSION,
            "roi": roi_raw,
            "changed_pixel_ratio": changed_ratio,
            "periodic_ms": periodic_ms,
            "source": evidence.source.model_dump(mode="json"),
            "slides": [slide.model_dump(mode="json") for slide in evidence.slides],
            "transcript": transcript.model_dump(mode="json") if transcript else None,
            "revisions": revision_hash,
            "ocr": ocr,
            "ocr_warnings": [issue.model_dump(mode="json") for issue in ocr_warnings],
            "images": images,
        }
    )


def _title_author_origin(
    transcript: Transcript | None, evidence: EvidenceManifest
) -> tuple[str, str | None, str | None]:
    config = transcript.request_config if transcript else {}
    title = config.get("title") or Path(evidence.source.path).stem
    author = config.get("author") or None
    origin_url = config.get("origin_url") or None
    return str(title), author, origin_url


def _compute(project_root: Path) -> ReadingDocument:
    try:
        evidence = manifest.load(project_root)
    except FileNotFoundError as exc:
        raise ReadingError(f"manifest not found in {project_root}") from exc
    raw_transcript = knowledge.load_transcript(project_root)
    ocr, ocr_warnings = knowledge._load_ocr(project_root, evidence)
    store = revisions.load(project_root, evidence.source.content_hash)
    transcript = raw_transcript
    if transcript is not None:
        transcript, _ = revisions.apply_transcript(transcript, store)

    config = evidence.config
    reading_config = config.get("reading") or {}
    if not isinstance(reading_config, dict):
        raise ReadingError("manifest config.reading must be a table")
    roi_raw = reading_config.get("roi")
    roi = _parse_roi(roi_raw)
    dedup_config = config.get("dedup") or {}
    changed_ratio = float(dedup_config.get("changed_pixel_ratio", 0.005))
    scenes_config = config.get("scenes") or {}
    periodic_ms = int(round(float(scenes_config.get("periodic_sec", 3)) * 1000))

    candidates, images = _expand_candidates(project_root, evidence)
    runs = _build_runs(
        project_root, candidates, changed_ratio=changed_ratio, roi=roi
    )
    sections = _build_sections(
        runs, duration_ms=evidence.source.duration_ms, periodic_ms=periodic_ms
    )
    segments = transcript.segments if transcript else []
    slides = {slide.slide_id: slide for slide in evidence.slides}
    title, author, origin_url = _title_author_origin(transcript, evidence)
    return ReadingDocument(
        schema_version=SCHEMA_VERSION,
        input_fingerprint=_fingerprint(
            evidence,
            raw_transcript,
            revisions.hash_of(store),
            ocr,
            ocr_warnings,
            images,
            roi_raw,
            changed_ratio,
            periodic_ms,
        ),
        source_hash=evidence.source.content_hash,
        title=title,
        author=author,
        origin_url=origin_url,
        duration_ms=evidence.source.duration_ms,
        transcript_label=source_label(transcript),
        sections=_assemble_sections(
            project_root, sections, segments, slides=slides, ocr=ocr
        ),
    )


def build(project_root: Path) -> ReadingDocument:
    """Arrange the current evidence and atomically persist the derived cache."""
    document = _compute(project_root)
    checkpoint.atomic_write_json(
        project_root / READING_FILE, document.model_dump(mode="json")
    )
    return document


def load_current(project_root: Path) -> ReadingDocument:
    """Return the persisted document after validating schema, input fingerprint
    and referenced paths.  Never writes; any mismatch is a ``ReadingError``."""
    path = project_root / READING_FILE
    if not path.is_file():
        raise ReadingError("reading view not built yet; run the reading export first")
    try:
        document = ReadingDocument.model_validate_json(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ReadingError(f"cannot parse {path}: {exc}") from exc
    if document.schema_version != SCHEMA_VERSION:
        raise ReadingError(
            f"unsupported reading schema {document.schema_version}; rebuild the reading view"
        )
    fresh = _compute(project_root)
    if fresh.input_fingerprint != document.input_fingerprint:
        raise ReadingError("reading view is out of date; rebuild it")
    root = project_root.resolve()
    for section in document.sections:
        images = ([section.primary] if section.primary is not None else []) + list(
            section.additional
        )
        for image in images:
            candidate = (project_root / image.file).resolve()
            if not candidate.is_relative_to(root) or not candidate.is_file():
                raise ReadingError(f"reading image missing or outside project: {image.file}")
    # Validation is read-only: an expired snapshot is reported, never rewritten.
    return document
