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

import cv2
import numpy as np
from pydantic import Field

from . import checkpoint, dedup, knowledge, manifest, ocr as ocr_mod, revisions
from .fingerprint import file_hash, stable_hash
from .i18n import fill
from .models import (
    EvidenceManifest,
    Model,
    QualityIssue,
    SlideInfo,
    Transcript,
    TranscriptSegment,
)

RULES_VERSION = "reading-6"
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
# Coarse-sampling primary veto (reading-4): a primary backed by exactly two
# samples spanning less than half the sampling period, on a coarse (talk
# preset) period, with a spec-P text-line score at or below this, is demoted.
VETO_MIN_PERIODIC_MS = 20_000
VETO_MAX_TEXT_LINE_SCORE = 2
# Long text-only sections become navigation windows of at most one chapter
# (knowledge.MAX_CHAPTER_MS); dense contemporaneous-image stretches use a
# shorter 2-minute window so readers do not scan dozens of images in one card.
WINDOW_LOOKBACK_MS = 60_000
TEXT_SECTION_MAX_IMAGES = 6
TEXT_SECTION_IMAGE_WINDOW_MS = 120_000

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
    hd: bool = False


class ReadingMember(Model):
    id: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    text: str
    original_text: str | None = None
    revision_note: str | None = None
    starred: bool = False
    bookmark_note: str | None = None
    bookmark_id: str | None = None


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


def source_label_parts(transcript: Transcript | None) -> tuple[str, dict[str, object]]:
    """Label key (Chinese, see ``i18n.EXPORT_EN``) and values; never from file names."""
    if transcript is None:
        return "还没有转写", {}
    provider = transcript.provider
    if provider == "subtitle":
        return "本地字幕", {}
    if provider == "course2md":
        attribution = transcript.request_config.get("attribution")
        if attribution:
            return str(attribution), {}
        confirmed = transcript.request_config.get("transcript_source")
        if confirmed:
            return "course2md 原始时间线（{source}）", {"source": confirmed}
        return "course2md 原始时间线", {}
    if provider == "course2md-asr":
        return "语音识别稿（course2md {model}）", {"model": transcript.model}
    if provider in {"auto", "mlx-whisper", "mlx_whisper"}:
        return "语音识别稿（ASR）", {}
    if provider in {"faster-whisper", "faster_whisper"}:
        return "语音识别稿（{provider}）", {"provider": "faster-whisper"}
    if provider in {"sensevoice", "sherpa-onnx", "sherpa_onnx"}:
        return "语音识别稿（SenseVoice）", {}
    return "转写（{provider}）", {"provider": provider}


def source_label(transcript: Transcript | None) -> str:
    """Unified source label in Chinese (the workspace translates it for display)."""
    key, values = source_label_parts(transcript)
    return fill(key, values)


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
        last_alt_sig: np.ndarray | None = None
        for sample in run.samples[1:]:
            current = signature(sample)
            assert current is not None
            ratio = dedup.changed_pixel_ratio(base, current)
            if ratio > changed_ratio or _has_changed_tile(base, current):
                if (
                    last_alt_sig is None
                    or dedup.changed_pixel_ratio(last_alt_sig, current) > changed_ratio
                    or _has_changed_tile(last_alt_sig, current)
                ):
                    run.alternates.append(sample)
                    last_alt_sig = current
            else:
                unchanged.append(sample)
        if (
            len(unchanged) >= STABLE_MIN_SAMPLES
            and unchanged[-1].at_ms - unchanged[0].at_ms >= STABLE_MIN_SPAN_MS
        ):
            run.primary = run.samples[0]
    return runs


def _primary_text_line_score(path: Path) -> int:
    """Fixed spec-P text-line score of one full image.

    Grayscale decode; downscale to a 640px long edge only when larger
    (INTER_AREA, sides rounded, minimum 1px); 3x3 gradient thresholded at
    >=48; long horizontal/vertical rules (33px openings) subtracted; one
    9x1 horizontal close; 4-connectivity.  A component counts when its bbox
    is 12-80% of W wide, 1-8% of H tall, aspect >=3.5, the line-removed
    pre-close fill inside the bbox is 8-65%, and all four bbox sides stay
    within a 3% image margin (bounds inclusive).  Unreadable images score 0.
    """
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.size == 0:
        return 0
    height, width = image.shape
    longest = max(height, width)
    if longest > 640:
        scale = 640.0 / longest
        scaled = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        scaled = image
    gradient = cv2.morphologyEx(scaled, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    binary = (gradient >= 48).astype(np.uint8)
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((1, 33), np.uint8))
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((33, 1), np.uint8))
    stripped = cv2.subtract(binary, cv2.bitwise_or(horizontal, vertical))
    closed = cv2.morphologyEx(stripped, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        closed, connectivity=4
    )
    height, width = closed.shape
    lines = 0
    for index in range(1, count):
        x, y, w, h, _area = (int(value) for value in stats[index])
        if not (0.12 * width <= w <= 0.80 * width):
            continue
        if not (0.01 * height <= h <= 0.08 * height):
            continue
        if w < 3.5 * h:
            continue
        fill = float(stripped[y : y + h, x : x + w].mean())
        if not (0.08 <= fill <= 0.65):
            continue
        if (
            x < 0.03 * width
            or y < 0.03 * height
            or x + w > 0.97 * width
            or y + h > 0.97 * height
        ):
            continue
        lines += 1
    return lines


def _veto_short_coarse_primaries(root: Path, runs: list[_Run], periodic_ms: int) -> None:
    """Demote primaries whose only evidence is two coarse samples spanning
    less than half the sampling period with weak text signal.

    A run is vetoed only when ALL hold: the sampling period is coarse
    (``periodic_ms >= VETO_MIN_PERIODIC_MS``; the 3s slides default and
    disabled periodic sampling are untouched); the run has a primary and
    exactly two usable samples (so the second agrees with the anchor under
    the existing stability decision); ``2 * span < periodic_ms``; and the
    full primary image scores at most ``VETO_MAX_TEXT_LINE_SCORE`` spec-P
    text lines.  The span is sampling evidence, not a claimed dwell time.
    Runs without a primary, with a span of at least half a period, or with
    more than two samples are never decoded here.  Vetoing only clears
    ``run.primary``: runs, samples and alternates stay, no replacement frame
    is picked, and section assembly keeps its usual text-run output, so the
    former first frame survives once as a collapsed contemporaneous image.
    """
    if periodic_ms < VETO_MIN_PERIODIC_MS:
        return
    for run in runs:
        if run.primary is None or len(run.samples) != 2:
            continue
        if 2 * (run.samples[-1].at_ms - run.samples[0].at_ms) >= periodic_ms:
            continue
        if _primary_text_line_score(root / run.primary.file) <= VETO_MAX_TEXT_LINE_SCORE:
            run.primary = None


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


def _group_paragraphs(
    segments: list[TranscriptSegment],
    *,
    source_hash: str = "",
    bookmarks: dict[str, tuple[str, str]] | None = None,
) -> list[ReadingParagraph]:
    """Break on pause >3500ms or a merge beyond 420 Unicode chars; an overlong
    single segment stays whole.  Texts keep their own spacing and wording."""
    paragraphs: list[ReadingParagraph] = []
    for segment in segments:
        member = _member(segment, source_hash=source_hash, bookmarks=bookmarks)
        if paragraphs:
            previous = paragraphs[-1].segments[-1]
            merged = (
                sum(len(m.text) for m in paragraphs[-1].segments)
                + len(paragraphs[-1].segments)  # joining spaces
                + len(segment.text)
            )
            if (
                segment.start_ms - previous.end_ms <= PAUSE_BREAK_MS
                and merged <= PARAGRAPH_MAX_CHARS
            ):
                paragraphs[-1].segments.append(member)
                paragraphs[-1].end_ms = segment.end_ms
                continue
        paragraphs.append(
            ReadingParagraph(
                start_ms=segment.start_ms, end_ms=segment.end_ms, segments=[member]
            )
        )
    return paragraphs


def _member(
    segment: TranscriptSegment,
    *,
    source_hash: str = "",
    bookmarks: dict[str, tuple[str, str]] | None = None,
) -> ReadingMember:
    bm_id: str | None = None
    bm_note: str | None = None
    starred = False
    if bookmarks and source_hash:
        key = revisions.transcript_key(source_hash, segment.start_ms, segment.end_ms)
        if key in bookmarks:
            bm_id, raw_note = bookmarks[key]
            starred = True
            bm_note = raw_note or None
    return ReadingMember(
        id=segment.id,
        start_ms=segment.start_ms,
        end_ms=segment.end_ms,
        text=segment.text,
        original_text=segment.original_text,
        revision_note=segment.revision_note,
        starred=starred,
        bookmark_note=bm_note,
        bookmark_id=bm_id,
    )


def _image(
    root: Path,
    sample: _Sample,
    slides: dict[str, SlideInfo],
    ocr: dict[str, dict],
    frame_ocr: dict[tuple[str, int], dict] | None = None,
) -> ReadingImage:
    """OCR attaches only to the validated frame or representative frame identity."""
    if frame_ocr is not None:
        frame_payload = frame_ocr.get((sample.slide_id, sample.at_ms))
        if frame_payload is not None:
            return ReadingImage(
                slide_id=sample.slide_id,
                file=str(frame_payload["file"]),
                at_ms=sample.at_ms,
                ocr_text=frame_payload.get("text"),
                hd=True,
            )
    ocr_text = None
    slide = slides.get(sample.slide_id)
    if slide is not None and sample.file == slide.file and sample.slide_id in ocr:
        ocr_text = ocr[sample.slide_id].get("text")
    return ReadingImage(
        slide_id=sample.slide_id, file=sample.file, at_ms=sample.at_ms, ocr_text=ocr_text
    )


def _text_sections(
    start_ms: int,
    end_ms: int,
    segments: list[TranscriptSegment],
    additional: list[ReadingImage],
    *,
    source_hash: str = "",
    bookmarks: dict[str, tuple[str, str]] | None = None,
) -> list[ReadingSection]:
    """One text-only section, windowed for navigation when it runs long.

    Windows tile ``[start_ms, end_ms]`` in spans of at most
    ``knowledge.MAX_CHAPTER_MS``.  A non-final window ends at the last speech
    start inside ``[deadline - WINDOW_LOOKBACK_MS, deadline)`` that follows an
    earlier in-window speech by a pause greater than ``PAUSE_BREAK_MS``; with
    no such pause it ends at the deadline.  Members and images belong to the
    half-open window containing their ``start_ms``/``at_ms`` (same-start
    speech stays together, an image exactly at an internal cut opens the next
    window), except that events exactly at the original end close the final
    window.  Windows without any event are skipped — the next one starts at
    the next actual event — and a trailing eventless span produces nothing.
    A section within the limit is returned unchanged.
    """
    end_ms = max(end_ms, start_ms)
    window_span = (
        TEXT_SECTION_IMAGE_WINDOW_MS
        if len(additional) > TEXT_SECTION_MAX_IMAGES
        else knowledge.MAX_CHAPTER_MS
    )
    lookback = min(WINDOW_LOOKBACK_MS, window_span // 4)
    if end_ms - start_ms <= window_span:
        return [
            ReadingSection(
                start_ms=start_ms,
                end_ms=end_ms,
                primary=None,
                additional=additional,
                paragraphs=_group_paragraphs(
                    segments, source_hash=source_hash, bookmarks=bookmarks
                ),
            )
        ]

    windows: list[ReadingSection] = []
    seg_cursor = 0
    img_cursor = 0
    window_start = start_ms
    while True:
        deadline = window_start + window_span
        if deadline >= end_ms:
            window_segments = segments[seg_cursor:]
            window_images = additional[img_cursor:]
            if window_segments or window_images:
                windows.append(
                    ReadingSection(
                        start_ms=window_start,
                        end_ms=end_ms,
                        primary=None,
                        additional=window_images,
                        paragraphs=_group_paragraphs(
                            window_segments, source_hash=source_hash, bookmarks=bookmarks
                        ),
                    )
                )
            break

        seg_limit = seg_cursor
        while (
            seg_limit < len(segments)
            and segments[seg_limit].start_ms < deadline
        ):
            seg_limit += 1
        img_limit = img_cursor
        while (
            img_limit < len(additional) and additional[img_limit].at_ms < deadline
        ):
            img_limit += 1

        # Prefix max of speech ends inside this window, for the pause check.
        prefix_max_end: list[int] = []
        for segment in segments[seg_cursor:seg_limit]:
            prefix_max_end.append(
                max(segment.end_ms, prefix_max_end[-1] if prefix_max_end else 0)
            )

        cut: int | None = None
        for offset in range(seg_limit - 1, seg_cursor - 1, -1):
            candidate = segments[offset]
            if candidate.start_ms < deadline - lookback:
                break
            if offset == seg_cursor:
                break  # cutting here would leave the window without speech
            if (
                candidate.start_ms - prefix_max_end[offset - seg_cursor - 1]
                > PAUSE_BREAK_MS
            ):
                cut = candidate.start_ms
                break

        window_end = deadline if cut is None else cut
        seg_next = seg_cursor
        while (
            seg_next < len(segments) and segments[seg_next].start_ms < window_end
        ):
            seg_next += 1
        img_next = img_cursor
        while (
            img_next < len(additional) and additional[img_next].at_ms < window_end
        ):
            img_next += 1

        if seg_next > seg_cursor or img_next > img_cursor:
            windows.append(
                ReadingSection(
                    start_ms=window_start,
                    end_ms=window_end,
                    primary=None,
                    additional=additional[img_cursor:img_next],
                    paragraphs=_group_paragraphs(
                        segments[seg_cursor:seg_next],
                        source_hash=source_hash,
                        bookmarks=bookmarks,
                    ),
                )
            )
            window_start = window_end
        else:
            # No events in this window: restart at the next actual event.
            next_event: int | None = None
            if seg_next < len(segments):
                next_event = segments[seg_next].start_ms
            if img_next < len(additional) and (
                next_event is None or additional[img_next].at_ms < next_event
            ):
                next_event = additional[img_next].at_ms
            if next_event is None:
                break
            window_start = next_event
        seg_cursor = seg_next
        img_cursor = img_next
    return windows


def _assemble_sections(
    root: Path,
    sections: list[_Section],
    segments: list[TranscriptSegment],
    *,
    slides: dict[str, SlideInfo],
    ocr: dict[str, dict],
    frame_ocr: dict[tuple[str, int], dict] | None = None,
    source_hash: str = "",
    bookmarks: dict[str, tuple[str, str]] | None = None,
) -> list[ReadingSection]:
    """Bind segments to run sections; segments a section cannot cover become
    pure-text sections (never split, never re-illustrated, never borrowed).

    Text-only output (run sections without a stable primary, leading,
    overflow, trailing, or the no-frames case) is emitted through
    ``_text_sections`` so long stretches become navigation windows; primary
    image sections are never windowed."""
    output: list[ReadingSection] = []
    if not sections:
        if segments:
            output.extend(
                _text_sections(
                    segments[0].start_ms,
                    segments[-1].end_ms,
                    segments,
                    [],
                    source_hash=source_hash,
                    bookmarks=bookmarks,
                )
            )
        return output

    def emit_image_section(section: _Section, bound: list[TranscriptSegment]) -> None:
        primary_run = section.primary_run
        assert primary_run is not None and primary_run.primary is not None
        additional = [
            _image(root, sample, slides, ocr, frame_ocr) for sample in primary_run.alternates
        ]
        output.append(
            ReadingSection(
                start_ms=section.start_ms,
                end_ms=section.end_ms,
                primary=_image(root, primary_run.primary, slides, ocr, frame_ocr),
                additional=additional,
                paragraphs=_group_paragraphs(
                    bound, source_hash=source_hash, bookmarks=bookmarks
                ),
            )
        )

    def emit_text_runs(section: _Section, bound: list[TranscriptSegment]) -> None:
        additional = [
            _image(root, sample, slides, ocr, frame_ocr)
            for run in section.runs
            for sample in [run.samples[0], *run.alternates]
        ]
        output.extend(
            _text_sections(
                section.start_ms,
                section.end_ms,
                bound,
                additional,
                source_hash=source_hash,
                bookmarks=bookmarks,
            )
        )

    index = 0
    leading = [seg for seg in segments if seg.start_ms < sections[0].start_ms]
    if leading:
        output.extend(
            _text_sections(
                leading[0].start_ms,
                sections[0].start_ms,
                leading,
                [],
                source_hash=source_hash,
                bookmarks=bookmarks,
            )
        )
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
            output.extend(
                _text_sections(
                    overflow[0].start_ms,
                    section.end_ms,
                    overflow,
                    [],
                    source_hash=source_hash,
                    bookmarks=bookmarks,
                )
            )
    while index < len(segments):
        trailing.append(segments[index])
        index += 1
    if trailing:
        output.extend(
            _text_sections(
                trailing[0].start_ms,
                trailing[-1].end_ms,
                trailing,
                [],
                source_hash=source_hash,
                bookmarks=bookmarks,
            )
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
    frame_ocr: dict[tuple[str, int], dict] | None = None,
    frame_ocr_warnings: list[QualityIssue] | None = None,
) -> str:
    payload: dict[str, object] = {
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
    if frame_ocr:
        payload["frame_ocr"] = {
            f"{slide_id}:{at_ms}": value
            for (slide_id, at_ms), value in sorted(frame_ocr.items())
        }
    if frame_ocr_warnings:
        payload["frame_ocr_warnings"] = [
            issue.model_dump(mode="json") for issue in frame_ocr_warnings
        ]
    return stable_hash(payload)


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
    frame_ocr, frame_ocr_warnings = ocr_mod.load_frame_ocr(project_root, evidence)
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
    _veto_short_coarse_primaries(project_root, runs, periodic_ms)
    sections = _build_sections(
        runs, duration_ms=evidence.source.duration_ms, periodic_ms=periodic_ms
    )
    segments = transcript.segments if transcript else []
    slides = {slide.slide_id: slide for slide in evidence.slides}
    title, author, origin_url = _title_author_origin(transcript, evidence)
    bookmarks = revisions.active_bookmarks(store, raw_transcript)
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
            frame_ocr=frame_ocr,
            frame_ocr_warnings=frame_ocr_warnings,
        ),
        source_hash=evidence.source.content_hash,
        title=title,
        author=author,
        origin_url=origin_url,
        duration_ms=evidence.source.duration_ms,
        transcript_label=source_label(transcript),
        sections=_assemble_sections(
            project_root,
            sections,
            segments,
            slides=slides,
            ocr=ocr,
            frame_ocr=frame_ocr,
            source_hash=evidence.source.content_hash,
            bookmarks=bookmarks,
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
