"""Same-picture OCR term suggestions: equal-length Han windows, no model calls.

A suggestion compares the *current effective* transcript text with a validated
OCR page whose representative frame was actually sampled while that speech
segment was playing.  Only equal-length windows of 2-6 Han characters whose
toneless first readings are identical are compared, so a similarity heuristic
can never turn "shen" into "sheng".  Everything is a proposal: nothing changes
until a person ticks the exact ids, and applying them is one ordinary
transcript revision.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from pydantic import Field

from . import checkpoint, knowledge, manifest, ocr as ocr_mod, revisions
from .fingerprint import stable_hash
from .models import EvidenceManifest, Model, Transcript, TranscriptSegment
from .timeutil import ms_to_hms

RULES_VERSION = "suggest-1"
SCHEMA_VERSION = 1
SUGGESTIONS_FILE = Path("revisions") / "suggestions.json"

WINDOW_MIN = 2  # shortest compared Han window
WINDOW_MAX = 6  # longest compared Han window
DEFAULT_PERIODIC_MS = 3000  # fallback sampling period when config omits it
RISK_RADIUS = 6  # code points of surrounding context scored for risk

_PURE_HAN = re.compile(r"^[\u4e00-\u9fff]+$")
_RISK_CHAR = re.compile(
    r"[0-9\uff10-\uff19%+\-*/=<>^\u00b1\u00d7\u00f7\u00b7\u2103\u00b0]"
    r"|[\u4e0d\u6ca1\u65e0\u522b\u975e\u672a\u52ff\u83ab\u5426]"
    r"|[\u7c73\u514b\u5428\u5347\u79d2\u5206\u65f6\u5ea6\u5143\u74e6\u4f0f"
    r"\u5b89\u6b27\u8d6b\u5e15\u725b\u7126\u5bf8\u5c3a\u91cc\u4ea9\u65a4"
    r"\u4e24\u78c5]"
)
_RISK_LATIN = ("kg", "cm", "mm", "km", "mg", "ml", "hz", "db", "ms")


class SuggestError(RuntimeError):
    pass


class Suggestion(Model):
    id: str
    segment_key: str
    segment_id: str
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    before: str
    after: str
    base_hash: str
    slide_id: str
    at_ms: int = Field(ge=0)
    ocr_hash: str
    ocr_text: str
    risk: Literal["high", "review"] = "review"


class _Store(Model):
    schema_version: int = SCHEMA_VERSION
    source_hash: str = ""
    rejected_ids: list[str] = Field(default_factory=list)
    suggestions: list[Suggestion] = Field(default_factory=list)


@dataclass(frozen=True)
class _Hit:
    segment_key: str
    segment_id: str
    start_char: int
    end_char: int
    before: str
    after: str
    base_hash: str
    slide_id: str
    at_ms: int
    ocr_hash: str
    ocr_text: str
    risk: Literal["high", "review"]


def _require_pinyin() -> Callable[[str], list[str]]:
    """Import the optional dependency only when suggestions are generated."""
    try:
        from pypinyin import lazy_pinyin
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch
        raise SuggestError(
            "OCR term suggestions need pypinyin; install it with: "
            "pip install 'mediagist[terms]'"
        ) from exc
    return lazy_pinyin


def _han_runs(text: str) -> list[tuple[int, str]]:
    """Maximal runs of Han characters with their absolute offsets."""
    runs: list[tuple[int, str]] = []
    start: int | None = None
    for index, char in enumerate(text):
        if _is_han(char):
            if start is None:
                start = index
        elif start is not None:
            runs.append((start, text[start:index]))
            start = None
    if start is not None:
        runs.append((start, text[start:]))
    return runs


def _is_han(char: str) -> bool:
    return "\u4e00" <= char <= "\u9fff"


def _syllables(
    run: str, cache: dict[str, str], lazy_pinyin: Callable[[str], list[str]]
) -> list[str]:
    """Per-character default first reading; phrase context never overrides it.

    ``lazy_pinyin("调试")`` reads "tiao" from the word dictionary, while the
    character's own default is "diao"; comparing characters keeps the rule the
    plan pins ("默认首读") instead of silently changing with the neighbours.
    """
    output: list[str] = []
    for char in run:
        if char not in cache:
            parts = lazy_pinyin(char)
            cache[char] = parts[0] if len(parts) == 1 else f"\x00{char}"
        output.append(cache[char])
    return output


def _windows(
    text: str, cache: dict[str, str], lazy_pinyin: Callable[[str], list[str]]
) -> list[tuple[int, int, str, tuple[str, ...]]]:
    """Every 2-6 character Han window as ``(start, end, chunk, toneless)``."""
    output: list[tuple[int, int, str, tuple[str, ...]]] = []
    for offset, run in _han_runs(text):
        syllables = _syllables(run, cache, lazy_pinyin)
        for index in range(len(run)):
            for length in range(WINDOW_MIN, WINDOW_MAX + 1):
                if index + length > len(run):
                    break
                output.append(
                    (
                        offset + index,
                        offset + index + length,
                        run[index:index + length],
                        tuple(syllables[index:index + length]),
                    )
                )
    return output


def _risk(text: str, start_char: int, end_char: int) -> Literal["high", "review"]:
    """Digits, units, negation or formula symbols near the change need review."""
    window = text[max(0, start_char - RISK_RADIUS) : end_char + RISK_RADIUS]
    if _RISK_CHAR.search(window):
        return "high"
    lowered = window.lower()
    if any(unit in lowered for unit in _RISK_LATIN):
        return "high"
    return "review"


def _ocr_hash(payload: dict) -> str:
    return stable_hash(
        {"image": payload.get("image_hash"), "text": str(payload.get("text") or "")}
    )[:32]


def _suggestion_id(source_hash: str, hit: _Hit) -> str:
    return stable_hash(
        {
            "source": source_hash,
            "segment": hit.segment_key,
            "base": hit.base_hash,
            "start": hit.start_char,
            "end": hit.end_char,
            "before": hit.before,
            "after": hit.after,
            "slide": hit.slide_id,
            "ocr": hit.ocr_hash,
        }
    )[:24]


def _base_text(segment: TranscriptSegment) -> str:
    """Same base rule as ``revisions._segment_base``; compared exactly."""
    return segment.original_text if segment.original_text is not None else segment.text


def _periodic_ms(evidence: EvidenceManifest) -> int:
    scenes = evidence.config.get("scenes")
    raw = scenes.get("periodic_sec") if isinstance(scenes, dict) else None
    try:
        seconds = int(raw) if raw is not None else DEFAULT_PERIODIC_MS // 1000
    except (TypeError, ValueError):
        seconds = DEFAULT_PERIODIC_MS // 1000
    return max(0, seconds * 1000)


def _sample_intervals(
    evidence: EvidenceManifest, periodic_ms: int
) -> dict[tuple[str, int], tuple[int, int]]:
    """Sampling interval of each measured frame moment: ``ts_ms`` up to the
    next candidate sampling moment, capped at one periodic period."""
    moments: set[int] = set()
    for slide in evidence.slides:
        if slide.status == "filtered":
            continue
        moments.add(slide.ts_ms)
        for occurrence in slide.occurrences:
            moments.add(occurrence.ts_ms)
    ordered = sorted(moments)
    output: dict[tuple[str, int], tuple[int, int]] = {}
    for slide in evidence.slides:
        if slide.status == "filtered":
            continue
        for start in sorted(ocr_mod._valid_moments(slide)):
            end = start + periodic_ms
            for moment in ordered:
                if moment > start:
                    end = min(end, moment)
                    break
            if end > start:
                output[(slide.slide_id, start)] = (start, end)
    return output


def _intervals(
    evidence: EvidenceManifest, periodic_ms: int
) -> dict[str, tuple[int, int]]:
    """Sampling interval of each representative frame."""
    sample_map = _sample_intervals(evidence, periodic_ms)
    return {
        slide.slide_id: sample_map[(slide.slide_id, slide.ts_ms)]
        for slide in evidence.slides
        if slide.status != "filtered" and (slide.slide_id, slide.ts_ms) in sample_map
    }


def _effective_ocr(
    root: Path, evidence: EvidenceManifest
) -> dict[tuple[str, int], dict]:
    """Unified OCR view: representative slide OCR plus validated HD frame OCR."""
    ocr, _quality = knowledge._load_ocr(root, evidence)
    frame_ocr, _frame_quality = ocr_mod.load_frame_ocr(root, evidence)
    slides = {
        slide.slide_id: slide
        for slide in evidence.slides
        if slide.status != "filtered"
    }
    combined: dict[tuple[str, int], dict] = {}
    for slide_id, payload in ocr.items():
        slide = slides.get(slide_id)
        if slide is not None:
            combined[(slide_id, slide.ts_ms)] = payload
    combined.update(frame_ocr)
    return combined


def _generate(
    root: Path,
    evidence: EvidenceManifest,
    transcript: Transcript | None,
    ocr: dict[tuple[str, int], dict],
    lazy_pinyin: Callable[[str], list[str]],
) -> list[Suggestion]:
    if transcript is None:
        return []
    effective, _issues = revisions.apply_transcript(
        transcript, revisions.load(root, transcript.source_hash)
    )
    intervals = _sample_intervals(evidence, _periodic_ms(evidence))
    slides = {slide.slide_id: slide for slide in evidence.slides}
    cache: dict[str, str] = {}
    groups: dict[tuple[str, int, int, str, str], list[_Hit]] = defaultdict(list)
    for segment in effective.segments:
        key = revisions.transcript_key(
            transcript.source_hash, segment.start_ms, segment.end_ms
        )
        text = segment.text
        base_hash = stable_hash(text)
        windows = _windows(text, cache, lazy_pinyin)
        if not windows:
            continue
        by_signature: dict[tuple[int, tuple[str, ...]], list[tuple[int, str]]] = (
            defaultdict(list)
        )
        for start, _end, chunk, signature in windows:
            by_signature[(len(chunk), signature)].append((start, chunk))
        for (slide_id, at_ms), payload in ocr.items():
            interval = intervals.get((slide_id, at_ms))
            if interval is None:
                continue
            if max(segment.start_ms, interval[0]) >= min(segment.end_ms, interval[1]):
                continue  # empty intersection: no same-picture claim
            slide = slides.get(slide_id)
            if slide is None or slide.status == "filtered":
                continue
            ocr_text = str(payload.get("text") or "")
            if not ocr_text:
                continue
            ocr_hash = _ocr_hash(payload)
            for _start, _end, chunk, signature in _windows(
                ocr_text, cache, lazy_pinyin
            ):
                for segment_start, segment_chunk in by_signature.get(
                    (len(chunk), signature), ()
                ):
                    differences = [
                        index
                        for index in range(len(chunk))
                        if segment_chunk[index] != chunk[index]
                    ]
                    if not 1 <= len(differences) <= 2:
                        continue
                    low = differences[0]
                    high = differences[-1] + 1
                    before = segment_chunk[low:high]
                    after = chunk[low:high]
                    if (
                        before == after
                        or _PURE_HAN.match(before) is None
                        or _PURE_HAN.match(after) is None
                    ):
                        continue
                    start_char = segment_start + low
                    end_char = segment_start + high
                    if text[start_char:end_char] != before:
                        continue
                    groups[
                        (key, start_char, end_char, before, after)
                    ].append(
                        _Hit(
                            segment_key=key,
                            segment_id=segment.id,
                            start_char=start_char,
                            end_char=end_char,
                            before=before,
                            after=after,
                            base_hash=base_hash,
                            slide_id=slide_id,
                            at_ms=at_ms,
                            ocr_hash=ocr_hash,
                            ocr_text=ocr_text,
                            risk=_risk(text, start_char, end_char),
                        )
                    )
    alternatives: dict[tuple[str, int, int], set[str]] = defaultdict(set)
    for segment_key, start, end, _before, after in groups:
        alternatives[(segment_key, start, end)].add(after)
    output: list[Suggestion] = []
    for (segment_key, start, end, _before, _after), hits in groups.items():
        if len(alternatives[(segment_key, start, end)]) > 1:
            continue  # same slot, different replacement: not a machine choice
        hit = min(hits, key=lambda item: (item.at_ms, item.slide_id))
        output.append(
            Suggestion(
                id=_suggestion_id(transcript.source_hash, hit),
                segment_key=hit.segment_key,
                segment_id=hit.segment_id,
                start_char=hit.start_char,
                end_char=hit.end_char,
                before=hit.before,
                after=hit.after,
                base_hash=hit.base_hash,
                slide_id=hit.slide_id,
                at_ms=hit.at_ms,
                ocr_hash=hit.ocr_hash,
                ocr_text=hit.ocr_text,
                risk=hit.risk,
            )
        )
    output.sort(key=lambda item: (item.at_ms, item.segment_key, item.start_char))
    return output


def _load_store(root: Path) -> _Store:
    path = root / SUGGESTIONS_FILE
    if not path.is_file():
        return _Store()
    store = _Store.model_validate_json(path.read_text(encoding="utf-8"))
    if store.schema_version != SCHEMA_VERSION:
        raise SuggestError(f"unsupported suggestions schema {store.schema_version}")
    return store


def _save_store(root: Path, store: _Store) -> None:
    checkpoint.atomic_write_json(
        root / SUGGESTIONS_FILE, store.model_dump(mode="json")
    )


def _effective(
    root: Path, transcript: Transcript
) -> tuple[Transcript, dict[str, list[TranscriptSegment]]]:
    """Effective transcript plus the stable-key index used by every check."""
    effective, _issues = revisions.apply_transcript(
        transcript, revisions.load(root, transcript.source_hash)
    )
    by_key: dict[str, list[TranscriptSegment]] = defaultdict(list)
    for segment in effective.segments:
        by_key[
            revisions.transcript_key(
                transcript.source_hash, segment.start_ms, segment.end_ms
            )
        ].append(segment)
    return effective, by_key


def _usable(
    store: _Store,
    by_key: dict[str, list[TranscriptSegment]],
    evidence: EvidenceManifest,
    ocr: dict[tuple[str, int], dict],
) -> dict[str, Suggestion]:
    """Persisted suggestions that still match every piece of current evidence."""
    slides = {slide.slide_id: slide for slide in evidence.slides}
    rejected = set(store.rejected_ids)
    output: dict[str, Suggestion] = {}
    for item in store.suggestions:
        if item.id in rejected:
            continue
        matches = by_key.get(item.segment_key, [])
        if len(matches) != 1:
            continue  # missing segment or ambiguous same-time key
        segment = matches[0]
        if segment.id != item.segment_id:
            continue
        if stable_hash(segment.text) != item.base_hash:
            continue
        if not 0 <= item.start_char < item.end_char <= len(segment.text):
            continue
        if segment.text[item.start_char : item.end_char] != item.before:
            continue
        payload = ocr.get((item.slide_id, item.at_ms))
        if payload is None:
            continue
        if str(payload.get("text") or "") != item.ocr_text:
            continue
        if _ocr_hash(payload) != item.ocr_hash:
            continue
        slide = slides.get(item.slide_id)
        if slide is None or slide.status == "filtered" or item.at_ms not in ocr_mod._valid_moments(slide):
            continue
        output[item.id] = item
    return output


def _stale_reason(
    store: _Store,
    by_key: dict[str, list[TranscriptSegment]],
    evidence: EvidenceManifest,
    ocr: dict[tuple[str, int], dict],
    identifier: str,
) -> str:
    """Distinguish unknown, rejected, stale evidence and a changed base text."""
    if identifier in set(store.rejected_ids):
        return f"suggestion was rejected: {identifier}"
    item = next(
        (candidate for candidate in store.suggestions if candidate.id == identifier),
        None,
    )
    if item is None:
        return f"unknown suggestion id: {identifier}"
    matches = by_key.get(item.segment_key, [])
    if len(matches) == 1 and matches[0].id == item.segment_id:
        segment = matches[0]
        if (
            stable_hash(segment.text) != item.base_hash
            or not 0 <= item.start_char < item.end_char <= len(segment.text)
            or segment.text[item.start_char : item.end_char] != item.before
        ):
            return (
                "transcript text differs from the suggested base; "
                "refresh and review the current evidence"
            )
    payload = ocr.get((item.slide_id, item.at_ms))
    slide = next(
        (candidate for candidate in evidence.slides if candidate.slide_id == item.slide_id),
        None,
    )
    if (
        payload is None
        or slide is None
        or slide.status == "filtered"
        or item.at_ms not in ocr_mod._valid_moments(slide)
        or str(payload.get("text") or "") != item.ocr_text
        or _ocr_hash(payload) != item.ocr_hash
    ):
        return "OCR evidence is stale; refresh and review the current evidence"
    return "suggestion is stale; refresh and review the current evidence"


def refresh(root: Path) -> list[Suggestion]:
    """Regenerate suggestions from current evidence and persist them atomically."""
    lazy_pinyin = _require_pinyin()
    evidence = manifest.load(root)
    transcript = knowledge.load_transcript(root)
    ocr = _effective_ocr(root, evidence)
    store = _load_store(root)
    source_hash = (
        transcript.source_hash
        if transcript is not None
        else evidence.source.content_hash
    )
    rejected = set(store.rejected_ids)
    suggestions = [
        item
        for item in _generate(root, evidence, transcript, ocr, lazy_pinyin)
        if item.id not in rejected
    ]
    _save_store(
        root,
        _Store(
            schema_version=SCHEMA_VERSION,
            source_hash=source_hash,
            rejected_ids=store.rejected_ids,
            suggestions=suggestions,
        ),
    )
    return suggestions


def list_current(root: Path) -> list[Suggestion]:
    """Still-valid persisted suggestions; validates only, never writes."""
    store = _load_store(root)
    if not store.suggestions:
        return []
    evidence = manifest.load(root)
    transcript = knowledge.load_transcript(root)
    if transcript is None:
        return []
    ocr = _effective_ocr(root, evidence)
    _effective_transcript, by_key = _effective(root, transcript)
    return list(_usable(store, by_key, evidence, ocr).values())


def _check_ids(ids: list[str]) -> None:
    if not ids:
        raise SuggestError("select at least one suggestion")
    if len(set(ids)) != len(ids):
        raise SuggestError("duplicate suggestion ids in one request")
    if any(not identifier for identifier in ids):
        raise SuggestError("empty suggestion id")


def accept(root: Path, ids: list[str]) -> revisions.Revision:
    """Apply exactly the checked suggestions of ONE segment as one revision."""
    _require_pinyin()  # confirmation shares the optional dependency contract
    _check_ids(ids)
    store = _load_store(root)
    evidence = manifest.load(root)
    transcript = knowledge.load_transcript(root)
    if transcript is None:
        raise SuggestError("no transcript to revise; transcribe or import it first")
    ocr = _effective_ocr(root, evidence)
    _effective_transcript, by_key = _effective(root, transcript)
    usable = _usable(store, by_key, evidence, ocr)
    selected: list[Suggestion] = []
    for identifier in ids:
        item = usable.get(identifier)
        if item is not None:
            selected.append(item)
            continue
        raise SuggestError(_stale_reason(store, by_key, evidence, ocr, identifier))
    keys = {item.segment_key for item in selected}
    if len(keys) != 1:
        raise SuggestError(
            "accept one transcript segment at a time; regenerate and reselect"
        )
    segment_key = next(iter(keys))
    source_hash = transcript.source_hash
    raw_matches = [
        segment
        for segment in transcript.segments
        if revisions.transcript_key(source_hash, segment.start_ms, segment.end_ms)
        == segment_key
    ]
    if len(raw_matches) != 1:
        raise SuggestError("suggestion target segment is missing or ambiguous; refresh")
    raw_segment = raw_matches[0]
    revision_store = revisions.load(root, source_hash)
    for revision in revision_store.revisions:
        if (
            revision.target.kind == "transcript"
            and revision.target.field == "text"
            and revision.target.key == segment_key
            and revision.original_value != _base_text(raw_segment)
        ):
            raise SuggestError(
                "the segment has an unresolved stale revision; resolve it first"
            )
    effective_matches = by_key.get(segment_key, [])
    if len(effective_matches) != 1:
        raise SuggestError("suggestion target segment is missing or ambiguous; refresh")
    ordered = sorted(selected, key=lambda item: (item.start_char, item.end_char))
    for previous, current in zip(ordered, ordered[1:]):
        if previous.end_char > current.start_char:
            raise SuggestError(
                "selected suggestions overlap; accept one of them first"
            )
    text = effective_matches[0].text
    for item in sorted(selected, key=lambda item: item.start_char, reverse=True):
        if text[item.start_char : item.end_char] != item.before:
            raise SuggestError(
                "transcript text changed while composing the edit; refresh"
            )
        text = text[: item.start_char] + item.after + text[item.end_char :]
    previous_note = next(
        (
            revision.note
            for revision in revision_store.revisions
            if revision.target.kind == "transcript"
            and revision.target.field == "text"
            and revision.target.key == segment_key
        ),
        None,
    )
    lines = [previous_note] if previous_note else []
    for item in sorted(selected, key=lambda hit: (hit.at_ms, hit.start_char)):
        lines.append(
            f"{ms_to_hms(item.at_ms)} 画面 OCR「{item.ocr_text}」："
            f"{item.before}→{item.after}"
        )
    return revisions.add_edit(
        root,
        kind="transcript",
        key=segment_key,
        field="text",
        value=text,
        note="\n".join(lines) if lines else None,
        expected_base=_base_text(raw_segment),
    )


def reject(root: Path, ids: list[str]) -> None:
    """Record rejected ids atomically; revisions and evidence stay untouched."""
    _check_ids(ids)
    store = _load_store(root)
    current = {item.id for item in list_current(root)}
    missing = [identifier for identifier in ids if identifier not in current]
    if missing:
        raise SuggestError(
            "cannot reject stale or unknown suggestions: " + ", ".join(missing)
        )
    store.rejected_ids.extend(ids)
    _save_store(root, store)
