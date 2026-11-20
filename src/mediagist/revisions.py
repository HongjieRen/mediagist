"""User corrections stored by stable identity, not by list position.

Sequence ids such as ``unit_00003`` change meaning when the extractor re-runs.
A correction therefore targets a content key derived from the source and the
evidence span.  If that span no longer exists the correction becomes an orphan:
it is reported, never silently re-attached to a different unit.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Literal
from uuid import uuid4

from . import checkpoint
from .fingerprint import stable_hash
from .models import (
    Chapter,
    EvidenceRef,
    KnowledgeUnit,
    KnowledgePackage,
    QualityIssue,
    Transcript,
    utc_now,
)
from .models import Model
from pydantic import Field

STORE_FILE = Path("revisions") / "revisions.json"

TargetKind = Literal["transcript", "unit", "chapter"]
TargetField = Literal["text", "title", "summary", "detail", "slide_ids"]


class RevisionTarget(Model):
    kind: TargetKind
    key: str
    field: TargetField


class Revision(Model):
    id: str
    target: RevisionTarget
    value: str
    original_value: str
    note: str | None = None
    created_at: str = Field(default_factory=utc_now)


class RevisionStore(Model):
    schema_version: int = 1
    source_hash: str
    revisions: list[Revision] = Field(default_factory=list)


class RevisionStatus(Model):
    id: str
    kind: TargetKind
    field: TargetField
    value: str
    note: str | None = None
    status: Literal["active", "orphaned", "superseded"] = "active"
    label: str = ""


def transcript_key(source_hash: str, start_ms: int, end_ms: int) -> str:
    return stable_hash(
        {"kind": "transcript", "source": source_hash, "start": start_ms, "end": end_ms}
    )[:20]


def unit_key(source_hash: str, unit_type: str, evidence: list[EvidenceRef]) -> str:
    spans = sorted(
        (ref.kind, ref.ref_id, ref.start_ms or 0, ref.end_ms or 0) for ref in evidence
    )
    return stable_hash(
        {"kind": "unit", "source": source_hash, "type": unit_type, "spans": spans}
    )[:20]


def chapter_key(source_hash: str, start_ms: int, end_ms: int) -> str:
    return stable_hash(
        {"kind": "chapter", "source": source_hash, "start": start_ms, "end": end_ms}
    )[:20]


def unit_identity(source_hash: str, unit) -> str:
    return unit.key or unit_key(source_hash, unit.type, unit.evidence)


def chapter_identity(source_hash: str, chapter) -> str:
    return chapter.key or chapter_key(source_hash, chapter.start_ms, chapter.end_ms)


def _span(unit) -> tuple[int, int]:
    if isinstance(unit, Chapter):
        return unit.start_ms, unit.end_ms
    starts = [ref.start_ms for ref in unit.evidence if ref.start_ms is not None]
    ends = [ref.end_ms for ref in unit.evidence if ref.end_ms is not None]
    if not starts or not ends:
        return 0, 0
    return min(starts), max(ends)


def _unit_generated_identity(unit: KnowledgeUnit) -> str:
    return stable_hash({
        "type": unit.type,
        "title": unit.title,
        "summary": unit.summary,
        "detail": unit.detail,
        "conditions": unit.conditions,
        "status": unit.status,
        "evidence": [ref.model_dump(mode="json") for ref in unit.evidence],
    })


def _carry_score(new, old) -> float:
    left, right = _span(new), _span(old)
    if left[1] <= left[0] or right[1] <= right[0]:
        return 0.0
    overlap = max(0, min(left[1], right[1]) - max(left[0], right[0]))
    containment = overlap / min(left[1] - left[0], right[1] - right[0])
    if containment < 0.5:
        return 0.0
    # Fuzzy text similarity can miss a negation (下降 / 不下降). Do not guess.
    title = "".join(new.title.casefold().split())
    old_title = "".join((old.generated_title or old.title).casefold().split())
    if title != old_title:
        return 0.0
    if not isinstance(new, Chapter) and new.evidence == old.evidence:
        return 2.0
    scale = max(left[1] - left[0], right[1] - right[0])
    proximity = 1 - min(abs(left[0] - right[0]) / scale, 1)
    return containment * 0.9 + proximity * 0.1


def _unique_matches(scores: list[list[float]]) -> dict[int, int]:
    """Only inherit when both sides have a single, unambiguous candidate."""
    proposals = {}
    for index, row in enumerate(scores):
        ranked = sorted(enumerate(row), key=lambda item: item[1], reverse=True)
        if not ranked or ranked[0][1] < 0.6:
            continue
        if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < 0.1:
            continue
        proposals[index] = ranked[0][0]
    counts = Counter(proposals.values())
    return {new: old for new, old in proposals.items() if counts[old] == 1}


def carry_identities(
    source_hash: str,
    units: list,
    chapters: list,
    previous_units: list,
    previous_chapters: list,
) -> tuple[list, list]:
    """Prefer unique generated content; otherwise match by title and evidence."""
    generated = [_unit_generated_identity(unit) for unit in units]
    previous_by_content: dict[str, list[int]] = {}
    for i, unit in enumerate(previous_units):
        identity = unit.generated_identity
        if identity is None and not unit.user_edited and unit.origin != "user":
            identity = _unit_generated_identity(unit)
        if identity is not None:
            previous_by_content.setdefault(identity, []).append(i)
    counts = Counter(generated)
    matches = {
        i: old[0]
        for i, identity in enumerate(generated)
        if counts[identity] == 1 and len(old := previous_by_content.get(identity, [])) == 1
    }
    if len(matches) < len(units):
        # Judge fallback ambiguity against the full set, not by elimination.
        reserved = set(matches.values())
        for i, old_index in _unique_matches([
            [_carry_score(unit, old) if unit.type == old.type else 0.0 for old in previous_units]
            for unit in units
        ]).items():
            if i not in matches and old_index not in reserved:
                matches[i] = old_index
    new_units = [
        unit.model_copy(update={
            "key": unit_identity(source_hash, previous_units[matches[i]])
            if i in matches else uuid4().hex[:20],
            "generated_title": unit.title,
            "generated_identity": generated[i],
        })
        for i, unit in enumerate(units)
    ]
    matches = _unique_matches([
        [_carry_score(ch, old) for old in previous_chapters]
        for ch in chapters
    ])
    new_chapters = [
        ch.model_copy(update={
            "key": chapter_identity(source_hash, previous_chapters[matches[i]])
            if i in matches else uuid4().hex[:20],
            "generated_title": ch.title,
        })
        for i, ch in enumerate(chapters)
    ]
    return new_units, new_chapters


def load(root: Path, source_hash: str | None = None) -> RevisionStore:
    path = root / STORE_FILE
    if not path.is_file():
        return RevisionStore(source_hash=source_hash or "")
    store = RevisionStore.model_validate_json(path.read_text(encoding="utf-8"))
    if source_hash and store.source_hash != source_hash:
        return RevisionStore(source_hash=source_hash)
    return store


def save(root: Path, store: RevisionStore) -> None:
    checkpoint.atomic_write_json(root / STORE_FILE, store.model_dump(mode="json"))


def upsert(
    store: RevisionStore,
    *,
    kind: TargetKind,
    key: str,
    field: TargetField,
    value: str,
    original_value: str,
    note: str | None = None,
) -> Revision:
    """One active revision per target+field; the newest supersedes the rest."""
    for existing in store.revisions:
        if (
            existing.target.kind == kind
            and existing.target.key == key
            and existing.target.field == field
        ):
            store.revisions.remove(existing)
    revision = Revision(
        id=f"rev_{uuid4().hex[:12]}",
        target=RevisionTarget(kind=kind, key=key, field=field),
        value=value,
        original_value=original_value,
        note=note,
    )
    store.revisions.append(revision)
    return revision


def remove(store: RevisionStore, revision_id: str) -> bool:
    for revision in store.revisions:
        if revision.id == revision_id:
            store.revisions.remove(revision)
            return True
    return False


def hash_of(store: RevisionStore) -> str:
    return stable_hash([item.model_dump(mode="json") for item in store.revisions])


def _read_transcript(root: Path) -> Transcript | None:
    path = root / "transcript" / "transcript.json"
    if not path.is_file():
        return None
    return Transcript.model_validate_json(path.read_text(encoding="utf-8"))


def _read_package(root: Path) -> KnowledgePackage | None:
    path = root / "knowledge" / "knowledge.json"
    if not path.is_file():
        return None
    return KnowledgePackage.model_validate_json(path.read_text(encoding="utf-8"))


def resolve_target(
    root: Path, kind: TargetKind, key: str, field: TargetField
) -> tuple[str, str]:
    """Return ``(current_value, original_value)`` for an existing target."""
    if kind == "transcript":
        transcript = _read_transcript(root)
        if transcript is None:
            raise KeyError("transcript not found")
        for segment in transcript.segments:
            if (
                transcript_key(transcript.source_hash, segment.start_ms, segment.end_ms)
                == key
            ):
                return segment.text, segment.original_text or segment.text
        raise KeyError(f"no transcript segment matches {key}")
    package = _read_package(root)
    if package is None:
        raise KeyError("knowledge package not found")
    if kind == "unit":
        for unit in package.units:
            if unit_identity(package.source_hash, unit) == key:
                if field not in {"title", "summary", "detail"}:
                    raise KeyError(f"units support title/summary/detail, not {field}")
                return str(getattr(unit, field) or ""), str(getattr(unit, field) or "")
        raise KeyError(f"no unit matches {key}")
    if field != "title":
        raise KeyError("chapters support title only")
    for chapter in package.chapters:
        if chapter_identity(package.source_hash, chapter) == key:
            return chapter.title, chapter.title
    raise KeyError(f"no chapter matches {key}")


def add_edit(
    root: Path,
    *,
    kind: TargetKind,
    key: str,
    field: TargetField,
    value: str,
    note: str | None = None,
) -> Revision:
    value = value.strip()
    if not value:
        raise ValueError("revision value must not be empty")
    transcript = _read_transcript(root)
    package = _read_package(root)
    source_hash = (
        package.source_hash
        if package is not None
        else transcript.source_hash
        if transcript is not None
        else ""
    )
    store = load(root, source_hash)
    current, original = resolve_target(root, kind, key, field)
    previous = [
        item
        for item in store.revisions
        if item.target.kind == kind
        and item.target.key == key
        and item.target.field == field
    ]
    if previous:
        original = previous[-1].original_value
    revision = upsert(
        store,
        kind=kind,
        key=key,
        field=field,
        value=value,
        original_value=original,
        note=note,
    )
    save(root, store)
    return revision


def delete_edit(root: Path, revision_id: str) -> bool:
    transcript = _read_transcript(root)
    package = _read_package(root)
    source_hash = (
        package.source_hash
        if package is not None
        else transcript.source_hash
        if transcript is not None
        else ""
    )
    store = load(root, source_hash)
    removed = remove(store, revision_id)
    if removed:
        save(root, store)
    return removed



def apply_transcript(
    transcript: Transcript, store: RevisionStore
) -> tuple[Transcript, list[QualityIssue]]:
    """Return an effective copy.  Persisted ASR output is never modified."""
    by_key = {
        (item.target.key, item.target.field): item
        for item in store.revisions
        if item.target.kind == "transcript"
    }
    issues: list[QualityIssue] = []
    segments = []
    for segment in transcript.segments:
        key = transcript_key(transcript.source_hash, segment.start_ms, segment.end_ms)
        revision = by_key.pop((key, "text"), None)
        if revision is None:
            segments.append(segment)
            continue
        segments.append(
            segment.model_copy(
                update={
                    "text": revision.value,
                    "original_text": revision.original_value,
                    "revision_note": revision.note,
                }
            )
        )
    for (_, _), revision in by_key.items():
        issues.append(
            QualityIssue(
                code="revision_orphaned",
                message=(
                    "a transcript correction no longer matches any recognized "
                    "segment; review it under revisions"
                ),
                severity="warning",
                ref=revision.id,
            )
        )
    return transcript.model_copy(update={"segments": segments}), issues


def unit_revision_keys(store: RevisionStore) -> set[tuple[str, str]]:
    return {
        (item.target.key, item.target.field)
        for item in store.revisions
        if item.target.kind == "unit"
    }


def apply_package(
    package: KnowledgePackage, store: RevisionStore
) -> tuple[KnowledgePackage, list[QualityIssue]]:
    if package.source_hash != store.source_hash and store.revisions:
        return package, [
            QualityIssue(
                code="revision_source_mismatch",
                message="revision store belongs to another source; nothing applied",
                severity="warning",
            )
        ]

    issues: list[QualityIssue] = []
    pending = {
        (item.target.key, item.target.field): item for item in store.revisions
    }
    units = []
    for unit in package.units:
        key = unit_identity(package.source_hash, unit)
        updates: dict = {}
        for field in ("title", "summary", "detail"):
            revision = pending.pop((key, field), None)
            if revision is not None:
                updates[field] = revision.value
        if updates:
            updates.update(
                {"user_edited": True, "origin": "user"}
            )
            unit = unit.model_copy(update=updates)
        units.append(unit)

    chapters = []
    for chapter in package.chapters:
        key = chapter_identity(package.source_hash, chapter)
        revision = pending.pop((key, "title"), None)
        if revision is not None:
            chapter = chapter.model_copy(
                update={"title": revision.value, "title_origin": "user"}
            )
        chapters.append(chapter)

    for (_, field), revision in pending.items():
        if revision.target.kind in {"unit", "chapter"}:
            issues.append(
                QualityIssue(
                    code="revision_orphaned",
                    message=f"a {revision.target.kind} correction no longer matches rebuilt content",
                    severity="warning",
                    ref=revision.id,
                )
            )
    return (
        package.model_copy(update={"units": units, "chapters": chapters}),
        issues,
    )


def uncovered_edits(package: KnowledgePackage, store: RevisionStore) -> list[str]:
    """Ids whose manual edits are not reproducible from the revision store.

    Such edits would be lost on rebuild, so a normal rebuild must refuse.
    """
    keys = unit_revision_keys(store)
    chapter_keys = {
        (item.target.key, item.target.field)
        for item in store.revisions
        if item.target.kind == "chapter"
    }
    uncovered: list[str] = []
    for unit in package.units:
        if not unit.user_edited and unit.origin != "user":
            continue
        key = unit_identity(package.source_hash, unit)
        if not any((key, field) in keys for field in ("title", "summary", "detail")):
            uncovered.append(unit.id)
    for chapter in package.chapters:
        if chapter.title_origin != "user":
            continue
        key = chapter_identity(package.source_hash, chapter)
        if (key, "title") not in chapter_keys:
            uncovered.append(chapter.id)
    return uncovered


def statuses(
    store: RevisionStore,
    transcript: Transcript | None,
    package: KnowledgePackage | None,
) -> list[RevisionStatus]:
    transcript_keys = (
        {
            transcript_key(transcript.source_hash, segment.start_ms, segment.end_ms): segment
            for segment in transcript.segments
        }
        if transcript
        else {}
    )
    unit_keys = (
        {
            unit_identity(package.source_hash, unit): unit
            for unit in package.units
        }
        if package
        else {}
    )
    chapter_keys = (
        {
            chapter_identity(package.source_hash, chapter): chapter
            for chapter in package.chapters
        }
        if package
        else {}
    )
    by_target: dict[tuple[str, str], Revision] = {}
    for revision in store.revisions:
        by_target[(revision.target.key, revision.target.field)] = revision

    output: list[RevisionStatus] = []
    for revision in store.revisions:
        newer = by_target.get((revision.target.key, revision.target.field))
        label = ""
        status: Literal["active", "orphaned", "superseded"] = "active"
        if newer is not None and newer.id != revision.id:
            status = "superseded"
        elif revision.target.kind == "transcript":
            segment = transcript_keys.get(revision.target.key)
            if segment is None:
                status = "orphaned"
            elif revision.target.field == "text":
                label = segment.text[:60]
        elif revision.target.kind == "unit":
            unit = unit_keys.get(revision.target.key)
            if unit is None:
                status = "orphaned"
            else:
                value = getattr(unit, revision.target.field, "")
                label = str(value)[:60]
        else:
            chapter = chapter_keys.get(revision.target.key)
            if chapter is None:
                status = "orphaned"
            else:
                label = chapter.title[:60]
        output.append(
            RevisionStatus(
                id=revision.id,
                kind=revision.target.kind,
                field=revision.target.field,
                value=revision.value,
                note=revision.note,
                status=status,
                label=label,
            )
        )
    return output
