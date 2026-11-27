"""Import a course2md note directory as an external transcript.

Only the frozen raw timeline is read: ``manifest.json`` identifies the note,
``meta.json`` describes the source page, and ``timeline.jsonl`` carries the
original speech events.  ``document.json`` holds processed prose and is never
read, and paths named inside JSON content are never followed — only the fixed
filenames above are opened.  The schema check validates fields only; it does
not prove which course2md binary produced the note.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from urllib.parse import urlsplit

from ..config import Config
from ..fingerprint import file_hash, source_info
from ..models import QualityIssue, Transcript
from ..project import process
from ..transcribe import TranscriptError, save_external_transcript

UPSTREAM_SCHEMA = 2
DURATION_TOLERANCE_MS = 1000
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _read_json_object(path: Path, label: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TranscriptError(f"cannot read course2md {label}: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise TranscriptError(f"course2md {label} is not a JSON object: {path}")
    return payload


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _speech_cues(timeline_path: Path) -> list[tuple[int, int, str]]:
    """Raw speech events as ``(start_ms, end_ms, text)`` cues, text verbatim."""
    try:
        lines = timeline_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise TranscriptError(f"cannot read course2md timeline: {timeline_path}: {exc}") from exc
    cues: list[tuple[int, int, str]] = []
    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError as exc:
            raise TranscriptError(
                f"course2md timeline line {lineno} is not valid JSON: {exc}"
            ) from exc
        if not isinstance(event, dict) or event.get("type") != "speech":
            continue
        start = _finite_number(event.get("start"))
        end = _finite_number(event.get("end"))
        text = event.get("text")
        if start is None or end is None:
            raise TranscriptError(
                f"course2md timeline line {lineno} has a non-finite start/end"
            )
        if not isinstance(text, str) or not text.strip():
            raise TranscriptError(f"course2md timeline line {lineno} has no text")
        cues.append((round(start * 1000), round(end * 1000), text))
    if not cues:
        raise TranscriptError("course2md timeline contains no speech events")
    return cues


def _clamp_tail(
    cues: list[tuple[int, int, str]], duration_ms: int
) -> tuple[list[tuple[int, int, str]], QualityIssue | None]:
    """Clamp speech that drifts past the container duration.

    Allow up to one second of observed subtitle tail drift. A cue starting at
    or past the media end, or ending beyond this tolerance, is invalid.
    """
    normalized: list[tuple[int, int, str]] = []
    clamped = 0
    for start_ms, end_ms, text in cues:
        if start_ms >= duration_ms:
            raise TranscriptError(
                f"course2md speech event starts beyond the media duration: {start_ms} ms"
            )
        if end_ms > duration_ms:
            if end_ms - duration_ms > DURATION_TOLERANCE_MS:
                raise TranscriptError(
                    f"course2md speech event ends beyond the media duration: {end_ms} ms"
                )
            end_ms = duration_ms
            clamped += 1
        normalized.append((start_ms, end_ms, text))
    if not normalized:
        raise TranscriptError("course2md timeline contains no usable speech events")
    if not clamped:
        return normalized, None
    return normalized, QualityIssue(
        code="course2md_tail_clamp",
        message=(
            f"course2md speech events past the media duration: "
            f"{clamped} clamped"
        ),
        severity="warning",
    )


def _origin_url(value: object) -> str | None:
    """Keep only http(s) URLs with a hostname and no embedded credentials."""
    if not isinstance(value, str):
        return None
    try:
        parts = urlsplit(value)
    except ValueError:
        return None
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return None
    if parts.username or parts.password:
        return None
    return value


def _verified_receipt(receipt: Path, task_id: str, media: Path) -> dict:
    """Validate run.json plus its media.sha256 marker; never skip silently."""
    payload = _read_json_object(receipt, "receipt")
    if payload.get("success") is not True:
        raise TranscriptError(f"course2md receipt does not report success: {receipt}")
    if payload.get("task_id") != task_id:
        raise TranscriptError("course2md receipt task_id does not match the note manifest")
    marker = receipt.parent / "media.sha256"
    try:
        recorded = marker.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise TranscriptError(f"course2md media marker unreadable: {marker}: {exc}") from exc
    if len(recorded) != 64 or not set(recorded) <= _HEX_DIGITS:
        raise TranscriptError(f"course2md media marker is not a full SHA-256: {marker}")
    if recorded.lower() != file_hash(media):
        raise TranscriptError("course2md media marker does not match the given media file")
    return payload


def _non_blank(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def import_course2md(
    note_dir: Path,
    media: Path,
    output_dir: Path,
    cfg: Config,
    *,
    receipt: Path | None = None,
) -> Transcript:
    """Import the raw course2md timeline for *media* into a mediagist project."""
    note_dir = note_dir.expanduser()
    if not note_dir.is_dir():
        raise TranscriptError(f"course2md note directory not found: {note_dir}")
    manifest_payload = _read_json_object(note_dir / "manifest.json", "manifest")
    if manifest_payload.get("schema") != UPSTREAM_SCHEMA:
        raise TranscriptError(
            f"unsupported course2md manifest schema: {manifest_payload.get('schema')!r}"
        )
    task_id = _non_blank(manifest_payload.get("task_id"))
    if task_id is None:
        raise TranscriptError("course2md manifest has no task_id")

    timeline_path = note_dir / "timeline.jsonl"
    cues = _speech_cues(timeline_path)
    input_sha256 = file_hash(timeline_path)

    media = media.expanduser().resolve()
    try:
        probed = source_info(media)
    except (OSError, RuntimeError) as exc:
        raise TranscriptError(f"cannot probe media {media}: {exc}") from exc
    if not probed.has_video:
        raise TranscriptError(f"media has no video stream: {media}")
    if probed.duration_ms <= 0:
        raise TranscriptError(f"media duration is zero: {media}")

    meta_path = note_dir / "meta.json"
    meta = _read_json_object(meta_path, "meta") if meta_path.is_file() else {}
    meta_duration = _finite_number(meta.get("duration"))
    if meta_duration is not None and meta_duration > 0:
        meta_duration_ms = round(meta_duration * 1000)
        if abs(meta_duration_ms - probed.duration_ms) > DURATION_TOLERANCE_MS:
            raise TranscriptError(
                f"course2md meta duration ({meta_duration_ms} ms) does not match "
                f"the media duration ({probed.duration_ms} ms)"
            )

    receipt_payload = (
        _verified_receipt(receipt.expanduser(), task_id, media)
        if receipt is not None
        else None
    )

    # Resolved before creating the project so a missing parser never leaves
    # a half-imported project behind.
    from ..subtitles import SubtitleError, segments_from_cues

    cues, tail_issue = _clamp_tail(cues, probed.duration_ms)
    try:
        segments = segments_from_cues(cues, probed.duration_ms)
    except SubtitleError as exc:
        raise TranscriptError(f"invalid course2md timeline cues: {exc}") from exc

    evidence = process(media, output_dir, cfg, resume=True, force=False)
    if evidence.source.content_hash != probed.content_hash or evidence.duration_ms != probed.duration_ms:
        raise TranscriptError("media changed during course2md import")

    request_config: dict = {
        "upstream_schema": UPSTREAM_SCHEMA,
        "upstream_task_id": task_id,
    }
    if receipt_payload is not None:
        request_config["media_verified"] = True
        transcript_source = _non_blank(receipt_payload.get("transcript_source"))
        if transcript_source is not None:
            request_config["transcript_source"] = transcript_source
        origin = _origin_url(meta.get("webpage_url"))
        if origin is not None:
            request_config["origin_url"] = origin
        for key, meta_key in (
            ("title", "title"),
            ("author", "uploader"),
            ("platform_id", "id"),
            ("extractor", "extractor"),
        ):
            value = _non_blank(meta.get(meta_key))
            if value is not None:
                request_config[key] = value
    else:
        request_config["attribution"] = "course2md 原始时间线（媒体由用户指定）"

    transcript = Transcript(
        source_hash=evidence.source.content_hash,
        provider="course2md",
        model="原始时间线",
        language=None,
        request_config=request_config,
        segments=segments,
        quality=[tail_issue] if tail_issue is not None else [],
    )
    return save_external_transcript(
        output_dir.expanduser().resolve(),
        transcript,
        input_sha256=input_sha256,
        force=False,
        resume=True,
    )


def list_notes(library_root: Path, *, max_depth: int = 3) -> list[dict]:
    """Read-only scan of published course2md note folders under *library_root*.

    Skips hidden directories and symlinks escaping *library_root*.  Never follows
    paths stored inside JSON payloads.
    """
    root = library_root.expanduser().resolve()
    if not root.is_dir():
        return []

    notes: list[dict] = []

    def scan(directory: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = sorted(directory.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        manifest_path = directory / "manifest.json"
        timeline_path = directory / "timeline.jsonl"
        if manifest_path.is_file() and timeline_path.is_file():
            try:
                manifest_payload = _read_json_object(manifest_path, "manifest")
                task_id = _non_blank(manifest_payload.get("task_id"))
                if manifest_payload.get("schema") == UPSTREAM_SCHEMA and task_id is not None:
                    meta_path = directory / "meta.json"
                    meta = _read_json_object(meta_path, "meta") if meta_path.is_file() else {}
                    duration = _finite_number(meta.get("duration"))
                    speech_count = sum(
                        1
                        for line in timeline_path.read_text(encoding="utf-8").splitlines()
                        if line.strip() and '"speech"' in line
                    )
                    notes.append(
                        {
                            "note_dir": str(directory),
                            "task_id": task_id,
                            "title": _non_blank(meta.get("title")) or directory.name,
                            "extractor": _non_blank(meta.get("extractor")) or "local",
                            "duration_ms": round(duration * 1000) if duration and duration > 0 else None,
                            "speech_count": speech_count,
                        }
                    )
            except (TranscriptError, OSError):
                pass
            return
        for entry in entries:
            if entry.name.startswith(".") or not entry.is_dir():
                continue
            try:
                resolved = entry.resolve()
            except OSError:
                continue
            if resolved != root and root not in resolved.parents:
                continue
            scan(resolved, depth + 1)

    scan(root, 0)
    return notes
