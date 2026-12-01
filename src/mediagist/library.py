"""Lightweight multi-project library metadata (pinning, tags, cross-project search)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import checkpoint, knowledge, manifest, revisions
from .timeutil import ms_to_hms

META_FILE = ".mediagist-library.json"
MAX_TAGS = 16
MAX_TAG_LEN = 32


def _clean_tags(tags: list[str] | None) -> list[str]:
    if tags is None:
        return []
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        tag = str(raw).strip()
        if not tag:
            continue
        if len(tag) > MAX_TAG_LEN:
            raise ValueError(f"tag exceeds {MAX_TAG_LEN} characters: {tag[:16]}...")
        key = tag.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(tag)
        if len(cleaned) >= MAX_TAGS:
            break
    return cleaned


def load_meta(root: Path) -> dict[str, dict[str, Any]]:
    path = root / META_FILE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    projects = data.get("projects") if isinstance(data, dict) else None
    if not isinstance(projects, dict):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for name, entry in projects.items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            continue
        result[name] = {
            "pinned": bool(entry.get("pinned", False)),
            "tags": [str(t) for t in (entry.get("tags") or []) if str(t).strip()],
        }
    return result


def save_meta(root: Path, projects: dict[str, dict[str, Any]]) -> None:
    checkpoint.atomic_write_json(
        root / META_FILE,
        {"schema_version": 1, "projects": projects},
    )


def update_project_meta(
    root: Path,
    name: str,
    *,
    pinned: bool | None = None,
    tags: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    meta = load_meta(root)
    existing = dict(meta.get(name) or {"pinned": False, "tags": []})
    if pinned is not None:
        existing["pinned"] = bool(pinned)
    if tags is not None:
        existing["tags"] = _clean_tags(tags)
    updated = {**meta, name: existing}
    save_meta(root, updated)
    return updated


def all_tags(meta: dict[str, dict[str, Any]]) -> list[str]:
    tags = {
        tag
        for entry in meta.values()
        for tag in (entry.get("tags") or [])
        if str(tag).strip()
    }
    return sorted(tags, key=str.casefold)


def sort_projects(
    rows: list[dict[str, Any]], meta: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for row in rows:
        entry = meta.get(row["name"]) or {}
        enriched.append({
            **row,
            "pinned": bool(entry.get("pinned", False)),
            "tags": list(entry.get("tags") or []),
        })
    return sorted(
        enriched,
        key=lambda item: (
            0 if item["pinned"] else 1,
            -(0 if not item.get("updated_at") else 1),
            str(item.get("name", "")).casefold(),
        ),
    )


def _snippet(text: str, needle: str, radius: int = 40) -> str:
    idx = text.casefold().find(needle)
    if idx < 0:
        return text[: radius * 2]
    start = max(0, idx - radius)
    end = min(len(text), idx + len(needle) + radius)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return f"{prefix}{text[start:end].strip()}{suffix}"


def search_library(
    root: Path,
    query: str,
    *,
    tag: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    needle = query.strip().casefold()
    if not needle:
        return []
    tag_needle = (tag or "").strip().casefold()
    meta = load_meta(root)
    hits: list[dict[str, Any]] = []

    for project_dir in sorted(root.iterdir()):
        if not project_dir.is_dir() or not (project_dir / "run.json").is_file():
            continue
        name = project_dir.name
        entry = meta.get(name) or {}
        proj_tags = [str(t) for t in (entry.get("tags") or [])]
        if tag_needle and tag_needle not in {t.casefold() for t in proj_tags}:
            continue
        if needle in name.casefold():
            hits.append({
                "project": name,
                "kind": "project",
                "title": name,
                "snippet": name,
                "ms": 0,
                "time": "00:00:00",
                "tags": proj_tags,
            })

        package_path = project_dir / "knowledge" / "knowledge.json"
        if package_path.is_file():
            try:
                package = knowledge.load(project_dir)
            except Exception:
                package = None
            if package is not None:
                for unit in package.units:
                    blob = " ".join(
                        part for part in (unit.title, unit.summary, unit.detail or "") if part
                    )
                    if needle in blob.casefold():
                        ms = next(
                            (ref.start_ms for ref in unit.evidence if ref.start_ms is not None),
                            0,
                        )
                        hits.append({
                            "project": name,
                            "kind": "unit",
                            "title": unit.title,
                            "snippet": _snippet(blob, needle),
                            "ms": ms,
                            "time": ms_to_hms(ms),
                            "tags": proj_tags,
                        })
                        if len(hits) >= limit:
                            return hits

        try:
            evidence = manifest.load(project_dir)
            transcript = knowledge.load_transcript(project_dir)
        except Exception:
            evidence = None
            transcript = None

        if evidence is not None and transcript is not None:
            store = revisions.load(project_dir, evidence.source.content_hash)
            effective, _ = revisions.apply_transcript(transcript, store)
            bm_by_key = {
                item.target.key: item.value
                for item in store.revisions
                if item.target.kind == "bookmark" and item.target.field == "note"
            }
            for seg in effective.segments:
                key = revisions.transcript_key(
                    evidence.source.content_hash, seg.start_ms, seg.end_ms
                )
                bm_note = bm_by_key.get(key)
                if bm_note and needle in bm_note.casefold():
                    hits.append({
                        "project": name,
                        "kind": "bookmark",
                        "title": "书签笔记",
                        "snippet": _snippet(f"{bm_note} · {seg.text}", needle),
                        "ms": seg.start_ms,
                        "time": ms_to_hms(seg.start_ms),
                        "tags": proj_tags,
                    })
                    if len(hits) >= limit:
                        return hits
                elif needle in seg.text.casefold():
                    hits.append({
                        "project": name,
                        "kind": "transcript",
                        "title": "转写片段",
                        "snippet": _snippet(seg.text, needle),
                        "ms": seg.start_ms,
                        "time": ms_to_hms(seg.start_ms),
                        "tags": proj_tags,
                    })
                    if len(hits) >= limit:
                        return hits
    return hits
