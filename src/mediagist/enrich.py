"""Semantic enrichment over the evidence timeline.

One pipeline, interchangeable backends: ``local`` and ``cloud`` both speak the
OpenAI-compatible chat protocol.  The backend name only selects a default
address and a credential rule, never a different code path.

The model is only allowed to cite ``block_id`` values that were handed to it.
Evidence times and transcript ids are expanded from our own data, so a model
cannot invent a citation.  Optional verbatim ``quote`` values narrow evidence
to the segments that actually contain the quote.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from . import checkpoint
from .config import Config
from .models import (
    Chapter,
    ComparisonRow,
    EvidenceManifest,
    EvidenceRef,
    KnowledgeUnit,
    Overview,
    QualityIssue,
    Relation,
    SlideInfo,
    Transcript,
    TranscriptSegment,
    Visual,
    VisualEdge,
)
from .timeutil import ms_to_hms

PROMPT_VERSION = "enrich-v3"
ALLOWED_UNIT_TYPES = {
    "concept",
    "claim",
    "mechanism",
    "method",
    "example",
    "evidence",
    "condition",
    "question",
}
ALLOWED_RELATIONS = {
    "solves",
    "steps_to",
    "supports",
    "limits",
    "contrasts",
    "example_of",
    "related",
}


class EnrichmentError(RuntimeError):
    pass


class EnrichmentCancelled(EnrichmentError):
    pass


def check_cancelled(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise EnrichmentCancelled("processing cancelled")


@dataclass
class Capabilities:
    context_chars: int = 128000
    json_mode: bool = True
    images: bool = False


class EnrichmentProvider(Protocol):
    name: str
    model: str
    capabilities: Capabilities

    def complete(self, system: str, user: str) -> str:
        """Return raw assistant text for one request."""


class OpenAICompatibleProvider:
    """Works against any OpenAI-compatible /v1/chat/completions endpoint."""

    name = "openai-compatible"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None,
        timeout_sec: float,
        max_retries: int,
        temperature: float,
        context_chars: int,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_sec = max(5.0, timeout_sec)
        self.max_retries = max(0, max_retries)
        self.temperature = temperature
        self.cancelled = cancelled
        self.request_count = 0
        self.request_limit: int | None = None
        self.capabilities = Capabilities(
            context_chars=context_chars, json_mode=True, images=False
        )

    def _request(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.capabilities.json_mode:
            payload["response_format"] = {"type": "json_object"}
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if self.api_key:
            request.add_header("Authorization", f"Bearer {self.api_key}")
        with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
            body = json.loads(response.read().decode("utf-8"))
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise EnrichmentError(
                f"unexpected response shape from {self.base_url}"
            ) from exc
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) if isinstance(part, dict) else str(part)
                for part in content
            )
        text = str(content).strip()
        if not text:
            raise EnrichmentError("model returned empty content")
        return text

    def complete(self, system: str, user: str) -> str:
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            check_cancelled(self.cancelled)
            if self.request_limit is not None and self.request_count >= self.request_limit:
                raise EnrichmentError("enrichment request budget exhausted during retry")
            try:
                self.request_count += 1
                return self._request(system, user)
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", "replace")[:400]
                except Exception:
                    pass
                hint = (
                    " (check base_url, model name and API key)"
                    if exc.code in {401, 403, 404}
                    else ""
                )
                last = EnrichmentError(f"HTTP {exc.code}{hint}: {detail}")
                if exc.code in {400, 401, 403, 404}:
                    break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last = EnrichmentError(f"cannot reach {self.base_url}: {exc}")
            except (ValueError, EnrichmentError) as exc:
                last = exc
            if attempt < self.max_retries:
                time.sleep(min(4, 2**attempt))
        raise EnrichmentError(str(last) if last else "model request failed")


def resolve_provider(
    cfg: Config, *, cancelled: Callable[[], bool] | None = None,
) -> EnrichmentProvider:
    backend = cfg.enrich.backend.strip().lower()
    if backend in {"", "none"}:
        raise EnrichmentError(
            "semantic enrichment is not configured; set [enrich].backend to "
            "local or cloud, or keep using the evidence-only skeleton"
        )
    if backend not in {"local", "cloud"}:
        raise EnrichmentError(
            f"unsupported enrichment backend {cfg.enrich.backend!r}; expected local or cloud"
        )
    base_url = cfg.enrich.base_url.strip()
    if backend == "local":
        base_url = base_url or "http://127.0.0.1:8080/v1"
    elif not base_url:
        raise EnrichmentError(
            "cloud backend needs [enrich].base_url; no vendor address is assumed"
        )
    if not cfg.enrich.model.strip():
        raise EnrichmentError("[enrich].model is required")
    api_key = os.environ.get(cfg.enrich.api_key_env) or None
    if backend == "cloud" and not api_key:
        raise EnrichmentError(
            f"cloud backend needs an API key in ${cfg.enrich.api_key_env}"
        )
    return OpenAICompatibleProvider(
        base_url=base_url,
        model=cfg.enrich.model,
        api_key=api_key,
        timeout_sec=cfg.enrich.timeout_sec,
        max_retries=cfg.enrich.max_retries,
        temperature=cfg.enrich.temperature,
        context_chars=cfg.enrich.context_chars,
        cancelled=cancelled,
    )


@dataclass
class Block:
    id: str
    start_ms: int
    end_ms: int
    segments: list[TranscriptSegment]
    slides: list[tuple[SlideInfo, int, int]]

def display_ranges(
    timeline: list[SlideInfo], duration_ms: int
) -> dict[str, list[tuple[int, int]]]:
    ranges: dict[str, list[tuple[int, int]]] = {}
    for index, slide in enumerate(timeline):
        end = timeline[index + 1].ts_ms if index + 1 < len(timeline) else duration_ms
        ranges.setdefault(slide.slide_id, []).append((slide.ts_ms, end))
    return ranges


def build_blocks(
    evidence: EvidenceManifest,
    transcript: Transcript,
    ocr: dict[str, dict],
    date_range: dict[str, list[tuple[int, int]]],
    cfg: Config,
) -> list[Block]:
    segments = sorted(transcript.segments, key=lambda item: item.start_ms)
    blocks: list[Block] = []
    current: list[TranscriptSegment] = []
    chars = 0

    def flush() -> None:
        nonlocal current, chars
        if not current:
            return
        start = current[0].start_ms
        end = max(segment.end_ms for segment in current)
        slides: list[tuple[SlideInfo, int, int]] = []
        for slide in evidence.slides:
            if slide.status == "filtered":
                continue
            overlaps = [
                (max(start, a), min(end, b))
                for a, b in date_range.get(slide.slide_id, [])
                if max(start, a) < min(end, b)
            ]
            if overlaps:
                slides.append((slide, overlaps[0][0], overlaps[0][1]))
        slides.sort(key=lambda item: item[1])
        blocks.append(
            Block(
                id=f"b{len(blocks) + 1:04d}",
                start_ms=start,
                end_ms=end,
                segments=list(current),
                slides=slides[:4],
            )
        )
        current = []
        chars = 0

    for segment in segments:
        size = len(segment.text.strip()) + 16
        too_big = current and chars + size > cfg.enrich.block_chars
        too_long = (
            current
            and segment.end_ms - current[0].start_ms >= cfg.enrich.block_seconds * 1000
        )
        if too_big or too_long:
            flush()
        current.append(segment)
        chars += size
    flush()
    return blocks


def _block_payload(block: Block, ocr: dict[str, dict]) -> dict[str, Any]:
    return {
        "block_id": block.id,
        "time": f"{ms_to_hms(block.start_ms)}-{ms_to_hms(block.end_ms)}",
        "transcript": "".join(segment.text for segment in block.segments).strip(),
        "slides": [
            {
                "slide_id": slide.slide_id,
                "text": str(ocr.get(slide.slide_id, {}).get("text", "")).strip()[:400],
            }
            for slide, _, _ in block.slides
            if str(ocr.get(slide.slide_id, {}).get("text", "")).strip()
        ],
    }


SYSTEM_PROMPT = """你是严谨的学习材料编辑。你只能依据用户给出的证据块写作，不得补充外部事实，也不得推断没有说出的原因或结果。

只输出一个 JSON 对象，不要 Markdown，不要解释。结构：
{
  "overview": {"thesis": "", "key_questions": [], "takeaways": [], "limits": [], "block_ids": []},
  "chapters": [{
    "title": "", "summary": "", "block_ids": [],
    "units": [{"type": "concept|claim|mechanism|method|example|evidence|condition|question",
               "title": "", "summary": "", "detail": "", "conditions": [],
               "status": "supported|uncertain", "block_ids": [], "quote": ""}],
    "relations": [{"source_title": "", "target_title": "",
                   "type": "solves|steps_to|supports|limits|contrasts|example_of|related",
                   "note": "", "block_ids": []}],
    "visuals": [{"kind": "steps", "title": "", "block_ids": [], "steps": []},
                {"kind": "comparison", "title": "", "block_ids": [],
                 "columns": [], "rows": [{"label": "", "values": []}]},
                {"kind": "relations", "title": "", "block_ids": [],
               "nodes": [], "edges": [{"source": "", "target": "", "label": ""}]}]
  }]
}

规则：
- 每个章节、单元、关系、图示都必须给出 block_ids，且只能使用输入中存在的 block_id。
- 每个单元必须提供 quote：逐字片段，最多 60 字，必须能在证据块原文中逐字找到；不要改写。找不到逐字依据就不要生成这个单元。
- quote 必须直接复制识别原文，包括其中的错字；不要拿润色后的摘要充当引文。
- 证据不足时不要写确定结论；用 status="uncertain" 并在 detail 说明缺什么。
- 识别结果可能有错字或单位异常；不要把可疑数字写成确定知识。统计、预测和计划要注明是讲者说法，保留“不到、超过、可能、希望”等限定词。
- 不要把时间先后、共同出现写成因果。只有明确步骤才用 steps；只有明确比较维度才用 comparison；只有明确关系才用 relations；否则不要生成图示。
- 章节标题要概括主题，不要用“第一部分”“视频开头”这类空标题。
- 每章 1-6 个互不重复的单元，证据少时只写一个；不要为了凑类型把同一结论改名为概念、例子和机制。
- 优先保留材料明确讲出的组成、机制、限制、里程碑与未来计划，不用空泛总结替代具体信息。
- 简体中文输出，术语保留原文。"""


def _user_prompt(blocks: list[Block], ocr: dict[str, dict], language: str) -> str:
    payload = [_block_payload(block, ocr) for block in blocks]
    return (
        f"输出语言：{language}\n"
        f"证据块（共 {len(blocks)} 个）：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n请为这些证据块生成总览、章节、单元、关系与必要图示。"
    )


def _parse_json(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        cleaned = cleaned.rsplit("```", 1)[0]
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise EnrichmentError(f"model did not return valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise EnrichmentError("model response must be a JSON object")
    return payload


class _Builder:
    def __init__(
        self,
        evidence: EvidenceManifest,
        blocks: list[Block],
        date_range: dict[str, list[tuple[int, int]]],
    ) -> None:
        self.evidence = evidence
        self.by_id = {block.id: block for block in blocks}
        self.date_range = date_range
        self.issues: list[QualityIssue] = []
        self.chapters: list[Chapter] = []
        self.units: list[KnowledgeUnit] = []
        self.relations: list[Relation] = []
        self.visuals: list[Visual] = []
        self.overview_blocks: list[Block] = []
        self.overview: Overview | None = None
        self.theses: list[str] = []
        self.allowed_ids = set(self.by_id)

    def _block_ids(self, payload: dict) -> list[str]:
        ids = payload.get("block_ids") or []
        if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
            raise EnrichmentError("block_ids must be a list of block identifiers")
        unknown = set(ids) - self.allowed_ids
        if unknown:
            raise EnrichmentError(f"response cited block not supplied in this request: {sorted(unknown)}")
        return list(dict.fromkeys(ids))

    def _refs(self, block_ids: list[str], quote: str, owner: str) -> list[EvidenceRef]:
        selected: list[Block] = []
        for block_id in block_ids:
            block = self.by_id.get(block_id)
            if block is None:
                raise EnrichmentError(f"{owner} cited unknown block {block_id!r}")
            selected.append(block)
        refs: list[EvidenceRef] = []
        quote = "".join(quote.split())
        narrowed = False
        if quote:
            for block in selected:
                # ASR boundaries are not sentence boundaries. Match against the
                # contiguous text and map exact character spans back to segments.
                texts = ["".join(segment.text.split()) for segment in block.segments]
                spans = [match.span() for match in re.finditer(re.escape(quote), "".join(texts))]
                offset = 0
                matches = []
                for segment, text in zip(block.segments, texts):
                    end = offset + len(text)
                    if any(offset < right and end > left for left, right in spans):
                        matches.append(segment)
                    offset = end
                if matches:
                    refs.extend(
                        EvidenceRef(
                            kind="transcript",
                            ref_id=segment.id,
                            start_ms=segment.start_ms,
                            end_ms=segment.end_ms,
                        )
                        for segment in matches
                    )
                    narrowed = True
                    lower = min(segment.start_ms for segment in matches) - 3000
                    upper = max(segment.end_ms for segment in matches) + 3000
                    for slide, start, end in block.slides:
                        if max(start, lower) < min(end, upper):
                            refs.append(
                                EvidenceRef(
                                    kind="slide",
                                    ref_id=slide.slide_id,
                                    start_ms=max(start, lower, block.start_ms),
                                    end_ms=min(end, upper, block.end_ms),
                                )
                            )
            if narrowed:
                return refs
            self.issues.append(
                QualityIssue(
                    code="quote_not_found",
                    message=f"{owner} quote was not found verbatim; widened to the whole block",
                    severity="warning",
                    ref=owner,
                )
            )
            refs = []
        for block in selected:
            refs.extend(
                EvidenceRef(
                    kind="transcript",
                    ref_id=segment.id,
                    start_ms=segment.start_ms,
                    end_ms=segment.end_ms,
                )
                for segment in block.segments
            )
            for slide, start, end in block.slides:
                refs.append(
                    EvidenceRef(
                        kind="slide",
                        ref_id=slide.slide_id,
                        start_ms=max(start, block.start_ms),
                        end_ms=min(end, block.end_ms),
                    )
                )
        deduped: dict[tuple, EvidenceRef] = {}
        for ref in refs:
            deduped[(ref.kind, ref.ref_id, ref.start_ms, ref.end_ms)] = ref
        return list(deduped.values())

    def _span(self, block_ids: list[str]) -> tuple[int, int]:
        blocks = [self.by_id[item] for item in block_ids if item in self.by_id]
        if not blocks:
            return 0, 0
        return min(b.start_ms for b in blocks), max(b.end_ms for b in blocks)

    def add(self, payload: dict[str, Any], allowed_ids: set[str] | None = None) -> None:
        self.allowed_ids = allowed_ids if allowed_ids is not None else set(self.by_id)
        overview = payload.get("overview") or {}
        if isinstance(overview, dict):
            self._add_overview(overview)
        for chapter_payload in payload.get("chapters") or []:
            if isinstance(chapter_payload, dict):
                self._add_chapter(chapter_payload)

    def _add_overview(self, payload: dict) -> None:
        block_ids = self._block_ids(payload)
        if not block_ids:
            return
        evidence = self._refs(block_ids, "", "overview")
        thesis = str(payload.get("thesis", "")).strip()
        if thesis and thesis not in self.theses:
            self.theses.append(thesis)
        if self.overview is None:
            self.overview = Overview(
                thesis=str(payload.get("thesis", "")).strip(),
                evidence=evidence,
            )
        self.overview.key_questions = _merge(
            self.overview.key_questions, payload.get("key_questions"), 8
        )
        self.overview.takeaways = _merge(
            self.overview.takeaways, payload.get("takeaways"), 12
        )
        self.overview.limits = _merge(
            self.overview.limits, payload.get("limits"), 12
        )
        self.overview.evidence = _merge_refs(self.overview.evidence, evidence)
        self.overview_blocks.extend(
            self.by_id[item] for item in block_ids if item in self.by_id
        )

    def _add_chapter(self, payload: dict) -> None:
        block_ids = self._block_ids(payload)
        title = " ".join(str(payload.get("title", "")).split())
        raw_units = [unit for unit in payload.get("units") or [] if isinstance(unit, dict)]
        if not block_ids or not title or not raw_units:
            return
        start, end = self._span(block_ids)
        if end <= start:
            return
        chapter_id = f"chapter_{len(self.chapters) + 1:04d}"
        chapter = Chapter(
            id=chapter_id,
            title=title[:80],
            summary=" ".join(str(payload.get("summary", "")).split()) or None,
            start_ms=start,
            end_ms=end,
            title_origin="model",
        )
        unit_ids: list[str] = []
        unit_titles: dict[str, str] = {}
        for raw in raw_units[:8]:
            unit = self._add_unit(raw, chapter_id)
            if unit is None:
                continue
            if unit.title.casefold() in unit_titles:
                self.issues.append(
                    QualityIssue(
                        code="duplicate_unit",
                        message=f"dropped duplicate unit {unit.title!r}",
                        severity="info",
                        ref=unit.id,
                    )
                )
                self.units.remove(unit)
                continue
            unit_titles[unit.title.casefold()] = unit.id
            unit_ids.append(unit.id)
        if not unit_ids:
            return
        chapter.unit_ids = unit_ids
        self.chapters.append(chapter)
        for unit_id in unit_ids:
            self.relations.append(
                Relation(
                    id=f"rel_{len(self.relations) + 1:05d}",
                    source_id=unit_id,
                    target_id=chapter_id,
                    type="part_of",
                    origin="structure",
                    note="章节归类，不代表语义依赖",
                )
            )
        self._add_relations(payload.get("relations") or [], chapter_id, unit_titles)
        self._add_visuals(payload.get("visuals") or [], chapter_id)

    def _add_unit(self, payload: dict, chapter_id: str) -> KnowledgeUnit | None:
        block_ids = self._block_ids(payload)
        title = " ".join(str(payload.get("title", "")).split())
        summary = " ".join(str(payload.get("summary", "")).split())
        if not block_ids or not title or not summary:
            return None
        unit_id = f"unit_{len(self.units) + 1:05d}"
        quote = str(payload.get("quote", "") or "").strip()
        if not quote:
            self.issues.append(
                QualityIssue(
                    code="unit_without_quote",
                    message=f"unit {title!r} has no verbatim quote; evidence stays block-wide",
                    severity="warning",
                    ref=unit_id,
                )
            )
        evidence = self._refs(block_ids, quote, unit_id)
        if not evidence:
            return None
        unit_type = str(payload.get("type", "concept")).strip()
        if unit_type not in ALLOWED_UNIT_TYPES:
            self.issues.append(
                QualityIssue(
                    code="unknown_unit_type",
                    message=f"unit {title!r} had unknown type {unit_type!r}; stored as concept",
                    severity="info",
                )
            )
            unit_type = "concept"
        status = str(payload.get("status", "supported"))
        if status not in {"supported", "uncertain", "unsupported"}:
            status = "uncertain"
        if status == "supported" and (
            not quote or any(issue.code == "quote_not_found" and issue.ref == unit_id for issue in self.issues)
        ):
            status = "uncertain"
        unit = KnowledgeUnit(
            id=unit_id,
            chapter_id=chapter_id,
            type=unit_type,  # type: ignore[arg-type]
            title=title[:120],
            summary=summary,
            detail=(str(payload.get("detail", "")).strip() or None),
            conditions=[
                " ".join(str(item).split())
                for item in payload.get("conditions") or []
                if str(item).strip()
            ][:8],
            evidence=evidence,
            origin="model",
            status=status,  # type: ignore[arg-type]
        )
        self.units.append(unit)
        return unit

    def _add_relations(
        self, payload: list, chapter_id: str, unit_titles: dict[str, str]
    ) -> None:
        for raw in payload[:16]:
            if not isinstance(raw, dict):
                continue
            source = unit_titles.get(str(raw.get("source_title", "")).casefold())
            target = unit_titles.get(str(raw.get("target_title", "")).casefold())
            relation_type = str(raw.get("type", ""))
            block_ids = self._block_ids(raw)
            if (
                source is None
                or target is None
                or source == target
                or relation_type not in ALLOWED_RELATIONS
                or not block_ids
            ):
                self.issues.append(
                    QualityIssue(
                        code="relation_dropped",
                        message="a model relation lacked resolvable endpoints or evidence",
                        severity="info",
                    )
                )
                continue
            self.relations.append(
                Relation(
                    id=f"rel_{len(self.relations) + 1:05d}",
                    source_id=source,
                    target_id=target,
                    type=relation_type,  # type: ignore[arg-type]
                    evidence=self._refs(
                        block_ids, "", f"rel_{len(self.relations) + 1:05d}"
                    ),
                    origin="model",
                    note=str(raw.get("note", "")).strip() or None,
                )
            )

    def _add_visuals(self, payload: list, chapter_id: str) -> None:
        for raw in payload[:4]:
            if not isinstance(raw, dict):
                continue
            block_ids = self._block_ids(raw)
            visual_id = f"visual_{len(self.visuals) + 1:05d}"
            if not block_ids:
                continue
            kind = str(raw.get("kind", ""))
            try:
                if kind == "steps":
                    visual = Visual(
                        id=visual_id,
                        chapter_id=chapter_id,
                        kind="steps",
                        title=raw.get("title") or "步骤",
                        steps=raw.get("steps") or [],
                        evidence=self._refs(block_ids, "", visual_id),
                    )
                elif kind == "comparison":
                    visual = Visual(
                        id=visual_id,
                        chapter_id=chapter_id,
                        kind="comparison",
                        title=raw.get("title") or "对比",
                        columns=raw.get("columns") or [],
                        rows=[
                            ComparisonRow.model_validate(row)
                            for row in raw.get("rows") or []
                            if isinstance(row, dict)
                        ],
                        evidence=self._refs(block_ids, "", visual_id),
                    )
                elif kind == "relations":
                    visual = Visual(
                        id=visual_id,
                        chapter_id=chapter_id,
                        kind="relations",
                        title=raw.get("title") or "关系",
                        nodes=raw.get("nodes") or [],
                        edges=[
                            VisualEdge.model_validate(edge)
                            for edge in raw.get("edges") or []
                            if isinstance(edge, dict)
                        ],
                        evidence=self._refs(block_ids, "", visual_id),
                    )
                else:
                    continue
            except ValueError as exc:
                self.issues.append(
                    QualityIssue(
                        code="visual_dropped",
                        message=f"invalid {kind} visual dropped: {exc}",
                        severity="warning",
                        ref=visual_id,
                    )
                )
                continue
            self.visuals.append(visual)

    def merge_chapters(self) -> None:
        """Join adjacent same-title chapters without inventing continuity."""
        merged: list[Chapter] = []
        for chapter in self.chapters:
            if (
                merged
                and merged[-1].title.casefold() == chapter.title.casefold()
                and chapter.start_ms - merged[-1].end_ms < 60_000
            ):
                merged[-1].end_ms = max(merged[-1].end_ms, chapter.end_ms)
                merged[-1].unit_ids.extend(chapter.unit_ids)
                for unit in self.units:
                    if unit.chapter_id == chapter.id:
                        unit.chapter_id = merged[-1].id
                for visual in self.visuals:
                    if visual.chapter_id == chapter.id:
                        visual.chapter_id = merged[-1].id
                continue
            merged.append(chapter)
        self.chapters = merged
        # Drop structural relations that still point at merged-away chapters.
        known = {chapter.id for chapter in self.chapters}
        known |= {unit.id for unit in self.units}
        self.relations = [
            relation
            for relation in self.relations
            if relation.source_id in known and relation.target_id in known
        ]
        for index, relation in enumerate(self.relations, start=1):
            relation.id = f"rel_{index:05d}"

    def finish(self) -> tuple[Overview | None, list[Chapter], list[KnowledgeUnit], list[Relation], list[Visual]]:
        self.merge_chapters()
        if self.overview is not None and self.theses:
            self.overview.thesis = self.theses[0] if len(self.theses) == 1 else (
                "分段主题（按原片顺序）：\n" + "\n".join(f"{i}. {text}" for i, text in enumerate(self.theses, 1))
            )
        if self.overview is not None and self.overview_blocks:
            start = min(block.start_ms for block in self.overview_blocks)
            end = max(block.end_ms for block in self.overview_blocks)
            if end > start:
                self.overview.limits = _merge(
                    self.overview.limits,
                    [
                        f"总览依据 {ms_to_hms(start)}–{ms_to_hms(end)} 的内容归纳，"
                        "仍需抽查原片确认"
                    ],
                    12,
                )
        return (
            self.overview,
            self.chapters,
            self.units,
            self.relations,
            self.visuals,
        )


def _merge(existing: list[str], incoming: Any, cap: int) -> list[str]:
    output = list(existing)
    for item in incoming or []:
        text = " ".join(str(item).split())
        if text and text not in output:
            output.append(text)
    return output[:cap]


def _merge_refs(existing: list[EvidenceRef], incoming: list[EvidenceRef]) -> list[EvidenceRef]:
    seen = {(ref.kind, ref.ref_id, ref.start_ms, ref.end_ms) for ref in existing}
    for ref in incoming:
        key = (ref.kind, ref.ref_id, ref.start_ms, ref.end_ms)
        if key not in seen:
            existing.append(ref)
            seen.add(key)
    return existing


@dataclass
class EnrichmentResult:
    overview: Overview | None
    chapters: list[Chapter]
    units: list[KnowledgeUnit]
    relations: list[Relation]
    visuals: list[Visual]
    quality: list[QualityIssue]
    coverage: dict[str, int]
    usage: dict[str, int]


def enrich(
    evidence: EvidenceManifest,
    transcript: Transcript,
    ocr: dict[str, dict],
    provider: EnrichmentProvider,
    cfg: Config,
    *,
    root: Path | None = None,
    timeline: list[SlideInfo] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> EnrichmentResult:
    if not transcript.segments:
        raise EnrichmentError("no transcript segments to enrich")
    timeline = timeline or sorted(evidence.slides, key=lambda slide: slide.ts_ms)
    ranges = display_ranges(timeline, evidence.duration_ms)
    blocks = build_blocks(evidence, transcript, ocr, ranges, cfg)
    if not blocks:
        raise EnrichmentError("no evidence blocks to enrich")
    total = len(blocks)
    limit = cfg.enrich.max_blocks if cfg.enrich.max_blocks > 0 else total
    selected = blocks[:limit]
    context_chars = min(cfg.enrich.context_chars, provider.capabilities.context_chars)
    # Pack by the actual prompt size, including OCR and the system prompt.
    groups: list[list[Block]] = []
    group: list[Block] = []
    for block in selected:
        candidate = [*group, block]
        if group and (
            len(candidate) > max(1, cfg.enrich.max_blocks_per_call)
            or len(SYSTEM_PROMPT) + len(_user_prompt(candidate, ocr, cfg.enrich.language)) > context_chars
        ):
            groups.append(group)
            group = []
        group.append(block)
        if len(SYSTEM_PROMPT) + len(_user_prompt(group, ocr, cfg.enrich.language)) > context_chars:
            raise EnrichmentError("one evidence block exceeds context_chars; reduce block_chars or split the oversized transcript segment")
    if group:
        groups.append(group)
    builder = _Builder(evidence, selected, ranges)
    quality: list[QualityIssue] = []
    calls = 0
    sent = 0
    input_chars = output_chars = 0
    request_start = getattr(provider, "request_count", 0)
    if isinstance(provider, OpenAICompatibleProvider):
        provider.request_limit = request_start + cfg.enrich.max_calls

    def requests_used() -> int:
        return getattr(provider, "request_count", calls) - request_start

    for group in groups:
        check_cancelled(cancelled)
        if requests_used() >= cfg.enrich.max_calls:
            quality.append(
                QualityIssue(
                    code="enrichment_budget",
                    message=(
                        f"stopped after {requests_used()} model requests (including retries); "
                        f"{len(selected) - sent} blocks were not processed"
                    ),
                    severity="warning",
                )
            )
            break
        user = _user_prompt(group, ocr, cfg.enrich.language)
        before_request = requests_used()
        raw = provider.complete(SYSTEM_PROMPT, user)
        check_cancelled(cancelled)
        calls += 1
        sent += len(group)
        input_chars += (len(SYSTEM_PROMPT) + len(user)) * (requests_used() - before_request)
        output_chars += len(raw)
        if root is not None:
            checkpoint.atomic_write_json(
                root / "enrich" / f"call_{calls:04d}.request.json",
                {"system": SYSTEM_PROMPT, "user": user, "model": provider.model},
            )
            checkpoint.atomic_write_json(
                root / "enrich" / f"call_{calls:04d}.response.json",
                {"raw": raw},
            )
        payload = _parse_json(raw)
        builder.add(payload, {block.id for block in group})

    if limit < total:
        quality.append(
            QualityIssue(
                code="enrichment_limited",
                message=(
                    f"only the first {limit} of {total} evidence blocks were enriched; "
                    "raise [enrich].max_blocks or set it to 0 for full coverage"
                ),
                severity="warning",
            )
        )
    overview, chapters, units, relations, visuals = builder.finish()
    if not chapters or not units:
        raise EnrichmentError("model produced no usable chapters or units")
    if quality:
        builder.issues = [*quality, *builder.issues]
    body_segments = {ref.ref_id for unit in units for ref in unit.evidence if ref.kind == "transcript"}
    used = sum(any(segment.id in body_segments for segment in block.segments) for block in blocks)
    return EnrichmentResult(
        overview=overview,
        chapters=chapters,
        units=units,
        relations=relations,
        visuals=visuals,
        quality=builder.issues,
        coverage={"blocks_total": total, "blocks_sent": sent, "blocks_used": used},
        usage={"calls": requests_used(), "input_chars": input_chars, "output_chars": output_chars},
    )
