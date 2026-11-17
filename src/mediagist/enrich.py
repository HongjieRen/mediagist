"""Semantic enrichment over the evidence timeline.

One pipeline, interchangeable backends: ``local`` and ``cloud`` both speak the
OpenAI-compatible chat protocol.  The backend name only selects a default
address and a credential rule, never a different code path.

The model does one thing per request: extract concrete knowledge points from
the evidence blocks it was handed.  It never writes chapters, relations or
diagrams — those come from the deterministic skeleton or stay absent.  Every
accepted unit must carry a verbatim ``quote`` that we can locate in the cited
block's own transcript text; candidates without a locatable quote are dropped
with a visible issue instead of falling back to block-wide evidence.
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
    EvidenceManifest,
    EvidenceRef,
    KnowledgeUnit,
    QualityIssue,
    SlideInfo,
    Transcript,
    TranscriptSegment,
)
from .timeutil import ms_to_hms

PROMPT_VERSION = "enrich-v4"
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


SYSTEM_PROMPT = """你是严谨的学习材料编辑。你只能依据用户给出的证据块写作，不得补充外部事实，也不得推断没有说出的原因或结果。

只输出一个 JSON 对象，不要 Markdown，不要解释。结构：
{"units": [{"type": "concept|claim|mechanism|method|example|evidence|condition|question",
            "title": "", "summary": "", "detail": "",
            "block_ids": [], "quote": "", "uncertainty": ""}]}

规则：
- 每个单元必须给出 block_ids，且只能使用输入中存在的 block_id。
- 每个单元必须提供 quote：逐字片段，最多 60 字，必须能在该 block 的 segments 原文中逐字找到；不要改写。找不到逐字依据就不要输出这个单元。
- quote 必须直接复制识别原文，包括其中的错字；不要拿润色后的摘要充当引文；context_before、context_after 与 slides 中的文字不能作为 quote。
- 每个单元只表达一个具体知识点：标题概括主题，summary 一句忠实概括，detail 可选补充。不要凑数量，证据少时只输出一个单元，同一结论不要换个类型重复输出。
- 识别结果可能有错字或单位异常；不要把可疑数字写成确定知识。统计、预测和计划要注明是讲者说法，保留“不到、超过、可能、希望”等限定词。
- 术语或数字无法确认时，把歧义写进 uncertainty；此时单元仍须提供逐字 quote。
- 简体中文输出，术语保留原文。"""


def _segment_entries(segments: list[TranscriptSegment]) -> list[dict[str, Any]]:
    return [
        {
            "id": segment.id,
            "time": f"{ms_to_hms(segment.start_ms)}-{ms_to_hms(segment.end_ms)}",
            "text": segment.text.strip(),
        }
        for segment in segments
        if segment.text.strip()
    ]


def _block_payload(
    block: Block,
    ocr: dict[str, dict],
    context: dict[str, list[TranscriptSegment]] | None,
) -> dict[str, Any]:
    context = context or {}

    def slide_text(slide_id: str) -> str:
        return str(ocr.get(slide_id, {}).get("text", "")).strip()

    return {
        "block_id": block.id,
        "time": f"{ms_to_hms(block.start_ms)}-{ms_to_hms(block.end_ms)}",
        "segments": _segment_entries(block.segments),
        "context_before": _segment_entries(context.get("before", [])),
        "context_after": _segment_entries(context.get("after", [])),
        "slides": [
            {
                "slide_id": slide.slide_id,
                "time": f"{ms_to_hms(start)}-{ms_to_hms(end)}",
                "text": slide_text(slide.slide_id)[:400],
            }
            for slide, start, end in block.slides
            if slide_text(slide.slide_id)
        ],
    }


def _block_contexts(
    selected: list[Block], cfg: Config
) -> dict[str, dict[str, list[TranscriptSegment]]]:
    """Neighboring transcript context per block, bounded by seconds and chars.

    Context only helps the model resolve the topic; quotes are verified against
    the block's own segments, never against context.
    """
    limit_ms = max(0, cfg.enrich.context_seconds) * 1000
    limit_chars = max(0, cfg.enrich.neighbor_chars)
    contexts: dict[str, dict[str, list[TranscriptSegment]]] = {}
    for index, block in enumerate(selected):
        entry: dict[str, list[TranscriptSegment]] = {"before": [], "after": []}
        if limit_ms and limit_chars:
            if index > 0:
                for segment in reversed(selected[index - 1].segments):
                    if block.start_ms - segment.end_ms > limit_ms:
                        break
                    entry["before"].append(segment)
                    if sum(len(item.text) for item in entry["before"]) >= limit_chars:
                        break
                entry["before"].reverse()
            if index + 1 < len(selected):
                for segment in selected[index + 1].segments:
                    if segment.start_ms - block.end_ms > limit_ms:
                        break
                    entry["after"].append(segment)
                    if sum(len(item.text) for item in entry["after"]) >= limit_chars:
                        break
        contexts[block.id] = entry
    return contexts


def _user_prompt(
    blocks: list[Block],
    ocr: dict[str, dict],
    language: str,
    contexts: dict[str, dict[str, list[TranscriptSegment]]],
) -> str:
    payload = [_block_payload(block, ocr, contexts.get(block.id)) for block in blocks]
    return (
        f"输出语言：{language}\n"
        f"证据块（共 {len(blocks)} 个）：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n请只为这些证据块提取具体知识点（units）。"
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
    """Admits only units whose verbatim quote is locatable in a cited block.

    Candidates without a locatable quote are dropped with a visible issue; the
    raw responses stay on disk under enrich/ for audit.  There is deliberately
    no fallback to block-wide evidence: a quote that cannot be found is not
    presented as supported content.
    """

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
        self.units: list[KnowledgeUnit] = []
        self.unit_titles: dict[str, str] = {}
        self.allowed_ids = set(self.by_id)

    def _block_ids(self, payload: dict) -> list[str]:
        ids = payload.get("block_ids") or []
        if not isinstance(ids, list):
            raise EnrichmentError("block_ids must be a list")
        unknown = sorted({str(item) for item in ids} - self.allowed_ids)
        if unknown:
            raise EnrichmentError(f"response cited block not supplied in this request: {sorted(unknown)}")
        return list(dict.fromkeys(ids))

    def add(self, payload: dict[str, Any], allowed_ids: set[str] | None = None) -> None:
        self.allowed_ids = allowed_ids if allowed_ids is not None else set(self.by_id)
        raw_units = payload.get("units") if isinstance(payload, dict) else None
        for raw in raw_units or []:
            if isinstance(raw, dict):
                self._add_unit(raw)

    def _quote_refs(
        self, block_ids: list[str], quote: str, owner: str
    ) -> list[EvidenceRef] | None:
        """Evidence refs narrowed by the quote, or None when not locatable."""
        normalized = "".join(quote.split())
        for block_id in block_ids:
            block = self.by_id[block_id]
            # ASR boundaries are not sentence boundaries. Match against the
            # contiguous text and map exact character spans back to segments.
            texts = ["".join(segment.text.split()) for segment in block.segments]
            spans = [match.span() for match in re.finditer(re.escape(normalized), "".join(texts))]
            if not spans:
                continue
            matched: list[TranscriptSegment] = []
            offset = 0
            for segment, text in zip(block.segments, texts):
                end = offset + len(text)
                if any(offset < right and end > left for left, right in spans):
                    matched.append(segment)
                offset = end
            refs = [
                EvidenceRef(
                    kind="transcript",
                    ref_id=segment.id,
                    start_ms=segment.start_ms,
                    end_ms=segment.end_ms,
                    quote=quote,
                )
                for segment in matched
            ]
            lower = min(segment.start_ms for segment in matched) - 3000
            upper = max(segment.end_ms for segment in matched) + 3000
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
            return refs
        self.issues.append(
            QualityIssue(
                code="quote_not_found",
                message=f"{owner} dropped: quote was not found verbatim in the cited block",
                severity="warning",
                ref=owner,
            )
        )
        return None

    def _add_unit(self, payload: dict) -> KnowledgeUnit | None:
        title = " ".join(str(payload.get("title", "")).split())
        summary = " ".join(str(payload.get("summary", "")).split())
        owner = title or "未命名单元"
        block_ids = self._block_ids(payload)
        if not block_ids or not title or not summary:
            return None
        if title.casefold() in self.unit_titles:
            self.issues.append(
                QualityIssue(
                    code="duplicate_unit",
                    message=f"dropped duplicate unit {title!r}",
                    severity="info",
                    ref=self.unit_titles[title.casefold()],
                )
            )
            return None
        quote = str(payload.get("quote", "") or "").strip()
        if not quote:
            self.issues.append(
                QualityIssue(
                    code="unit_dropped",
                    message=f"unit {title!r} dropped: a verbatim quote is required",
                    severity="warning",
                    ref=owner,
                )
            )
            return None
        evidence = self._quote_refs(block_ids, quote, owner)
        if evidence is None:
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
        uncertainty = " ".join(str(payload.get("uncertainty", "")).split())
        detail = " ".join(str(payload.get("detail", "")).split()) or None
        if uncertainty:
            note = f"识别歧义：{uncertainty}"
            detail = f"{detail}\n\n{note}" if detail else note
        unit = KnowledgeUnit(
            id=f"unit_{len(self.units) + 1:05d}",
            chapter_id="",  # knowledge.build attaches it to a skeleton chapter
            type=unit_type,  # type: ignore[arg-type]
            title=title[:120],
            summary=summary,
            detail=detail,
            conditions=[
                " ".join(str(item).split())
                for item in payload.get("conditions") or []
                if str(item).strip()
            ][:8],
            evidence=evidence,
            origin="model",
            status="uncertain" if uncertainty else "supported",
        )
        self.units.append(unit)
        self.unit_titles[title.casefold()] = unit.id
        return unit


@dataclass
class EnrichmentResult:
    units: list[KnowledgeUnit]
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
    contexts = _block_contexts(selected, cfg)
    # Pack by the actual prompt size, including OCR, context and the system prompt.
    groups: list[list[Block]] = []
    group: list[Block] = []
    for block in selected:
        candidate = [*group, block]
        if group and (
            len(candidate) > max(1, cfg.enrich.max_blocks_per_call)
            or len(SYSTEM_PROMPT) + len(_user_prompt(candidate, ocr, cfg.enrich.language, contexts)) > context_chars
        ):
            groups.append(group)
            group = []
        group.append(block)
        if len(SYSTEM_PROMPT) + len(_user_prompt(group, ocr, cfg.enrich.language, contexts)) > context_chars:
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
        user = _user_prompt(group, ocr, cfg.enrich.language, contexts)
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
    units = builder.units
    if not units:
        raise EnrichmentError(
            "model produced no usable units; every candidate lacked a locatable verbatim quote"
        )
    body_segments = {ref.ref_id for unit in units for ref in unit.evidence if ref.kind == "transcript"}
    used = sum(any(segment.id in body_segments for segment in block.segments) for block in blocks)
    return EnrichmentResult(
        units=units,
        quality=[*quality, *builder.issues],
        coverage={"blocks_total": total, "blocks_sent": sent, "blocks_used": used},
        usage={"calls": requests_used(), "input_chars": input_chars, "output_chars": output_chars},
    )
