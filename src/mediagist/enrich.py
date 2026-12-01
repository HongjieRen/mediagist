"""Semantic enrichment over the evidence timeline.

One pipeline, interchangeable backends: ``local`` and ``cloud`` both speak the
OpenAI-compatible chat protocol.  The backend name only selects a default
address and a credential rule, never a different code path.

The model does one thing per request: extract concrete knowledge points from
the evidence blocks it was handed.  It never writes chapters, relations or
diagrams — those come from the deterministic skeleton or stay absent.  Every
accepted unit must carry a verbatim ``quote`` that we can locate in the cited
block's supplied transcript or OCR text; candidates without a locatable quote are dropped
with a visible issue instead of falling back to block-wide evidence.

Locating a quote ignores whitespace, full-/half-width forms, letter case and
clause punctuation, but never digits, decimal points, signs, units or words.
The stored quote is the matching excerpt of the source, not the model's copy.
"""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, StrictStr, ValidationError

from . import checkpoint
from .config import Config
from .enrich_images import (
    PreparedImage,
    build_multimodal_content,
    looks_like_vision_unsupported,
    prepare_group_images,
)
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

PROMPT_VERSION = "enrich-v6"
QUOTE_MATCHER = "quote-match-v4"
# Clause punctuation is ignored, except punctuation inside numbers and times.
_IGNORABLE_PUNCT = frozenset(
    ";!?\"'`()[]{}"
    "、。・·“”‘’「」『』《》〈〉【】〔〕〖〗"
)
_DIGIT_GUARDED = frozenset(".,:")
_RANGE_PUNCT = frozenset("—―…‥")
_NUMBER_OPERATORS = frozenset(".,:+-−–/~×÷<>=≤≥≈") | _RANGE_PUNCT
_NUMBER_QUALIFIERS = (
    "不到", "不足", "少于", "低于", "小于", "多于", "超过", "高于", "大于",
    "至少", "至多", "约",
)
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


class _Candidate(BaseModel):
    """Validate model fields without coercing nulls or objects into prose."""

    model_config = ConfigDict(extra="ignore")

    type: StrictStr = "concept"
    title: StrictStr
    summary: StrictStr
    detail: StrictStr | None = None
    conditions: list[StrictStr] | None = None
    block_ids: list[StrictStr] = Field(default_factory=list)
    quote: StrictStr = ""
    quote_kind: Literal["transcript", "slide", "visual"] = "transcript"
    quote_ref_id: StrictStr | None = None
    uncertainty: StrictStr | None = None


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
        images_enabled: bool = False,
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
        self._omit_temperature = False
        self._vision_unsupported = False
        self.last_call_used_images = False
        self.vision_fallback_reason: str | None = None
        self.capabilities = Capabilities(
            context_chars=context_chars, json_mode=True, images=images_enabled
        )

    def _request(
        self,
        system: str,
        user: str,
        images: list[PreparedImage] | None = None,
    ) -> str:
        user_content: str | list[dict[str, Any]] = (
            build_multimodal_content(user, images) if images else user
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
        }
        if not self._omit_temperature:
            payload["temperature"] = self.temperature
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

    def complete(
        self,
        system: str,
        user: str,
        images: list[PreparedImage] | None = None,
    ) -> str:
        last: Exception | None = None
        attempt = 0
        active_images = images if (images and not self._vision_unsupported) else None
        self.last_call_used_images = bool(active_images)
        while attempt <= self.max_retries:
            check_cancelled(self.cancelled)
            if self.request_limit is not None and self.request_count >= self.request_limit:
                raise EnrichmentError("enrichment request budget exhausted during retry")
            try:
                self.request_count += 1
                self.last_call_used_images = bool(active_images)
                if active_images:
                    return self._request(system, user, active_images)
                return self._request(system, user)
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", "replace")[:400]
                except Exception:
                    pass
                # Some reasoning endpoints (e.g. Kimi) reject non-default temperature with 400.
                if (
                    exc.code == 400
                    and not self._omit_temperature
                    and "temperature" in detail.lower()
                ):
                    self._omit_temperature = True
                    continue
                # If the endpoint rejects image_url payloads, fall back cleanly to text-only.
                if (
                    exc.code in {400, 422}
                    and active_images
                    and not self._vision_unsupported
                    and looks_like_vision_unsupported(detail)
                ):
                    self._vision_unsupported = True
                    self.vision_fallback_reason = detail[:200]
                    active_images = None
                    self.last_call_used_images = False
                    continue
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
            attempt += 1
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
    if api_key is None:
        from .settings import load_api_key

        api_key = load_api_key()
    if backend == "cloud" and not api_key:
        raise EnrichmentError(
            f"cloud backend needs an API key in ${cfg.enrich.api_key_env} "
            "or saved on the workspace settings page"
        )
    return OpenAICompatibleProvider(
        base_url=base_url,
        model=cfg.enrich.model,
        api_key=api_key,
        timeout_sec=cfg.enrich.timeout_sec,
        max_retries=cfg.enrich.max_retries,
        temperature=cfg.enrich.temperature,
        context_chars=cfg.enrich.context_chars,
        images_enabled=cfg.enrich.input_mode == "multimodal",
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
            "block_ids": [], "quote_kind": "transcript", "quote_ref_id": "",
            "quote": "", "uncertainty": ""}]}

规则：
- 每个单元必须给出 block_ids，且只能使用输入中存在的 block_id。
- 每个单元必须提供 quote：逐字片段，最多 60 字，必须能在所引 block 实际提供的 segments 或 slides 文字中逐字找到；不要改写。找不到逐字依据就不要输出这个单元。
- quote_kind="transcript" 引用转写，可不填 quote_ref_id；quote_kind="slide" 引用 OCR，必须将 quote_ref_id 填为当前 block 提供的 slide_id。画面独有的信息也应保留，英文 OCR 直接引用英文原文。
- quote 必须直接复制识别原文，包括其中的错字；不要拿润色后的摘要充当引文；context_before、context_after 只辅助理解，不能作为 quote。不得把完整 OCR 中未发送的文字当作依据。
- 每个单元表达一个完整知识点：标题概括主题，summary 一句忠实概括，detail 可选补充。同一子主题下紧密相关的多句论述应合并为一个单元，避免拆成过多零散单句；不要凑数量，证据少时只输出一个单元，同一结论不要换个类型重复输出。
- 识别结果可能有错字或单位异常；不要把可疑数字写成确定知识。统计、预测和计划要注明是讲者说法，保留“不到、超过、可能、希望”等限定词。
- 只有核心数字、单位、专有名词或主结论结合上下文与画面仍无法确认、确实需要人工核对时，才把歧义写进 uncertainty（此类单元不会进入总览主要结论）；若只是转写同音错字但结合画面或语境已明确（quote 仍须保留原错字），或仅为讲者常规观点/计划且已在 summary 注明“讲者称”，uncertainty 请留空字符串。
- 若明确涉及数学公式，在 summary/detail 中可用标准 `$...$` 或 `$$...$$` 排版（quote 仍须保留原文）。
- 简体中文输出，术语保留原文。"""


MULTIMODAL_SYSTEM_ADDENDUM = """附加读图规则（仅本次请求附带了关键帧截图）：
- 优先使用 quote_kind="transcript" 或 quote_kind="slide" 的逐字引文。
- 只有当某知识点来自图表、流程图、公式、架构图或 OCR 截断/乱码区域，无法在 segments 或 slides 文字中找到逐字引文时，才可将 quote_kind 设为 "visual"，将 quote_ref_id 填为本次附带截图对应的 slide_id，并在 quote 中用不超过 60 字简明说明图中所见依据。
- 若画面模糊、小字看不清或结论存疑，仍须把原因写进 uncertainty；不得臆测图中看不清的数字或文字。"""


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
                "truncated": len(slide_text(slide.slide_id)) > 400,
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
                chars = 0
                for segment in reversed(selected[index - 1].segments):
                    if segment.end_ms > block.start_ms:
                        continue
                    size = len(segment.text.strip())
                    if segment.start_ms < block.start_ms - limit_ms or chars + size > limit_chars:
                        break
                    entry["before"].append(segment)
                    chars += size
                entry["before"].reverse()
            if index + 1 < len(selected):
                chars = 0
                for segment in selected[index + 1].segments:
                    if segment.start_ms < block.end_ms:
                        continue
                    size = len(segment.text.strip())
                    if segment.end_ms > block.end_ms + limit_ms or chars + size > limit_chars:
                        break
                    entry["after"].append(segment)
                    chars += size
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


def _match_index(text: str) -> tuple[str, list[int]]:
    """Return the comparison key of ``text`` and, per key char, its source index.

    Normalization is per source character so every key character maps back to
    one position in the original text; quote and evidence go through the same
    function, so they stay comparable.
    """
    flat: list[tuple[str, int]] = []
    for index, source in enumerate(text):
        # Fold width variants, not compatibility characters like ² or ½.
        if unicodedata.east_asian_width(source) in {"F", "H"}:
            source = unicodedata.normalize("NFKC", source)
        flat.extend((char, index) for char in source.casefold() if not char.isspace())
    key: list[str] = []
    positions: list[int] = []
    for offset, (char, index) in enumerate(flat):
        if char in _IGNORABLE_PUNCT:
            continue
        if char in _DIGIT_GUARDED or char in _RANGE_PUNCT:
            before_digit = offset > 0 and flat[offset - 1][0].isdigit()
            after_digit = offset + 1 < len(flat) and flat[offset + 1][0].isdigit()
            if char in _RANGE_PUNCT:
                # A dash or ellipsis next to a number can delimit a range.
                if not (before_digit or after_digit):
                    continue
            elif not (after_digit and (before_digit or char == ".")):
                continue
        key.append(char)
        positions.append(index)
    return "".join(key), positions


def _match_key(text: str) -> str:
    return _match_index(text)[0]


def _quote_spans(key: str, needle: str):
    """Find excerpts without clipping numeric tokens or common qualifiers."""
    for match in re.finditer(re.escape(needle), key):
        left, right = match.span()
        before = key[left - 1] if left else ""
        after = key[right] if right < len(key) else ""
        if needle[0].isdigit() and (
            before.isdigit()
            or before in _NUMBER_OPERATORS
            or key.endswith(_NUMBER_QUALIFIERS, 0, left)
        ):
            continue
        if (needle[-1].isdigit() or needle[-1] in _NUMBER_OPERATORS) and (
            after.isdigit() or after in _NUMBER_OPERATORS or after in {"%", "‰"}
        ):
            continue
        yield left, right


def _join_excerpt(parts: list[str]) -> str:
    """Join per-segment excerpts; keep a space only between Latin words."""
    joined = ""
    for part in (item.strip() for item in parts):
        if not part:
            continue
        if (
            joined
            and joined[-1].isascii() and joined[-1].isalnum()
            and part[0].isascii() and part[0].isalnum()
        ):
            joined += " "
        joined += part
    return joined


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
        ocr: dict[str, dict],
    ) -> None:
        self.evidence = evidence
        self.by_id = {block.id: block for block in blocks}
        self.date_range = date_range
        # Use the same truncated OCR payload the model sees, not full OCR files.
        self.sent_slides = {
            block.id: _block_payload(block, ocr, None)["slides"] for block in blocks
        }
        self.issues: list[QualityIssue] = []
        self.units: list[KnowledgeUnit] = []
        self.used_block_ids: set[str] = set()
        self.unit_signatures: dict[tuple, str] = {}
        self.allowed_ids = set(self.by_id)
        self.sent_image_ids: set[str] = set()

    def _block_ids(self, payload: dict) -> list[str]:
        ids = payload.get("block_ids") or []
        if not isinstance(ids, list):
            raise EnrichmentError("block_ids must be a list")
        unknown = sorted({str(item) for item in ids} - self.allowed_ids)
        if unknown:
            raise EnrichmentError(f"response cited block not supplied in this request: {sorted(unknown)}")
        return list(dict.fromkeys(ids))

    def add(
        self,
        payload: dict[str, Any],
        allowed_ids: set[str] | None = None,
        sent_image_ids: set[str] | None = None,
    ) -> None:
        self.allowed_ids = allowed_ids if allowed_ids is not None else set(self.by_id)
        self.sent_image_ids = sent_image_ids if sent_image_ids is not None else set()
        raw_units = payload.get("units") or []
        if not isinstance(raw_units, list):
            raise EnrichmentError("units must be a list")
        for raw in raw_units:
            if isinstance(raw, dict):
                self._add_unit(raw)
            else:
                self.issues.append(QualityIssue(
                    code="unit_dropped", message="candidate dropped: unit must be an object",
                ))

    def _quote_refs(
        self, block_ids: list[str], quote: str, owner: str,
        kind: str = "transcript", ref_id: str | None = None,
    ) -> tuple[list[EvidenceRef], str] | None:
        """Return the narrowed evidence and the supplied block it came from.

        The returned refs carry the source excerpt that matched, so what is
        shown as a verbatim quote is the recognized text itself.
        """
        if kind == "visual":
            if not ref_id or ref_id not in self.sent_image_ids:
                self.issues.append(
                    QualityIssue(
                        code="visual_not_sent",
                        message=(
                            f"{owner} dropped: quote_kind='visual' requires a slide_id "
                            "that was actually sent as an image in this request"
                        ),
                        severity="warning",
                        ref=owner,
                    )
                )
                return None
            for block_id in block_ids:
                block = self.by_id[block_id]
                for slide, start, end in block.slides:
                    if slide.slide_id == ref_id:
                        return [EvidenceRef(
                            kind="slide",
                            ref_id=slide.slide_id,
                            start_ms=start,
                            end_ms=end,
                            quote=quote[:60].strip(),
                            note="visual",
                        )], block_id
            self.issues.append(
                QualityIssue(
                    code="visual_not_sent",
                    message=f"{owner} dropped: visual slide_id {ref_id!r} not in cited block",
                    severity="warning",
                    ref=owner,
                )
            )
            return None
        needle = _match_key(quote)
        for block_id in block_ids if needle else []:
            block = self.by_id[block_id]
            if kind == "slide":
                for slide, start, end in block.slides:
                    if slide.slide_id != ref_id:
                        continue
                    sent = next((
                        item for item in self.sent_slides[block_id]
                        if item["slide_id"] == ref_id
                    ), None)
                    if not sent:
                        continue
                    key, positions = _match_index(sent["text"])
                    for left, right in _quote_spans(key, needle):
                        excerpt = sent["text"][positions[left] : positions[right - 1] + 1]
                        return [EvidenceRef(
                            kind="slide", ref_id=slide.slide_id,
                            start_ms=start, end_ms=end, quote=excerpt.strip(),
                        )], block_id
                continue
            # ASR boundaries are not sentence boundaries. Match against the
            # contiguous key and map character spans back to segments.
            texts = [segment.text for segment in block.segments]
            key_parts: list[str] = []
            origins: list[tuple[int, int]] = []
            for index, text in enumerate(texts):
                part, positions = _match_index(text)
                key_parts.append(part)
                origins.extend((index, position) for position in positions)
            for left, right in _quote_spans("".join(key_parts), needle):
                first_seg, first_char = origins[left]
                last_seg, last_char = origins[right - 1]
                matched = block.segments[first_seg : last_seg + 1]
                if not ref_id or any(segment.id == ref_id for segment in matched):
                    break
            else:
                continue
            if first_seg == last_seg:
                excerpt = texts[first_seg][first_char : last_char + 1].strip()
            else:
                excerpt = _join_excerpt([
                    texts[first_seg][first_char:],
                    *texts[first_seg + 1 : last_seg],
                    texts[last_seg][: last_char + 1],
                ])
            refs = [
                EvidenceRef(
                    kind="transcript",
                    ref_id=segment.id,
                    start_ms=segment.start_ms,
                    end_ms=segment.end_ms,
                    quote=excerpt,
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
            return refs, block_id
        self.issues.append(
            QualityIssue(
                code="quote_not_found",
                message=(
                    f"{owner} dropped: quote was not found in the cited block "
                    "(only whitespace, character width, case and clause punctuation are ignored)"
                ),
                severity="warning",
                ref=owner,
            )
        )
        return None

    def _add_unit(self, payload: dict) -> KnowledgeUnit | None:
        try:
            candidate = _Candidate.model_validate(payload)
        except ValidationError as exc:
            fields = ", ".join(str(error["loc"][0]) for error in exc.errors())
            self.issues.append(QualityIssue(
                code="unit_dropped",
                message=f"candidate dropped: invalid fields ({fields})",
            ))
            return None
        title = " ".join(candidate.title.split())
        summary = " ".join(candidate.summary.split())
        owner = title or "未命名单元"
        block_ids = self._block_ids({"block_ids": candidate.block_ids})
        if not block_ids or not title or not summary:
            self.issues.append(QualityIssue(
                code="unit_dropped", message=f"{owner} dropped: title, summary and block_ids are required",
            ))
            return None
        quote = candidate.quote.strip()
        quote_ref_id = (candidate.quote_ref_id or "").strip() or None
        if not quote or (candidate.quote_kind in {"slide", "visual"} and quote_ref_id is None):
            self.issues.append(
                QualityIssue(
                    code="unit_dropped",
                    message=f"unit {title!r} dropped: a verbatim quote and explicit slide ID for OCR are required",
                    severity="warning",
                    ref=owner,
                )
            )
            return None
        quote_match = self._quote_refs(
            block_ids, quote, owner, candidate.quote_kind, quote_ref_id,
        )
        if quote_match is None:
            return None
        evidence, cited_block_id = quote_match
        unit_type = candidate.type.strip()
        if unit_type not in ALLOWED_UNIT_TYPES:
            self.issues.append(
                QualityIssue(
                    code="unknown_unit_type",
                    message=f"unit {title!r} had unknown type {unit_type!r}; stored as concept",
                    severity="info",
                )
            )
            unit_type = "concept"
        uncertainty = " ".join((candidate.uncertainty or "").split())
        detail = " ".join((candidate.detail or "").split()) or None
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
                " ".join(item.split())
                for item in candidate.conditions or []
                if item.strip()
            ][:8],
            evidence=evidence,
            origin="model",
            status="uncertain" if uncertainty else "supported",
        )
        # Same title alone says nothing about equivalence. Only collapse exact
        # content with the same evidence (including its occurrence and quote).
        signature = (
            unit.title.casefold(), unit.type, unit.summary, unit.detail,
            tuple(unit.conditions), unit.status,
            tuple((r.kind, r.ref_id, r.start_ms, r.end_ms, r.quote) for r in evidence),
        )
        if signature in self.unit_signatures:
            self.issues.append(QualityIssue(
                code="duplicate_unit", message=f"dropped duplicate unit {title!r}",
                severity="info", ref=self.unit_signatures[signature],
            ))
            return None
        self.units.append(unit)
        self.unit_signatures[signature] = unit.id
        self.used_block_ids.add(cited_block_id)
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
    builder = _Builder(evidence, selected, ranges, ocr)
    quality: list[QualityIssue] = []
    calls = 0
    sent = 0
    images_sent = 0
    vision_fallback_recorded = False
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
        group_images: list[PreparedImage] = []
        if (
            cfg.enrich.input_mode == "multimodal"
            and provider.capabilities.images
            and root is not None
            and not getattr(provider, "_vision_unsupported", False)
        ):
            group_images = prepare_group_images(
                group,
                root,
                max_images=cfg.enrich.max_images_per_call,
                max_px=cfg.enrich.max_image_px,
            )
        system = f"{SYSTEM_PROMPT}\n\n{MULTIMODAL_SYSTEM_ADDENDUM}" if group_images else SYSTEM_PROMPT
        before_request = requests_used()
        if group_images:
            raw = provider.complete(system, user, images=group_images)  # type: ignore[call-arg]
            used_images = bool(getattr(provider, "last_call_used_images", True))
        else:
            raw = provider.complete(system, user)
            used_images = False
        check_cancelled(cancelled)
        if group_images and not used_images and not vision_fallback_recorded:
            vision_fallback_recorded = True
            reason = getattr(provider, "vision_fallback_reason", "") or "模型不支持图片输入"
            quality.append(
                QualityIssue(
                    code="enrichment_vision_fallback",
                    message=f"所连模型不支持图文输入，已自动降级为纯文本继续整理（{reason}）",
                    severity="warning",
                )
            )
        calls += 1
        sent += len(group)
        if used_images:
            images_sent += len(group_images)
        input_chars += (len(system) + len(user)) * (requests_used() - before_request)
        output_chars += len(raw)
        sent_image_ids = {img.slide_id for img in group_images} if used_images else set()
        if root is not None:
            checkpoint.atomic_write_json(
                root / "enrich" / f"call_{calls:04d}.request.json",
                {
                    "system": system,
                    "user": user,
                    "model": provider.model,
                    "input_mode": "multimodal" if used_images else "text",
                    "images": [img.audit_meta() for img in (group_images if used_images else [])],
                },
            )
            checkpoint.atomic_write_json(
                root / "enrich" / f"call_{calls:04d}.response.json",
                {"raw": raw},
            )
        payload = _parse_json(raw)
        builder.add(payload, {block.id for block in group}, sent_image_ids=sent_image_ids)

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
            "model produced no usable units; check candidate fields and verbatim quotes in the enrich audit"
        )
    return EnrichmentResult(
        units=units,
        quality=[*quality, *builder.issues],
        coverage={"blocks_total": total, "blocks_sent": sent, "blocks_used": len(builder.used_block_ids)},
        usage={
            "calls": requests_used(),
            "input_chars": input_chars,
            "output_chars": output_chars,
            "images_sent": images_sent,
        },
    )
