"""Portable exports: Markdown study notes and an offline HTML study manual."""

from __future__ import annotations

import html
import os
from pathlib import Path
from urllib.parse import quote

from . import knowledge as knowledge_mod
from . import manifest, revisions
from . import reading as reading_mod
from .knowledge import _NON_TITLE
from .models import (
    EvidenceManifest,
    EvidenceRef,
    KnowledgePackage,
    KnowledgeUnit,
    SlideInfo,
    Visual,
)
from .timeutil import ms_to_hms


def _load(project_root: Path) -> tuple[EvidenceManifest, KnowledgePackage]:
    evidence = manifest.load(project_root)
    package = knowledge_mod.load(project_root)
    transcript = knowledge_mod.load_transcript(project_root)
    knowledge_mod.validate_current(project_root, package, evidence, transcript)
    return evidence, package


def _video_relative(evidence: EvidenceManifest, export_dir: Path) -> str:
    try:
        relative = os.path.relpath(evidence.source.path, export_dir)
    except ValueError:
        return Path(evidence.source.path).as_uri()
    return quote(relative)


def _slide_relative(slide_file: str) -> str:
    return quote("../" + slide_file)


def _source_link(evidence: EvidenceManifest, export_dir: Path, ts_ms: int) -> str:
    return f"{_video_relative(evidence, export_dir)}#t={ts_ms / 1000:.1f}"


def _ocr_texts(project_root: Path) -> dict[str, str]:
    pages, _ = knowledge_mod._load_ocr(project_root, manifest.load(project_root))
    return {key: str(page.get("text", "")) for key, page in pages.items()}


def _effective_segments(project_root: Path) -> dict:
    transcript = knowledge_mod.load_transcript(project_root)
    if transcript is None:
        return {}
    effective, _ = revisions.apply_transcript(transcript, revisions.load(project_root, transcript.source_hash))
    return {segment.id: segment for segment in effective.segments}


def _source_label(project_root: Path) -> str:
    return reading_mod.source_label(knowledge_mod.load_transcript(project_root))


def _is_noise(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    meaningful = [
        line
        for line in lines
        if len(line) >= 4
        and line.lower().replace(" ", "") not in _NON_TITLE
        and len(set(line)) > 2
    ]
    return not meaningful


def _slide_refs(unit: KnowledgeUnit) -> list[EvidenceRef]:
    return [ref for ref in unit.evidence if ref.kind == "slide"]


def _unit_images(
    unit: KnowledgeUnit,
    evidence: EvidenceManifest,
    ocr: dict[str, str],
    limit: int = 2,
) -> list[tuple[EvidenceRef, SlideInfo]]:
    seen: list[tuple[EvidenceRef, SlideInfo]] = []
    for ref in _slide_refs(unit):
        slide = next(
            (item for item in evidence.slides if item.slide_id == ref.ref_id), None
        )
        if slide is None or any(existing.slide_id == slide.slide_id for _, existing in seen):
            continue
        if _is_noise(ocr.get(slide.slide_id, "")):
            continue
        seen.append((ref, slide))
        if len(seen) >= limit:
            break
    return seen


def _ref_time(ref: EvidenceRef) -> int:
    return ref.start_ms or 0


def export_markdown(project_root: Path) -> Path:
    evidence, package = _load(project_root)
    export_dir = project_root / "knowledge"
    export_dir.mkdir(parents=True, exist_ok=True)
    target = export_dir / "notes.md"
    segments = _effective_segments(project_root)
    ocr = _ocr_texts(project_root)
    source_label = _source_label(project_root)

    lines: list[str] = []
    title = Path(evidence.source.path).stem
    lines.append(f"# {title} · 学习手册")
    lines.append("")
    lines.append(
        f"> 时长 {ms_to_hms(evidence.duration_ms)} · "
        f"画面 {len(evidence.slides)} 张 · "
        f"模式：{'语义整理版' if package.mode == 'enriched' else '证据整理版'}"
    )
    lines.append("")
    if package.usage:
        lines.append(f"> 模型请求 {package.usage.get('calls', 0)} 次（含重试）；输入 {package.usage.get('input_chars', 0)} 字符，非计费 token 数")
        lines.append("")
    for issue in package.quality:
        if issue.severity in {"warning", "error"}:
            lines.append(f"> ⚠️ {issue.message}")
    lines.append("")

    if package.overview is not None:
        overview = package.overview
        lines.append("## 总览")
        lines.append("")
        if overview.thesis:
            lines.append(overview.thesis)
            lines.append("")
        if overview.key_questions:
            lines.append("### 关键问题")
            lines.append("")
            lines.extend(f"- {item}" for item in overview.key_questions)
            lines.append("")
        if overview.takeaways:
            lines.append("### 主要结论")
            lines.append("")
            lines.extend(f"- {item}" for item in overview.takeaways)
            lines.append("")
        if overview.limits:
            lines.append("### 阅读时注意")
            lines.append("")
            lines.extend(f"- {item}" for item in overview.limits)
            lines.append("")
        if overview.evidence:
            first = min(_ref_time(ref) for ref in overview.evidence)
            lines.append(
                f"[总览依据](<{_source_link(evidence, export_dir, first)}>)"
            )
            lines.append("")

    units_by_id = {unit.id: unit for unit in package.units}
    visuals_by_chapter: dict[str, list[Visual]] = {}
    for visual in package.visuals:
        visuals_by_chapter.setdefault(visual.chapter_id, []).append(visual)

    for chapter in package.chapters:
        lines.append(f"## {chapter.title}")
        lines.append("")
        lines.append(
            f"`{ms_to_hms(chapter.start_ms)} – {ms_to_hms(chapter.end_ms)}` · "
            f"[打开原片](<{_source_link(evidence, export_dir, chapter.start_ms)}>)"
        )
        lines.append("")
        if chapter.summary:
            lines.append(chapter.summary)
            lines.append("")
        for visual in visuals_by_chapter.get(chapter.id, []):
            lines.extend(_visual_markdown(visual))
        for unit_id in chapter.unit_ids:
            unit = units_by_id.get(unit_id)
            if unit is None:
                continue
            start = _ref_time(unit.evidence[0]) if unit.evidence else chapter.start_ms
            badge = " · 人工修订" if unit.user_edited else (
                " · 模型归纳" if unit.origin == "model" else ""
            )
            lines.append(f"### {unit.title}{badge}")
            lines.append("")
            lines.append(
                f"`{ms_to_hms(start)}` · [回看](<{_source_link(evidence, export_dir, start)}>)"
            )
            lines.append("")
            images = _unit_images(unit, evidence, ocr)
            source_card = _source_card_evidence(
                unit, package.mode, images, segments, ocr
            )
            if source_card is not None:
                if unit.status != "supported":
                    lines.extend(["**待核对**" if unit.status == "uncertain" else "**缺少支持**", ""])
                ocr_text, transcript_text = source_card
                for _, slide in images:
                    lines.append(f"![]({_slide_relative(slide.file)})")
                    lines.append("")
                if ocr_text:
                    lines.append("**画面文字（OCR）**")
                    lines.append("")
                    lines.append(f"<pre>{html.escape(ocr_text)}</pre>")
                    lines.append("")
                if transcript_text:
                    lines.append("<details>")
                    lines.append(f"<summary>{html.escape(source_label)}</summary>")
                    lines.append("")
                    lines.append(f"<pre>{html.escape(transcript_text)}</pre>")
                    lines.append("")
                    lines.append("</details>")
                    lines.append("")
                if unit.conditions:
                    lines.append("适用条件：")
                    lines.append("")
                    lines.extend(f"- {item}" for item in unit.conditions)
                    lines.append("")
                continue
            lines.append(unit.summary)
            lines.append("")
            if unit.status != "supported":
                lines.extend(["**待核对**" if unit.status == "uncertain" else "**缺少支持**", ""])
            if unit.detail:
                lines.extend([unit.detail, ""])
            if unit.conditions:
                lines.append("适用条件：")
                lines.append("")
                lines.extend(f"- {item}" for item in unit.conditions)
                lines.append("")
            for _, slide in images:
                lines.append(f"![]({_slide_relative(slide.file)})")
                lines.append("")
            detail = _unit_detail(unit, segments, ocr)
            if detail:
                lines.append("<details>")
                lines.append("<summary>原文证据</summary>")
                lines.append("")
                lines.append(detail)
                lines.append("")
                lines.append("</details>")
                lines.append("")
        lines.append("---")
        lines.append("")

    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def _unit_transcript(unit: KnowledgeUnit, segments: dict) -> str:
    return "\n".join(
        _segment_detail(segment)
        for segment in (
            segments.get(ref.ref_id)
            for ref in unit.evidence
            if ref.kind == "transcript"
        )
        if segment is not None
    )


def _unit_detail(
    unit: KnowledgeUnit,
    segments: dict,
    ocr: dict[str, str],
) -> str:
    parts: list[str] = []
    quotes = list(dict.fromkeys(
        quote for quote in (ref.quote for ref in unit.evidence) if quote
    ))
    if quotes:
        parts.append("【逐字引文】\n" + "\n".join(quotes))
    text = _unit_transcript(unit, segments)
    if text:
        parts.append(f"【演讲原文】\n{text}")
    slide_refs = [ref for ref in unit.evidence if ref.kind == "slide"]
    slide_text = "\n".join(
        f"[{ref.ref_id}] {ocr.get(ref.ref_id, '')}".strip()
        for ref in slide_refs
        if ocr.get(ref.ref_id)
    )
    if slide_text:
        parts.append(f"【画面文字】\n{slide_text}")
    return "\n\n".join(parts)


def _source_card_evidence(
    unit: KnowledgeUnit,
    package_mode: str,
    images: list[tuple[EvidenceRef, SlideInfo]],
    segments: dict,
    ocr: dict[str, str],
) -> tuple[str, str] | None:
    """Evidence text for the image-first source layout, or None to keep the old one.

    Returns (ocr_text, transcript_text). Both may be empty strings for a
    pure-visual card; None means this card must use the existing layout.
    """
    if not (
        package_mode == "skeleton"
        and unit.type == "source_section"
        and unit.origin == "source"
        and not unit.user_edited
        and images
    ):
        return None
    ocr_text = "\n".join(
        text
        for _, slide in images
        if (text := ocr.get(slide.slide_id, "").strip())
    )
    return ocr_text, _unit_transcript(unit, segments)


def _segment_detail(segment) -> str:
    text = f"[{ms_to_hms(segment.start_ms)}] {segment.text}"
    if segment.original_text is not None:
        text += f"\n  原文：{segment.original_text}\n  人工修订：{segment.text}"
        if segment.revision_note:
            text += f"\n  修订说明：{segment.revision_note}"
    return text


def _unit_detail_html(unit: KnowledgeUnit, segments: dict, ocr: dict[str, str]) -> str:
    detail = _unit_detail(unit, segments, ocr)
    if not detail:
        return ""
    return (
        "<details><summary>原文证据</summary>"
        f"<pre>{html.escape(detail)}</pre></details>"
    )


def _visual_markdown(visual: Visual) -> list[str]:
    lines = [f"**{visual.title}**", ""]
    if visual.kind == "steps":
        lines.extend(f"{index}. {step}" for index, step in enumerate(visual.steps, 1))
    elif visual.kind == "comparison":
        lines.append("| 维度 | " + " | ".join(visual.columns) + " |")
        lines.append("|" + "|".join(["---"] * (len(visual.columns) + 1)) + "|")
        for row in visual.rows:
            lines.append(f"| {row.label} | " + " | ".join(row.values) + " |")
    else:
        lines.extend(
            f"- {edge.source} → {edge.target}"
            + (f"（{edge.label}）" if edge.label else "")
            for edge in visual.edges
        )
    lines.append("")
    return lines


def _svg_relations(visual: Visual) -> str:
    import math

    count = max(1, len(visual.nodes))
    positions = {}
    for index, node in enumerate(visual.nodes):
        angle = (2 * math.pi * index / count) - math.pi / 2
        positions[node] = (160 + 95 * math.cos(angle), 110 + 82 * math.sin(angle))
    parts = [
        '<svg viewBox="0 0 320 220" class="relations" role="img" '
        f'aria-label="{html.escape(visual.title)}">',
        '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" '
        'orient="auto"><path d="M0,0 L7,3 L0,6 Z" fill="#5d6a75"/></marker></defs>',
    ]
    for edge in visual.edges:
        x1, y1 = positions[edge.source]
        x2, y2 = positions[edge.target]
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            'stroke="#8a97a1" stroke-width="1.5" marker-end="url(#arrow)"/>'
        )
    for node, (x, y) in positions.items():
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="34" fill="#e4efe9" '
            'stroke="#0b6b5d"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{y + 4:.1f}" text-anchor="middle" '
            f'font-size="10">{html.escape(node[:18])}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _visual_html(visual: Visual) -> str:
    if visual.kind == "steps":
        body = "<ol class='steps'>" + "".join(
            f"<li>{html.escape(step)}</li>" for step in visual.steps
        ) + "</ol>"
    elif visual.kind == "comparison":
        head = "".join(f"<th>{html.escape(column)}</th>" for column in visual.columns)
        rows = "".join(
            "<tr><th>{}</th>{}</tr>".format(
                html.escape(row.label),
                "".join(f"<td>{html.escape(value)}</td>" for value in row.values),
            )
            for row in visual.rows
        )
        body = f"<table><thead><tr><th></th>{head}</tr></thead><tbody>{rows}</tbody></table>"
    else:
        body = _svg_relations(visual)
    return (
        f"<figure class='visual'><figcaption>{html.escape(visual.title)}</figcaption>"
        f"{body}</figure>"
    )


def _render_unit(
    unit: KnowledgeUnit,
    evidence: EvidenceManifest,
    export_dir: Path,
    segments: dict,
    ocr: dict[str, str],
    package_mode: str,
    source_label: str,
) -> str:
    start = _ref_time(unit.evidence[0]) if unit.evidence else 0
    images_list = _unit_images(unit, evidence, ocr)
    badge = ""
    if unit.user_edited:
        badge = "<span class='badge user'>人工修订</span>"
    elif unit.origin == "model":
        badge = "<span class='badge model'>模型归纳</span>"
    if unit.status != "supported":
        label = "待核对" if unit.status == "uncertain" else "缺少支持"
        badge += f"<span class='badge warn'>{label}</span>"
    conditions = ""
    if unit.conditions:
        conditions = "<ul class='conditions'>" + "".join(
            f"<li>{html.escape(item)}</li>" for item in unit.conditions
        ) + "</ul>"
    images = "".join(
        "<figure><img loading='lazy' src='{}' alt='{}'>"
        "<figcaption>{}</figcaption></figure>".format(
            html.escape(_slide_relative(slide.file)),
            html.escape(slide.slide_id),
            html.escape(ms_to_hms(_ref_time(ref))),
        )
        for ref, slide in images_list
    )
    source_card = _source_card_evidence(
        unit, package_mode, images_list, segments, ocr
    )
    if source_card is not None:
        ocr_text, transcript_text = source_card
        evidence_html = images
        if ocr_text:
            evidence_html += (
                f"<p class='meta'><strong>画面文字（OCR）</strong></p>"
                f"<pre>{html.escape(ocr_text)}</pre>"
            )
        if transcript_text:
            evidence_html += (
                f"<details><summary>{html.escape(source_label)}</summary>"
                f"<pre>{html.escape(transcript_text)}</pre></details>"
            )
        evidence_html += conditions
        search_text = f"{unit.title} {ocr_text} {transcript_text}"
        return f"""
    <article class="unit" data-search="{html.escape(search_text.lower())}">
      <header>
        <h3>{html.escape(unit.title)} {badge}</h3>
        <button class="seek" data-ms="{start}">{html.escape(ms_to_hms(start))}</button>
      </header>
      {evidence_html}
    </article>
    """
    detail = f"<p class='detail'>{html.escape(unit.detail)}</p>" if unit.detail else ""
    return f"""
    <article class="unit" data-search="{html.escape((unit.title + ' ' + unit.summary + ' ' + (unit.detail or '')).lower())}">
      <header>
        <h3>{html.escape(unit.title)} {badge}</h3>
        <button class="seek" data-ms="{start}">{html.escape(ms_to_hms(start))}</button>
      </header>
      <p class="summary">{html.escape(unit.summary)}</p>
      {detail}
      {conditions}
      {images}
      {_unit_detail_html(unit, segments, ocr)}
    </article>
    """


def export_html(project_root: Path) -> Path:
    evidence, package = _load(project_root)
    export_dir = project_root / "knowledge"
    export_dir.mkdir(parents=True, exist_ok=True)
    target = export_dir / "index.html"
    segments = _effective_segments(project_root)
    ocr = _ocr_texts(project_root)
    source_label = _source_label(project_root)

    units_by_id = {unit.id: unit for unit in package.units}
    visuals_by_chapter: dict[str, list[Visual]] = {}
    for visual in package.visuals:
        visuals_by_chapter.setdefault(visual.chapter_id, []).append(visual)

    nav_html: list[str] = []
    chapters_html: list[str] = []
    if package.overview is not None:
        nav_html.append('<a href="#overview">总览</a>')
        overview = package.overview
        blocks = []
        if overview.thesis:
            blocks.append(f"<p class='thesis'>{html.escape(overview.thesis)}</p>")
        for heading, items in (
            ("关键问题", overview.key_questions),
            ("主要结论", overview.takeaways),
            ("阅读时注意", overview.limits),
        ):
            if items:
                blocks.append(
                    f"<h3>{heading}</h3><ul>"
                    + "".join(f"<li>{html.escape(item)}</li>" for item in items)
                    + "</ul>"
                )
        if overview.evidence:
            first = min(_ref_time(ref) for ref in overview.evidence)
            blocks.append(
                f"<button class='seek' data-ms='{first}'>总览依据 {html.escape(ms_to_hms(first))}</button>"
            )
        chapters_html.append(
            "<section class='chapter overview' id='overview'>"
            "<header class='chapter-head'><h2>总览</h2></header>"
            + "".join(blocks)
            + "</section>"
        )

    for chapter in package.chapters:
        nav_html.append(f'<a href="#{chapter.id}">{html.escape(chapter.title)}</a>')
        cards = [
            _render_unit(
                units_by_id[unit_id], evidence, export_dir, segments, ocr,
                package_mode=package.mode, source_label=source_label,
            )
            for unit_id in chapter.unit_ids
            if unit_id in units_by_id
        ]
        visuals = "".join(
            _visual_html(visual) for visual in visuals_by_chapter.get(chapter.id, [])
        )
        summary = (
            f"<p class='chapter-summary'>{html.escape(chapter.summary)}</p>"
            if chapter.summary
            else ""
        )
        chapters_html.append(
            f"""
            <section class="chapter" id="{chapter.id}">
              <header class="chapter-head">
                <h2>{html.escape(chapter.title)}</h2>
                <div class="meta">{html.escape(ms_to_hms(chapter.start_ms))} – {html.escape(ms_to_hms(chapter.end_ms))}</div>
              </header>
              {summary}
              {visuals}
              {''.join(cards)}
            </section>
            """
        )

    quality_html = ""
    if package.quality:
        quality_items = "".join(
            f"<li class='{html.escape(issue.severity)}'>{html.escape(issue.message)}</li>"
            for issue in package.quality
        )
        quality_html = (
            "<details class='quality'><summary>处理说明与限制</summary>"
            f"<ul>{quality_items}</ul></details>"
        )

    video_src = _video_relative(evidence, export_dir)
    title = html.escape(Path(evidence.source.path).stem)
    mode_label = (
        "语义整理版 · 每条均可展开证据"
        if package.mode == "enriched"
        else "证据整理版 · 未生成语义摘要"
    )
    coverage = ""
    if package.coverage:
        coverage = (
            f"<br>正文引用证据块 {package.coverage.get('blocks_used', 0)}/"
            f"{package.coverage.get('blocks_total', 0)}"
        )

    document = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · 学习手册</title>
<style>
:root {{ --ink:#1d2329; --muted:#5d6a75; --line:#dde3e8; --bg:#f7f8f6; --card:#fff; --accent:#0b6b5d; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Noto Sans CJK SC",sans-serif; color:var(--ink); background:var(--bg); line-height:1.65; }}
.layout {{ display:grid; grid-template-columns:250px minmax(0,1fr); min-height:100vh; }}
aside {{ position:sticky; top:0; height:100vh; overflow:auto; padding:20px 16px; background:#eef2ef; border-right:1px solid var(--line); }}
aside h1 {{ font-size:16px; margin:0 0 4px; }}
aside .sub {{ color:var(--muted); font-size:12px; margin-bottom:16px; }}
aside input {{ width:100%; padding:8px 10px; border:1px solid var(--line); border-radius:8px; margin-bottom:14px; font:inherit; }}
aside nav a {{ display:block; padding:6px 8px; color:var(--ink); text-decoration:none; border-radius:6px; font-size:13px; }}
aside nav a:hover {{ background:#dfe8e2; }}
main {{ padding:28px clamp(16px,4vw,48px) 80px; max-width:980px; }}
.hint {{ background:#fff8e6; border:1px solid #edd9a3; padding:10px 14px; border-radius:10px; font-size:13px; margin-bottom:18px; }}
.quality {{ margin-bottom:18px; font-size:13px; color:var(--muted); }}
.quality li.warning {{ color:#8a5a00; }}
.quality li.error {{ color:#a32222; }}
.chapter {{ margin:0 0 42px; scroll-margin-top:20px; }}
.chapter-head {{ border-bottom:2px solid var(--ink); padding-bottom:8px; margin-bottom:16px; }}
.chapter-head h2 {{ font-size:22px; margin:0; }}
.meta, .chapter-summary {{ color:var(--muted); font-size:14px; }}
.overview .thesis {{ font-size:18px; }}
.unit {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin-bottom:16px; }}
.unit header {{ display:flex; align-items:baseline; justify-content:space-between; gap:12px; }}
.unit h3 {{ font-size:17px; margin:0 0 4px; }}
.summary {{ margin:6px 0 10px; }}
.badge {{ font-size:11px; font-weight:400; border-radius:999px; padding:2px 8px; vertical-align:middle; }}
.badge.model {{ background:#eef2f8; color:#3c5a7a; }}
.badge.user {{ background:#e4efe9; color:var(--accent); }}
.badge.warn {{ background:#fff4d8; color:#8a5a00; }}
.detail, .thesis {{ white-space:pre-wrap; }}
.conditions {{ font-size:13px; color:var(--muted); margin:6px 0 10px; }}
.seek {{ border:1px solid var(--line); background:#f4f7f5; color:var(--accent); border-radius:999px; padding:4px 10px; cursor:pointer; font:inherit; font-size:12px; white-space:nowrap; }}
.seek:hover {{ background:#e4efe9; }}
figure {{ margin:12px 0; }}
figure img {{ max-width:100%; border:1px solid var(--line); border-radius:8px; }}
.visual {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:12px 16px; }}
.visual figcaption {{ font-weight:600; margin-bottom:8px; }}
.relations {{ width:100%; max-width:420px; height:auto; }}
table {{ border-collapse:collapse; width:100%; font-size:14px; }}
th, td {{ border:1px solid var(--line); padding:6px 10px; text-align:left; }}
.steps {{ margin:0; padding-left:20px; }}
figcaption {{ color:var(--muted); font-size:12px; }}
pre {{ white-space:pre-wrap; word-break:break-word; background:#f6f7f5; padding:12px; border-radius:8px; font-family:inherit; font-size:14px; }}
details summary {{ cursor:pointer; color:var(--accent); font-size:13px; }}
.video-wrap {{ position:sticky; top:0; z-index:5; background:var(--bg); padding:8px 0 14px; }}
video {{ width:100%; max-height:42vh; background:#000; border-radius:10px; }}
.empty {{ display:none; color:var(--muted); padding:20px 0; }}
@media (max-width:820px) {{
  .layout {{ grid-template-columns:1fr; }}
  aside {{ position:static; height:auto; border-right:0; border-bottom:1px solid var(--line); }}
  aside nav {{ display:flex; flex-wrap:wrap; gap:4px; }}
  main {{ padding:18px 14px 60px; }}
}}
</style>
</head>
<body>
<div class="layout">
  <aside>
    <h1>{title}</h1>
    <div class="sub">{html.escape(mode_label)}{coverage}<br>{html.escape(ms_to_hms(evidence.duration_ms))} · {len(evidence.slides)} 张画面</div>
    <input id="search" type="search" placeholder="搜索文字…" aria-label="搜索">
    <nav>{''.join(nav_html)}</nav>
  </aside>
  <main>
    <div class="video-wrap"><video id="player" controls preload="metadata" src="{html.escape(video_src)}"></video></div>
    <div class="hint">这是“图文知识 + 原始证据”的离线页面。点击时间按钮可跳到原片；若移动了视频或目录，原片链接会失效。</div>
    {quality_html}
    <div id="empty" class="empty">没有匹配的内容。</div>
    {''.join(chapters_html)}
  </main>
</div>
<script>
const player = document.getElementById('player');
const START_MS = {evidence.source.format_start_ms or 0};
let pendingSeek = null;
function landSeek(target) {{
  player.currentTime = target;
  player.scrollIntoView({{behavior:'smooth', block:'start'}});
  player.play().catch(() => {{}});
}}
player.addEventListener('durationchange', () => {{
  if (pendingSeek !== null) {{
    const target = pendingSeek;
    pendingSeek = null;
    landSeek(target);
  }}
}});
function seekTo(ms) {{
  const target = (ms + START_MS) / 1000;
  // Chrome exposes the container timeline for files with a start offset and
  // reports a stale normalized duration first; a seek past it would clamp to
  // the first frame, so wait once for the settled duration.
  if (START_MS > 0 && player.readyState >= 1 && target > player.duration) {{
    pendingSeek = target;
    setTimeout(() => {{
      if (pendingSeek !== null) {{
        const pending = pendingSeek;
        pendingSeek = null;
        landSeek(pending);
      }}
    }}, 600);
    return;
  }}
  landSeek(target);
}}
document.querySelectorAll('.seek').forEach(button => {{
  button.addEventListener('click', () => {{
    if (player) seekTo(Number(button.dataset.ms || 0));
  }});
}});
const search = document.getElementById('search');
const units = Array.from(document.querySelectorAll('.unit'));
const empty = document.getElementById('empty');
search.addEventListener('input', () => {{
  const query = search.value.trim().toLowerCase();
  let visible = 0;
  units.forEach(unit => {{
    const match = !query || (unit.dataset.search || '').includes(query);
    unit.style.display = match ? '' : 'none';
    if (match) visible += 1;
  }});
  document.querySelectorAll('.chapter').forEach(section => {{
    const hasVisible = Array.from(section.querySelectorAll('.unit')).some(unit => unit.style.display !== 'none');
    section.style.display = !query || hasVisible ? '' : 'none';
  }});
  empty.style.display = visible === 0 ? 'block' : 'none';
}});
</script>
</body>
</html>
"""
    target.write_text(document, encoding="utf-8")
    return target


def _reading_markdown(
    document: reading_mod.ReadingDocument,
    evidence: EvidenceManifest,
    export_dir: Path,
) -> str:
    video = _video_relative(evidence, export_dir)

    def seek(ms: int) -> str:
        return f"[{ms_to_hms(ms, with_ms=True)}]({video}#t={ms / 1000:.3f})"

    lines = [f"# {document.title}", ""]
    lines.append(f"> 来源：{document.transcript_label} · 时长 {ms_to_hms(document.duration_ms)}")
    if document.origin_url:
        lines.append(f"> [查看来源]({document.origin_url})")
    lines.append("")
    for section in document.sections:
        lines.append(
            f"## {ms_to_hms(section.start_ms, with_ms=True)} – "
            f"{ms_to_hms(section.end_ms, with_ms=True)}"
        )
        lines.append("")
        if section.primary is not None:
            image = section.primary
            lines.append(f"![{image.slide_id}]({_slide_relative(image.file)})")
            lines.append(f"{seek(image.at_ms)} 画面")
            if image.ocr_text:
                lines.append("")
                lines.append("画面文字（OCR）：")
                lines.append("")
                lines.append(f"<pre>{html.escape(image.ocr_text)}</pre>")
            lines.append("")
        for paragraph in section.paragraphs:
            for member in paragraph.segments:
                lines.append(f"- {seek(member.start_ms)} {member.text}")
                if member.original_text is not None:
                    note = (
                        f"（修订说明：{member.revision_note}）" if member.revision_note else ""
                    )
                    lines.append(f"  - 原文：{member.original_text}{note}")
            lines.append("")
        if section.additional:
            lines.append("同期画面：")
            lines.append("")
            for image in section.additional:
                lines.append(
                    f"- {seek(image.at_ms)} ![{image.slide_id}]({_slide_relative(image.file)})"
                )
            lines.append("")
    return "\n".join(lines)


def _reading_html(
    document: reading_mod.ReadingDocument,
    evidence: EvidenceManifest,
    export_dir: Path,
) -> str:
    video_src = _video_relative(evidence, export_dir)

    def seek(ms: int, label: str | None = None) -> str:
        return (
            f"<button class='seek' data-ms='{ms}'>"
            f"{html.escape(label or ms_to_hms(ms, with_ms=True))}</button>"
        )

    def figure(image: reading_mod.ReadingImage) -> str:
        ocr = ""
        if image.ocr_text:
            ocr = (
                "<details><summary>画面文字（OCR）</summary>"
                f"<pre>{html.escape(image.ocr_text)}</pre></details>"
            )
        return (
            f"<figure><img loading='lazy' src='{html.escape(_slide_relative(image.file))}' "
            f"alt='{html.escape(image.slide_id)}'>"
            f"<figcaption>{seek(image.at_ms)} {html.escape(image.slide_id)}</figcaption>"
            f"{ocr}</figure>"
        )

    sections_html: list[str] = []
    for index, section in enumerate(document.sections, start=1):
        paragraphs = []
        for paragraph in section.paragraphs:
            members = []
            for member in paragraph.segments:
                detail = ""
                if member.original_text is not None:
                    note = (
                        f"\n修订说明：{member.revision_note}" if member.revision_note else ""
                    )
                    detail = (
                        "<details class='original'><summary>原文与修订</summary>"
                        f"<pre>{html.escape(member.original_text)}{html.escape(note)}</pre>"
                        "</details>"
                    )
                members.append(
                    f"<span class='member'>{seek(member.start_ms)} "
                    f"{html.escape(member.text)}{detail}</span>"
                )
            paragraphs.append(f"<p>{' '.join(members)}</p>")
        additional = ""
        if section.additional:
            figures = "".join(figure(image) for image in section.additional)
            additional = (
                f"<details class='fold'><summary>同期画面（{len(section.additional)}）</summary>"
                f"{figures}</details>"
            )
        primary = figure(section.primary) if section.primary is not None else ""
        sections_html.append(
            f"<section class='chapter' id='reading-section-{index}'>"
            f"<header class='chapter-head'><h2>{html.escape(ms_to_hms(section.start_ms))} – "
            f"{html.escape(ms_to_hms(section.end_ms))}</h2>"
            f"<div class='meta'>{seek(section.start_ms, '跳到本节')}</div></header>"
            f"{primary}{''.join(paragraphs)}{additional}</section>"
        )

    toc = ""
    if len(document.sections) >= 2:
        entries = "".join(
            f"<li><a href='#reading-section-{index}'>"
            f"{html.escape(ms_to_hms(section.start_ms))} – "
            f"{html.escape(ms_to_hms(section.end_ms))}</a></li>"
            for index, section in enumerate(document.sections, start=1)
        )
        toc = (
            f"<details class='toc'><summary>节目录（{len(document.sections)} 节）</summary>"
            f"<ol>{entries}</ol></details>"
        )

    origin = ""
    if document.origin_url:
        origin = (
            f" · <a href='{html.escape(document.origin_url)}' "
            f"target='_blank' rel='noopener'>查看来源</a>"
        )
    title = html.escape(document.title)
    body = "".join(sections_html) or "<div class='empty'>这份材料还没有可展示的内容。</div>"
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · 阅读版</title>
<style>
:root {{ --ink:#1d2329; --muted:#5d6a75; --line:#dde3e8; --bg:#f7f8f6; --card:#fff; --accent:#0b6b5d; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Noto Sans CJK SC",sans-serif; color:var(--ink); background:var(--bg); line-height:1.65; }}
main {{ padding:28px clamp(16px,4vw,48px) 80px; max-width:980px; margin:0 auto; }}
h1 {{ font-size:22px; margin:0 0 4px; }}
.meta {{ color:var(--muted); font-size:13px; }}
.hint {{ background:#fff8e6; border:1px solid #edd9a3; padding:10px 14px; border-radius:10px; font-size:13px; margin:14px 0 18px; }}
.chapter {{ margin:0 0 42px; scroll-margin-top:calc(42vh + 40px); }}
.chapter-head {{ border-bottom:2px solid var(--ink); padding-bottom:8px; margin-bottom:16px; display:flex; align-items:baseline; justify-content:space-between; gap:12px; }}
.chapter-head h2 {{ font-size:18px; margin:0; }}
.toc {{ margin:0 0 22px; }}
.toc ol {{ margin:8px 0 0; padding-left:22px; columns:2; }}
.toc li {{ margin:2px 0; font-size:13px; }}
.seek {{ border:1px solid var(--line); background:#f4f7f5; color:var(--accent); border-radius:999px; padding:3px 9px; cursor:pointer; font:inherit; font-size:12px; white-space:nowrap; }}
.seek:hover {{ background:#e4efe9; }}
figure {{ margin:12px 0; }}
figure img {{ max-width:100%; border:1px solid var(--line); border-radius:8px; }}
figcaption {{ color:var(--muted); font-size:12px; }}
.member {{ display:inline; }}
p {{ margin:10px 0; }}
details summary {{ cursor:pointer; color:var(--accent); font-size:13px; }}
details.original {{ display:inline; }}
details.original summary {{ display:inline; font-size:12px; margin-left:4px; }}
.fold {{ margin:10px 0; }}
pre {{ white-space:pre-wrap; word-break:break-word; background:#f6f7f5; padding:12px; border-radius:8px; font-family:inherit; font-size:14px; }}
.video-wrap {{ position:sticky; top:0; z-index:5; background:var(--bg); padding:8px 0 14px; }}
video {{ width:100%; max-height:42vh; background:#000; border-radius:10px; }}
.empty {{ color:var(--muted); padding:20px 0; }}
a {{ color:var(--accent); }}
</style>
</head>
<body>
<main>
  <h1>{title}</h1>
  <div class="meta">来源：{html.escape(document.transcript_label)} · 时长 {html.escape(ms_to_hms(document.duration_ms))}{origin}</div>
  <div class="video-wrap"><video id="player" controls preload="metadata" src="{html.escape(video_src)}"></video></div>
  <div class="hint">这是阅读版离线页面：按画面分节，点击时间按钮跳到原片核对；若移动了视频或目录，原片链接会失效。</div>
  {toc}
  {body}
</main>
<script>
const player = document.getElementById('player');
const START_MS = {evidence.source.format_start_ms or 0};
let pendingSeek = null;
function landSeek(target) {{
  player.currentTime = target;
  player.scrollIntoView({{behavior:'smooth', block:'start'}});
  player.play().catch(() => {{}});
}}
player.addEventListener('durationchange', () => {{
  if (pendingSeek !== null) {{
    const target = pendingSeek;
    pendingSeek = null;
    landSeek(target);
  }}
}});
function seekTo(ms) {{
  const target = (ms + START_MS) / 1000;
  // Chrome exposes the container timeline for files with a start offset and
  // reports a stale normalized duration first; a seek past it would clamp to
  // the first frame, so wait once for the settled duration.
  if (START_MS > 0 && player.readyState >= 1 && target > player.duration) {{
    pendingSeek = target;
    setTimeout(() => {{
      if (pendingSeek !== null) {{
        const pending = pendingSeek;
        pendingSeek = null;
        landSeek(pending);
      }}
    }}, 600);
    return;
  }}
  landSeek(target);
}}
document.querySelectorAll('.seek').forEach(button => {{
  button.addEventListener('click', () => {{
    if (player) seekTo(Number(button.dataset.ms || 0));
  }});
}});
</script>
</body>
</html>
"""


def export_reading(project_root: Path) -> dict[str, str]:
    """Rebuild the reading view and write its offline Markdown/HTML snapshots."""
    document = reading_mod.build(project_root)
    evidence = manifest.load(project_root)
    export_dir = project_root / "knowledge"
    export_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = export_dir / "reading.md"
    html_path = export_dir / "reading.html"
    markdown_path.write_text(
        _reading_markdown(document, evidence, export_dir), encoding="utf-8"
    )
    html_path.write_text(
        _reading_html(document, evidence, export_dir), encoding="utf-8"
    )
    return {"reading_markdown": str(markdown_path), "reading_html": str(html_path)}


def export_all(project_root: Path) -> dict[str, str]:
    markdown = export_markdown(project_root)
    html_path = export_html(project_root)
    paths = {"markdown": str(markdown), "html": str(html_path)}
    paths.update(export_reading(project_root))
    return paths
