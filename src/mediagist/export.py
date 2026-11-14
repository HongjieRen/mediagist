"""Portable exports: Markdown notes and an offline HTML evidence viewer."""

from __future__ import annotations

import html
import os
from pathlib import Path
from urllib.parse import quote

from . import knowledge as knowledge_mod
from . import manifest
from .models import EvidenceManifest, KnowledgeUnit
from .timeutil import ms_to_hms


def _video_relative(evidence: EvidenceManifest, export_dir: Path) -> str:
    try:
        relative = os.path.relpath(evidence.source.path, export_dir)
    except ValueError:
        return Path(evidence.source.path).as_uri()
    return quote(relative)


def _slide_relative(slide_file: str) -> str:
    return quote("../" + slide_file)


def _source_link(evidence: EvidenceManifest, export_dir: Path, ts_ms: int) -> str:
    relative = _video_relative(evidence, export_dir)
    return f"{relative}#t={ts_ms / 1000:.1f}"


def export_markdown(project_root: Path) -> Path:
    evidence = manifest.load(project_root)
    package = knowledge_mod.load(project_root)
    export_dir = project_root / "knowledge"
    export_dir.mkdir(parents=True, exist_ok=True)
    target = export_dir / "notes.md"

    lines: list[str] = []
    title = Path(evidence.source.path).stem
    lines.append(f"# {title} · 学习笔记")
    lines.append("")
    lines.append(
        f"> 时长 {ms_to_hms(evidence.duration_ms)} · "
        f"画面 {len(evidence.slides)} 张 · "
        f"模式：{'证据整理版' if package.mode == 'skeleton' else '语义增强版'}"
    )
    lines.append("")
    for issue in package.quality:
        if issue.severity in {"warning", "error"}:
            lines.append(f"> ⚠️ {issue.message}")
    lines.append("")

    units_by_id = {unit.id: unit for unit in package.units}
    for chapter in package.chapters:
        lines.append(f"## {chapter.title}")
        lines.append("")
        lines.append(
            f"`{ms_to_hms(chapter.start_ms)} – {ms_to_hms(chapter.end_ms)}` · "
            f"[打开原片](<{_source_link(evidence, export_dir, chapter.start_ms)}>)"
        )
        lines.append("")
        for unit_id in chapter.unit_ids:
            unit = units_by_id.get(unit_id)
            if unit is None:
                continue
            lines.append(f"### {unit.title}")
            lines.append("")
            lines.append(
                f"`{ms_to_hms(unit.evidence[0].start_ms or 0)}` · "
                f"[回看](<{_source_link(evidence, export_dir, unit.evidence[0].start_ms or 0)}>)"
            )
            lines.append("")
            lines.append(unit.summary)
            lines.append("")
            slide_refs = [ref for ref in unit.evidence if ref.kind == "slide"]
            for ref in slide_refs:
                slide = next(
                    (item for item in evidence.slides if item.slide_id == ref.ref_id), None
                )
                if slide:
                    lines.append(f"![]({_slide_relative(slide.file)})")
                    lines.append("")
            if unit.detail:
                lines.append("<details>")
                lines.append("<summary>原文与画面文字</summary>")
                lines.append("")
                lines.append(unit.detail)
                lines.append("")
                lines.append("</details>")
                lines.append("")
        lines.append("---")
        lines.append("")

    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def _render_unit(unit: KnowledgeUnit, evidence: EvidenceManifest, export_dir: Path) -> str:
    start = unit.evidence[0].start_ms if unit.evidence else 0
    start = start or 0
    slide_refs = [ref for ref in unit.evidence if ref.kind == "slide"]
    images: list[str] = []
    for ref in slide_refs:
        slide = next((item for item in evidence.slides if item.slide_id == ref.ref_id), None)
        if slide:
            images.append(
                '<figure><img loading="lazy" src="{}" alt="{}">'
                '<figcaption>{}</figcaption></figure>'.format(
                    html.escape(_slide_relative(slide.file)),
                    html.escape(slide.slide_id),
                    html.escape(ms_to_hms(slide.ts_ms)),
                )
            )
    detail = ""
    if unit.detail:
        detail = (
            "<details><summary>原文与画面文字</summary><pre>{}</pre></details>".format(
                html.escape(unit.detail)
            )
        )
    return f"""
    <article class="unit" data-search="{html.escape((unit.title + ' ' + unit.summary + ' ' + (unit.detail or '')).lower())}">
      <header>
        <h3>{html.escape(unit.title)}</h3>
        <button class="seek" data-ms="{start}">{html.escape(ms_to_hms(start))}</button>
      </header>
      <p class="summary">{html.escape(unit.summary)}</p>
      {''.join(images)}
      {detail}
    </article>
    """


def export_html(project_root: Path) -> Path:
    evidence = manifest.load(project_root)
    package = knowledge_mod.load(project_root)
    export_dir = project_root / "knowledge"
    export_dir.mkdir(parents=True, exist_ok=True)
    target = export_dir / "index.html"

    units_by_id = {unit.id: unit for unit in package.units}
    chapters_html: list[str] = []
    nav_html: list[str] = []
    for chapter in package.chapters:
        nav_html.append(
            f'<a href="#{chapter.id}">{html.escape(chapter.title)}</a>'
        )
        cards = "".join(
            _render_unit(units_by_id[unit_id], evidence, export_dir)
            for unit_id in chapter.unit_ids
            if unit_id in units_by_id
        )
        chapters_html.append(
            f"""
            <section class="chapter" id="{chapter.id}">
              <header class="chapter-head">
                <h2>{html.escape(chapter.title)}</h2>
                <div class="meta">{html.escape(ms_to_hms(chapter.start_ms))} – {html.escape(ms_to_hms(chapter.end_ms))}</div>
              </header>
              {cards}
            </section>
            """
        )

    quality_html = ""
    if package.quality:
        items = "".join(
            f"<li class='{issue.severity}'>{html.escape(issue.message)}</li>"
            for issue in package.quality
        )
        quality_html = f"<details class='quality'><summary>处理说明与限制</summary><ul>{items}</ul></details>"

    video_src = _video_relative(evidence, export_dir)
    title = html.escape(Path(evidence.source.path).stem)
    mode_label = "证据整理版 · 未生成语义摘要" if package.mode == "skeleton" else "语义增强版"

    document = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · 学习笔记</title>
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
.meta {{ color:var(--muted); font-size:13px; }}
.unit {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin-bottom:16px; }}
.unit header {{ display:flex; align-items:baseline; justify-content:space-between; gap:12px; }}
.unit h3 {{ font-size:17px; margin:0 0 4px; }}
.summary {{ margin:6px 0 10px; }}
.seek {{ border:1px solid var(--line); background:#f4f7f5; color:var(--accent); border-radius:999px; padding:4px 10px; cursor:pointer; font:inherit; font-size:12px; white-space:nowrap; }}
.seek:hover {{ background:#e4efe9; }}
figure {{ margin:12px 0; }}
figure img {{ max-width:100%; border:1px solid var(--line); border-radius:8px; }}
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
    <div class="sub">{html.escape(mode_label)}<br>{html.escape(ms_to_hms(evidence.duration_ms))} · {len(evidence.slides)} 张画面</div>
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
document.querySelectorAll('.seek').forEach(button => {{
  button.addEventListener('click', () => {{
    const ms = Number(button.dataset.ms || 0);
    if (player) {{
      player.currentTime = ms / 1000;
      player.scrollIntoView({{behavior:'smooth', block:'start'}});
      player.play().catch(() => {{}});
    }}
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
    section.style.display = hasVisible ? '' : 'none';
  }});
  empty.style.display = visible === 0 ? 'block' : 'none';
}});
</script>
</body>
</html>
"""
    target.write_text(document, encoding="utf-8")
    return target


def export_all(project_root: Path) -> dict[str, str]:
    markdown = export_markdown(project_root)
    html_path = export_html(project_root)
    return {"markdown": str(markdown), "html": str(html_path)}
