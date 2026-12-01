"""Portable reading-view exports: Obsidian-friendly Markdown and interactive HTML."""

from __future__ import annotations

import html
import json
from pathlib import Path

from . import manifest
from . import reading as reading_mod
from .models import EvidenceManifest
from .timeutil import ms_to_hms


def _yaml_str(value: str) -> str:
    """Render a scalar string safely as a double-quoted YAML value."""
    return json.dumps(value, ensure_ascii=False)


def _reading_markdown(
    document: reading_mod.ReadingDocument,
    evidence: EvidenceManifest,
    export_dir: Path,
) -> str:
    from .export import _slide_relative, _video_relative

    video = _video_relative(evidence, export_dir)

    def seek(ms: int) -> str:
        return f"[{ms_to_hms(ms, with_ms=True)}]({video}#t={ms / 1000:.3f})"

    lines = [
        "---",
        f"title: {_yaml_str(document.title)}",
        f"source: {_yaml_str(document.transcript_label)}",
        f"duration: {_yaml_str(ms_to_hms(document.duration_ms))}",
        f"duration_ms: {document.duration_ms}",
        f"sections: {len(document.sections)}",
    ]
    if document.author:
        lines.append(f"author: {_yaml_str(document.author)}")
    if document.origin_url:
        lines.append(f"origin_url: {_yaml_str(document.origin_url)}")
    lines.extend(["tags:", "  - mediagist", "  - video-notes", "---", ""])

    lines.extend([f"# {document.title}", ""])
    lines.append(f"> 来源：{document.transcript_label} · 时长 {ms_to_hms(document.duration_ms)}")
    if document.origin_url:
        lines.append(f"> [查看来源]({document.origin_url})")
    lines.append("")
    starred_members = [
        member
        for section in document.sections
        for paragraph in section.paragraphs
        for member in paragraph.segments
        if member.starred
    ]
    if starred_members:
        lines.extend(["## 重点书签", ""])
        for member in starred_members:
            note_part = f"（笔记：{member.bookmark_note}）" if member.bookmark_note else ""
            lines.append(f"- ★ {seek(member.start_ms)} {member.text}{note_part}")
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
                star = "★ " if member.starred else ""
                bm_note = f"（笔记：{member.bookmark_note}）" if member.bookmark_note else ""
                lines.append(f"- {star}{seek(member.start_ms)} {member.text}{bm_note}")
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
    from .export import _slide_relative, _video_relative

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
                star_badge = ""
                if member.starred:
                    note_txt = (
                        f"（{html.escape(member.bookmark_note)}）"
                        if member.bookmark_note
                        else ""
                    )
                    star_badge = f"<span class='bm-tag'>★{note_txt}</span> "
                cls = "member starred" if member.starred else "member"
                starred_attr = " data-starred='1'" if member.starred else ""
                members.append(
                    f"<span class='{cls}' data-start='{member.start_ms}' "
                    f"data-end='{member.end_ms}'{starred_attr}>{seek(member.start_ms)} "
                    f"{star_badge}{html.escape(member.text)}{detail}</span>"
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
            f"<section class='chapter' id='reading-section-{index}' "
            f"data-start='{section.start_ms}' data-end='{section.end_ms}'>"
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
.chapter {{ margin:0 0 42px; scroll-margin-top:calc(42vh + 80px); }}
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
.member {{ display:inline; border-radius:4px; transition:background .15s; }}
.member.active-playing {{ background:#dff3eb; box-shadow:0 0 0 2px #dff3eb; }}
.member.starred {{ background:#fff6db; border-radius:4px; padding:1px 3px; }}
.bm-tag {{ color:#9a6700; font-size:12px; font-weight:600; }}
.chapter.active-playing > .chapter-head {{ border-bottom-color:var(--accent); }}
p {{ margin:10px 0; }}
details summary {{ cursor:pointer; color:var(--accent); font-size:13px; }}
details.original {{ display:inline; }}
details.original summary {{ display:inline; font-size:12px; margin-left:4px; }}
.fold {{ margin:10px 0; }}
pre {{ white-space:pre-wrap; word-break:break-word; background:#f6f7f5; padding:12px; border-radius:8px; font-family:inherit; font-size:14px; }}
.video-wrap {{ position:sticky; top:0; z-index:5; background:var(--bg); padding:8px 0 10px; }}
video {{ width:100%; max-height:42vh; background:#000; border-radius:10px; display:block; }}
.reading-toolbar {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-top:8px; }}
.reading-toolbar input[type=search] {{ flex:1 1 200px; padding:6px 10px; border:1px solid var(--line); border-radius:8px; font:inherit; font-size:13px; background:#fff; }}
.rate-btn {{ border:1px solid var(--line); background:#fff; border-radius:999px; padding:3px 9px; cursor:pointer; font:inherit; font-size:12px; }}
.rate-btn.active {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
.follow {{ display:flex; gap:5px; align-items:center; font-size:12px; color:var(--muted); }}
.empty {{ color:var(--muted); padding:20px 0; }}
a {{ color:var(--accent); }}
</style>
</head>
<body>
<main>
  <h1>{title}</h1>
  <div class="meta">来源：{html.escape(document.transcript_label)} · 时长 {html.escape(ms_to_hms(document.duration_ms))}{origin}</div>
  <div class="video-wrap">
    <video id="player" controls preload="metadata" src="{html.escape(video_src)}"></video>
    <div class="reading-toolbar">
      <input id="reading-search" type="search" placeholder="搜索本页讲稿或画面文字… (/ 聚焦)">
      <span id="reading-search-count" class="meta"></span>
      <button class="rate-btn active" data-rate="1" type="button">1x</button>
      <button class="rate-btn" data-rate="1.25" type="button">1.25x</button>
      <button class="rate-btn" data-rate="1.5" type="button">1.5x</button>
      <button class="rate-btn" data-rate="2" type="button">2x</button>
      <label class="follow"><input type="checkbox" id="follow-play"> 跟随播放</label>
      <label class="follow"><input type="checkbox" id="starred-only"> 只看标星</label>
    </div>
  </div>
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

const searchInput = document.getElementById('reading-search');
const searchCount = document.getElementById('reading-search-count');
const starredOnly = document.getElementById('starred-only');
const chapters = Array.from(document.querySelectorAll('.chapter'));
function applyReadingSearch() {{
  const query = (searchInput.value || '').trim().toLowerCase();
  const onlyStarred = Boolean(starredOnly && starredOnly.checked);
  let visible = 0;
  chapters.forEach(sec => {{
    const textMatch = !query || sec.textContent.toLowerCase().includes(query);
    const starMatch = !onlyStarred || Boolean(sec.querySelector('.member.starred'));
    const match = textMatch && starMatch;
    sec.style.display = match ? '' : 'none';
    if (match) visible += 1;
  }});
  searchCount.textContent = (query || onlyStarred) ? `命中 ${{visible}}/${{chapters.length}} 节` : '';
}}
searchInput.addEventListener('input', applyReadingSearch);
if (starredOnly) starredOnly.addEventListener('change', applyReadingSearch);

const rates = [1, 1.25, 1.5, 2];
const rateButtons = Array.from(document.querySelectorAll('.rate-btn'));
function setRate(rate) {{
  player.playbackRate = rate;
  rateButtons.forEach(btn => btn.classList.toggle('active', Number(btn.dataset.rate) === rate));
}}
rateButtons.forEach(btn => btn.addEventListener('click', () => setRate(Number(btn.dataset.rate || 1))));

let lastActiveMember = null;
const members = Array.from(document.querySelectorAll('.member[data-start]'));
const followPlay = document.getElementById('follow-play');
player.addEventListener('timeupdate', () => {{
  const ms = Math.max(0, Math.round(player.currentTime * 1000 - START_MS));
  let activeMember = null;
  for (const el of members) {{
    const start = Number(el.dataset.start);
    const end = Number(el.dataset.end);
    const hit = ms >= start && ms <= end;
    el.classList.toggle('active-playing', hit);
    if (hit && !activeMember) activeMember = el;
  }}
  for (const sec of chapters) {{
    const start = Number(sec.dataset.start);
    const end = Number(sec.dataset.end);
    sec.classList.toggle('active-playing', ms >= start && ms <= end);
  }}
  if (followPlay.checked && activeMember && activeMember !== lastActiveMember) {{
    lastActiveMember = activeMember;
    activeMember.scrollIntoView({{block:'nearest', behavior:'smooth'}});
  }}
}});

document.addEventListener('keydown', (event) => {{
  const tag = (event.target && event.target.tagName) || '';
  // Leave browser and OS shortcuts (Cmd+←, Cmd+[ …) alone.
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {{
    if (event.key === 'Escape' && event.target === searchInput) {{
      searchInput.value = '';
      applyReadingSearch();
      searchInput.blur();
    }}
    return;
  }}
  if (event.key === ' ') {{
    event.preventDefault();
    if (player.paused) player.play().catch(() => {{}});
    else player.pause();
  }} else if (event.key === 'ArrowLeft') {{
    event.preventDefault();
    player.currentTime = Math.max(0, player.currentTime - 5);
  }} else if (event.key === 'ArrowRight') {{
    event.preventDefault();
    player.currentTime = Math.max(0, player.currentTime + 5);
  }} else if (event.key === '[' || event.key === ']') {{
    const idx = rates.indexOf(player.playbackRate);
    const cur = idx === -1 ? 0 : idx;
    const next = event.key === '[' ? Math.max(0, cur - 1) : Math.min(rates.length - 1, cur + 1);
    setRate(rates[next]);
  }} else if (event.key === '/') {{
    event.preventDefault();
    searchInput.focus();
  }}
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
