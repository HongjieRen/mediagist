"""Portable reading-view exports: Obsidian-friendly Markdown and interactive HTML."""

from __future__ import annotations

import html
import json
from pathlib import Path

from . import knowledge as knowledge_mod
from . import manifest, math_render
from . import reading as reading_mod
from .i18n import Labels, material_language, runtime_js
from .models import EvidenceManifest, KnowledgePackage, KnowledgeUnit
from .timeutil import ms_to_hms


def _load_enriched_overlay(
    project_root: Path, source_hash: str
) -> KnowledgePackage | None:
    path = project_root / "knowledge" / "knowledge.json"
    if not path.is_file():
        return None
    try:
        pkg = knowledge_mod.load(project_root)
    except Exception:
        return None
    if pkg.mode != "enriched" or pkg.source_hash != source_hash:
        return None
    return pkg


def _unit_time_ms(unit: KnowledgeUnit) -> int:
    starts = [ref.start_ms for ref in unit.evidence if ref.start_ms is not None]
    return min(starts) if starts else 0


def _map_units_to_sections(
    sections: list[reading_mod.ReadingSection],
    units: list[KnowledgeUnit],
) -> dict[int, list[KnowledgeUnit]]:
    if not sections or not units:
        return {}
    mapped: dict[int, list[KnowledgeUnit]] = {}
    for unit in units:
        pt = _unit_time_ms(unit)
        target_idx = next(
            (i for i, sec in enumerate(sections) if sec.start_ms <= pt < sec.end_ms),
            None,
        )
        if target_idx is None:
            target_idx = min(
                range(len(sections)),
                key=lambda i: min(
                    abs(pt - sections[i].start_ms), abs(pt - sections[i].end_ms)
                ),
            )
        mapped.setdefault(target_idx, []).append(unit)
    return mapped


def _yaml_str(value: str) -> str:
    """Render a scalar string safely as a double-quoted YAML value."""
    return json.dumps(value, ensure_ascii=False)


def _reading_markdown(
    document: reading_mod.ReadingDocument,
    evidence: EvidenceManifest,
    export_dir: Path,
    package: KnowledgePackage | None = None,
    labels: Labels | None = None,
    source: str | None = None,
) -> str:
    from .export import _slide_relative, _video_relative

    L = labels or Labels("zh")
    source_text = source if source is not None else document.transcript_label
    video = _video_relative(evidence, export_dir)

    def seek(ms: int) -> str:
        return f"[{ms_to_hms(ms, with_ms=True)}]({video}#t={ms / 1000:.3f})"

    lines = [
        "---",
        f"title: {_yaml_str(document.title)}",
        f"source: {_yaml_str(source_text)}",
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
    lines.append(f"> {L('来源：')}{source_text} · {L('时长')} {ms_to_hms(document.duration_ms)}")
    if document.origin_url:
        lines.append(f"> [{L('查看来源')}]({document.origin_url})")
    lines.append("")
    if package is not None and package.overview is not None:
        ov = package.overview
        lines.extend([f"## {L('语义总览')}", ""])
        if ov.thesis:
            lines.extend([ov.thesis, ""])
        if ov.takeaways:
            lines.extend([f"### {L('主要结论')}", ""])
            lines.extend(f"- {item}" for item in ov.takeaways)
            lines.append("")
    section_units = (
        _map_units_to_sections(document.sections, package.units)
        if package is not None
        else {}
    )
    starred_members = [
        member
        for section in document.sections
        for paragraph in section.paragraphs
        for member in paragraph.segments
        if member.starred
    ]
    if starred_members:
        lines.extend([f"## {L('重点书签')}", ""])
        for member in starred_members:
            note_part = L("（笔记：{note}）", note=member.bookmark_note) if member.bookmark_note else ""
            lines.append(f"- ★ {seek(member.start_ms)} {member.text}{note_part}")
        lines.append("")
    for idx, section in enumerate(document.sections):
        lines.append(
            f"## {ms_to_hms(section.start_ms, with_ms=True)} – "
            f"{ms_to_hms(section.end_ms, with_ms=True)}"
        )
        lines.append("")
        sec_units = section_units.get(idx, [])
        if sec_units:
            lines.extend([f"### {L('本节要点')}", ""])
            for unit in sec_units:
                badges: list[str] = []
                if any(ref.note == "visual" for ref in unit.evidence):
                    badges.append(L("画面读图"))
                if unit.status != "supported":
                    badges.append(L("待核对"))
                badge_txt = f"（{' · '.join(badges)}）" if badges else ""
                lines.append(f"- **{unit.title}**{badge_txt}：{unit.summary}")
            lines.append("")
        if section.primary is not None:
            image = section.primary
            lines.append(f"![{image.slide_id}]({_slide_relative(image.file)})")
            lines.append(f"{seek(image.at_ms)} {L('画面')}")
            if image.ocr_text:
                lines.append("")
                lines.append(L("画面文字（OCR）："))
                lines.append("")
                lines.append(f"<pre>{html.escape(image.ocr_text)}</pre>")
            lines.append("")
        for paragraph in section.paragraphs:
            for member in paragraph.segments:
                star = "★ " if member.starred else ""
                bm_note = L("（笔记：{note}）", note=member.bookmark_note) if member.bookmark_note else ""
                lines.append(f"- {star}{seek(member.start_ms)} {member.text}{bm_note}")
                if member.original_text is not None:
                    note = (
                        L("（修订说明：{note}）", note=member.revision_note) if member.revision_note else ""
                    )
                    lines.append(f"  - {L('原文：')}{member.original_text}{note}")
            lines.append("")
        if section.additional:
            lines.append(L("同期画面："))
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
    package: KnowledgePackage | None = None,
    labels: Labels | None = None,
    source_html: str | None = None,
) -> str:
    from .export import _slide_relative, _video_relative

    L = labels or Labels("zh")
    source_html = source_html if source_html is not None else html.escape(document.transcript_label)
    video_src = _video_relative(evidence, export_dir)

    def seek(ms: int, label_html: str | None = None) -> str:
        return (
            f"<button class='seek' data-ms='{ms}'>"
            f"{label_html or html.escape(ms_to_hms(ms, with_ms=True))}</button>"
        )

    def figure(image: reading_mod.ReadingImage) -> str:
        ocr = ""
        if image.ocr_text:
            ocr = (
                f"<details><summary>{L.ui('画面文字（OCR）')}</summary>"
                f"<pre>{html.escape(image.ocr_text)}</pre></details>"
            )
        return (
            f"<figure><img loading='lazy' src='{html.escape(_slide_relative(image.file))}' "
            f"alt='{html.escape(image.slide_id)}'>"
            f"<figcaption>{seek(image.at_ms)} {html.escape(image.slide_id)}</figcaption>"
            f"{ocr}</figure>"
        )

    section_units = (
        _map_units_to_sections(document.sections, package.units)
        if package is not None
        else {}
    )
    overview_html = ""
    if package is not None and package.overview is not None:
        ov = package.overview
        takeaways_html = (
            f"<h3>{L.ui('主要结论')}</h3><ul>"
            + "".join(f"<li>{html.escape(item)}</li>" for item in ov.takeaways)
            + "</ul>"
            if ov.takeaways
            else ""
        )
        overview_html = (
            "<section class='chapter semantic-overview' id='semantic-overview'>"
            f"<h2>{L.ui('语义总览')}</h2>"
            + (f"<p class='thesis'>{html.escape(ov.thesis)}</p>" if ov.thesis else "")
            + takeaways_html
            + "</section>"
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
                        f"\n{L('修订说明：')}{member.revision_note}" if member.revision_note else ""
                    )
                    detail = (
                        f"<details class='original'><summary>{L.ui('原文与修订')}</summary>"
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
                f"<details class='fold'><summary>{L.ui('同期画面（{n}）', n=len(section.additional))}</summary>"
                f"{figures}</details>"
            )
        primary = figure(section.primary) if section.primary is not None else ""
        sec_units = section_units.get(index - 1, [])
        insights_html = ""
        if sec_units:
            items = []
            for unit in sec_units:
                u_badges = ""
                if any(ref.note == "visual" for ref in unit.evidence):
                    u_badges += f"<span class='bm-tag'>{L.ui('画面读图')}</span>"
                if unit.status != "supported":
                    u_badges += f"<span class='bm-tag'>{L.ui('待核对')}</span>"
                items.append(
                    f"<li><b>{html.escape(unit.title)}</b> {u_badges}：{html.escape(unit.summary)}</li>"
                )
            insights_html = (
                f"<div class='section-insights'><strong>{L.ui('本节要点')}</strong><ul>"
                + "".join(items)
                + "</ul></div>"
            )
        sections_html.append(
            f"<section class='chapter' id='reading-section-{index}' "
            f"data-start='{section.start_ms}' data-end='{section.end_ms}'>"
            f"<header class='chapter-head'><h2>{html.escape(ms_to_hms(section.start_ms))} – "
            f"{html.escape(ms_to_hms(section.end_ms))}</h2>"
            f"<div class='meta'>{seek(section.start_ms, L.ui('跳到本节'))}</div></header>"
            f"{insights_html}{primary}{''.join(paragraphs)}{additional}</section>"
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
            f"<details class='toc'><summary>{L.ui('节目录（{n} 节）', n=len(document.sections))}</summary>"
            f"<ol>{entries}</ol></details>"
        )

    origin = ""
    if document.origin_url:
        origin = (
            f" · <a href='{html.escape(document.origin_url)}' "
            f"target='_blank' rel='noopener'>{L.ui('查看来源')}</a>"
        )
    title = html.escape(document.title)
    body = "".join(sections_html) or f"<div class='empty'>{L.ui('这份材料还没有可展示的内容。')}</div>"
    return f"""<!doctype html>
<html lang="{L.html_lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · {html.escape(L('阅读版'))}</title>
{L.title_meta(document.title + ' · ', '阅读版')}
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
.semantic-overview {{ background:#f5f8f6; border:1px solid var(--line); border-radius:12px; padding:14px 18px; margin-bottom:20px; }}
.section-insights {{ background:#f8faf9; border-left:3px solid var(--accent); padding:8px 12px; border-radius:6px; margin:10px 0; font-size:14px; }}
.section-insights ul {{ margin:6px 0 0; padding-left:18px; }}
{math_render.MATH_CSS}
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
.rate-btn, .lang-btn {{ border:1px solid var(--line); background:#fff; border-radius:999px; padding:3px 9px; cursor:pointer; font:inherit; font-size:12px; }}
.rate-btn.active {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
.follow {{ display:flex; gap:5px; align-items:center; font-size:12px; color:var(--muted); }}
.empty {{ color:var(--muted); padding:20px 0; }}
a {{ color:var(--accent); }}
</style>
</head>
<body>
<main>
  <h1>{title}</h1>
  <div class="meta">{L.ui('来源：')}{source_html} · {L.ui('时长')} {html.escape(ms_to_hms(document.duration_ms))}{origin}</div>
  <div class="video-wrap">
    <video id="player" controls preload="metadata" src="{html.escape(video_src)}"></video>
    <div class="reading-toolbar">
      <input id="reading-search" type="search" placeholder="{html.escape(L('搜索本页讲稿或画面文字… (/ 聚焦)'))}" data-k-placeholder="搜索本页讲稿或画面文字… (/ 聚焦)">
      <span id="reading-search-count" class="meta"></span>
      <button class="rate-btn active" data-rate="1" type="button">1x</button>
      <button class="rate-btn" data-rate="1.25" type="button">1.25x</button>
      <button class="rate-btn" data-rate="1.5" type="button">1.5x</button>
      <button class="rate-btn" data-rate="2" type="button">2x</button>
      <label class="follow"><input type="checkbox" id="follow-play"> {L.ui('跟随播放')}</label>
      <label class="follow"><input type="checkbox" id="starred-only"> {L.ui('只看标星')}</label>
      <button class="lang-btn" id="lang-btn" type="button" title="English / 中文">EN</button>
    </div>
  </div>
  <div class="hint">{L.ui('这是阅读版离线页面：按画面分节，点击时间按钮跳到原片核对；若移动了视频或目录，原片链接会失效。')}</div>
  {overview_html}
  {toc}
  {body}
</main>
<script>
{runtime_js(L.lang)}const player = document.getElementById('player');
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
  searchCount.textContent = (query || onlyStarred) ? tr('命中 {{visible}}/{{total}} 节', {{ visible, total: chapters.length }}) : '';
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
{math_render.MATH_JS}
renderMath(document.body);
</script>
</body>
</html>
"""


def export_labels(project_root: Path) -> tuple[Labels, str, dict[str, object]]:
    """Labels in the material's language, plus the transcript source label key."""
    transcript = knowledge_mod.load_transcript(project_root)
    if transcript is not None:
        lang = material_language(transcript.language, transcript.text)
    else:  # no speech: judge by the slide text; nothing at all reads as Chinese
        pages, _ = knowledge_mod._load_ocr(project_root, manifest.load(project_root))
        lang = material_language(None, "\n".join(str(page.get("text", "")) for page in pages.values()))
    key, values = reading_mod.source_label_parts(transcript)
    return Labels(lang), key, values


def export_reading(project_root: Path) -> dict[str, str]:
    """Rebuild the reading view and write its offline Markdown/HTML snapshots."""
    document = reading_mod.build(project_root)
    evidence = manifest.load(project_root)
    package = _load_enriched_overlay(project_root, evidence.source.content_hash)
    export_dir = project_root / "knowledge"
    export_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = export_dir / "reading.md"
    html_path = export_dir / "reading.html"
    labels, source_key, source_values = export_labels(project_root)
    markdown_path.write_text(
        _reading_markdown(
            document, evidence, export_dir, package=package, labels=labels,
            source=labels(source_key, **source_values),
        ),
        encoding="utf-8",
    )
    html_path.write_text(
        _reading_html(
            document, evidence, export_dir, package=package, labels=labels,
            source_html=labels.ui(source_key, **source_values),
        ),
        encoding="utf-8",
    )
    return {"reading_markdown": str(markdown_path), "reading_html": str(html_path)}
