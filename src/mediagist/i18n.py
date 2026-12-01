"""Labels for exported notes and the offline pages, in Chinese or English.

Keys are the Chinese text, with ``{name}`` placeholders.  Exports are written
in the language of the material (an English lecture gets English headings);
the offline HTML pages also switch their interface labels to the reader's
browser language at runtime.  Content (transcripts, OCR text, notes, titles)
is never translated.
"""

from __future__ import annotations

import html
import json
import re

EXPORT_EN: dict[str, str] = {
    # shared
    "学习手册": "Study handbook",
    "阅读版": "Reading view",
    "总览": "Overview",
    "语义总览": "Semantic overview",
    "关键问题": "Key questions",
    "主要结论": "Main conclusions",
    "阅读时注意": "Read with care",
    "人工修订": "Revised by you",
    "模型归纳": "Model summary",
    "画面读图": "Read from the image",
    "待核对": "Check this",
    "缺少支持": "Unsupported",
    "画面文字（OCR）": "Text on screen (OCR)",
    "画面文字（OCR）：": "Text on screen (OCR):",
    "适用条件：": "Applies when:",
    "原文证据": "Source evidence",
    "【逐字引文】": "[Verbatim quotes]",
    "【画面读图】": "[Read from the image]",
    "【演讲原文】": "[Speech]",
    "【画面文字】": "[Text on screen]",
    "原文：": "Original: ",
    "人工修订：": "Revised: ",
    "修订说明：": "Note: ",
    "（修订说明：{note}）": " (note: {note})",
    "（笔记：{note}）": " (note: {note})",
    "（{label}）": " ({label})",
    "维度": "Aspect",
    "来源：": "Source: ",
    "时长": "Duration",
    "查看来源": "View source",
    "打开原片": "Open video",
    "回看": "Watch",
    "总览依据": "Overview source",
    "跟随播放": "Follow playback",
    "只看标星": "Starred only",
    # notes.md / index.html
    "{title} · 学习手册": "{title} · Study handbook",
    "时长 {duration} · 画面 {slides} 张 · 模式：{mode}": "Duration {duration} · {slides} frames · Mode: {mode}",
    "语义整理版": "Semantic notes",
    "证据整理版": "Evidence notes",
    "图文多模态（发送 {n} 张画面）": "text + images ({n} frames sent)",
    "纯文本": "text only",
    "模型请求 {calls} 次（含重试）；输入 {chars} 字符，非计费 token 数":
        "Model requests: {calls} (incl. retries); input: {chars} characters (not billed tokens)",
    "处理说明与限制": "Processing notes and limits",
    "语义整理版 · 每条均可展开证据": "Semantic notes · every point expands to its evidence",
    "证据整理版 · 未生成语义摘要": "Evidence notes · no semantic summary",
    "正文引用证据块 {used}/{total}": "Evidence blocks cited: {used}/{total}",
    "{n} 张画面": "{n} frames",
    "搜索文字…": "Search…",
    "搜索": "Search",
    "这是“图文知识 + 原始证据”的离线页面。点击时间按钮可跳到原片；若移动了视频或目录，原片链接会失效。":
        "Offline notes with their original evidence. Click a time to jump to the video; "
        "moving the video or this folder breaks the video link.",
    "没有匹配的内容。": "No matches.",
    # reading.md / reading.html
    "重点书签": "Bookmarks",
    "本节要点": "Key points in this section",
    "画面": "frame",
    "同期画面：": "Other frames:",
    "同期画面（{n}）": "Other frames ({n})",
    "原文与修订": "Original and revision",
    "跳到本节": "Jump to section",
    "节目录（{n} 节）": "Sections ({n})",
    "这份材料还没有可展示的内容。": "Nothing to show for this material yet.",
    "搜索本页讲稿或画面文字… (/ 聚焦)": "Search the transcript or on-screen text… (/ to focus)",
    "这是阅读版离线页面：按画面分节，点击时间按钮跳到原片核对；若移动了视频或目录，原片链接会失效。":
        "Offline reading view: sections follow the slides; click a time to check it in the video. "
        "Moving the video or this folder breaks the video link.",
    "命中 {visible}/{total} 节": "{visible}/{total} sections match",
    # transcript source labels
    "还没有转写": "No transcript yet",
    "本地字幕": "Local subtitles",
    "course2md 原始时间线": "course2md raw timeline",
    "course2md 原始时间线（{source}）": "course2md raw timeline ({source})",
    "语音识别稿（course2md {model}）": "Speech recognition (course2md {model})",
    "语音识别稿（ASR）": "Speech recognition (ASR)",
    "语音识别稿（SenseVoice）": "Speech recognition (SenseVoice)",
    "语音识别稿（{provider}）": "Speech recognition ({provider})",
    "转写（{provider}）": "Transcript ({provider})",
}

_CJK = re.compile(r"[一-鿿]")


def fill(text: str, values: dict[str, object]) -> str:
    for name, value in values.items():
        text = text.replace("{" + name + "}", str(value))
    return text


def material_language(language: str | None, text: str = "") -> str:
    """"zh" or "en" for labels: the recorded language, else the share of Chinese text."""
    code = (language or "").strip().lower()
    if code.startswith("zh"):
        return "zh"
    if code and code != "auto":
        return "en"
    sample = text[:8000]
    cjk = len(_CJK.findall(sample))
    latin_words = len(re.findall(r"[A-Za-z]+", sample))
    if not cjk and not latin_words:
        return "zh"
    # A Chinese character carries about a word; mixed slides still read as Chinese.
    return "zh" if cjk >= latin_words * 0.5 else "en"


class Labels:
    """Render label keys in one language; ``ui`` marks them for the page's switcher."""

    def __init__(self, lang: str) -> None:
        self.lang = "en" if lang == "en" else "zh"

    def __call__(self, key: str, **values: object) -> str:
        text = EXPORT_EN.get(key, key) if self.lang == "en" else key
        return fill(text, values)

    def ui(self, key: str, **values: object) -> str:
        attrs = f" data-k='{html.escape(key)}'"
        if values:
            attrs += f" data-v='{html.escape(json.dumps(values, ensure_ascii=False))}'"
        return f"<span class='ui'{attrs}>{html.escape(self(key, **values))}</span>"

    @property
    def html_lang(self) -> str:
        return "en" if self.lang == "en" else "zh-CN"

    def title_meta(self, prefix: str, key: str) -> str:
        """``<meta>`` the runtime uses to retitle the page: *prefix* is escaped text."""
        return (
            f"<meta name='mg-title' data-prefix='{html.escape(prefix)}' "
            f"data-k='{html.escape(key)}'>"
        )


def runtime_js(default_lang: str) -> str:
    """Script for an offline page: switch `.ui` labels to the reader's language.

    The page is written in *default_lang*; a saved choice ("mediagist.lang") or
    the browser language decides what is shown.  Expects a ``#lang-btn``.
    """
    table = json.dumps(EXPORT_EN, ensure_ascii=False).replace("</", "<\\/")
    return (
        "const UI_EN = " + table + ";\n"
        "const LANG = (() => {\n"
        "  try {\n"
        "    const saved = localStorage.getItem('mediagist.lang');\n"
        "    if (saved === 'zh' || saved === 'en') return saved;\n"
        "  } catch (_) {}\n"
        "  return /^zh\\b/i.test(navigator.language || '') ? 'zh' : 'en';\n"
        "})();\n"
        "function tr(key, vars) {\n"
        "  let text = LANG === 'en' && Object.prototype.hasOwnProperty.call(UI_EN, key) ? UI_EN[key] : key;\n"
        "  if (vars) text = text.replace(/\\{(\\w+)\\}/g, (match, name) => (name in vars ? String(vars[name]) : match));\n"
        "  return text;\n"
        "}\n"
        "(function applyLanguage() {\n"
        "  const button = document.getElementById('lang-btn');\n"
        "  if (button) {\n"
        "    button.textContent = LANG === 'en' ? '中文' : 'EN';\n"
        "    button.addEventListener('click', () => {\n"
        "      try { localStorage.setItem('mediagist.lang', LANG === 'en' ? 'zh' : 'en'); } catch (_) {}\n"
        "      location.reload();\n"
        "    });\n"
        f"  }}\n  if (LANG === {json.dumps(default_lang)}) return;\n"
        "  document.documentElement.lang = LANG === 'en' ? 'en' : 'zh-CN';\n"
        "  document.querySelectorAll('.ui').forEach((el) => {\n"
        "    el.textContent = tr(el.dataset.k, el.dataset.v ? JSON.parse(el.dataset.v) : null);\n"
        "  });\n"
        "  document.querySelectorAll('[data-k-placeholder]').forEach((el) => {\n"
        "    el.placeholder = tr(el.dataset.kPlaceholder);\n"
        "  });\n"
        "  const titleMeta = document.querySelector('meta[name=\"mg-title\"]');\n"
        "  if (titleMeta) document.title = titleMeta.dataset.prefix + tr(titleMeta.dataset.k);\n"
        "})();\n"
    )
