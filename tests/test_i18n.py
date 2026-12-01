"""Export labels follow the material's language; content is never translated."""

from __future__ import annotations

import json
from pathlib import Path

from mediagist import checkpoint, export, i18n, knowledge, reading
from mediagist.models import Transcript, TranscriptSegment


def test_material_language() -> None:
    assert i18n.material_language("zh") == "zh"
    assert i18n.material_language("en-US") == "en"
    assert i18n.material_language("ja") == "en"
    assert i18n.material_language(None, "Today we look at gradient descent") == "en"
    assert i18n.material_language("auto", "今天讲梯度下降 with a few English words") == "zh"
    assert i18n.material_language(None, "") == "zh"


def test_labels_and_source_label_parts() -> None:
    en = i18n.Labels("en")
    assert en("同期画面（{n}）", n=3) == "Other frames (3)"
    assert en("not a key") == "not a key"
    assert i18n.Labels("zh")("同期画面（{n}）", n=3) == "同期画面（3）"
    span = en.ui("节目录（{n} 节）", n=2)
    assert "data-k='节目录（{n} 节）'" in span and ">Sections (2)<" in span
    transcript = Transcript(source_hash="h", provider="course2md-asr", model="qwen3-1.7b")
    assert reading.source_label_parts(transcript) == (
        "语音识别稿（course2md {model}）", {"model": "qwen3-1.7b"}
    )
    assert reading.source_label(transcript) == "语音识别稿（course2md qwen3-1.7b）"
    assert reading.source_label(None) == "还没有转写"
    for key in ("还没有转写", "本地字幕", "语音识别稿（ASR）", "转写（{provider}）"):
        assert key in i18n.EXPORT_EN


def test_english_lecture_exports_with_english_labels(evidence_project: Path) -> None:
    root = evidence_project
    transcript = Transcript.model_validate_json(
        (root / "transcript/transcript.json").read_text(encoding="utf-8")
    )
    english = transcript.model_copy(update={
        "language": "en",
        "segments": [TranscriptSegment(id="seg_1", start_ms=0, end_ms=6000, text="Gradient descent, step one")],
    })
    checkpoint.atomic_write_json(root / "transcript/transcript.json", english.model_dump(mode="json"))
    knowledge.build(root)
    paths = export.export_all(root)

    notes = Path(paths["markdown"]).read_text(encoding="utf-8")
    assert "Study handbook" in notes and "学习手册" not in notes
    assert "Gradient descent, step one" in notes  # content untouched
    assert "画面 0" not in notes  # generated fallback titles follow the material too
    reading_md = Path(paths["reading_markdown"]).read_text(encoding="utf-8")
    assert "> Source: Transcript (fixture) · Duration" in reading_md
    for page in (paths["html"], paths["reading_html"]):
        text = Path(page).read_text(encoding="utf-8")
        assert '<html lang="en">' in text
        assert 'id="lang-btn"' in text and "const UI_EN = " in text
        # The page can switch back: every label keeps its Chinese key.
        assert "data-k='" in text
    reading_html = Path(paths["reading_html"]).read_text(encoding="utf-8")
    assert "Jump to section" in reading_html and "跳到本节" in reading_html  # label + key


def test_chinese_lecture_keeps_chinese_labels(evidence_project: Path) -> None:
    knowledge.build(evidence_project)
    paths = export.export_all(evidence_project)
    assert "学习手册" in Path(paths["markdown"]).read_text(encoding="utf-8")
    page = Path(paths["reading_html"]).read_text(encoding="utf-8")
    assert '<html lang="zh-CN">' in page
    table = page.split("const UI_EN = ", 1)[1].split(";\n", 1)[0]
    assert json.loads(table)["跳到本节"] == "Jump to section"


def test_fallback_frame_titles_follow_the_material() -> None:
    assert knowledge._frame_title("en", 8000) == "Frame 00:00:08"
    assert knowledge._frame_title("zh", 8000) == "画面 00:00:08"
    english = Transcript(source_hash="h", language="en", provider="subtitle", model="m")
    assert knowledge.material_language_of(english, {}) == "en"
    assert knowledge.material_language_of(None, {"s1": {"text": "Gradient descent basics"}}) == "en"
    assert knowledge.material_language_of(None, {}) == "zh"
