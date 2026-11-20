"""Quote location ignores formatting, never content."""

from __future__ import annotations

from pathlib import Path

import pytest

from mediagist import enrich, knowledge, verify
from tests.test_enrich import _cfg, _transcript
from tests.test_review_fixes import PayloadProvider, _ocr, _unit


@pytest.mark.parametrize("quote,source", [
    ("养护植物需要看光照", "养护植物，需要看光照。"),
    ("“有用”和「有趣」", "有用和有趣"),
    ("ＣＥＳ展会反响不错！", "CES 展会反响不错"),
    ("计划五月上线——众筹", "计划五月上线，众筹"),
    ("比例：30%", "比例30%"),
    ("hardware software", "Hardware, Software"),
])
def test_formatting_differences_are_ignored(quote: str, source: str) -> None:
    assert enrich._match_key(quote) == enrich._match_key(source)


@pytest.mark.parametrize("quote,source", [
    ("增长1.5倍", "增长15倍"),
    ("7%", "7"),
    ("<5%", "5%"),
    ("10:30开始", "1030开始"),
    ("-3度", "3度"),
    ("3–5年", "35年"),
    ("不到一半", "一半"),
])
def test_numbers_signs_and_words_still_count(quote: str, source: str) -> None:
    assert enrich._match_key(quote) != enrich._match_key(source)


def test_quote_without_punctuation_is_accepted_and_stores_source_text(evidence_project: Path) -> None:
    _transcript(evidence_project, ["养护植物，需要看光照。", "结束"])
    package = knowledge.build(
        evidence_project,
        provider=PayloadProvider([_unit(quote="养护植物需要看光照")]),
        cfg=_cfg(),
    )
    unit = package.units[0]
    transcript_refs = [r for r in unit.evidence if r.kind == "transcript"]
    assert [r.ref_id for r in transcript_refs] == ["seg_001"]
    # The displayed "verbatim quote" is the recognized text, not the model copy.
    assert transcript_refs[0].quote == "养护植物，需要看光照"
    assert unit.status == "supported"
    assert package.generator["matcher"] == enrich.QUOTE_MATCHER
    assert verify.verify(evidence_project).ok


def test_punctuation_insensitive_quote_spans_adjacent_segments(evidence_project: Path) -> None:
    _transcript(evidence_project, ["第一段原文，", "第二段原文。", "第三段不应引用"])
    package = knowledge.build(
        evidence_project,
        provider=PayloadProvider([_unit(quote="第一段原文、第二段原文")]),
        cfg=_cfg(),
    )
    refs = [r for r in package.units[0].evidence if r.kind == "transcript"]
    assert [r.ref_id for r in refs] == ["seg_001", "seg_002"]
    assert refs[0].quote == "第一段原文，第二段原文"


def test_latin_words_keep_a_space_across_segments(evidence_project: Path) -> None:
    _transcript(evidence_project, ["we start with", "hardware first"])
    package = knowledge.build(
        evidence_project,
        provider=PayloadProvider([_unit(quote="With hardware")]),
        cfg=_cfg(),
    )
    refs = [r for r in package.units[0].evidence if r.kind == "transcript"]
    assert refs[0].quote == "with hardware"


@pytest.mark.parametrize("source,quote", [
    ("增长了1.5倍", "增长了15倍"),
    ("占比7%", "占比7盆"),
    ("温度不到5度", "温度5度"),
    ("温度不到5度", "5度"),
    ("增长1.5倍", "5倍"),
    ("占比<5%", "5%"),
    ("面积2²平米", "22平米"),
    ("样本1,500份", "样本1500份"),
    ("占比5—7%", "占比57%"),
    ("占比5 … 7%", "占比57%"),
    ("占比5——7%", "7%"),
])
def test_changed_content_is_still_rejected(evidence_project: Path, source: str, quote: str) -> None:
    _transcript(evidence_project, [source])
    package = knowledge.build(
        evidence_project,
        provider=PayloadProvider([_unit(quote=quote), _unit(title="有效", quote=source)]),
        cfg=_cfg(),
    )
    assert [u.title for u in package.units] == ["有效"]
    assert any(q.code == "quote_not_found" for q in package.quality)


def test_repeated_transcript_quote_uses_the_requested_occurrence(evidence_project: Path) -> None:
    _transcript(evidence_project, ["比例，30%", "比例：30%"])
    package = knowledge.build(
        evidence_project,
        provider=PayloadProvider([_unit(quote="比例30%", quote_ref_id="seg_002")]),
        cfg=_cfg(),
    )
    refs = [ref for ref in package.units[0].evidence if ref.kind == "transcript"]
    assert [(ref.ref_id, ref.start_ms, ref.quote) for ref in refs] == [
        ("seg_002", 1500, "比例：30%"),
    ]


def test_ocr_quote_cannot_clip_comparison(evidence_project: Path) -> None:
    _ocr(evidence_project, "slide_0001", "占比＜５％")
    package = knowledge.build(
        evidence_project,
        provider=PayloadProvider([
            _unit(quote_kind="slide", quote_ref_id="slide_0001", quote="5%"),
            _unit(quote_kind="slide", quote_ref_id="slide_0001", quote="占比<5%", title="有效"),
        ]),
        cfg=_cfg(),
    )
    assert [(unit.title, unit.evidence[0].quote) for unit in package.units] == [
        ("有效", "占比＜５％"),
    ]

def test_punctuation_only_quote_matches_nothing(evidence_project: Path) -> None:
    _transcript(evidence_project, ["养护植物，需要看光照。"])
    package = knowledge.build(
        evidence_project,
        provider=PayloadProvider([
            _unit(quote="，。！"), _unit(title="有效", quote="需要看光照"),
        ]),
        cfg=_cfg(),
    )
    assert [u.title for u in package.units] == ["有效"]
    assert any(q.code == "quote_not_found" for q in package.quality)


def test_ocr_quote_ignores_punctuation_and_case(evidence_project: Path) -> None:
    root = evidence_project
    _transcript(root, ["开场", "项目介绍", "产品组成请看图", "结束"])
    _ocr(root, "slide_0002", "Hardware, Software & Data")
    provider = PayloadProvider(lambda blocks: [
        _unit(
            block_ids=["b0003"], quote_kind="slide", quote_ref_id="slide_0002",
            quote="hardware software & data",
        )
    ] if blocks[0]["block_id"] == "b0003" else [])
    package = knowledge.build(
        root, provider=provider, cfg=_cfg(block_seconds=1, max_blocks_per_call=1),
    )
    ref = package.units[0].evidence[0]
    assert (ref.kind, ref.ref_id, ref.quote) == ("slide", "slide_0002", "Hardware, Software & Data")
    assert verify.verify(root).ok


def test_matcher_change_invalidates_cached_package(evidence_project: Path, monkeypatch) -> None:
    provider = PayloadProvider([_unit()])
    knowledge.build(evidence_project, provider=provider, cfg=_cfg())
    before = len(provider.calls)
    knowledge.build(evidence_project, provider=provider, cfg=_cfg())
    assert len(provider.calls) == before
    monkeypatch.setattr(enrich, "QUOTE_MATCHER", "quote-match-test")
    knowledge.build(evidence_project, provider=provider, cfg=_cfg())
    assert len(provider.calls) > before
