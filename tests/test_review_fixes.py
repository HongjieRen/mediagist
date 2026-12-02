"""Accuracy regressions reproduced during the evidence-first contract review."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mediagist import checkpoint, enrich, export, knowledge, manifest, revisions, verify
from mediagist.fingerprint import file_hash
from mediagist.models import Chapter, EvidenceRef, KnowledgeUnit, TranscriptSegment
from tests.test_enrich import FakeProvider, _cfg, _request_blocks, _transcript


class PayloadProvider(FakeProvider):
    def __init__(self, units):
        super().__init__()
        self.units = units

    def complete(self, system, user):
        self.calls.append(user)
        blocks = _request_blocks(user)
        units = self.units(blocks) if callable(self.units) else self.units
        return json.dumps({"units": units}, ensure_ascii=False)


def _unit(**updates):
    return {
        "type": "claim", "title": "产品组成", "summary": "产品包括硬件和软件",
        "block_ids": ["b0001"], "quote": "原始转写", **updates,
    }


def _ocr(root: Path, slide_id: str, text: str) -> None:
    evidence = manifest.load(root)
    slide = next(s for s in evidence.slides if s.slide_id == slide_id)
    page = {
        "source_hash": evidence.source.content_hash, "slide_id": slide_id,
        "file": slide.file, "image_hash": file_hash(root / slide.file), "text": text,
    }
    checkpoint.atomic_write_json(root / "ocr" / f"{slide_id}.json", page)
    checkpoint.atomic_write_json(root / "ocr/index.json", {
        "source_hash": evidence.source.content_hash,
        "slides": {slide_id: f"ocr/{slide_id}.json"},
    })


def test_ocr_only_point_has_precise_quote_coverage_and_overview(evidence_project):
    root = evidence_project
    _transcript(root, ["开场", "项目介绍", "产品组成请看图", "结束"])
    _ocr(root, "slide_0002", "硬件、软件、基础数据")
    provider = PayloadProvider(lambda blocks: [
        _unit(
            block_ids=["b0003"], quote_kind="slide", quote_ref_id="slide_0002",
            quote="硬件、软件、基础数据",
        )
    ] if blocks[0]["block_id"] == "b0003" else [])
    package = knowledge.build(
        root, provider=provider, cfg=_cfg(block_seconds=1, max_blocks_per_call=1),
    )
    assert len(package.units) == 1
    ref = package.units[0].evidence[0]
    assert (ref.kind, ref.ref_id, ref.quote) == (
        "slide", "slide_0002", "硬件、软件、基础数据",
    )
    assert (ref.start_ms, ref.end_ms) == (3000, 4000)
    assert package.coverage["blocks_used"] == 1
    assert package.overview.evidence[0] == ref
    paths = export.export_all(root)
    for name in ("markdown", "html"):
        document = Path(paths[name]).read_text(encoding="utf-8")
        assert "【逐字引文】" in document
        assert "硬件、软件、基础数据" in document
    assert verify.verify(root).ok


def test_ocr_quote_uses_supplied_return_appearance(evidence_project):
    root = evidence_project
    _transcript(root, ["开场", "项目介绍", "其他画面", "返回产品图"])
    _ocr(root, "slide_0001", "图中重点")
    provider = PayloadProvider(lambda blocks: [
        _unit(
            block_ids=["b0004"], quote_kind="slide", quote_ref_id="slide_0001",
            quote="图中重点",
        )
    ] if blocks[0]["block_id"] == "b0004" else [])
    package = knowledge.build(
        root, provider=provider, cfg=_cfg(block_seconds=1, max_blocks_per_call=1),
    )
    assert package.units[0].evidence[0].start_ms == 4500
    assert package.coverage["blocks_used"] == 1
    assert verify.verify(root).ok


def test_ocr_coverage_counts_only_the_block_that_supplied_the_quote(evidence_project):
    root = evidence_project
    transcript = knowledge.load_transcript(root)
    assert transcript is not None
    transcript.segments = [
        TranscriptSegment(id="s1", start_ms=0, end_ms=3500, text="请看图"),
        TranscriptSegment(id="s2", start_ms=3000, end_ms=3800, text="下一段讲解"),
    ]
    checkpoint.atomic_write_json(
        root / "transcript/transcript.json", transcript.model_dump(mode="json"),
    )
    _ocr(root, "slide_0002", "硬件、软件、基础数据")
    package = knowledge.build(
        root,
        provider=PayloadProvider([
            _unit(quote_kind="slide", quote_ref_id="slide_0002", quote="硬件、软件、基础数据"),
        ]),
        cfg=_cfg(block_seconds=1, max_blocks_per_call=1, max_calls=1),
    )
    assert package.coverage == {"blocks_total": 2, "blocks_sent": 1, "blocks_used": 1}


def test_ocr_unit_is_assigned_to_its_chapter_not_the_first():
    chapters = [
        Chapter(id="c1", title="第一章", start_ms=0, end_ms=360000),
        Chapter(id="c2", title="第二章", start_ms=360000, end_ms=720000),
    ]
    unit = KnowledgeUnit(
        id="u1", chapter_id="", type="claim", title="画面重点", summary="第二章的图文",
        evidence=[EvidenceRef(
            kind="slide", ref_id="slide2", start_ms=360000, end_ms=361000,
            quote="第二章的图文",
        )],
    )
    kept, relations = knowledge._attach_units_to_chapters(chapters, [unit], [])
    assert unit.chapter_id == "c2"
    assert [c.id for c in kept] == ["c2"]
    assert relations[0].target_id == "c2"


@pytest.mark.parametrize("ref_id,quote", [
    ("slide_0001", "未发送的末尾"),
    ("slide_0002", "画面只在别块出现"),
    ("slide_9999", "原始转写"),
    (None, "原始转写"),
])
def test_ocr_quote_cannot_use_unsent_or_unspecified_evidence(evidence_project, ref_id, quote):
    root = evidence_project
    _transcript(root, ["原始转写", "后续内容"])
    _ocr(root, "slide_0001", "甲" * 400 + "未发送的末尾")
    provider = PayloadProvider([
        _unit(quote_kind="slide", quote_ref_id=ref_id, quote=quote, title="非法画面引用"),
        _unit(title="有效转写"),
    ])
    package = knowledge.build(
        root, provider=provider,
        cfg=_cfg(block_seconds=1, max_blocks_per_call=1, max_calls=1),
    )
    assert [u.title for u in package.units] == ["有效转写"]
    assert any(q.code in {"quote_not_found", "unit_dropped"} for q in package.quality)


def test_same_title_in_distinct_blocks_is_not_a_duplicate(evidence_project):
    _transcript(evidence_project, ["项目甲采用硬件销售", "项目乙采用软件订阅"])
    provider = PayloadProvider(lambda blocks: [
        _unit(
            title="商业模式", summary=blocks[0]["segments"][0]["text"],
            quote=blocks[0]["segments"][0]["text"],
            block_ids=[blocks[0]["block_id"]],
        )
    ])
    package = knowledge.build(
        evidence_project, provider=provider, cfg=_cfg(block_seconds=1, max_blocks_per_call=1),
    )
    assert len(package.units) == 2
    assert package.coverage["blocks_used"] == 2
    assert not any(q.code == "duplicate_unit" for q in package.quality)


@pytest.mark.parametrize("difference", [
    {"summary": "这是另一个观点"},
    {"conditions": ["仅在缺水时"]},
    {"uncertainty": "产品名称尚待确认"},
])
def test_shared_title_and_evidence_do_not_imply_same_content(evidence_project, difference):
    package = knowledge.build(
        evidence_project,
        provider=PayloadProvider([_unit(), _unit(**difference)]), cfg=_cfg(),
    )
    assert len(package.units) == 2


def test_exact_duplicate_candidate_is_dropped(evidence_project):
    package = knowledge.build(
        evidence_project, provider=PayloadProvider([_unit(), _unit()]), cfg=_cfg(),
    )
    assert len(package.units) == 1
    assert any(q.code == "duplicate_unit" for q in package.quality)


@pytest.mark.parametrize("difference", [
    {"summary": "还有另一条观点"},
    {"conditions": ["仅在缺水时"]},
])
def test_same_evidence_distinct_points_keep_summary_revisions_on_rebuild(evidence_project, difference):
    root = evidence_project
    candidates = [
        _unit(summary="产品包括硬件和软件"),
        _unit(**difference),
    ]
    package = knowledge.build(
        root, provider=PayloadProvider(candidates), cfg=_cfg(),
    )
    edited_key, sibling_key = (unit.key for unit in package.units)
    revisions.add_edit(
        root, kind="unit", key=edited_key,
        field="summary", value="人工确认后的摘要",
    )

    for response, order in (
        (candidates, [edited_key, sibling_key]),
        (candidates[::-1], [sibling_key, edited_key]),
    ):
        rebuilt = knowledge.build(root, provider=PayloadProvider(response), cfg=_cfg(), force=True)
        assert [unit.key for unit in rebuilt.units] == order
        units = {unit.key: unit for unit in rebuilt.units}
        assert units[edited_key].summary == "人工确认后的摘要"
        assert units[edited_key].user_edited
        assert units[sibling_key].summary == candidates[1]["summary"]
        assert not units[sibling_key].user_edited
        assert verify.verify(root).ok


def test_overview_uses_effective_summary_and_chapter_title(evidence_project):
    root = evidence_project
    package = knowledge.build(root, provider=FakeProvider(), cfg=_cfg())
    revisions.add_edit(
        root, kind="unit", key=package.units[0].key,
        field="summary", value="人工确认后的正确摘要",
    )
    revisions.add_edit(
        root, kind="chapter", key=package.chapters[0].key,
        field="title", value="人工确认后的章节",
    )
    package = knowledge.build(root, provider=FakeProvider(), cfg=_cfg())
    assert package.overview.takeaways[0] == "人工确认后的正确摘要"
    assert package.overview.thesis == "人工确认后的章节"
    paths = export.export_all(root)
    for name in ("markdown", "html"):
        overview = Path(paths[name]).read_text(encoding="utf-8").split("原文证据")[0]
        assert "人工确认后的正确摘要" in overview
    assert verify.verify(root).ok


def test_uncertain_points_are_not_presented_as_main_conclusions(evidence_project):
    package = knowledge.build(evidence_project, provider=FakeProvider(uncertain=True), cfg=_cfg())
    assert package.units[1].status == "uncertain"
    assert package.units[1].summary not in package.overview.takeaways
    assert any("待核对" in limit for limit in package.overview.limits)
    assert all(ref in package.units[0].evidence for ref in package.overview.evidence)


def test_all_uncertain_still_has_navigation_but_no_certain_takeaways(evidence_project):
    package = knowledge.build(
        evidence_project,
        provider=PayloadProvider([_unit(uncertainty="数字和单位不清晰")]), cfg=_cfg(),
    )
    assert package.overview.takeaways == []
    assert package.overview.evidence
    assert any("待核对" in limit for limit in package.overview.limits)
    assert verify.verify(evidence_project).ok


def test_overview_refs_come_from_the_actual_excerpt_not_chapter_start(evidence_project):
    _transcript(evidence_project, ["不相关开场", "其他介绍", "后半段重点"])
    package = knowledge.build(
        evidence_project,
        provider=PayloadProvider([_unit(quote="后半段重点")]), cfg=_cfg(),
    )
    assert [r.ref_id for r in package.overview.evidence if r.kind == "transcript"] == ["seg_003"]
    assert package.overview.evidence[0].quote == "后半段重点"
    markdown = export.export_markdown(evidence_project).read_text(encoding="utf-8")
    overview_link = next(line for line in markdown.splitlines() if "[总览依据]" in line)
    assert "#t=3.0" in overview_link


@pytest.mark.parametrize("oversized", ["time", "chars"])
def test_neighbor_context_never_exceeds_either_cap(oversized):
    cfg = _cfg(context_seconds=15, neighbor_chars=1200)
    start, end = (0, 120000) if oversized == "time" else (119000, 120000)
    text = "甲" * (5000 if oversized == "chars" else 100)
    before = TranscriptSegment(id="before", start_ms=start, end_ms=end, text=text)
    target = TranscriptSegment(id="target", start_ms=120000, end_ms=121000, text="当前片段")
    after = TranscriptSegment(
        id="after", start_ms=121000,
        end_ms=241000 if oversized == "time" else 122000, text=text,
    )
    blocks = [
        enrich.Block(f"b{i}", s.start_ms, s.end_ms, [s], [])
        for i, s in enumerate([before, target, after])
    ]
    context = enrich._block_contexts(blocks, cfg)["b1"]
    assert context == {"before": [], "after": []}


def test_neighbor_context_includes_whole_segments_at_exact_caps():
    cfg = _cfg(context_seconds=15, neighbor_chars=100)
    segments = [
        TranscriptSegment(id="s0", start_ms=0, end_ms=5000, text="更早片段"),
        TranscriptSegment(id="s1", start_ms=5000, end_ms=20000, text="甲" * 100),
        TranscriptSegment(id="s2", start_ms=20000, end_ms=21000, text="当前片段"),
        TranscriptSegment(id="s3", start_ms=21000, end_ms=36000, text="乙" * 100),
    ]
    blocks = [
        enrich.Block("b0", 0, 20000, segments[:2], []),
        enrich.Block("b1", 20000, 21000, [segments[2]], []),
        enrich.Block("b2", 21000, 36000, [segments[3]], []),
    ]
    context = enrich._block_contexts(blocks, cfg)["b1"]
    assert [s.id for s in context["before"]] == ["s1"]
    assert [s.id for s in context["after"]] == ["s3"]


def test_nullable_optional_fields_do_not_become_literal_none(evidence_project):
    package = knowledge.build(
        evidence_project,
        provider=PayloadProvider([_unit(uncertainty=None, detail=None, conditions=None)]),
        cfg=_cfg(),
    )
    unit = package.units[0]
    assert unit.status == "supported"
    assert unit.detail is None
    assert unit.conditions == []


@pytest.mark.parametrize("invalid", [
    {"title": None}, {"summary": {"text": "不是字符串"}}, {"quote": 123},
    {"uncertainty": {"reason": "不是字符串"}}, {"conditions": "不是列表"},
    {"conditions": [123]}, {"block_ids": [123]},
])
def test_invalid_candidate_fields_are_rejected_not_stringified(evidence_project, invalid):
    package = knowledge.build(
        evidence_project,
        provider=PayloadProvider([_unit(**invalid), _unit(title="有效单元")]), cfg=_cfg(),
    )
    assert [u.title for u in package.units] == ["有效单元"]
    assert any(q.code == "unit_dropped" for q in package.quality)


def test_all_rejected_candidates_keep_existing_package_and_raw_audit(evidence_project):
    root = evidence_project
    knowledge.build(root)
    path = root / "knowledge/knowledge.json"
    before = path.read_bytes()
    with pytest.raises(enrich.EnrichmentError, match="no usable units"):
        knowledge.build(
            root, provider=PayloadProvider([_unit(quote="不存在的引文")]), cfg=_cfg(),
        )
    assert path.read_bytes() == before
    response = root / "enrich/call_0001.response.json"
    assert "不存在的引文" in json.loads(response.read_text(encoding="utf-8"))["raw"]
