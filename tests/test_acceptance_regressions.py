"""Regressions from the independent 0.3 acceptance run."""

from __future__ import annotations

import json
import threading
import urllib.error
from pathlib import Path

import pytest

from mediagist import checkpoint, enrich, export, knowledge, revisions, serve, verify
from mediagist.models import Chapter, EvidenceRef, KnowledgeUnit
from tests.test_enrich import FakeProvider, _cfg, _request_blocks, _transcript
from tests.test_serve import _call


def _unit(id: str, title: str, start: int, end: int, key: str = "") -> KnowledgeUnit:
    return KnowledgeUnit(
        id=id, key=key, chapter_id="c", type="claim", title=title, summary=title,
        evidence=[EvidenceRef(kind="transcript", ref_id="s", start_ms=start, end_ms=end)],
    )


@pytest.mark.parametrize("new_title", ["香蕉出口创新高", "太阳能成本不下降"])
def test_unrelated_claim_does_not_inherit_revision_identity(new_title: str) -> None:
    old = _unit("old", "太阳能成本下降", 0, 10000, "old-key")
    new = _unit("new", new_title, 0, 10000)
    units, _ = revisions.carry_identities("source", [new], [], [old], [])
    assert units[0].key != old.key


def test_split_identities_are_unique_and_do_not_arbitrarily_pick_a_child() -> None:
    old = _unit("old", "同一结论", 0, 10000, "old-key")
    children = [_unit("a", old.title, 0, 5000), _unit("b", old.title, 5000, 10000)]
    units, _ = revisions.carry_identities("source", children, [], [old], [])
    assert len({u.key for u in units}) == 2
    assert all(u.key != old.key for u in units)
    old_ch = Chapter(id="oldc", key="chapter-key", title="同一主题", start_ms=0, end_ms=10000)
    children_ch = [
        Chapter(id="a", title=old_ch.title, start_ms=0, end_ms=5000),
        Chapter(id="b", title=old_ch.title, start_ms=5000, end_ms=10000),
    ]
    _, chapters = revisions.carry_identities("source", [], children_ch, [], [old_ch])
    assert len({c.key for c in chapters}) == 2
    assert all(c.key != old_ch.key for c in chapters)


class SameType(FakeProvider):
    def complete(self, system, user):
        payload = json.loads(super().complete(system, user))
        payload["units"][1]["type"] = "concept"
        return json.dumps(payload, ensure_ascii=False)


def test_two_concepts_can_share_one_evidence_block(evidence_project: Path) -> None:
    package = knowledge.build(evidence_project, provider=SameType(), cfg=_cfg())
    assert len(package.units) == len({u.key for u in package.units}) == 2


def test_delete_revision_allows_normal_rebuild(evidence_project: Path) -> None:
    package = knowledge.build(evidence_project)
    original = package.units[0].title
    revision = revisions.add_edit(
        evidence_project, kind="unit", key=package.units[0].key,
        field="title", value="人工标题",
    )
    knowledge.build(evidence_project)
    revisions.delete_edit(evidence_project, revision.id)
    assert knowledge.build(evidence_project).units[0].title == original


def test_other_manual_field_is_not_covered_by_title_revision(evidence_project: Path) -> None:
    package = knowledge.build(evidence_project)
    revisions.add_edit(evidence_project, kind="unit", key=package.units[0].key, field="title", value="存储标题")
    package = knowledge.build(evidence_project)
    package.units[0].summary = "没有保存为修订的手工摘要"
    checkpoint.atomic_write_json(evidence_project / "knowledge/knowledge.json", package.model_dump(mode="json"))
    with pytest.raises(knowledge.KnowledgeError, match="manual edits"):
        knowledge.build(evidence_project)


def test_actual_quote_narrowing_keeps_edited_title_identity(evidence_project: Path) -> None:
    _transcript(evidence_project, ["第一段原文", "第二段原文", "第三段原文"])
    # The spanning quote anchors evidence across two segments; narrowing the
    # quote must not orphan a stored title revision.
    package = knowledge.build(
        evidence_project, provider=FakeProvider(quote="第一段原文第二段原文"), cfg=_cfg()
    )
    key = package.units[0].key
    revisions.add_edit(evidence_project, kind="unit", key=key, field="title", value="与模型标题完全不同的用户标题")
    knowledge.build(evidence_project, provider=FakeProvider(quote="第一段原文第二段原文"), cfg=_cfg())
    package = knowledge.build(evidence_project, provider=FakeProvider(quote="第二段原文"), cfg=_cfg(), force=True)
    assert package.units[0].key == key
    assert package.units[0].title == "与模型标题完全不同的用户标题"
    assert [r.ref_id for r in package.units[0].evidence if r.kind == "transcript"] == ["seg_002"]


def test_failed_model_run_can_retry_with_existing_revisions(evidence_project: Path) -> None:
    package = knowledge.build(evidence_project, provider=FakeProvider(), cfg=_cfg())
    revisions.add_edit(evidence_project, kind="unit", key=package.units[0].key, field="title", value="人工标题")
    knowledge.build(evidence_project, provider=FakeProvider(), cfg=_cfg())
    with pytest.raises(enrich.EnrichmentError):
        knowledge.build(evidence_project, provider=FakeProvider(unknown_block=True), cfg=_cfg(), force=True)
    package = knowledge.build(evidence_project, provider=FakeProvider(), cfg=_cfg())
    assert package.units[0].title == "人工标题"


def test_legacy_revision_title_is_not_used_as_model_identity(evidence_project: Path) -> None:
    package = knowledge.build(evidence_project, provider=FakeProvider(), cfg=_cfg())
    revisions.add_edit(evidence_project, kind="unit", key=package.units[0].key, field="title", value="完全不同的人工标题")
    package = knowledge.build(evidence_project, provider=FakeProvider(), cfg=_cfg())
    for unit in package.units:
        unit.generated_title = None
    path = evidence_project / "knowledge/knowledge.json"
    checkpoint.atomic_write_json(path, package.model_dump(mode="json"))
    state = checkpoint.load(evidence_project)
    checkpoint.complete(evidence_project, state, "knowledge", state.stages["knowledge"].fingerprint, [path])
    rebuilt = knowledge.build(evidence_project, provider=FakeProvider(quote="原始转写"), cfg=_cfg(), force=True)
    assert rebuilt.units[0].title == "完全不同的人工标题"


def test_quote_from_context_is_dropped(evidence_project: Path) -> None:
    _transcript(evidence_project, ["本块原文内容", "相邻块上下文内容"])

    class ContextQuote(FakeProvider):
        def complete(self, system, user):
            self.calls.append(user)
            blocks = _request_blocks(user)
            first = blocks[0]
            context_after = "".join(
                str(segment.get("text", "")) for segment in first.get("context_after", [])
            )
            own = "".join(str(segment.get("text", "")) for segment in first.get("segments", []))
            return json.dumps(
                {
                    "units": [
                        {
                            "type": "concept",
                            "title": f"引用上下文{len(self.calls)}",
                            "summary": "摘要",
                            "block_ids": [first["block_id"]],
                            "quote": context_after or "这段上下文不存在",
                        },
                        {
                            "type": "method",
                            "title": f"引用本块{len(self.calls)}",
                            "summary": "摘要",
                            "block_ids": [first["block_id"]],
                            "quote": own[:20],
                        },
                    ]
                },
                ensure_ascii=False,
            )

    package = knowledge.build(
        evidence_project,
        provider=ContextQuote(),
        cfg=_cfg(block_chars=5, block_seconds=1, max_blocks_per_call=1),
    )
    # Context may disambiguate the topic but never counts as quote evidence.
    assert [unit.title for unit in package.units] == ["引用本块1", "引用本块2"]
    assert all(unit.status == "supported" for unit in package.units)
    assert sum(1 for q in package.quality if q.code == "quote_not_found") == 2
    assert verify.verify(evidence_project).ok


def test_quote_matches_revised_transcript_text(evidence_project: Path) -> None:
    transcript = knowledge.load_transcript(evidence_project)
    assert transcript is not None
    segment = transcript.segments[0]
    revisions.add_edit(
        evidence_project, kind="transcript",
        key=revisions.transcript_key(transcript.source_hash, segment.start_ms, segment.end_ms),
        field="text", value="人工纠正文字", note="纠正术语",
    )
    package = knowledge.build(
        evidence_project, provider=FakeProvider(quote="人工纠正文字"), cfg=_cfg()
    )
    assert package.units[0].evidence[0].ref_id == "seg_1"
    assert package.units[0].status == "supported"


@pytest.mark.parametrize("field,value", [("max_calls", 10), ("language", "en"), ("base_url", "http://localhost:9999/v1"), ("context_seconds", 30)])
def test_enrichment_settings_invalidate_cache(evidence_project: Path, field: str, value) -> None:
    _transcript(evidence_project, ["第一段", "第二段", "第三段", "第四段"])
    provider = FakeProvider()
    cfg = _cfg(block_chars=5, block_seconds=1, max_blocks_per_call=1, max_calls=1)
    knowledge.build(evidence_project, provider=provider, cfg=cfg)
    before = len(provider.calls)
    setattr(cfg.enrich, field, value)
    package = knowledge.build(evidence_project, provider=provider, cfg=cfg)
    assert len(provider.calls) > before
    if field == "max_calls":
        assert package.coverage["blocks_used"] == 4


class CitationProvider(FakeProvider):
    def __init__(self, ids):
        super().__init__()
        self.ids = ids

    def complete(self, system, user):
        payload = json.loads(super().complete(system, user))
        payload["units"][0]["block_ids"] = self.ids
        return json.dumps(payload, ensure_ascii=False)


@pytest.mark.parametrize("ids", [["b0001", "b9999"], ["b0004"]])
def test_citations_must_be_in_this_request(evidence_project: Path, ids) -> None:
    _transcript(evidence_project, ["第一段", "第二段", "第三段", "第四段"])
    cfg = _cfg(block_chars=5, block_seconds=1, max_blocks_per_call=1, max_calls=1)
    with pytest.raises(enrich.EnrichmentError, match="block"):
        knowledge.build(evidence_project, provider=CitationProvider(ids), cfg=cfg)


def test_unverified_quote_drops_candidate_and_keeps_audit(evidence_project: Path) -> None:
    package = knowledge.build(evidence_project, provider=FakeProvider(quote="不存在的逐字引用"), cfg=_cfg())
    # The unverifiable candidate never reaches the body; the valid sibling unit
    # stays supported, the drop is a visible warning, and the raw response
    # remains on disk for audit.
    assert len(package.units) == 1
    assert package.units[0].status == "supported"
    assert any(q.code == "quote_not_found" and q.severity == "warning" for q in package.quality)
    assert (evidence_project / "enrich/call_0001.response.json").is_file()
    revisions.add_edit(evidence_project, kind="unit", key=package.units[0].key, field="title", value="只改标题")
    package = knowledge.build(evidence_project, provider=FakeProvider(quote="不存在的逐字引用"), cfg=_cfg())
    assert package.units[0].title == "只改标题"
    html = export.export_html(evidence_project).read_text(encoding="utf-8")
    assert "只改标题" in html


def test_verbatim_quote_can_span_adjacent_asr_segments(evidence_project: Path) -> None:
    _transcript(evidence_project, ["第一段原文", "第二段原文", "第三段不应引用"])
    package = knowledge.build(evidence_project, provider=FakeProvider(quote="第一段原文第二段原文"), cfg=_cfg())
    unit = package.units[0]
    assert [r.ref_id for r in unit.evidence if r.kind == "transcript"] == ["seg_001", "seg_002"]
    assert unit.status == "supported"
    assert not any(q.code == "quote_not_found" and q.ref == unit.id for q in package.quality)


def test_units_without_quote_are_dropped_not_published(evidence_project: Path) -> None:
    class NoQuote(FakeProvider):
        def complete(self, system, user):
            payload = json.loads(super().complete(system, user))
            payload["units"][0]["quote"] = ""
            return json.dumps(payload, ensure_ascii=False)

    package = knowledge.build(evidence_project, provider=NoQuote(), cfg=_cfg())
    assert len(package.units) == 1
    assert any(q.code == "unit_dropped" for q in package.quality)
    assert verify.verify(evidence_project).ok


class FirstBlockOnly(FakeProvider):
    def complete(self, system, user):
        blocks = _request_blocks(user)
        first = blocks[0]
        text = "".join(str(segment.get("text", "")) for segment in first.get("segments", []))
        return json.dumps(
            {
                "units": [
                    {
                        "type": "concept",
                        "title": f"概念{len(self.calls)}",
                        "summary": "摘要",
                        "block_ids": [first["block_id"]],
                        "quote": text[:20],
                    }
                ]
            },
            ensure_ascii=False,
        )


def test_overview_does_not_count_as_body_coverage(evidence_project: Path) -> None:
    _transcript(evidence_project, ["第一段", "第二段", "第三段", "第四段"])
    package = knowledge.build(evidence_project, provider=FirstBlockOnly(), cfg=_cfg(block_chars=5, block_seconds=1))
    assert package.coverage["blocks_used"] == 1
    assert any(q.code == "enrichment_partial" for q in package.quality)


def test_overview_is_assembled_from_accepted_units(evidence_project: Path) -> None:
    _transcript(evidence_project, ["第一段", "第二段", "第三段", "第四段"])
    package = knowledge.build(
        evidence_project,
        provider=FakeProvider(),
        cfg=_cfg(block_chars=5, block_seconds=1, max_blocks_per_call=1),
    )
    assert package.overview is not None
    assert package.overview.thesis  # chapter titles, in source order
    assert package.overview.takeaways == ["摘要A", "摘要B"] * 4
    assert any("逐字引文核验" in limit for limit in package.overview.limits)
    assert all(ref.quote for ref in package.overview.evidence)
    assert all(
        any(ref in unit.evidence for unit in package.units)
        for ref in package.overview.evidence
    )


def test_oversized_request_is_rejected_before_model_call(evidence_project: Path) -> None:
    provider = FakeProvider()
    with pytest.raises(enrich.EnrichmentError, match="context"):
        knowledge.build(evidence_project, provider=provider, cfg=_cfg(context_chars=100))
    assert not provider.calls


def test_export_shows_corrected_and_original_transcript(evidence_project: Path) -> None:
    transcript = knowledge.load_transcript(evidence_project)
    assert transcript is not None
    segment = transcript.segments[0]
    revisions.add_edit(evidence_project, kind="transcript", key=revisions.transcript_key(transcript.source_hash, segment.start_ms, segment.end_ms), field="text", value="正确转写", note="纠正术语")
    knowledge.build(evidence_project)
    for path in export.export_all(evidence_project).values():
        text = Path(path).read_text(encoding="utf-8")
        assert "正确转写" in text and "原始转写" in text and "纠正术语" in text


def test_cancellation_stops_followup_calls_and_preserves_package(evidence_project: Path) -> None:
    knowledge.build(evidence_project)
    path = evidence_project / "knowledge/knowledge.json"
    before = path.read_bytes()
    _transcript(evidence_project, ["第一段", "第二段", "第三段", "第四段"])
    cancelled = threading.Event()

    class CancelAfterFirst(FakeProvider):
        def complete(self, system, user):
            text = super().complete(system, user)
            cancelled.set()
            return text

    provider = CancelAfterFirst()
    with pytest.raises(enrich.EnrichmentCancelled):
        knowledge.build(evidence_project, provider=provider, cfg=_cfg(block_chars=5, block_seconds=1, max_blocks_per_call=1), cancelled=cancelled.is_set)
    assert len(provider.calls) == 1
    assert path.read_bytes() == before


def test_request_budget_includes_transient_retries(evidence_project: Path, monkeypatch) -> None:
    _transcript(evidence_project, ["第一段", "第二段", "第三段", "第四段"])
    provider = enrich.OpenAICompatibleProvider(
        base_url="http://unused.invalid/v1", model="fixture", api_key=None,
        timeout_sec=5, max_retries=1, temperature=0.2, context_chars=128000,
    )
    fake = FakeProvider()
    attempts = []

    def request(system, user):
        attempts.append(user)
        if len(attempts) == 1:
            raise urllib.error.URLError("transient")
        return fake.complete(system, user)

    monkeypatch.setattr(provider, "_request", request)
    monkeypatch.setattr(enrich.time, "sleep", lambda _: None)
    package = knowledge.build(evidence_project, provider=provider, cfg=_cfg(block_chars=5, block_seconds=1, max_blocks_per_call=1, max_calls=2))
    assert len(attempts) == 2
    assert package.coverage["blocks_used"] == 1
    assert package.usage["calls"] == 2


def test_job_cancels_model_work_without_export(evidence_project: Path, api_workspace, monkeypatch) -> None:
    knowledge.build(evidence_project)
    path = evidence_project / "knowledge/knowledge.json"
    before = path.read_bytes()
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    class BlockingProvider(FakeProvider):
        def complete(self, system, user):
            started.set()
            assert release.wait(10)
            return super().complete(system, user)

    provider = BlockingProvider()
    monkeypatch.setattr(serve, "resolve_provider", lambda cfg, **kwargs: provider)
    exports = []
    monkeypatch.setattr(serve.export, "export_all", lambda root: exports.append(root))
    manager = api_workspace[0].jobs
    update = manager._update

    def observe(job, **changes):
        update(job, **changes)
        if changes.get("status") in {"cancelled", "failed", "done"}:
            finished.set()

    monkeypatch.setattr(manager, "_update", observe)
    job = manager.submit({"kind": "rebuild", "name": evidence_project.name, "project": str(evidence_project), "enrich": True})
    try:
        assert started.wait(10)
        assert manager.cancel(job["id"])
    finally:
        release.set()
    assert finished.wait(10)
    assert job["status"] == "cancelled" and job["finished_at"]
    assert not exports
    assert path.read_bytes() == before


@pytest.fixture()
def api_workspace(evidence_project: Path):
    server = serve.Server(("127.0.0.1", 0), serve.Handler, evidence_project.parent, _cfg())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}", evidence_project.name
    finally:
        server.shutdown()
        server.server_close()


def test_api_marks_stale_knowledge(evidence_project: Path, api_workspace) -> None:
    knowledge.build(evidence_project)
    _transcript(evidence_project, ["变化后的原文"])
    server, base, name = api_workspace
    status, payload, _ = _call(base, f"/api/knowledge?name={name}", token=server.token)
    assert status == 200 and payload["stale"] is True


def test_api_default_rebuild_preserves_enriched_mode(evidence_project: Path, api_workspace, monkeypatch) -> None:
    knowledge.build(evidence_project, provider=FakeProvider(), cfg=_cfg())
    server, base, name = api_workspace
    submitted = []
    monkeypatch.setattr(server.jobs, "submit", lambda spec: submitted.append(spec) or spec)
    status, _, _ = _call(base, "/api/rebuild", method="POST", token=server.token, body={"name": name})
    assert status == 200 and submitted[0]["enrich"] is True


@pytest.mark.parametrize("range_header,expected", [("bytes=-5", 206), ("bytes=99999-", 416), ("bytes=9-2", 416), ("bytes=-0", 416)])
def test_video_suffix_and_invalid_ranges(evidence_project: Path, api_workspace, range_header, expected) -> None:
    server, base, name = api_workspace
    status, data, headers = _call(base, f"/media/video?name={name}", token=server.token, headers={"Range": range_header})
    assert status == expected
    if expected == 206:
        assert data == (evidence_project / "source.fixture").read_bytes()[-5:]
    else:
        assert headers["Content-Range"].startswith("bytes */")
