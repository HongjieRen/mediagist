from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from mediagist import enrich as enrich_mod
from mediagist import export, knowledge, verify
from mediagist.config import Config


def _transcript(root: Path, texts: list[str]) -> None:
    payload = json.loads((root / "transcript/transcript.json").read_text(encoding="utf-8"))
    payload["segments"] = [
        {
            "id": f"seg_{index + 1:03d}",
            "start_ms": index * 1500,
            "end_ms": index * 1500 + 1200,
            "text": text,
        }
        for index, text in enumerate(texts)
    ]
    (root / "transcript/transcript.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _request_blocks(user: str) -> list[dict]:
    payload = json.loads(user[user.index("[") : user.rindex("]") + 1])
    return payload


class FakeProvider:
    name = "fake-chat"
    model = "fake-1"
    capabilities = enrich_mod.Capabilities()

    def __init__(self, *, quote: str = "", unknown_block: bool = False, uncertain: bool = False):
        self.calls: list[str] = []
        self.quote = quote
        self.unknown_block = unknown_block
        self.uncertain = uncertain

    def complete(self, system: str, user: str) -> str:
        self.calls.append(user)
        blocks = _request_blocks(user)
        assert blocks, "prompt must contain evidence blocks"
        first, last = blocks[0], blocks[-1]

        def block_text(block: dict) -> str:
            return "".join(str(segment.get("text", "")) for segment in block.get("segments", []))

        number = len(self.calls)
        cited_first = ["b9999"] if self.unknown_block else [first["block_id"]]
        cited_last = ["b9999"] if self.unknown_block else [last["block_id"]]
        units = [
            {
                "type": "concept",
                "title": f"概念{number}A",
                "summary": "摘要A",
                "detail": "细节A",
                "conditions": ["条件A"],
                "block_ids": cited_first,
                "quote": self.quote or block_text(first)[:20],
            },
            {
                "type": "method",
                "title": f"方法{number}B",
                "summary": "摘要B",
                "detail": "",
                "conditions": [],
                "block_ids": cited_last,
                "quote": block_text(last)[-20:] or block_text(last)[:20],
            },
        ]
        if self.uncertain:
            units[1]["uncertainty"] = "示例歧义"
        return json.dumps({"units": units}, ensure_ascii=False)


def _cfg(**overrides) -> Config:
    cfg = Config()
    cfg.enrich.block_chars = overrides.pop("block_chars", 12000)
    cfg.enrich.block_seconds = overrides.pop("block_seconds", 600)
    cfg.enrich.max_blocks_per_call = overrides.pop("max_blocks_per_call", 4)
    cfg.enrich.max_calls = overrides.pop("max_calls", 40)
    for key, value in overrides.items():
        setattr(cfg.enrich, key, value)
    return cfg


def test_enriched_build_caches_and_verifies(evidence_project: Path) -> None:
    root = evidence_project
    provider = FakeProvider()
    package = knowledge.build(root, provider=provider, cfg=_cfg())
    assert package.mode == "enriched"
    assert package.overview is not None
    assert package.overview.thesis
    assert len(package.chapters) == 1
    assert len(package.units) == 2
    assert all(unit.origin == "model" for unit in package.units)
    assert all(unit.status == "supported" for unit in package.units)
    assert all(ref.quote for unit in package.units for ref in unit.evidence if ref.kind == "transcript")
    assert not package.visuals
    assert not [relation for relation in package.relations if relation.origin != "structure"]
    assert provider.calls
    assert verify.verify(root).ok
    calls = len(provider.calls)
    knowledge.build(root, provider=provider, cfg=_cfg())
    assert len(provider.calls) == calls


def test_enrichment_splits_calls_and_writes_audit(evidence_project: Path) -> None:
    root = evidence_project
    _transcript(
        root,
        ["第一段讲问题", "第二段讲方法", "第三段讲例子", "第四段讲条件"],
    )
    provider = FakeProvider()
    cfg = _cfg(block_chars=30, block_seconds=1, max_blocks_per_call=1)
    package = knowledge.build(root, provider=provider, cfg=cfg)
    assert len(provider.calls) == 4
    assert package.coverage["blocks_total"] == 4
    assert package.coverage["blocks_used"] == 4
    requests = sorted((root / "enrich").glob("call_*.request.json"))
    responses = sorted((root / "enrich").glob("call_*.response.json"))
    assert len(requests) == len(responses) == 4
    assert json.loads(requests[0].read_text(encoding="utf-8"))["model"] == "fake-1"


def test_enrichment_budget_is_labeled(evidence_project: Path) -> None:
    root = evidence_project
    _transcript(root, ["第一段", "第二段", "第三段", "第四段"])
    cfg = _cfg(block_chars=5, block_seconds=1, max_blocks_per_call=1, max_calls=1)
    provider = FakeProvider()
    package = knowledge.build(root, provider=provider, cfg=cfg)
    assert len(provider.calls) == 1
    assert package.coverage["blocks_total"] == 4
    assert package.coverage["blocks_used"] < 4
    assert any(issue.code == "enrichment_budget" for issue in package.quality)
    assert verify.verify(root).ok


def test_unknown_block_citation_fails_without_overwriting(evidence_project: Path) -> None:
    root = evidence_project
    knowledge.build(root)
    before = (root / "knowledge/knowledge.json").read_bytes()
    with pytest.raises(enrich_mod.EnrichmentError):
        knowledge.build(root, force=True, provider=FakeProvider(unknown_block=True), cfg=_cfg())
    assert (root / "knowledge/knowledge.json").read_bytes() == before


def test_model_visuals_and_relations_are_not_generated(evidence_project: Path) -> None:
    class LegacyShape(FakeProvider):
        def complete(self, system: str, user: str) -> str:
            payload = json.loads(super().complete(system, user))
            payload["visuals"] = [{"kind": "steps", "title": "步骤", "steps": ["一", "二"]}]
            payload["relations"] = [
                {"source_title": "概念1A", "target_title": "方法1B", "type": "supports"}
            ]
            return json.dumps(payload, ensure_ascii=False)

    root = evidence_project
    package = knowledge.build(root, provider=LegacyShape(), cfg=_cfg())
    assert not package.visuals
    assert not [relation for relation in package.relations if relation.origin != "structure"]
    assert verify.verify(root).ok


def test_quote_narrows_evidence_to_the_sentence(evidence_project: Path) -> None:
    root = evidence_project
    provider = FakeProvider(quote="原始转写")
    package = knowledge.build(root, provider=provider, cfg=_cfg())
    first = package.units[0]
    transcript_refs = [ref for ref in first.evidence if ref.kind == "transcript"]
    assert [ref.ref_id for ref in transcript_refs] == ["seg_1"]


def test_unknown_quote_drops_unit_and_reports(evidence_project: Path) -> None:
    root = evidence_project
    package = knowledge.build(
        root, provider=FakeProvider(quote="这句话不存在"), cfg=_cfg()
    )
    # The unit with the unlocatable quote is dropped, not widened to block-wide
    # evidence; the sibling unit with a valid quote is still admitted.
    assert len(package.units) == 1
    assert package.units[0].status == "supported"
    assert any(issue.code == "quote_not_found" for issue in package.quality)
    assert (root / "enrich/call_0001.response.json").is_file()


def test_enriched_export_renders_overview_units_and_quotes(evidence_project: Path) -> None:
    root = evidence_project
    knowledge.build(root, provider=FakeProvider(), cfg=_cfg())
    paths = export.export_all(root)
    html = Path(paths["html"]).read_text(encoding="utf-8")
    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
    assert "总览" in html and "主要结论" in html
    assert "【逐字引文】" in markdown
    assert "逐字引文" in html
    assert "摘要A" in markdown
    assert "<svg" not in html  # model diagrams are no longer generated


class _StubHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length))
        _Stub.requests.append((self.path, dict(self.headers), payload))
        if _Stub.reject_temperature and "temperature" in payload:
            err = json.dumps({
                "error": {"message": "invalid temperature: only 1 is allowed for this model"}
            }).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return
        if _Stub.bad_request:
            err = json.dumps({"error": {"message": "invalid model"}}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return
        if _Stub.failures:
            _Stub.failures -= 1
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"upstream error")
            return
        body = json.dumps(
            {"choices": [{"message": {"content": '{"ok": true}'}}]}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _Stub:
    requests: list = []
    failures = 0
    reject_temperature = False
    bad_request = False


@pytest.fixture()
def stub_server():
    _Stub.requests = []
    _Stub.failures = 0
    _Stub.reject_temperature = False
    _Stub.bad_request = False
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()


def test_openai_compatible_client_payload_and_auth(stub_server: str) -> None:
    provider = enrich_mod.OpenAICompatibleProvider(
        base_url=stub_server,
        model="fixture-model",
        api_key="secret",
        timeout_sec=5,
        max_retries=1,
        temperature=0.1,
        context_chars=8000,
    )
    assert provider.complete("system", "user") == '{"ok": true}'
    path, headers, payload = _Stub.requests[0]
    assert path == "/v1/chat/completions"
    assert headers["Authorization"] == "Bearer secret"
    assert payload["model"] == "fixture-model"
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["messages"][0]["content"] == "system"


def test_openai_compatible_client_retries_transient_failure(stub_server: str) -> None:
    _Stub.failures = 1
    provider = enrich_mod.OpenAICompatibleProvider(
        base_url=stub_server,
        model="fixture-model",
        api_key=None,
        timeout_sec=5,
        max_retries=1,
        temperature=0.1,
        context_chars=8000,
    )
    assert provider.complete("system", "user")
    assert len(_Stub.requests) == 2


def test_resolve_provider_rules() -> None:
    cfg = Config()
    with pytest.raises(enrich_mod.EnrichmentError):
        enrich_mod.resolve_provider(cfg)
    cfg.enrich.backend = "local"
    cfg.enrich.model = "local-model"
    provider = enrich_mod.resolve_provider(cfg)
    assert provider.base_url == "http://127.0.0.1:8080/v1"
    cfg.enrich.backend = "cloud"
    cfg.enrich.base_url = ""
    with pytest.raises(enrich_mod.EnrichmentError):
        enrich_mod.resolve_provider(cfg)
    cfg.enrich.base_url = "https://example.invalid/v1"
    with pytest.raises(enrich_mod.EnrichmentError):
        enrich_mod.resolve_provider(cfg)
    cfg.enrich.backend = "unknown"
    with pytest.raises(enrich_mod.EnrichmentError):
        enrich_mod.resolve_provider(cfg)


def test_openai_compatible_omits_temperature_on_400_temperature_error(stub_server: str) -> None:
    _Stub.reject_temperature = True
    provider = enrich_mod.OpenAICompatibleProvider(
        base_url=stub_server,
        model="reasoning-model",
        api_key="secret",
        timeout_sec=5,
        max_retries=0,
        temperature=0.2,
        context_chars=8000,
    )
    assert provider.complete("system", "user") == '{"ok": true}'
    assert len(_Stub.requests) == 2
    assert "temperature" in _Stub.requests[0][2]
    assert "temperature" not in _Stub.requests[1][2]
    # Subsequent call on the same provider remembers to omit temperature.
    assert provider.complete("system", "user2") == '{"ok": true}'
    assert len(_Stub.requests) == 3
    assert "temperature" not in _Stub.requests[2][2]

    # Unrelated HTTP 400 errors must still fail immediately without retrying.
    _Stub.requests.clear()
    _Stub.reject_temperature = False
    _Stub.bad_request = True
    with pytest.raises(enrich_mod.EnrichmentError, match="HTTP 400"):
        provider.complete("system", "user3")
    assert len(_Stub.requests) == 1


def test_enrich_defaults_and_v6_prompt() -> None:
    cfg = Config()
    assert cfg.enrich.block_seconds == 60
    assert cfg.enrich.block_chars == 4000
    assert cfg.enrich.max_blocks_per_call == 6
    assert cfg.enrich.timeout_sec == 180.0
    assert enrich_mod.PROMPT_VERSION == "enrich-v6"
    assert "不会进入总览主要结论" in enrich_mod.SYSTEM_PROMPT


def test_title_candidate_skips_courtesy_headings() -> None:
    ocr_text = "致谢\n感谢聆听\nTHANK YOU·Q & A\n从一道订单题，走完四篇论文的查询链路"
    assert knowledge._title_candidate(ocr_text) == "从一道订单题，走完四篇论文的查询链路"


def test_rebuilding_semantic_notes_keeps_a_backup(evidence_project: Path) -> None:
    root = evidence_project
    knowledge.build(root, provider=FakeProvider(), cfg=_cfg())
    enriched = (root / "knowledge/knowledge.json").read_bytes()
    package = knowledge.build(root, cfg=_cfg())  # evidence-only rebuild replaces them
    assert package.mode == "skeleton"
    backups = list((root / "backups").glob("knowledge-*.json"))
    assert [path.read_bytes() for path in backups] == [enriched]
    knowledge.build(root, cfg=_cfg(), force=True)  # skeleton over skeleton: only force backs up
    assert len(list((root / "backups").glob("knowledge-*.json"))) == 2
