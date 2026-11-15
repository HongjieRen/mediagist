from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from mediagist import enrich as enrich_mod
from mediagist import export, knowledge, verify
from mediagist.config import Config


def _transcript(root: Path, texts: list[str]) -> None:
    payload = json.loads((root / "transcript/transcript.json").read_text())
    payload["segments"] = [
        {
            "id": f"seg_{index + 1:03d}",
            "start_ms": index * 1500,
            "end_ms": index * 1500 + 1200,
            "text": text,
        }
        for index, text in enumerate(texts)
    ]
    (root / "transcript/transcript.json").write_text(json.dumps(payload, ensure_ascii=False))


class FakeProvider:
    name = "fake-chat"
    model = "fake-1"
    capabilities = enrich_mod.Capabilities()

    def __init__(self, *, quote: str = "", steps: int = 2, unknown_block: bool = False):
        self.calls: list[str] = []
        self.quote = quote
        self.steps = steps
        self.unknown_block = unknown_block

    def complete(self, system: str, user: str) -> str:
        self.calls.append(user)
        ids = list(dict.fromkeys(re.findall(r'"block_id":\s*"(b\d+)"', user)))
        assert ids, "prompt must contain evidence blocks"
        cited = ["b9999"] if self.unknown_block else ids
        number = len(self.calls)
        units = [
            {
                "type": "concept",
                "title": f"概念{number}A",
                "summary": "摘要A",
                "detail": "细节A",
                "conditions": ["条件A"],
                "status": "supported",
                "block_ids": cited[:1],
                "quote": self.quote,
            },
            {
                "type": "method",
                "title": f"方法{number}B",
                "summary": "摘要B",
                "detail": "",
                "conditions": [],
                "status": "uncertain",
                "block_ids": cited[-1:],
                "quote": "",
            },
        ]
        payload = {
            "overview": {
                "thesis": "总主题",
                "key_questions": ["问题？"],
                "takeaways": ["结论"],
                "limits": ["限制"],
                "block_ids": cited[:1],
            },
            "chapters": [
                {
                    "title": f"章节{number}",
                    "summary": "章摘要",
                    "block_ids": cited,
                    "units": units,
                    "relations": [
                        {
                            "source_title": f"概念{number}A",
                            "target_title": f"方法{number}B",
                            "type": "steps_to",
                            "note": "顺序",
                            "block_ids": cited[:1],
                        },
                        {
                            "source_title": "不存在的标题",
                            "target_title": "也不存在",
                            "type": "supports",
                            "block_ids": cited[:1],
                        },
                    ],
                    "visuals": [
                        {
                            "kind": "steps",
                            "title": "步骤",
                            "block_ids": cited[:1],
                            "steps": [f"第{i + 1}步" for i in range(self.steps)],
                        },
                        {
                            "kind": "comparison",
                            "title": "对比",
                            "block_ids": cited[:1],
                            "columns": ["A", "B"],
                            "rows": [{"label": "成本", "values": ["高", "低"]}],
                        },
                        {
                            "kind": "relations",
                            "title": "关系",
                            "block_ids": cited[:1],
                            "nodes": ["甲", "乙"],
                            "edges": [{"source": "甲", "target": "乙", "label": "导致"}],
                        },
                    ],
                }
            ],
        }
        return json.dumps(payload, ensure_ascii=False)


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
    assert package.overview.thesis == "总主题"
    assert len(package.chapters) == 1
    assert len(package.units) == 2
    assert {visual.kind for visual in package.visuals} == {
        "steps",
        "comparison",
        "relations",
    }
    assert any(
        relation.type == "steps_to" and relation.origin == "model"
        for relation in package.relations
    )
    assert all(visual.evidence for visual in package.visuals)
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
    assert json.loads(requests[0].read_text())["model"] == "fake-1"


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


def test_invalid_visual_is_dropped_not_published(evidence_project: Path) -> None:
    root = evidence_project
    package = knowledge.build(root, provider=FakeProvider(steps=1), cfg=_cfg())
    assert not [visual for visual in package.visuals if visual.kind == "steps"]
    assert any(issue.code == "visual_dropped" for issue in package.quality)
    assert verify.verify(root).ok


def test_quote_narrows_evidence_to_the_sentence(evidence_project: Path) -> None:
    root = evidence_project
    provider = FakeProvider(quote="原始转写")
    package = knowledge.build(root, provider=provider, cfg=_cfg())
    first = package.units[0]
    transcript_refs = [ref for ref in first.evidence if ref.kind == "transcript"]
    assert [ref.ref_id for ref in transcript_refs] == ["seg_1"]


def test_unknown_quote_widens_and_reports(evidence_project: Path) -> None:
    root = evidence_project
    package = knowledge.build(
        root, provider=FakeProvider(quote="这句话不存在"), cfg=_cfg()
    )
    assert any(issue.code == "quote_not_found" for issue in package.quality)


def test_enriched_export_renders_overview_and_visuals(evidence_project: Path) -> None:
    root = evidence_project
    knowledge.build(root, provider=FakeProvider(), cfg=_cfg())
    paths = export.export_all(root)
    html = Path(paths["html"]).read_text()
    markdown = Path(paths["markdown"]).read_text()
    assert "总览" in html and "主要结论" in html
    assert "<svg" in html
    assert "<table>" in html
    assert "章节1" in markdown
    assert "| 成本 | 高 | 低 |" in markdown


class _StubHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length))
        _Stub.requests.append((self.path, dict(self.headers), payload))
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


@pytest.fixture()
def stub_server():
    _Stub.requests = []
    _Stub.failures = 0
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
