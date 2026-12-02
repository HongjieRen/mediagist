from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from mediagist import cli, enrich as enrich_mod, export, knowledge, serve, verify
from mediagist.config import Config
from mediagist.enrich_images import prepare_group_images
from mediagist.manifest import load as load_manifest


def _write_slide(path: Path, width: int, height: int, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.putText(img, label, (20, min(height - 10, 80)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    assert cv2.imwrite(str(path), img)


class _VisionStub:
    requests: list[tuple[str, dict, dict]] = []
    reject_images: bool = False
    response_payload: dict = {"units": []}


class _VisionHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length))
        _VisionStub.requests.append((self.path, dict(self.headers), payload))
        user_content = payload["messages"][1]["content"]
        has_images = isinstance(user_content, list) and any(
            isinstance(part, dict) and part.get("type") == "image_url"
            for part in user_content
        )
        if _VisionStub.reject_images and has_images:
            err = json.dumps({"error": {"message": "image_url is not supported by this model"}}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return
        body = json.dumps({
            "choices": [{"message": {"content": json.dumps(_VisionStub.response_payload, ensure_ascii=False)}}]
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def vision_server():
    _VisionStub.requests = []
    _VisionStub.reject_images = False
    _VisionStub.response_payload = {"units": []}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _VisionHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()


def test_prepare_group_images_dedups_resizes_and_samples(evidence_project: Path) -> None:
    root = evidence_project
    evidence = load_manifest(root)
    transcript = knowledge.load_transcript(root)
    assert transcript is not None
    # Point slide_1 to a large 2560x1440 image so resize is exercised.
    slide_path = root / evidence.slides[0].file
    _write_slide(slide_path, 2560, 1440, "LARGE SLIDE")

    timeline = knowledge.slide_timeline(evidence)
    ranges = enrich_mod.display_ranges(timeline, evidence.duration_ms)
    cfg = Config()
    blocks = enrich_mod.build_blocks(evidence, transcript, {}, ranges, cfg)
    assert len(blocks) == 1
    # Duplicate the block to verify cross-block slide deduplication.
    prepared = prepare_group_images([blocks[0], blocks[0]], root, max_images=8, max_px=1280)
    assert len(prepared) == len(evidence.slides)
    item = prepared[0]
    assert item.slide_id == evidence.slides[0].slide_id
    assert max(item.width, item.height) == 1280
    assert item.data_url.startswith("data:image/jpeg;base64,")
    meta = item.audit_meta()
    assert meta["slide_id"] == item.slide_id
    assert meta["width"] == item.width
    assert meta["height"] == item.height
    assert meta["bytes"] == item.size_bytes
    assert "data_url" not in meta


def test_multimodal_visual_grounding_and_export(evidence_project: Path, vision_server: str) -> None:
    root = evidence_project
    evidence = load_manifest(root)
    slide_id = evidence.slides[0].slide_id
    _write_slide(root / evidence.slides[0].file, 1600, 900, "CHART 123")
    # Clear OCR text on slide_001 so _is_noise / empty OCR would apply if not visual.
    ocr_file = root / "ocr" / f"{slide_id}.json"
    if ocr_file.is_file():
        data = json.loads(ocr_file.read_text(encoding="utf-8"))
        data["text"] = ""
        ocr_file.write_text(json.dumps(data), encoding="utf-8")

    _VisionStub.response_payload = {
        "units": [
            {
                "type": "evidence",
                "title": "架构图显示双路流程",
                "summary": "画面架构图展示左右双路汇聚流程。",
                "detail": "从图例可见左侧负责召回、右侧负责重排。",
                "block_ids": ["b0001"],
                "quote_kind": "visual",
                "quote_ref_id": slide_id,
                "quote": "双路汇聚架构图",
                "uncertainty": "",
            },
            {
                "type": "evidence",
                "title": "模糊小字指标",
                "summary": "画面角落数值略模糊。",
                "block_ids": ["b0001"],
                "quote_kind": "visual",
                "quote_ref_id": slide_id,
                "quote": "角落数字",
                "uncertainty": "截图小字不清晰",
            },
        ]
    }

    cfg = Config()
    cfg.enrich.backend = "cloud"
    cfg.enrich.base_url = vision_server
    cfg.enrich.model = "vision-model"
    cfg.enrich.api_key_env = "MEDIAGIST_TEST_KEY"
    cfg.enrich.input_mode = "multimodal"

    provider = enrich_mod.OpenAICompatibleProvider(
        base_url=vision_server,
        model="vision-model",
        api_key="secret",
        timeout_sec=5,
        max_retries=0,
        temperature=0.2,
        context_chars=128000,
        images_enabled=True,
    )
    package = knowledge.build(root, provider=provider, cfg=cfg)
    assert package.generator["input_mode"] == "multimodal"
    assert package.usage["images_sent"] == len(evidence.slides)
    assert len(package.units) == 2

    clear_unit, uncertain_unit = package.units
    assert clear_unit.status == "supported"
    assert uncertain_unit.status == "uncertain"
    assert clear_unit.evidence[0].note == "visual"
    assert package.overview is not None
    assert clear_unit.summary in package.overview.takeaways
    assert uncertain_unit.summary not in package.overview.takeaways
    assert verify.verify(root).ok

    # Audit log must store metadata only, never base64.
    req_audit = (root / "enrich" / "call_0001.request.json").read_text(encoding="utf-8")
    assert "data:image/" not in req_audit
    audit_obj = json.loads(req_audit)
    assert audit_obj["input_mode"] == "multimodal"
    assert audit_obj["images"][0]["slide_id"] == slide_id

    # Request sent to server used multimodal content array.
    sent_content = _VisionStub.requests[0][2]["messages"][1]["content"]
    assert isinstance(sent_content, list)
    assert any(p.get("type") == "image_url" for p in sent_content)

    # Export renders 画面读图 badge and image even when OCR is empty.
    paths = export.export_all(root)
    md = Path(paths["markdown"]).read_text(encoding="utf-8")
    html = Path(paths["html"]).read_text(encoding="utf-8")
    assert "图文多模态" in md
    assert "画面读图" in md
    assert "【画面读图】" in md
    assert "画面读图" in html
    assert slide_id in html


def test_text_mode_rejects_visual_quote_kind(evidence_project: Path, vision_server: str) -> None:
    root = evidence_project
    evidence = load_manifest(root)
    slide_id = evidence.slides[0].slide_id
    _VisionStub.response_payload = {
        "units": [
            {
                "type": "concept",
                "title": "伪造读图",
                "summary": "纯文本模式下不应允许 visual 引用。",
                "block_ids": ["b0001"],
                "quote_kind": "visual",
                "quote_ref_id": slide_id,
                "quote": "架构图",
            },
            {
                "type": "concept",
                "title": "有效文本",
                "summary": "正常转写引用。",
                "block_ids": ["b0001"],
                "quote_kind": "transcript",
                "quote": "原始转写",
            },
        ]
    }
    cfg = Config()
    cfg.enrich.input_mode = "text"
    provider = enrich_mod.OpenAICompatibleProvider(
        base_url=vision_server,
        model="text-model",
        api_key="secret",
        timeout_sec=5,
        max_retries=0,
        temperature=0.2,
        context_chars=128000,
        images_enabled=False,
    )
    package = knowledge.build(root, provider=provider, cfg=cfg)
    assert len(package.units) == 1
    assert package.units[0].title == "有效文本"
    assert any(issue.code == "visual_not_sent" for issue in package.quality)
    assert isinstance(_VisionStub.requests[0][2]["messages"][1]["content"], str)


def test_vision_unsupported_falls_back_to_text_with_warning(
    evidence_project: Path, vision_server: str
) -> None:
    root = evidence_project
    evidence = load_manifest(root)
    slide_id = evidence.slides[0].slide_id
    _VisionStub.reject_images = True
    _VisionStub.response_payload = {
        "units": [
            {
                "type": "concept",
                "title": "降级后不应采纳 visual",
                "summary": "摘要",
                "block_ids": ["b0001"],
                "quote_kind": "visual",
                "quote_ref_id": slide_id,
                "quote": "图",
            },
            {
                "type": "concept",
                "title": "降级后保留文本",
                "summary": "摘要",
                "block_ids": ["b0001"],
                "quote_kind": "transcript",
                "quote": "原始转写",
            },
        ]
    }
    cfg = Config()
    cfg.enrich.input_mode = "multimodal"
    provider = enrich_mod.OpenAICompatibleProvider(
        base_url=vision_server,
        model="text-only-model",
        api_key="secret",
        timeout_sec=5,
        max_retries=0,
        temperature=0.2,
        context_chars=128000,
        images_enabled=True,
    )
    package = knowledge.build(root, provider=provider, cfg=cfg)
    assert len(_VisionStub.requests) == 2
    assert package.usage["images_sent"] == 0
    assert any(issue.code == "enrichment_vision_fallback" for issue in package.quality)
    assert [u.title for u in package.units] == ["降级后保留文本"]


def test_config_cli_and_serve_input_mode_validation(evidence_project: Path) -> None:
    cfg = Config()
    assert cfg.enrich.input_mode == "text"
    assert cfg.enrich.max_images_per_call == 8
    assert cfg.enrich.max_image_px == 1280

    with pytest.raises(Exception):
        Config.model_validate({"enrich": {"input_mode": "audio"}})

    runner = CliRunner()
    res = runner.invoke(
        cli.app,
        ["knowledge", str(evidence_project), "--enrich", "--input-mode", "invalid"],
    )
    assert res.exit_code != 0

    assert serve._validate_input_mode(None) is None
    assert serve._validate_input_mode("text") == "text"
    assert serve._validate_input_mode("multimodal") == "multimodal"
    with pytest.raises(ValueError):
        serve._validate_input_mode("video")
