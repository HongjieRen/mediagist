from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from mediagist import export as export_mod
from mediagist import knowledge, project, revisions, serve
from mediagist.config import Config
from mediagist.models import Transcript, TranscriptSegment


def _call(base: str, path: str, *, token: str | None = None, method: str = "GET",
          body: dict | None = None, origin: str | None = None,
          headers: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(base + path, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    if token:
        request.add_header(serve.TOKEN_HEADER, token)
    if origin:
        request.add_header("Origin", origin)
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = response.read()
            if response.headers.get("Content-Type", "").startswith("application/json"):
                return response.status, json.loads(payload), response.headers
            return response.status, payload, response.headers
    except urllib.error.HTTPError as exc:
        payload = exc.read()
        try:
            return exc.code, json.loads(payload), exc.headers
        except json.JSONDecodeError:
            return exc.code, payload, exc.headers


@pytest.fixture()
def workspace(synthetic_video: Path, tmp_path: Path):
    root = tmp_path / "workspace"
    root.mkdir()
    project.process(synthetic_video, root / "demo", Config())
    knowledge.build(root / "demo")
    server = serve.Server(("127.0.0.1", 0), serve.Handler, root, Config())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        yield {"base": base, "token": server.token, "root": root, "server": server}
    finally:
        server.shutdown()
        server.server_close()


def test_health_needs_no_token(workspace) -> None:
    status, payload, _ = _call(workspace["base"], "/api/health")
    assert status == 200 and payload["ok"] is True


def _write_subtitle_transcript(root: Path) -> Transcript:
    source_hash = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["source"]["content_hash"]
    transcript = Transcript(
        source_hash=source_hash,
        provider="subtitle",
        model="本地字幕",
        request_config={"subtitle_file": "a.vtt", "subtitle_sha256": "ab" * 32},
        segments=[
            TranscriptSegment(id="seg_00001", start_ms=0, end_ms=1000, text="第一句"),
            TranscriptSegment(id="seg_00002", start_ms=1000, end_ms=2000, text="第二句"),
        ],
    )
    (root / "transcript").mkdir(exist_ok=True)
    (root / "transcript" / "transcript.json").write_text(
        transcript.model_dump_json(), encoding="utf-8"
    )
    return transcript


def test_reading_api_lifecycle(workspace) -> None:
    base, token = workspace["base"], workspace["token"]
    root = workspace["root"] / "demo"
    transcript = _write_subtitle_transcript(root)
    knowledge.build(root)  # the package must be current before a full export

    status, payload, _ = _call(base, "/api/reading?name=demo", token=token)
    assert status == 200 and payload["reading"] is None and payload["stale_reason"]

    status, payload, _ = _call(base, "/api/transcript?name=demo", token=token)
    assert status == 200 and payload["source_label"] == "本地字幕"

    status, payload, _ = _call(
        base, "/api/export", token=token, method="POST", body={"name": "demo"}
    )
    assert status == 200
    assert {"markdown", "html", "reading_markdown", "reading_html"} <= set(payload["paths"])

    status, payload, _ = _call(base, "/api/reading?name=demo", token=token)
    assert status == 200 and payload["stale_reason"] is None
    reading = payload["reading"]
    assert reading["schema_version"] == 1
    assert reading["source_hash"] == transcript.source_hash
    assert reading["transcript_label"] == "本地字幕"
    members = [
        member
        for section in reading["sections"]
        for paragraph in section["paragraphs"]
        for member in paragraph["segments"]
    ]
    assert [member["text"] for member in members] == ["第一句", "第二句"]
    assert (root / "knowledge" / "reading.html").is_file()
    assert (root / "knowledge" / "reading.md").is_file()

    key = revisions.transcript_key(transcript.source_hash, 0, 1000)
    status, payload, _ = _call(
        base,
        "/api/revision",
        token=token,
        method="POST",
        body={"name": "demo", "kind": "transcript", "key": key, "field": "text",
              "value": "改过的第一句", "expected_base": "第一句"},
    )
    assert status == 200, payload

    status, payload, _ = _call(base, "/api/reading?name=demo", token=token)
    assert status == 200 and payload["reading"] is None and payload["stale_reason"]

    export_mod.export_reading(root)
    status, payload, _ = _call(base, "/api/reading?name=demo", token=token)
    assert status == 200 and payload["stale_reason"] is None
    members = [
        member
        for section in payload["reading"]["sections"]
        for paragraph in section["paragraphs"]
        for member in paragraph["segments"]
    ]
    revised = next(member for member in members if member["text"] == "改过的第一句")
    assert revised["original_text"] == "第一句"

    status, payload, _ = _call(
        base,
        "/api/revision",
        token=token,
        method="POST",
        body={"name": "demo", "kind": "transcript", "key": key, "field": "text",
              "value": "冲突候选", "expected_base": "已经变掉的底文"},
    )
    assert status == 400


def test_suggestions_api_wiring(workspace) -> None:
    pytest.importorskip("pypinyin")
    base, token = workspace["base"], workspace["token"]
    demo = workspace["root"] / "demo"
    _write_subtitle_transcript(demo)

    status, payload, _ = _call(base, "/api/suggestions?name=demo", token=token)
    assert status == 200
    assert payload["suggestions"] == [] and "error" not in payload

    status, payload, _ = _call(
        base, "/api/suggestions/refresh", token=token, method="POST", body={"name": "demo"}
    )
    assert status == 200 and payload["suggestions"] == []
    assert (demo / "revisions" / "suggestions.json").is_file()

    status, payload, _ = _call(
        base,
        "/api/suggestions/accept",
        token=token,
        method="POST",
        body={"name": "demo", "ids": ["not-a-real-id"]},
    )
    assert status == 400

    status, payload, _ = _call(
        base,
        "/api/suggestions/reject",
        token=token,
        method="POST",
        body={"name": "demo", "ids": ["not-a-real-id"]},
    )
    assert status == 400

    status, payload, _ = _call(
        base, "/api/suggestions/accept", token=token, method="POST", body={"name": "demo", "ids": []}
    )
    assert status == 400

    assert workspace["server"].project_lock(demo) is workspace["server"].project_lock(demo)


def test_api_requires_token(workspace) -> None:
    status, payload, _ = _call(workspace["base"], "/api/projects")
    assert status == 403
    status, payload, _ = _call(
        workspace["base"], "/api/projects", token=workspace["token"]
    )
    assert status == 200
    assert [item["name"] for item in payload["projects"]] == ["demo"]


def test_project_detail_exposes_revision_keys(workspace) -> None:
    token = workspace["token"]
    status, detail, _ = _call(
        workspace["base"], "/api/project?name=demo", token=token
    )
    assert status == 200 and detail["name"] == "demo"
    status, knowledge, _ = _call(
        workspace["base"], "/api/knowledge?name=demo", token=token
    )
    assert status == 200
    assert knowledge["package"]["mode"] == "skeleton"
    assert knowledge["keys"]["units"]
    assert "slides" in knowledge["manifest"]


def test_path_traversal_is_rejected(workspace) -> None:
    status, payload, _ = _call(
        workspace["base"], "/api/project?name=../etc", token=workspace["token"]
    )
    assert status == 400
    status, payload, _ = _call(
        workspace["base"],
        "/media/slide?name=demo&file=../../etc/passwd",
        token=workspace["token"],
    )
    assert status == 400


def test_revision_write_checks_token_and_origin(workspace) -> None:
    token = workspace["token"]
    _, detail, _ = _call(workspace["base"], "/api/knowledge?name=demo", token=token)
    unit = detail["package"]["units"][0]
    key = detail["keys"]["units"][unit["id"]]
    body = {
        "name": "demo",
        "kind": "unit",
        "key": key,
        "field": "title",
        "value": "人工标题",
        "note": "测试",
    }
    status, _, _ = _call(workspace["base"], "/api/revision", method="POST", body=body)
    assert status == 403
    status, _, _ = _call(
        workspace["base"],
        "/api/revision",
        method="POST",
        body=body,
        token=token,
        origin="https://evil.example",
    )
    assert status == 403
    status, payload, _ = _call(
        workspace["base"],
        "/api/revision",
        method="POST",
        body=body,
        token=token,
        origin=workspace["base"],
    )
    assert status == 200
    revision_id = payload["revision"]["id"]
    status, detail, _ = _call(
        workspace["base"], "/api/project?name=demo", token=token
    )
    assert detail["revisions"][0]["status"] == "active"
    status, payload, _ = _call(
        workspace["base"],
        "/api/revision/delete",
        method="POST",
        body={"name": "demo", "id": revision_id},
        token=token,
    )
    assert status == 200 and payload["deleted"] is True


def test_video_range_request(workspace) -> None:
    status, payload, headers = _call(
        workspace["base"],
        "/media/video?name=demo",
        token=workspace["token"],
        headers={"Range": "bytes=0-99"},
    )
    assert status == 206
    assert len(payload) == 100
    assert headers["Content-Range"].startswith("bytes 0-99/")


@pytest.mark.parametrize("error", [BrokenPipeError, ConnectionResetError])
def test_video_client_disconnect_mid_body_is_not_an_error(workspace, error) -> None:
    """A browser dropping the media stream (seek, tab close) must not make the
    handler try to answer with an error on the already-closed connection."""
    handler = serve.Handler.__new__(serve.Handler)
    sent: list[int] = []
    errors: list[tuple] = []

    class Gone:
        def write(self, _chunk: bytes) -> int:
            raise error()

    handler.headers = {}  # type: ignore[assignment]
    handler.wfile = Gone()  # type: ignore[assignment]
    handler.close_connection = False
    handler.send_response = lambda status, *_: sent.append(int(status))  # type: ignore[method-assign]
    handler.send_header = lambda *_: None  # type: ignore[method-assign]
    handler.end_headers = lambda: None  # type: ignore[method-assign]
    handler._error = lambda *args: errors.append(args)  # type: ignore[method-assign]

    handler._serve_video(workspace["root"] / "demo")

    assert sent == [200]
    assert errors == []
    assert handler.close_connection is True


def test_serve_file_sends_exactly_content_length(tmp_path) -> None:
    target = tmp_path / "blob.bin"
    target.write_bytes(b"x" * (1024 * 256 * 2 + 7))
    handler = serve.Handler.__new__(serve.Handler)
    written = bytearray()

    class Sink:
        def write(self, chunk: bytes) -> int:
            written.extend(chunk)
            return len(chunk)

    handler.wfile = Sink()  # type: ignore[assignment]
    handler.send_response = lambda *_: None  # type: ignore[method-assign]
    handler.send_header = lambda *_: None  # type: ignore[method-assign]
    handler.end_headers = lambda: None  # type: ignore[method-assign]
    handler._serve_file(target)
    assert bytes(written) == target.read_bytes()


def test_import_rejects_missing_video(workspace) -> None:
    status, payload, _ = _call(
        workspace["base"],
        "/api/import",
        method="POST",
        body={"video": "/no/such/video.mp4"},
        token=workspace["token"],
    )
    assert status == 400
    assert "not found" in payload["error"]


def test_rebuild_job_runs_and_reports(workspace) -> None:
    token = workspace["token"]
    status, payload, _ = _call(
        workspace["base"],
        "/api/rebuild",
        method="POST",
        body={"name": "demo", "enrich": False},
        token=token,
    )
    assert status == 200
    job_id = payload["job"]["id"]
    deadline = time.time() + 30
    job = None
    while time.time() < deadline:
        status, payload, _ = _call(workspace["base"], "/api/jobs", token=token)
        job = next(item for item in payload["jobs"] if item["id"] == job_id)
        if job["status"] in {"done", "failed", "cancelled"}:
            break
        time.sleep(0.1)
    assert job is not None
    assert job["status"] == "done", job
    status, detail, _ = _call(
        workspace["base"], "/api/project?name=demo", token=token
    )
    assert detail["units"] > 0


def test_webapp_is_served(workspace) -> None:
    status, payload, headers = _call(workspace["base"], "/")
    assert status == 200
    assert b"mediagist" in payload
    assert b"X-Mediagist-Token" in payload
    assert b"import-c2m-btn" in payload
    assert b"subtitle-path" in payload
    assert b"reading-hd-all" in payload
    assert b"hd-ocr-btn" in payload
    assert b"search-meta" in payload
    assert b"export-panel" in payload
    assert b"hd-ocr-provider" in payload
    assert b"suggest-select-safe" in payload
    assert b"follow-play" in payload
    assert b"event.metaKey || event.ctrlKey || event.altKey" in payload
    assert b"hd-ocr-scope" in payload
    assert b"section-hd-btn" in payload


def _wait_job(base_url: str, token: str, job_id: str) -> dict:
    deadline = time.time() + 30
    while time.time() < deadline:
        _, payload, _ = _call(base_url, "/api/jobs", token=token)
        job = next(item for item in payload["jobs"] if item["id"] == job_id)
        if job["status"] in {"done", "failed", "cancelled"}:
            return job
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} timed out")


def test_capabilities_and_course2md_notes_and_imports(
    synthetic_video: Path, tmp_path: Path
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    lib = tmp_path / "c2m_lib"
    note = lib / "local" / "lec1"
    note.mkdir(parents=True)
    (note / "manifest.json").write_text(
        json.dumps({"schema": 2, "task_id": "t-1"}), encoding="utf-8"
    )
    (note / "meta.json").write_text(
        json.dumps({"title": "测试课程", "duration": 6.0}), encoding="utf-8"
    )
    (note / "timeline.jsonl").write_text(
        json.dumps({"type": "speech", "start": 0.2, "end": 1.8, "text": "第一句"})
        + "\n",
        encoding="utf-8",
    )

    server = serve.Server(
        ("127.0.0.1", 0), serve.Handler, root, Config(), course2md_root=lib
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        status, caps, _ = _call(base_url, "/api/capabilities", token=server.token)
        assert status == 200
        assert caps["course2md_root"] == str(lib.resolve())

        status, listing, _ = _call(base_url, "/api/course2md/notes", token=server.token)
        assert status == 200 and listing["configured"] is True
        assert len(listing["notes"]) == 1

        # 1. Import via local VTT subtitles
        vtt = tmp_path / "sub.vtt"
        vtt.write_text("WEBVTT\n\n00:00:00.200 --> 00:00:01.600\n字幕句\n", encoding="utf-8")
        status, sub_resp, _ = _call(
            base_url,
            "/api/import",
            method="POST",
            body={
                "video": str(synthetic_video),
                "profile": "slides",
                "transcribe": False,
                "subtitles": str(vtt),
                "rolling_vtt": False,
            },
            token=server.token,
        )
        assert status == 200
        job_sub = _wait_job(base_url, server.token, sub_resp["job"]["id"])
        assert job_sub["status"] == "done", job_sub
        _, tr_sub, _ = _call(
            base_url, f"/api/transcript?name={job_sub['name']}", token=server.token
        )
        assert (
            tr_sub["source_label"] == "本地字幕"
            and tr_sub["segments"][0]["text"] == "字幕句"
        )

        # 2. Import via course2md note directory
        status, c2m_resp, _ = _call(
            base_url,
            "/api/import/course2md",
            method="POST",
            body={
                "note_dir": str(note),
                "video": str(synthetic_video),
                "profile": "slides",
            },
            token=server.token,
        )
        assert status == 200
        job_c2m = _wait_job(base_url, server.token, c2m_resp["job"]["id"])
        assert job_c2m["status"] == "done", job_c2m
        _, tr_c2m, _ = _call(
            base_url, f"/api/transcript?name={job_c2m['name']}", token=server.token
        )
        assert (
            "course2md" in tr_c2m["source_label"]
            and tr_c2m["segments"][0]["text"] == "第一句"
        )
    finally:
        server.shutdown()
        server.server_close()


def test_serve_ocr_frame_and_reading_hd(
    tmp_path: Path, synthetic_video: Path, monkeypatch
) -> None:
    from mediagist import ocr as ocr_mod
    from tests.test_ocr_hd_and_vision import _FakeProvider, _make_hd_project

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    proj_dir = _make_hd_project(ws_root, synthetic_video)
    provider = _FakeProvider(
        {"frame_": [{"text": "工作台高清文字", "score": 0.98, "box": None}]}
    )
    monkeypatch.setattr(ocr_mod, "resolve_provider", lambda cfg: provider)

    server = serve.Server(("127.0.0.1", 0), serve.Handler, ws_root, Config())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        status, caps, _ = _call(base_url, "/api/capabilities", token=server.token)
        assert status == 200
        assert "ocr" in caps
        assert "vision_available" in caps["ocr"]

        status, frame_no_rebuild, _ = _call(
            base_url,
            "/api/ocr/frame",
            method="POST",
            token=server.token,
            body={
                "name": proj_dir.name,
                "slide_id": "slide_0001",
                "at_ms": 2000,
                "rebuild_reading": False,
            },
        )
        assert status == 200
        assert frame_no_rebuild["reading"] is None

        status, frame_res, _ = _call(
            base_url,
            "/api/ocr/frame",
            method="POST",
            token=server.token,
            body={"name": proj_dir.name, "slide_id": "slide_0001", "at_ms": 2000},
        )
        assert status == 200
        assert frame_res["frame"]["file"] == "slides/hd/frame_00002000.jpg"
        assert "工作台高清文字" in frame_res["frame"]["text"]
        assert frame_res["reading"] is not None

        status, job_res, _ = _call(
            base_url,
            "/api/ocr/reading-hd",
            method="POST",
            token=server.token,
            body={"name": proj_dir.name, "scope": "shown"},
        )
        assert status == 200
        done = _wait_job(base_url, server.token, job_res["job"]["id"])
        assert done["status"] == "done", done
        assert "[shown]" in (done.get("summary") or "")
        assert "已处理" in (done.get("summary") or "")

        # HdFrameMismatch returns 409 with structured code
        def _raise_mismatch(*args, **kwargs):
            raise ocr_mod.HdFrameMismatch("changed ratio 0.25")

        monkeypatch.setattr(ocr_mod, "ocr_frame", _raise_mismatch)
        status, err_payload, _ = _call(
            base_url,
            "/api/ocr/frame",
            method="POST",
            token=server.token,
            body={"name": proj_dir.name, "slide_id": "slide_0001", "at_ms": 2000, "provider": "vision"},
        )
        assert status == 409
        assert err_payload["code"] == "hd_frame_mismatch"
    finally:
        server.shutdown()
        server.server_close()


def test_revision_endpoints_rebuild_existing_reading_json(workspace) -> None:
    from mediagist import reading as reading_mod

    root = workspace["root"] / "demo"
    _write_subtitle_transcript(root)
    reading_mod.build(root)
    token = workspace["token"]
    _, tr, _ = _call(workspace["base"], "/api/transcript?name=demo", token=token)
    seg = tr["segments"][0]
    seg_key = tr["keys"][seg["id"]]

    status, rev_res, _ = _call(
        workspace["base"],
        "/api/revision",
        method="POST",
        token=token,
        body={
            "name": "demo",
            "kind": "transcript",
            "key": seg_key,
            "field": "text",
            "value": "阅读版同步修订",
            "rebuild_reading": True,
        },
    )
    assert status == 200
    assert rev_res["reading"] is not None
    assert any(
        member.text == "阅读版同步修订"
        for section in reading_mod.load_current(root).sections
        for para in section.paragraphs
        for member in para.segments
    )

    status, del_res, _ = _call(
        workspace["base"],
        "/api/revision/delete",
        method="POST",
        token=token,
        body={"name": "demo", "id": rev_res["revision"]["id"], "rebuild_reading": True},
    )
    assert status == 200
    assert del_res["deleted"] is True
    assert del_res["reading"] is not None
    assert del_res["reading_error"] is None
    texts = [
        member.text
        for section in reading_mod.load_current(root).sections
        for para in section.paragraphs
        for member in para.segments
    ]
    assert "阅读版同步修订" not in texts
    assert seg["text"] in texts


def test_revision_survives_reading_rebuild_failure(workspace, monkeypatch) -> None:
    """The revision is durable before the reading rebuild; a rebuild failure
    is reported next to it, not as a failed request."""
    from mediagist import reading as reading_mod

    root = workspace["root"] / "demo"
    _write_subtitle_transcript(root)
    reading_mod.build(root)
    token = workspace["token"]
    _, tr, _ = _call(workspace["base"], "/api/transcript?name=demo", token=token)
    seg = tr["segments"][0]

    def _broken(_project_root):
        raise reading_mod.ReadingError("invalid reading roi 'x'")

    monkeypatch.setattr(reading_mod, "build", _broken)
    status, rev_res, _ = _call(
        workspace["base"],
        "/api/revision",
        method="POST",
        token=token,
        body={
            "name": "demo",
            "kind": "transcript",
            "key": tr["keys"][seg["id"]],
            "field": "text",
            "value": "重建失败也要保存",
            "rebuild_reading": True,
        },
    )
    assert status == 200, rev_res
    assert rev_res["reading"] is None
    assert "invalid reading roi" in rev_res["reading_error"]
    _, after, _ = _call(workspace["base"], "/api/transcript?name=demo", token=token)
    assert any(item["text"] == "重建失败也要保存" for item in after["segments"])

    status, del_res, _ = _call(
        workspace["base"],
        "/api/revision/delete",
        method="POST",
        token=token,
        body={"name": "demo", "id": rev_res["revision"]["id"], "rebuild_reading": True},
    )
    assert status == 200, del_res
    assert del_res["deleted"] is True
    assert "invalid reading roi" in del_res["reading_error"]
