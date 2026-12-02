"""Workspace: re-run ASR/OCR on an existing project, auto-refreshed notes, first-run checks."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from mediagist import asr_course2md, doctor, knowledge, ocr as ocr_mod, serve, transcribe as transcribe_mod
from mediagist.config import Config
from tests.test_enrich import _transcript
from tests.test_serve import _call


@pytest.fixture()
def workspace(evidence_project: Path, monkeypatch):
    server = serve.Server(("127.0.0.1", 0), serve.Handler, evidence_project.parent, Config())
    ran: list[dict] = []
    # Jobs are recorded, not executed, unless a test runs one itself.
    monkeypatch.setattr(server.jobs, "_run", lambda job: ran.append(job))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}", evidence_project, ran
    finally:
        server.shutdown()
        server.server_close()


def _post(server, base, path, body):
    return _call(base, path, token=server.token, method="POST", body=body)


def test_retranscribe_and_reocr_jobs_keep_the_notes_mode(workspace) -> None:
    server, base, project, _ = workspace
    knowledge.build(project)
    status, payload, _ = _post(server, base, "/api/project/retranscribe",
                               {"name": project.name, "asr_provider": "course2md", "asr_language": "zh"})
    assert status == 200
    job = payload["job"]
    assert (job["kind"], job["asr_provider"], job["asr_language"], job["enrich"]) == (
        "retranscribe", "course2md", "zh", False
    )
    status, payload, _ = _post(server, base, "/api/project/retranscribe",
                               {"name": project.name, "asr_provider": "sensevoice"})
    assert status == 400 and "unknown ASR engine" in payload["error"]
    status, payload, _ = _post(server, base, "/api/project/retranscribe",
                               {"name": project.name, "subtitles": "/no/such.vtt"})
    assert status == 400 and "subtitle file not found" in payload["error"]
    status, payload, _ = _post(server, base, "/api/project/reocr",
                               {"name": project.name, "ocr_provider": "vision"})
    assert status == 200 and payload["job"]["kind"] == "reocr" and payload["job"]["force"] is True
    status, payload, _ = _post(server, base, "/api/project/reocr",
                               {"name": project.name, "ocr_provider": "tesseract"})
    assert status == 400


def test_rerun_keeps_semantic_notes_instead_of_calling_the_model(
    workspace, monkeypatch
) -> None:
    from mediagist import verify as verify_mod
    from tests.test_enrich import FakeProvider, _cfg

    server, base, project, _ = workspace
    knowledge.build(project, provider=FakeProvider(), cfg=_cfg())
    status, payload, _ = _post(server, base, "/api/project/reocr",
                               {"name": project.name, "ocr_provider": "vision"})
    job = payload["job"]
    assert status == 200 and job["enrich"] is False and job["keep_semantic"] is True
    # Asking for it explicitly still rebuilds them.
    status, payload, _ = _post(server, base, "/api/project/reocr",
                               {"name": project.name, "ocr_provider": "vision", "enrich": True})
    assert payload["job"]["enrich"] is True and payload["job"]["keep_semantic"] is False

    manager = serve.JobManager(project.parent, Config())

    def fake_ocr(root, cfg, force=False):
        from mediagist import manifest
        from mediagist.fingerprint import file_hash

        evidence = manifest.load(root)
        slide = evidence.slides[0]
        ocr_dir = root / "ocr"
        ocr_dir.mkdir(parents=True, exist_ok=True)
        (ocr_dir / f"{slide.slide_id}.json").write_text(json.dumps({
            "source_hash": evidence.source.content_hash,
            "slide_id": slide.slide_id,
            "file": slide.file,
            "image_hash": file_hash(root / slide.file),
            "text": "updated OCR text",
        }), encoding="utf-8")
        (ocr_dir / "index.json").write_text(json.dumps({
            "source_hash": evidence.source.content_hash,
            "slides": {slide.slide_id: f"ocr/{slide.slide_id}.json"},
        }), encoding="utf-8")

    monkeypatch.setattr(ocr_mod, "ocr_project", fake_ocr)
    monkeypatch.setattr(manager, "_finish", lambda *args: pytest.fail("notes must not be rebuilt"))
    before = (project / "knowledge/knowledge.json").read_bytes()
    job = {"kind": "reocr", "project": str(project), "name": project.name,
           "ocr_provider": "vision", "force": True, "enrich": False, "keep_semantic": True}
    manager._run(job)
    assert (project / "knowledge/knowledge.json").read_bytes() == before
    assert "out of date" in job["warnings"][0]
    assert not verify_mod.verify(project).ok
    assert verify_mod.verify(project, allow_stale_knowledge=True).ok

    # Corrupt knowledge.json must still fail even when allow_stale_knowledge=True.
    (project / "knowledge/knowledge.json").write_text("{corrupt", encoding="utf-8")
    assert not verify_mod.verify(project, allow_stale_knowledge=True).ok


def test_retranscribe_job_keeps_project_chunking_and_switches_engine(
    evidence_project: Path, monkeypatch
) -> None:
    payload = json.loads((evidence_project / "manifest.json").read_text(encoding="utf-8"))
    payload["config"]["audio"]["chunk_minutes"] = 3.0
    (evidence_project / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    seen: dict = {}

    def fake_transcribe(project_dir, cfg, **kwargs):
        seen.update(provider=cfg.transcribe.provider, language=cfg.transcribe.language,
                    chunk=cfg.audio.chunk_minutes)

    monkeypatch.setattr(transcribe_mod, "transcribe_project", fake_transcribe)
    finished: list[Path] = []
    manager = serve.JobManager(evidence_project.parent, Config())
    monkeypatch.setattr(manager, "_finish", lambda project_dir, cfg, provider: finished.append(project_dir))
    monkeypatch.setattr(serve.verify_mod, "verify", lambda root: type("R", (), {"ok": True, "warnings": [], "errors": []})())
    manager._run({
        "kind": "retranscribe", "project": str(evidence_project), "name": evidence_project.name,
        "asr_provider": "whisper", "asr_language": "en",
    })
    assert seen == {"provider": "whisper", "language": "en", "chunk": 3.0}
    assert finished == [evidence_project.resolve()]

    ocr_seen: dict = {}
    monkeypatch.setattr(ocr_mod, "ocr_project", lambda root, cfg, force=False: ocr_seen.update(provider=cfg.ocr.provider, force=force))
    manager._run({
        "kind": "reocr", "project": str(evidence_project), "name": evidence_project.name,
        "ocr_provider": "paddleocr", "force": True,
    })
    assert ocr_seen == {"provider": "paddleocr", "force": True}


def test_edits_rebuild_skeleton_notes_but_never_call_the_model_again(workspace) -> None:
    server, _, project, ran = workspace
    knowledge.build(project)
    assert serve._auto_refresh(server, project) is None  # notes are current
    _transcript(project, ["改过的原文"])
    job = serve._auto_refresh(server, project)
    assert job is not None and job["auto"] is True and job["enrich"] is False
    # A running rebuild still allows one follow-up rebuild to be queued,
    # while an already-queued rebuild coalesces further edits.
    with server.jobs.lock:
        for item in server.jobs.jobs.values():
            item["status"] = "done"
        server.jobs.jobs["running_rebuild"] = {
            "id": "running_rebuild", "kind": "rebuild",
            "project": str(project), "status": "running",
        }
    follow_up = serve._auto_refresh(server, project)
    assert follow_up is not None and follow_up["id"] != "running_rebuild"
    with server.jobs.lock:
        server.jobs.jobs["queued_rebuild"] = {
            "id": "queued_rebuild", "kind": "rebuild",
            "project": str(project), "status": "queued",
        }
    assert serve._auto_refresh(server, project) is None

    package = knowledge.load(project)
    package.mode = "enriched"
    (project / "knowledge/knowledge.json").write_text(package.model_dump_json(), encoding="utf-8")
    for item in server.jobs.jobs.values():
        item["status"] = "done"
    assert serve._auto_refresh(server, project) is None


def test_doctor_reports_required_and_recommended_tools(monkeypatch) -> None:
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    monkeypatch.setattr(asr_course2md, "status", lambda cfg: {
        "ready": False, "binary": None, "version": None, "error": "course2md not found"})
    monkeypatch.setattr(transcribe_mod, "whisper_backend", lambda: None)
    report = doctor.summary(doctor.checks(Config()))
    assert report["ready"] is False and report["required_missing"] == ["ffmpeg"]
    assert "asr_any" in report["recommended_missing"]
    ffmpeg = next(item for item in report["checks"] if item["id"] == "ffmpeg")
    assert "brew install ffmpeg" in ffmpeg["hint"]
    assert ffmpeg["detail"] == "missing: ffmpeg, ffprobe" and ffmpeg["detail_zh"] == "缺少：ffmpeg, ffprobe"
    # Every check carries Chinese text for the workspace; the CLI prints the English.
    for item in report["checks"]:
        assert {"label_zh", "detail_zh", "hint_zh"} <= item.keys()
        assert any("\u4e00" <= ch <= "\u9fff" for ch in item["label_zh"] + item["detail_zh"])

    monkeypatch.setattr(doctor.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(transcribe_mod, "whisper_backend", lambda: "faster-whisper")
    report = doctor.summary(doctor.checks(Config()))
    assert report["ready"] is True
    whisper = next(item for item in report["checks"] if item["id"] == "whisper")
    assert whisper["ok"] and "large-v3-turbo" in whisper["detail"]


def test_doctor_endpoint(workspace) -> None:
    server, base, _, _ = workspace
    status, payload, _ = _call(base, "/api/doctor", token=server.token)
    assert status == 200 and {item["id"] for item in payload["checks"]} >= {"ffmpeg", "whisper", "ocr"}


def test_job_warnings_known_to_the_workspace_match_the_server() -> None:
    import inspect
    import re

    from mediagist import pipeline

    page = (Path(serve.__file__).parent / "webapp.html").read_text(encoding="utf-8")
    table = page.split("const JOB_WARNINGS_ZH = {", 1)[1].split("};", 1)[0]
    keys = re.findall(r"^\s*'([^']+)':", table, re.M)
    sources = inspect.getsource(pipeline) + inspect.getsource(serve)
    flat = re.sub(r'"\s+"', "", sources)  # join implicitly concatenated literals
    assert len(keys) == 3
    for key in keys:
        assert key in flat, key


def test_doctor_points_python_314_users_to_python_313_for_ocr(monkeypatch) -> None:
    monkeypatch.setattr(doctor.sys, "version_info", (3, 14, 0))
    monkeypatch.setattr(doctor, "_module", lambda name: False)
    from mediagist import ocr_vision

    monkeypatch.setattr(ocr_vision, "vision_available", lambda: False)
    ocr = next(item for item in doctor.checks(Config()) if item["id"] == "ocr")
    assert not ocr["ok"] and "python3.13" in ocr["hint"] and "python3.13" in ocr["hint_zh"]


def test_ocr_frame_returns_download_prompt_and_retries_with_consent(workspace, monkeypatch) -> None:
    from mediagist import downloads

    server, base, project, _ = workspace
    seen: list[bool] = []

    def fake_ocr_frame(project_dir, cfg, **kwargs):
        seen.append(cfg.downloads.allow_model_downloads)
        if not cfg.downloads.allow_model_downloads:
            raise downloads.ModelDownloadRequired(
                "PaddleOCR", downloads.PADDLE_MODELS, "PaddleOCR's model hosts"
            )
        return {"slide_id": "slide_0001", "at_ms": 0, "lines": [], "engine": "paddleocr"}

    monkeypatch.setattr(ocr_mod, "ocr_frame", fake_ocr_frame)
    status, payload, _ = _post(server, base, "/api/ocr/frame", {
        "name": project.name, "at_ms": 0, "slide_id": "slide_0001", "provider": "paddleocr",
    })
    assert status == 409 and payload["code"] == "model_download_required"
    assert payload["download"]["size"] == "about 200 MB"

    status, payload, _ = _post(server, base, "/api/ocr/frame", {
        "name": project.name, "at_ms": 0, "slide_id": "slide_0001",
        "provider": "paddleocr", "allow_download": True,
    })
    assert status == 200 and payload["frame"]["engine"] == "paddleocr"
    assert seen == [False, True]
