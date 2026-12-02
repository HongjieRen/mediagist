"""Local-only study workspace.

Binds to loopback, serves one small page and a JSON API.  Mutating requests need
a per-run token so another local web page cannot quietly rewrite a project.
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import secrets
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
from pathlib import Path
from queue import Queue
from typing import Any, BinaryIO

from . import __version__, asr_course2md, export, knowledge, library, manifest, math_render, ocr as ocr_mod
from . import pipeline, settings as settings_mod
from .downloads import ModelDownloadRequired
from . import reading as reading_mod
from . import revisions, transcribe as transcribe_mod, verify as verify_mod
from .config import Config
from .enrich import EnrichmentCancelled, check_cancelled, resolve_provider
from .importers import course2md as course2md_importer
from .timeutil import ms_to_hms

TOKEN_HEADER = "X-Mediagist-Token"
# Keys the job runner adds; everything else is the job's original request.
RUNTIME_KEYS = frozenset({
    "id", "status", "stage", "created_at", "started_at", "finished_at", "error",
    "error_code", "download", "traceback", "warnings", "summary", "cancel_requested",
    "retry_of",
})
MAX_BODY = 1_000_000


class JobManager:
    def __init__(self, root: Path, cfg: Config) -> None:
        self.root = root
        self.cfg = cfg
        self.path = root / ".mediagist" / "jobs.json"
        self.lock = threading.Lock()
        self.queue: Queue[dict] = Queue()
        self.jobs: dict[str, dict] = self._load()
        self._active: dict | None = None
        for job in self.jobs.values():
            if job.get("status") in {"queued", "running"}:
                job["status"] = "failed"
                job["error"] = "server stopped before the job finished"
                job["stage"] = "interrupted"
        self._save()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _load(self) -> dict[str, dict]:
        if not self.path.is_file():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
        return payload if isinstance(payload, dict) else {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # A unique name: two servers on one root must not rename each other's file.
        temporary = self.path.with_name(f"{self.path.stem}.{secrets.token_hex(4)}.tmp")
        temporary.write_text(
            json.dumps(self.jobs, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, self.path)

    def list(self) -> list[dict]:
        with self.lock:
            return sorted(
                self.jobs.values(), key=lambda item: item.get("created_at", ""), reverse=True
            )

    def submit(self, spec: dict) -> dict:
        job_id = f"job_{int(time.time() * 1000)}_{secrets.token_hex(3)}"
        job = {
            "id": job_id,
            "status": "queued",
            "stage": "queued",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "started_at": None,
            "finished_at": None,
            "error": None,
            **spec,
        }
        with self.lock:
            self.jobs[job_id] = job
            self._save()
        self.queue.put(job)
        return job

    def cancel(self, job_id: str) -> bool:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None or job["status"] not in {"queued", "running"}:
                return False
            job["cancel_requested"] = True
            self._save()
            return True

    def has_active(self, project_dir: Path) -> bool:
        key = str(project_dir)
        with self.lock:
            return any(
                job.get("project") == key and job.get("status") in {"queued", "running"}
                for job in self.jobs.values()
            )

    def has_queued_rebuild(self, project_dir: Path) -> bool:
        target = project_dir.resolve()
        with self.lock:
            for job in self.jobs.values():
                if job.get("kind") != "rebuild" or job.get("status") != "queued":
                    continue
                raw = job.get("project")
                if not raw:
                    continue
                if Path(str(raw)).resolve() == target:
                    return True
            return False

    def retry(self, job_id: str, *, allow_download: bool = False) -> dict:
        """Submit a finished-but-unsuccessful job again with the same request."""
        with self.lock:
            old = self.jobs.get(job_id)
            if old is None:
                raise ValueError(f"unknown job: {job_id}")
            if old["status"] not in {"failed", "cancelled"}:
                raise ValueError("only failed or cancelled jobs can be retried")
            spec = {key: value for key, value in old.items() if key not in RUNTIME_KEYS}
        spec["retry_of"] = job_id
        if allow_download:
            spec["allow_download"] = True
        return self.submit(spec)

    def _update(self, job: dict, **changes: Any) -> None:
        with self.lock:
            job.update(changes)
            self._save()

    def _worker(self) -> None:
        while True:
            job = self.queue.get()
            if job.get("cancel_requested"):
                self._update(job, status="cancelled", stage="cancelled", finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
                continue
            self._update(
                job,
                status="running",
                stage="starting",
                started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
            )
            self._active = job
            try:
                self._run(job)
                if job.get("cancel_requested"):
                    self._update(job, status="cancelled", stage="cancelled", finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
                else:
                    self._update(
                        job,
                        status="done",
                        stage="done",
                        finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    )
            except (
                EnrichmentCancelled,
                transcribe_mod.TranscriptCancelled,
                pipeline.PipelineCancelled,
            ):
                self._update(job, status="cancelled", stage="cancelled", finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
            except Exception as exc:  # the job boundary must report, not crash
                extra: dict[str, Any] = {}
                if isinstance(exc, ModelDownloadRequired):
                    extra = {"error_code": exc.code, "download": exc.as_dict()}
                self._update(
                    job,
                    status="failed",
                    error=str(exc),
                    stage=job.get("stage", "failed"),
                    finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    traceback=traceback.format_exc()[-2000:],
                    **extra,
                )
            finally:
                self._active = None

    def _run(self, job: dict) -> None:
        project_dir = Path(job["project"]).resolve()
        cfg = self.cfg.model_copy(deep=True)
        if job.get("allow_download"):
            cfg.downloads.allow_model_downloads = True
        if job.get("enrich_input_mode"):
            cfg.enrich.input_mode = job["enrich_input_mode"]
        provider = None
        if job.get("enrich"):
            provider = resolve_provider(cfg, cancelled=lambda: bool(job.get("cancel_requested")))
        if job["kind"] == "import":
            subtitles_raw = job.get("subtitles")
            if subtitles_raw:
                asr = pipeline.ASR_NONE
            elif job.get("transcribe"):
                asr = str(job.get("asr_provider") or cfg.transcribe.provider)
            else:
                asr = pipeline.ASR_NONE
            options = pipeline.PipelineOptions(
                asr=asr,
                language=str(job["asr_language"]) if job.get("asr_language") else None,
                subtitles=Path(str(subtitles_raw)) if subtitles_raw else None,
                rolling_vtt=bool(job.get("rolling_vtt")),
                ocr=bool(job.get("ocr")),
                ocr_provider=str(job["ocr_provider"]) if job.get("ocr_provider") else None,
                profile=str(job["profile"]) if job.get("profile") else None,
                force=bool(job.get("force")),
            )
            result = pipeline.run_pipeline(
                Path(job["video"]).expanduser(),
                project_dir,
                cfg,
                options,
                enrich_provider=provider,
                progress=lambda message: self._update(job, stage=message),
                cancelled=lambda: bool(job.get("cancel_requested")),
            )
            self._update(job, stage="done", warnings=result.warnings)
            return
        elif job["kind"] == "import_course2md":
            note_dir = Path(job["note_dir"]).expanduser()
            video = Path(job["video"]).expanduser()
            receipt_raw = job.get("receipt")
            receipt = Path(str(receipt_raw)).expanduser() if receipt_raw else None
            if job.get("profile"):
                cfg.apply_profile(str(job["profile"]))
            self._update(job, stage="importing course2md")
            course2md_importer.import_course2md(
                note_dir, video, project_dir, cfg, receipt=receipt
            )
            if job.get("cancel_requested"):
                return
            if job.get("ocr"):
                if job.get("ocr_provider"):
                    cfg.ocr.provider = str(job["ocr_provider"])
                self._update(job, stage="reading slides")
                ocr_mod.ocr_project(project_dir, cfg)
            check_cancelled(lambda: bool(job.get("cancel_requested")))
            self._finish(project_dir, cfg, provider)
        elif job["kind"] == "retranscribe":
            pipeline.inherit_project_config(cfg, project_dir, ("audio", "ocr"))
            if job.get("asr_provider"):
                cfg.transcribe.provider = str(job["asr_provider"])
            if job.get("asr_language"):
                cfg.transcribe.language = str(job["asr_language"])
            subtitles_raw = job.get("subtitles")
            if subtitles_raw:
                self._update(job, stage="importing subtitles")
                pipeline.import_subtitles(
                    project_dir, Path(str(subtitles_raw)),
                    rolling_vtt=bool(job.get("rolling_vtt")),
                )
            else:
                self._update(job, stage="transcribing audio")
                transcribe_mod.transcribe_project(
                    project_dir,
                    cfg,
                    cancelled=lambda: bool(job.get("cancel_requested")),
                    progress=lambda message: self._update(job, stage=message),
                )
            check_cancelled(lambda: bool(job.get("cancel_requested")))
            self._finish_rerun(job, project_dir, cfg, provider)
        elif job["kind"] == "reocr":
            pipeline.inherit_project_config(cfg, project_dir, ("ocr",))
            if job.get("ocr_provider"):
                cfg.ocr.provider = str(job["ocr_provider"])
            self._update(job, stage="reading slides")
            ocr_mod.ocr_project(project_dir, cfg, force=bool(job.get("force")))
            check_cancelled(lambda: bool(job.get("cancel_requested")))
            self._finish_rerun(job, project_dir, cfg, provider)
        elif job["kind"] == "reading_hd_ocr":
            cfg = self.cfg.model_copy(deep=True)
            if job.get("ocr_provider"):
                cfg.ocr.provider = str(job["ocr_provider"])
            self._update(job, stage="reading HD frames")
            hd_result = ocr_mod.ocr_reading_hd(
                project_dir,
                cfg,
                scope=str(job.get("scope") or "primary"),
                force=bool(job.get("force")),
                progress=lambda message: self._update(job, stage=message),
                cancelled=lambda: bool(job.get("cancel_requested")),
            )
            rejected_count = len(hd_result.get("rejected") or [])
            summary = (
                f"[{hd_result.get('scope', 'primary')}] "
                f"已处理 {hd_result['processed']}/{hd_result['total']}"
                f"（缓存 {hd_result['cached']}，跳过不一致 {rejected_count}）"
            )
            self._update(job, summary=summary)
            check_cancelled(lambda: bool(job.get("cancel_requested")))
            self._update(job, stage="refreshing suggestions")
            try:
                from . import suggest as suggest_mod

                suggest_mod.refresh(project_dir)
            except Exception:
                pass
        else:
            self._finish(project_dir, cfg, provider)
        self._update(job, stage="verifying")
        report = (
            verify_mod.verify(project_dir, allow_stale_knowledge=True)
            if job.get("keep_semantic")
            else verify_mod.verify(project_dir)
        )
        if not report.ok:
            raise RuntimeError("verification failed: " + "; ".join(report.errors[:5]))
        self._update(job, stage="done", warnings=[*job.get("warnings", []), *report.warnings])

    def _finish(self, project_dir: Path, cfg: Config, provider) -> None:
        def cancelled() -> bool:
            return bool(self._active and self._active.get("cancel_requested"))

        check_cancelled(cancelled)
        self._update_current(stage="organizing knowledge")
        knowledge.build(project_dir, provider=provider, cfg=cfg, cancelled=cancelled)
        check_cancelled(cancelled)
        self._update_current(stage="writing exports")
        export.export_all(project_dir)

    def _finish_rerun(self, job: dict, project_dir: Path, cfg: Config, provider) -> None:
        if not job.get("keep_semantic"):
            self._finish(project_dir, cfg, provider)
            return
        self._update(job, stage="writing exports")
        pipeline.refresh_reading(project_dir)
        self._update(job, warnings=[
            "semantic notes were kept and are now out of date; "
            "rebuild them when you want the model called again"
        ])

    def _update_current(self, **changes: Any) -> None:
        # Called from the worker thread; the active job is tracked by _worker.
        current = getattr(self, "_active", None)
        if current is not None:
            self._update(current, **changes)


def _rerun_notes(project_dir: Path, requested: Any) -> dict[str, bool]:
    """How a re-run of ASR/OCR treats the notes.

    Evidence-only notes are rebuilt.  Semantic notes are kept and only the
    reading view is refreshed: rebuilding them would call the model (and
    upload the material) again, which needs an explicit request.
    """
    if requested is not None:
        return {"enrich": bool(requested), "keep_semantic": False}
    enriched = _current_mode_enriched(project_dir, None)
    return {"enrich": False, "keep_semantic": enriched}


def _current_mode_enriched(project_dir: Path, requested: Any) -> bool:
    """Keep the project's current notes mode unless the request names one."""
    if requested is not None:
        return bool(requested)
    return (
        (project_dir / "knowledge/knowledge.json").is_file()
        and knowledge.load(project_dir).mode == "enriched"
    )


def _whisper_model_cached(cfg: Config) -> bool | None:
    from . import downloads

    backend = transcribe_mod.whisper_backend()
    if backend is None:
        return None
    name = (
        cfg.transcribe.model if backend == "mlx-whisper"
        else transcribe_mod.faster_whisper_model_name(cfg.transcribe.model)
    )
    return downloads.whisper_cached(backend, name)


def _validate_input_mode(value: Any) -> str | None:
    if value is None or value == "":
        return None
    normalized = str(value).strip().lower()
    if normalized not in {"text", "multimodal"}:
        raise ValueError(f"invalid enrich_input_mode {value!r}; expected text or multimodal")
    return normalized


def _safe_project(root: Path, name: str) -> Path:
    candidate = (root / name).resolve()
    if not candidate.is_dir() or root.resolve() not in candidate.parents:
        raise ValueError(f"unknown project: {name}")
    if not (candidate / "run.json").is_file():
        raise ValueError(f"not a mediagist project: {name}")
    return candidate


def _safe_child(base: Path, relative: str) -> Path:
    candidate = (base / relative).resolve()
    if candidate != base and base not in candidate.parents:
        raise ValueError("path escapes the project")
    return candidate


def _unique_project_dir(root: Path, stem: str) -> tuple[str, Path]:
    name = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", stem)[:60] or "project"
    suffix = 1
    base = name
    while (root / name).exists():
        suffix += 1
        name = f"{base}_{suffix}"
    return name, root / name


class Server(ThreadingHTTPServer):
    def __init__(
        self,
        address,
        handler,
        root: Path,
        cfg: Config,
        *,
        course2md_root: Path | None = None,
        config_file: Path | None = None,
    ) -> None:
        super().__init__(address, handler)
        self.root = root
        self.cfg = cfg
        self.config_file = config_file
        self._course2md_flag = course2md_root
        self.course2md_root = self._course2md_root(cfg)
        self.token = secrets.token_urlsafe(18)
        self.jobs = JobManager(root, cfg)
        webapp_text = (
            (Path(__file__).parent / "webapp.html")
            .read_text(encoding="utf-8")
            .replace("/*MATH_CSS*/", math_render.MATH_CSS)
            .replace("/*MATH_JS*/", math_render.MATH_JS)
        )
        self.webapp = webapp_text.encode("utf-8")
        self._locks_guard = threading.Lock()
        self._project_locks: dict[str, threading.Lock] = {}

    def _course2md_root(self, cfg: Config) -> Path | None:
        configured = self._course2md_flag or (
            Path(cfg.course2md.library_root).expanduser()
            if cfg.course2md.library_root.strip()
            else None
        )
        return configured.resolve() if configured else None

    def reload_config(self) -> None:
        """Pick up saved settings; queued jobs copy the config when they start."""
        cfg = Config.load(self.config_file)
        settings_mod.apply_download_source(cfg)
        self.cfg = cfg
        self.jobs.cfg = cfg
        self.course2md_root = self._course2md_root(cfg)

    def project_lock(self, project_dir: Path) -> threading.Lock:
        """One serial lock per project for suggestion/revision writes."""
        key = str(project_dir.resolve())
        with self._locks_guard:
            return self._project_locks.setdefault(key, threading.Lock())


def _rebuild_reading_after_revision(
    project_dir: Path, payload: dict
) -> tuple[dict | None, str | None]:
    """Refresh an existing reading view after a revision was saved or removed.

    The revision is already durable at this point, so a rebuild failure must
    not turn the request into an error (the client would report a saved edit
    as failed and a retry would hit the expected-base check).  The failure is
    returned alongside instead; the reading view then reports itself stale.
    """
    if not payload.get("rebuild_reading"):
        return None, None
    if not (project_dir / reading_mod.READING_FILE).is_file():
        return None, None
    try:
        return reading_mod.build(project_dir).model_dump(mode="json"), None
    except Exception as exc:  # report, the revision itself succeeded
        return None, str(exc) or type(exc).__name__


def _auto_refresh(server: "Server", project_dir: Path) -> dict | None:
    """After an edit, rebuild evidence-only notes in the background.

    Semantic (enriched) notes are not rebuilt automatically: that would
    call the model again.  They are marked stale and rebuilt on request.
    """
    try:
        if not (project_dir / "knowledge/knowledge.json").is_file():
            return None
        package = knowledge.load(project_dir)
        if package.mode != "skeleton" or server.jobs.has_queued_rebuild(project_dir):
            return None
        try:
            knowledge.validate_current(
                project_dir, package, manifest.load(project_dir),
                knowledge.load_transcript(project_dir),
            )
            return None
        except knowledge.KnowledgeError:
            pass
        return server.jobs.submit({
            "kind": "rebuild", "project": str(project_dir), "name": project_dir.name,
            "enrich": False, "auto": True,
        })
    except Exception:  # the edit itself succeeded; never fail the request here
        return None


class Handler(BaseHTTPRequestHandler):
    server: Server

    def log_message(self, fmt: str, *args) -> None:  # quieter default logging
        return

    # ---------- helpers ----------
    def _json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status)

    def _authorized(self) -> bool:
        supplied = self.headers.get(TOKEN_HEADER)
        if not supplied:
            query = urllib.parse.parse_qs(
                urllib.parse.urlparse(self.path).query
            )
            supplied = query.get("token", [None])[0]
        if supplied != self.server.token:
            self._error(HTTPStatus.FORBIDDEN, "missing or invalid token")
            return False
        origin = self.headers.get("Origin")
        if origin:
            allowed = {
                f"http://127.0.0.1:{self.server.server_port}",
                f"http://localhost:{self.server.server_port}",
            }
            if origin not in allowed:
                self._error(HTTPStatus.FORBIDDEN, "origin not allowed")
                return False
        return True

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            raise ValueError("invalid request size")
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("request body must be an object")
        return payload

    def _project(self, name: str) -> Path:
        return _safe_project(self.server.root, name)

    def _project_summary(self, name: str) -> dict:
        root = self._project(name)
        evidence = manifest.load(root)
        package = None
        package_path = root / "knowledge" / "knowledge.json"
        if package_path.is_file():
            package = knowledge.load(root)
        store = revisions.load(root, evidence.source.content_hash)
        transcript = knowledge.load_transcript(root)
        items = revisions.statuses(store, transcript, package)
        meta_entry = library.load_meta(self.server.root).get(name) or {}
        return {
            "name": name,
            "pinned": bool(meta_entry.get("pinned", False)),
            "tags": list(meta_entry.get("tags") or []),
            "duration_ms": evidence.duration_ms,
            "duration": ms_to_hms(evidence.duration_ms),
            "slides": len(evidence.slides),
            "segments": len(transcript.segments) if transcript else 0,
            "mode": package.mode if package else None,
            "chapters": len(package.chapters) if package else 0,
            "units": len(package.units) if package else 0,
            "revisions": [item.model_dump() for item in items],
            "quality": [issue.model_dump() for issue in evidence.quality]
            + ([issue.model_dump() for issue in package.quality] if package else []),
            "video": evidence.source.path,
            "updated_at": package.generated_at if package else evidence.generated_at,
        }

    # ---------- routing ----------
    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)
        try:
            if path in {"/", "/index.html"}:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(self.server.webapp)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(self.server.webapp)
                return
            if path == "/api/health":
                self._json({"ok": True, "version": __version__})
                return
            if not self._authorized():
                return
            if path == "/api/capabilities":
                from . import ocr_vision

                c2m_status = asr_course2md.status(self.server.cfg)
                paddle_ok = importlib.util.find_spec("paddleocr") is not None
                vision_ok = ocr_vision.vision_available()
                default_ocr = "paddleocr" if paddle_ok else ("vision" if vision_ok else "paddleocr")
                self._json(
                    {
                        "course2md_root": (
                            str(self.server.course2md_root)
                            if self.server.course2md_root
                            else None
                        ),
                        "asr": {
                            "mlx_whisper": transcribe_mod._has_mlx_whisper(),
                            "faster_whisper": transcribe_mod._has_faster_whisper(),
                            "whisper_backend": transcribe_mod.whisper_backend(),
                            "course2md_ready": c2m_status["ready"],
                            "course2md_version": c2m_status["version"],
                            "course2md_error": c2m_status["error"],
                            "whisper_model_cached": _whisper_model_cached(self.server.cfg),
                        },
                        "ocr": {
                            "vision_available": vision_ok,
                            "paddleocr_available": paddle_ok,
                            "default_provider": default_ocr,
                        },
                        "profiles": ["slides", "talk"],
                        "default_profile": self.server.cfg.profile,
                        "platform": sys.platform,
                        "ocr_ignore_lines": sorted(self.server.cfg.ocr.ignored_lines()),
                    }
                )
                return
            if path == "/api/course2md/notes":
                if self.server.course2md_root is None:
                    self._json({"configured": False, "notes": []})
                    return
                notes = course2md_importer.list_notes(self.server.course2md_root)
                self._json(
                    {
                        "configured": True,
                        "root": str(self.server.course2md_root),
                        "notes": notes,
                    }
                )
                return
            if path == "/api/projects":
                names = [
                    item.name
                    for item in self.server.root.iterdir()
                    if item.is_dir() and (item / "run.json").is_file()
                ]
                meta = library.load_meta(self.server.root)
                rows = library.sort_projects(
                    [self._project_summary(name) for name in names], meta
                )
                self._json({"projects": rows, "all_tags": library.all_tags(meta)})
                return
            if path == "/api/library/search":
                q = query.get("q", [""])[0]
                tag = query.get("tag", [""])[0] or None
                hits = library.search_library(self.server.root, q, tag=tag)
                self._json({"hits": hits})
                return
            if path == "/api/project":
                self._json(self._project_summary(query.get("name", [""])[0]))
                return
            if path == "/api/knowledge":
                project_dir = self._project(query.get("name", [""])[0])
                evidence = manifest.load(project_dir)
                package = None
                if (project_dir / "knowledge/knowledge.json").is_file():
                    package = knowledge.load(project_dir)
                package_units = package.units if package else []
                package_chapters = package.chapters if package else []
                package_hash = package.source_hash if package else ""
                stale_reason = None
                if package is not None:
                    try:
                        knowledge.validate_current(project_dir, package, evidence, knowledge.load_transcript(project_dir))
                    except knowledge.KnowledgeError as exc:
                        stale_reason = str(exc)
                self._json(
                    {
                        "stale": stale_reason is not None,
                        "stale_reason": stale_reason,
                        "package": package.model_dump(mode="json") if package else None,
                        "manifest": evidence.model_dump(mode="json"),
                        "ocr": export._ocr_texts(project_dir),
                        "keys": {
                            "units": {
                                unit.id: revisions.unit_identity(package_hash, unit)
                                for unit in package_units
                            },
                            "chapters": {
                                chapter.id: revisions.chapter_identity(
                                    package_hash, chapter
                                )
                                for chapter in package_chapters
                            },
                        },
                    }
                )
                return
            if path == "/api/transcript":
                project_dir = self._project(query.get("name", [""])[0])
                transcript = knowledge.load_transcript(project_dir)
                if transcript is None:
                    self._json({"segments": [], "source_label": reading_mod.source_label(None)})
                    return
                store = revisions.load(project_dir, transcript.source_hash)
                effective, issues = revisions.apply_transcript(transcript, store)
                self._json(
                    {
                        "segments": [
                            segment.model_dump(mode="json")
                            for segment in effective.segments
                        ],
                        "keys": {
                            segment.id: revisions.transcript_key(
                                transcript.source_hash,
                                segment.start_ms,
                                segment.end_ms,
                            )
                            for segment in transcript.segments
                        },
                        "issues": [issue.model_dump() for issue in issues],
                        "source_label": reading_mod.source_label(transcript),
                    }
                )
                return
            if path == "/api/reading":
                project_dir = self._project(query.get("name", [""])[0])
                try:
                    document = reading_mod.load_current(project_dir)
                except reading_mod.ReadingError as exc:
                    self._json({"reading": None, "stale_reason": str(exc)})
                    return
                self._json(
                    {"reading": document.model_dump(mode="json"), "stale_reason": None}
                )
                return
            if path == "/api/suggestions":
                project_dir = self._project(query.get("name", [""])[0])
                try:
                    from . import suggest as suggest_mod

                    items = suggest_mod.list_current(project_dir)
                    self._json(
                        {"suggestions": [item.model_dump(mode="json") for item in items]}
                    )
                except Exception as exc:  # missing dependency or broken evidence
                    self._json({"suggestions": [], "error": str(exc)})
                return
            if path == "/api/jobs":
                self._json({"jobs": self.server.jobs.list()})
                return
            if path == "/api/settings":
                self._json(settings_mod.read(self.server.cfg, self.server.config_file))
                return
            if path == "/api/doctor":
                from . import doctor as doctor_mod

                self._json(doctor_mod.summary(doctor_mod.checks(self.server.cfg)))
                return
            if path == "/media/video":
                self._serve_video(self._project(query.get("name", [""])[0]))
                return
            if path == "/media/slide":
                project_dir = self._project(query.get("name", [""])[0])
                target = _safe_child(project_dir, query.get("file", [""])[0])
                self._serve_file(target)
                return
            self._error(HTTPStatus.NOT_FOUND, "not found")
        except Exception as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))

    def do_POST(self) -> None:  # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        if not self._authorized():
            return
        try:
            payload = self._body()
            if path == "/api/import":
                video = Path(str(payload.get("video", ""))).expanduser()
                if not video.is_file():
                    self._error(HTTPStatus.BAD_REQUEST, f"video not found: {video}")
                    return
                subtitles_raw = str(payload.get("subtitles") or "").strip()
                rolling_vtt = bool(payload.get("rolling_vtt"))
                if subtitles_raw:
                    subtitle_path = Path(subtitles_raw).expanduser()
                    if not subtitle_path.is_file():
                        self._error(HTTPStatus.BAD_REQUEST, f"subtitle file not found: {subtitle_path}")
                        return
                elif rolling_vtt:
                    self._error(HTTPStatus.BAD_REQUEST, "rolling_vtt requires a subtitles path")
                    return
                name, project_dir = _unique_project_dir(self.server.root, video.stem)
                job = self.server.jobs.submit(
                    {
                        "kind": "import",
                        "project": str(project_dir),
                        "name": name,
                        "video": str(video),
                        "profile": payload.get("profile") or None,
                        "transcribe": bool(payload.get("transcribe")) and not subtitles_raw,
                        "asr_provider": payload.get("asr_provider") or None,
                        "asr_language": payload.get("asr_language") or None,
                        "subtitles": subtitles_raw or None,
                        "rolling_vtt": rolling_vtt,
                        "ocr": bool(payload.get("ocr")),
                        "ocr_provider": payload.get("ocr_provider") or None,
                        "enrich": bool(payload.get("enrich")),
                        "enrich_input_mode": _validate_input_mode(payload.get("enrich_input_mode")),
                        "force": bool(payload.get("force")),
                    }
                )
                self._json({"job": job})
                return
            if path == "/api/import/course2md":
                note_dir = Path(str(payload.get("note_dir", ""))).expanduser()
                video = Path(str(payload.get("video", ""))).expanduser()
                if not note_dir.is_dir() or not (note_dir / "timeline.jsonl").is_file():
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        f"course2md note directory not found or missing timeline.jsonl: {note_dir}",
                    )
                    return
                if not video.is_file():
                    self._error(HTTPStatus.BAD_REQUEST, f"video not found: {video}")
                    return
                receipt_raw = str(payload.get("receipt") or "").strip()
                if receipt_raw and not Path(receipt_raw).expanduser().is_file():
                    self._error(HTTPStatus.BAD_REQUEST, f"receipt not found: {receipt_raw}")
                    return
                name, project_dir = _unique_project_dir(self.server.root, video.stem)
                job = self.server.jobs.submit(
                    {
                        "kind": "import_course2md",
                        "project": str(project_dir),
                        "name": name,
                        "note_dir": str(note_dir),
                        "video": str(video),
                        "receipt": receipt_raw or None,
                        "profile": payload.get("profile") or None,
                        "ocr": bool(payload.get("ocr")),
                        "ocr_provider": payload.get("ocr_provider") or None,
                        "enrich": bool(payload.get("enrich")),
                        "enrich_input_mode": _validate_input_mode(payload.get("enrich_input_mode")),
                        "force": bool(payload.get("force")),
                    }
                )
                self._json({"job": job})
                return
            if path == "/api/ocr/frame":
                project_dir = self._project(payload.get("name", ""))
                at_ms_raw = payload.get("at_ms")
                if at_ms_raw is None or isinstance(at_ms_raw, bool):
                    raise ValueError("at_ms is required")
                at_ms = int(at_ms_raw)
                slide_id = str(payload["slide_id"]) if payload.get("slide_id") else None
                cfg = self.server.cfg.model_copy(deep=True)
                if payload.get("allow_download") is True:
                    cfg.downloads.allow_model_downloads = True
                if payload.get("provider"):
                    cfg.ocr.provider = str(payload["provider"])
                rebuild_reading = bool(payload.get("rebuild_reading", True))
                with self.server.project_lock(project_dir):
                    try:
                        frame = ocr_mod.ocr_frame(
                            project_dir,
                            cfg,
                            at_ms=at_ms,
                            slide_id=slide_id,
                            force=bool(payload.get("force")),
                        )
                    except ocr_mod.HdFrameMismatch as exc:
                        self._json(
                            {"error": str(exc), "code": "hd_frame_mismatch"},
                            status=HTTPStatus.CONFLICT,
                        )
                        return
                    except ModelDownloadRequired as exc:
                        self._json(
                            {"error": str(exc), "code": exc.code, "download": exc.as_dict()},
                            status=HTTPStatus.CONFLICT,
                        )
                        return
                    document_payload: dict | None = None
                    suggestions_payload: list[dict] | None = None
                    if rebuild_reading:
                        document_payload = reading_mod.build(project_dir).model_dump(mode="json")
                        try:
                            from . import suggest as suggest_mod

                            items = suggest_mod.refresh(project_dir)
                            suggestions_payload = [
                                item.model_dump(mode="json") for item in items
                            ]
                        except Exception:
                            suggestions_payload = None
                self._json(
                    {
                        "frame": frame,
                        "reading": document_payload,
                        "suggestions": suggestions_payload,
                    }
                )
                return
            if path == "/api/ocr/reading-hd":
                project_dir = self._project(payload.get("name", ""))
                job = self.server.jobs.submit(
                    {
                        "kind": "reading_hd_ocr",
                        "project": str(project_dir),
                        "name": project_dir.name,
                        "scope": str(payload.get("scope") or "primary"),
                        "ocr_provider": payload.get("provider") or None,
                        "force": bool(payload.get("force")),
                    }
                )
                self._json({"job": job})
                return
            if path == "/api/project/retranscribe":
                project_dir = self._project(payload.get("name", ""))
                asr_provider = str(payload.get("asr_provider") or "auto")
                if asr_provider not in settings_mod.ASR_PROVIDERS:
                    raise ValueError(f"unknown ASR engine: {asr_provider}")
                subtitles_raw = str(payload.get("subtitles") or "").strip()
                if subtitles_raw and not Path(subtitles_raw).expanduser().is_file():
                    raise ValueError(f"subtitle file not found: {subtitles_raw}")
                job = self.server.jobs.submit({
                    "kind": "retranscribe",
                    "project": str(project_dir),
                    "name": project_dir.name,
                    "asr_provider": asr_provider,
                    "asr_language": str(payload.get("asr_language") or "") or None,
                    "subtitles": subtitles_raw or None,
                    "rolling_vtt": bool(payload.get("rolling_vtt")),
                    **_rerun_notes(project_dir, payload.get("enrich")),
                })
                self._json({"job": job})
                return
            if path == "/api/project/reocr":
                project_dir = self._project(payload.get("name", ""))
                ocr_provider = str(payload.get("ocr_provider") or "auto")
                if ocr_provider not in settings_mod.OCR_PROVIDERS:
                    raise ValueError(f"unknown OCR engine: {ocr_provider}")
                job = self.server.jobs.submit({
                    "kind": "reocr",
                    "project": str(project_dir),
                    "name": project_dir.name,
                    "ocr_provider": ocr_provider,
                    "force": bool(payload.get("force", True)),
                    **_rerun_notes(project_dir, payload.get("enrich")),
                })
                self._json({"job": job})
                return
            if path == "/api/rebuild":
                project_dir = self._project(payload.get("name", ""))
                enriched = _current_mode_enriched(project_dir, payload.get("enrich"))
                job = self.server.jobs.submit(
                    {
                        "kind": "rebuild",
                        "project": str(project_dir),
                        "name": project_dir.name,
                        "enrich": bool(enriched),
                        "enrich_input_mode": _validate_input_mode(payload.get("enrich_input_mode")),
                    }
                )
                self._json({"job": job})
                return
            if path in {"/api/jobs/cancel"}:
                ok = self.server.jobs.cancel(str(payload.get("id", "")))
                self._json({"cancelled": ok})
                return
            if path == "/api/jobs/retry":
                job = self.server.jobs.retry(
                    str(payload.get("id", "")),
                    allow_download=payload.get("allow_download") is True,
                )
                self._json({"job": job})
                return
            if path == "/api/settings":
                values = payload.get("values")
                if values is not None:
                    if not isinstance(values, dict):
                        raise ValueError("values must be an object")
                    settings_mod.save(values, self.server.config_file)
                if payload.get("clear_api_key") is True:
                    settings_mod.save_api_key(None)
                elif isinstance(payload.get("api_key"), str) and payload["api_key"].strip():
                    settings_mod.save_api_key(payload["api_key"])
                self.server.reload_config()
                self._json(settings_mod.read(self.server.cfg, self.server.config_file))
                return
            if path == "/api/project/meta":
                project_dir = self._project(payload.get("name", ""))
                pinned = payload.get("pinned")
                tags = payload.get("tags")
                if tags is not None and not isinstance(tags, list):
                    raise ValueError("tags must be a list")
                updated = library.update_project_meta(
                    self.server.root,
                    project_dir.name,
                    pinned=bool(pinned) if pinned is not None else None,
                    tags=[str(t) for t in tags] if tags is not None else None,
                )
                self._json({
                    "name": project_dir.name,
                    "meta": updated[project_dir.name],
                    "all_tags": library.all_tags(updated),
                })
                return
            if path == "/api/revision":
                project_dir = self._project(payload.get("name", ""))
                with self.server.project_lock(project_dir):
                    revision = revisions.add_edit(
                        project_dir,
                        kind=payload.get("kind", ""),
                        key=payload.get("key", ""),
                        field=payload.get("field", ""),
                        value=payload.get("value", ""),
                        note=payload.get("note") or None,
                        expected_base=payload.get("expected_base") or None,
                    )
                    reading_doc, reading_error = _rebuild_reading_after_revision(
                        project_dir, payload
                    )
                self._json(
                    {
                        "revision": revision.model_dump(),
                        "reading": reading_doc,
                        "reading_error": reading_error,
                        "auto_rebuild_job": _auto_refresh(self.server, project_dir),
                    }
                )
                return
            if path == "/api/revision/delete":
                project_dir = self._project(payload.get("name", ""))
                with self.server.project_lock(project_dir):
                    ok = revisions.delete_edit(project_dir, str(payload.get("id", "")))
                    reading_doc, reading_error = _rebuild_reading_after_revision(
                        project_dir, payload
                    )
                self._json({
                    "deleted": ok, "reading": reading_doc, "reading_error": reading_error,
                    "auto_rebuild_job": _auto_refresh(self.server, project_dir),
                })
                return
            if path == "/api/revisions/replace-preview":
                project_dir = self._project(payload.get("name", ""))
                with self.server.project_lock(project_dir):
                    preview = revisions.preview_transcript_replace(
                        project_dir,
                        str(payload.get("find", "")),
                        str(payload.get("replace", "")),
                        case_sensitive=bool(payload.get("case_sensitive", True)),
                    )
                self._json(preview)
                return
            if path == "/api/revisions/replace":
                project_dir = self._project(payload.get("name", ""))
                with self.server.project_lock(project_dir):
                    res = revisions.apply_transcript_replace(
                        project_dir,
                        str(payload.get("find", "")),
                        str(payload.get("replace", "")),
                        case_sensitive=bool(payload.get("case_sensitive", True)),
                        note=payload.get("note") or None,
                    )
                    reading_doc, reading_error = _rebuild_reading_after_revision(
                        project_dir, payload
                    )
                self._json({
                    "result": res, "reading": reading_doc, "reading_error": reading_error,
                    "auto_rebuild_job": _auto_refresh(self.server, project_dir),
                })
                return
            if path == "/api/revisions/undo-batch":
                project_dir = self._project(payload.get("name", ""))
                with self.server.project_lock(project_dir):
                    removed = revisions.delete_batch(
                        project_dir, str(payload.get("batch_id", ""))
                    )
                    reading_doc, reading_error = _rebuild_reading_after_revision(
                        project_dir, payload
                    )
                self._json({
                    "removed": removed, "reading": reading_doc, "reading_error": reading_error,
                    "auto_rebuild_job": _auto_refresh(self.server, project_dir),
                })
                return
            if path == "/api/suggestions/refresh":
                from . import suggest as suggest_mod

                project_dir = self._project(payload.get("name", ""))
                with self.server.project_lock(project_dir):
                    items = suggest_mod.refresh(project_dir)
                self._json(
                    {"suggestions": [item.model_dump(mode="json") for item in items]}
                )
                return
            if path == "/api/suggestions/accept":
                from . import suggest as suggest_mod

                project_dir = self._project(payload.get("name", ""))
                ids = payload.get("ids") or []
                if not isinstance(ids, list):
                    raise ValueError("ids must be a list")
                with self.server.project_lock(project_dir):
                    revision = suggest_mod.accept(project_dir, [str(item) for item in ids])
                    remaining = suggest_mod.list_current(project_dir)
                self._json(
                    {
                        "revision": revision.model_dump(),
                        "suggestions": [item.model_dump(mode="json") for item in remaining],
                        "auto_rebuild_job": _auto_refresh(self.server, project_dir),
                    }
                )
                return
            if path == "/api/suggestions/reject":
                from . import suggest as suggest_mod

                project_dir = self._project(payload.get("name", ""))
                ids = payload.get("ids") or []
                if not isinstance(ids, list):
                    raise ValueError("ids must be a list")
                with self.server.project_lock(project_dir):
                    suggest_mod.reject(project_dir, [str(item) for item in ids])
                    remaining = suggest_mod.list_current(project_dir)
                self._json(
                    {"suggestions": [item.model_dump(mode="json") for item in remaining]}
                )
                return
            if path == "/api/export":
                project_dir = self._project(payload.get("name", ""))
                paths = export.export_all(project_dir)
                self._json({"paths": paths})
                return
            self._error(HTTPStatus.NOT_FOUND, "not found")
        except Exception as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))

    # ---------- files ----------
    def _serve_file(self, target: Path) -> None:
        if not target.is_file():
            self._error(HTTPStatus.NOT_FOUND, "file not found")
            return
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        size = target.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        with target.open("rb") as handle:
            self._stream(handle, size)

    def _serve_video(self, project_dir: Path) -> None:
        evidence = manifest.load(project_dir)
        target = Path(evidence.source.path)
        if not target.is_file():
            self._error(HTTPStatus.NOT_FOUND, "source video is missing")
            return
        size = target.stat().st_size
        content_type = mimetypes.guess_type(target.name)[0] or "video/mp4"
        start, end = 0, size - 1
        header = self.headers.get("Range")
        status = HTTPStatus.OK
        if header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
            valid = bool(match and (match[1] or match[2]) and size > 0)
            if valid and match:
                if match[1]:
                    start = int(match[1])
                    end = min(int(match[2]), size - 1) if match[2] else size - 1
                else:
                    suffix = int(match[2])
                    start = max(0, size - suffix)
                    valid = suffix > 0
                valid = valid and 0 <= start <= end < size
            if not valid:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = HTTPStatus.PARTIAL_CONTENT
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with target.open("rb") as handle:
            handle.seek(start)
            self._stream(handle, length)

    def _stream(self, handle: BinaryIO, length: int) -> bool:
        """Copy up to ``length`` bytes to the client; False if it went away.

        Browsers routinely drop a media connection mid-body (seeking, closing
        the tab).  The status line and headers are already sent, so there is
        no error response to give: just stop and close the connection.
        """
        remaining = length
        try:
            while remaining > 0:
                chunk = handle.read(min(1024 * 256, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
            return False
        return True


def run(
    root: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    config_file: Path | None = None,
    course2md_root: Path | None = None,
    open_browser: bool = True,
) -> None:
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("the workspace only binds to loopback addresses")
    root = root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    cfg = Config.load(config_file)
    settings_mod.apply_download_source(cfg)
    server = Server(
        (host, port), Handler, root, cfg,
        course2md_root=course2md_root, config_file=config_file,
    )
    url = f"http://{host}:{port}/?token={server.token}"
    print(f"mediagist workspace: {url}")
    print("keep this token private; the server stops when this process exits", flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
