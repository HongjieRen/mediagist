"""Environment checks shared by `mediagist doctor` and the workspace first-run guide.

Each check says what it found and, when something is missing, how to fix it.
Nothing here downloads, installs or loads a model.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from typing import Any

from . import asr_course2md, downloads
from . import transcribe as transcribe_mod
from .config import Config


def _check(
    check_id: str, label: str, ok: bool, detail: str, *, hint: str = "", level: str = "required"
) -> dict[str, Any]:
    """``level``: required (processing fails without it), recommended, or optional."""
    return {"id": check_id, "label": label, "ok": ok, "detail": detail, "hint": hint, "level": level}


def _module(name: str) -> bool:
    if name in sys.modules:
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def checks(cfg: Config) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    missing = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
    results.append(_check(
        "ffmpeg", "ffmpeg / ffprobe", not missing,
        "found" if not missing else f"missing: {', '.join(missing)}",
        hint="macOS: brew install ffmpeg · Linux: apt install ffmpeg · Windows: winget install ffmpeg",
    ))

    c2m = asr_course2md.status(cfg)
    zh_hint = (
        "brew install mizorewww/tap/course2md, then `course2md models prepare`"
        if sys.platform == "darwin"
        else "optional on Linux/Windows: course2md also needs llama-server there; "
        "Whisper turbo is the supported Chinese path"
    )
    results.append(_check(
        "course2md", "course2md (Qwen3-ASR, Chinese)", bool(c2m["ready"]),
        f"{c2m['version']} at {c2m['binary']}" if c2m["ready"] else str(c2m["error"]),
        hint="" if c2m["ready"] else zh_hint,
        level="recommended" if sys.platform == "darwin" else "optional",
    ))

    backend = transcribe_mod.whisper_backend()
    if backend is None:
        whisper_detail, whisper_hint = "not installed", "python -m pip install 'mediagist[asr]'"
    else:
        name = (
            cfg.transcribe.model if backend == "mlx-whisper"
            else transcribe_mod.faster_whisper_model_name(cfg.transcribe.model)
        )
        if downloads.whisper_cached(backend, name):
            whisper_detail, whisper_hint = f"{backend}, {name} downloaded", ""
        else:
            size = downloads.KNOWN_SIZES.get(name, "size unknown")
            whisper_detail = f"{backend}; {name} not downloaded yet ({size})"
            whisper_hint = (
                f"downloaded from {downloads.hf_source()} on first use, after you agree"
            )
    results.append(_check(
        "whisper", "Whisper turbo (other languages; Chinese fallback)", backend is not None,
        whisper_detail, hint=whisper_hint, level="recommended",
    ))
    results.append(_check(
        "asr_any", "At least one speech engine", backend is not None or bool(c2m["ready"]),
        "ready" if backend is not None or c2m["ready"] else "none installed",
        hint="install Whisper or course2md; without either, use subtitle files or no transcript",
        level="recommended",
    ))

    vision = False
    if sys.platform == "darwin":
        from . import ocr_vision

        vision = bool(ocr_vision.vision_available())
    paddle = _module("paddleocr")
    engines = [name for name, ok in (("Apple Vision", vision), ("PaddleOCR", paddle)) if ok]
    results.append(_check(
        "ocr", "Slide text (OCR)", bool(engines),
        ", ".join(engines) if engines else "no OCR engine",
        hint="" if engines else "python -m pip install 'mediagist[ocr]'",
        level="recommended",
    ))

    backend_name = cfg.enrich.backend.strip().lower()
    enrich_ready = backend_name in {"local", "cloud"} and bool(cfg.enrich.model.strip())
    results.append(_check(
        "enrich", "Semantic notes (experimental)", enrich_ready,
        f"{backend_name}: {cfg.enrich.model}" if enrich_ready else "not configured",
        hint="" if enrich_ready else "optional; set it up on the workspace settings page",
        level="optional",
    ))
    return results


def summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    required_missing = [item["id"] for item in results if item["level"] == "required" and not item["ok"]]
    recommended_missing = [
        item["id"] for item in results if item["level"] == "recommended" and not item["ok"]
    ]
    return {
        "ready": not required_missing,
        "required_missing": required_missing,
        "recommended_missing": recommended_missing,
        "checks": results,
    }
