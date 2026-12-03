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
    check_id: str, label: str, ok: bool, detail: str, *, hint: str = "", level: str = "required",
    zh: tuple[str, str, str] | None = None,
) -> dict[str, Any]:
    """``level``: required (processing fails without it), recommended, or optional.

    ``zh`` is (label, detail, hint) in Chinese for the workspace; the CLI prints English.
    """
    label_zh, detail_zh, hint_zh = zh or (label, detail, hint)
    return {
        "id": check_id, "label": label, "ok": ok, "detail": detail, "hint": hint, "level": level,
        "label_zh": label_zh, "detail_zh": detail_zh, "hint_zh": hint_zh,
    }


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
    ffmpeg_hint = "macOS: brew install ffmpeg · Linux: apt install ffmpeg · Windows: winget install ffmpeg"
    results.append(_check(
        "ffmpeg", "ffmpeg / ffprobe", not missing,
        "found" if not missing else f"missing: {', '.join(missing)}",
        hint=ffmpeg_hint,
        zh=("ffmpeg / ffprobe", "已找到" if not missing else f"缺少：{', '.join(missing)}",
            ffmpeg_hint.replace(": ", "：")),
    ))

    c2m = asr_course2md.status(cfg)
    if sys.platform == "darwin":
        c2m_hint = "optional manual engine (--asr course2md): brew install mizorewww/tap/course2md, then `course2md models prepare`"
        c2m_hint_zh = "可选的手动引擎（--asr course2md）：brew install mizorewww/tap/course2md，然后运行 `course2md models prepare`"
    else:
        c2m_hint = (
            "optional on Linux/Windows: course2md also needs llama-server there; "
            "Whisper turbo is the default speech engine"
        )
        c2m_hint_zh = "Linux/Windows 上可选：那里的 course2md 还需要 llama-server；默认使用 Whisper turbo"
    c2m_detail = f"{c2m['version']} at {c2m['binary']}" if c2m["ready"] else str(c2m["error"])
    results.append(_check(
        "course2md", "course2md (Qwen3-ASR, optional)", bool(c2m["ready"]),
        c2m_detail,
        hint="" if c2m["ready"] else c2m_hint,
        level="optional",
        zh=(
            "course2md（Qwen3-ASR，可选）",
            f"{c2m['version']}，位于 {c2m['binary']}" if c2m["ready"] else c2m_detail,
            "" if c2m["ready"] else c2m_hint_zh,
        ),
    ))

    backend = transcribe_mod.whisper_backend()
    install = "python -m pip install 'mediagist[asr]'"
    if backend is None:
        whisper_detail, whisper_hint = "not installed", install
        whisper_zh = ("未安装", install)
    else:
        name = (
            cfg.transcribe.model if backend == "mlx-whisper"
            else transcribe_mod.faster_whisper_model_name(cfg.transcribe.model)
        )
        if downloads.whisper_cached(backend, name):
            whisper_detail, whisper_hint = f"{backend}, {name} downloaded", ""
            whisper_zh = (f"{backend}，{name} 已下载", "")
        else:
            size = downloads.KNOWN_SIZES.get(name, "size unknown")
            whisper_detail = f"{backend}; {name} not downloaded yet ({size})"
            whisper_hint = (
                f"downloaded from {downloads.hf_source()} on first use, after you agree"
            )
            whisper_zh = (
                f"{backend}；{name} 还没下载（{size}）",
                f"第一次使用时经你同意后从 {downloads.hf_source()} 下载",
            )
    results.append(_check(
        "whisper", "Whisper turbo (default speech engine)", backend is not None,
        whisper_detail, hint=whisper_hint, level="recommended",
        zh=("Whisper turbo（默认语音识别引擎）", *whisper_zh),
    ))
    any_ready = backend is not None or bool(c2m["ready"])
    results.append(_check(
        "asr_any", "At least one speech engine", any_ready,
        "ready" if any_ready else "none installed",
        hint="install Whisper or course2md; without either, use subtitle files or no transcript",
        level="recommended",
        zh=(
            "至少一个语音识别引擎", "已就绪" if any_ready else "都没有安装",
            "安装 Whisper 或 course2md；都没有时，可以导入字幕文件或不生成文字",
        ),
    ))

    vision = False
    if sys.platform == "darwin":
        from . import ocr_vision

        vision = bool(ocr_vision.vision_available())
    paddle = _module("paddleocr")
    engines = [name for name, ok in (("Apple Vision", vision), ("PaddleOCR", paddle)) if ok]
    ocr_hint = "" if engines else "python -m pip install 'mediagist[ocr]'"
    ocr_hint_zh = ocr_hint
    if not engines and sys.version_info >= (3, 14):
        # PaddlePaddle publishes no 3.14 wheels yet, so the ocr extra is empty here.
        ocr_hint = (
            "PaddleOCR needs Python 3.13 or earlier: "
            "pipx install --python python3.13 'mediagist[asr,ocr]'"
        )
        ocr_hint_zh = (
            "PaddleOCR 需要 Python 3.13 或更早版本："
            "pipx install --python python3.13 'mediagist[asr,ocr]'"
        )
    ocr_detail = ", ".join(engines) if engines else "no OCR engine"
    ocr_detail_zh = "、".join(engines) if engines else "没有 OCR 引擎"
    if paddle and not downloads.paddle_models_cached():
        size = downloads.KNOWN_SIZES[downloads.PADDLE_MODELS]
        ocr_detail += f"; PaddleOCR models not downloaded yet ({size}, asked on first use)"
        ocr_detail_zh += f"；PaddleOCR 模型还没下载（{size}，第一次使用时会先问你）"
    results.append(_check(
        "ocr", "Slide text (OCR)", bool(engines), ocr_detail,
        hint=ocr_hint,
        level="recommended",
        zh=("画面文字（OCR）", ocr_detail_zh, ocr_hint_zh),
    ))

    backend_name = cfg.enrich.backend.strip().lower()
    enrich_ready = backend_name in {"local", "cloud"} and bool(cfg.enrich.model.strip())
    enrich_detail = f"{backend_name}: {cfg.enrich.model}" if enrich_ready else "not configured"
    results.append(_check(
        "enrich", "Semantic notes (experimental)", enrich_ready,
        enrich_detail,
        hint="" if enrich_ready else "optional; set it up on the workspace settings page",
        level="optional",
        zh=(
            "语义整理（实验功能）", enrich_detail if enrich_ready else "未配置",
            "" if enrich_ready else "可选；在工作台「设置」里配置",
        ),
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
