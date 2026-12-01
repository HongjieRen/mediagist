"""Ask before downloading speech and OCR models.

Whisper weights come from Hugging Face on first use (about 1.6 GB for the
default turbo model); course2md's Qwen3-ASR model is 1-2.4 GB; PaddleOCR's
pipeline models are about 200 MB.  None is fetched until the user agrees: the CLI asks (``--yes`` skips the question),
the workspace shows a "download and continue" button, and
``[downloads].allow_model_downloads = true`` allows it permanently.
"""

from __future__ import annotations

import os
from pathlib import Path

from .config import Config

PADDLE_MODELS = "PP-OCR pipeline"

# Sizes are shown to the user before they agree; unknown models say so.
KNOWN_SIZES = {
    "mlx-community/whisper-large-v3-turbo": "about 1.6 GB",
    "large-v3-turbo": "about 1.6 GB",
    "turbo": "about 1.6 GB",
    "qwen3-1.7b": "1-2.4 GB depending on platform",
    "qwen3-0.6b": "up to about 1 GB",
    PADDLE_MODELS: "about 200 MB",
}


class ModelDownloadRequired(RuntimeError):
    """A model is missing and the user has not agreed to download it yet."""

    code = "model_download_required"

    def __init__(self, engine: str, model: str, source: str) -> None:
        self.engine = engine
        self.model = model
        self.size = KNOWN_SIZES.get(model, "size unknown")
        self.source = source
        super().__init__(
            f"{engine} needs to download the model {model} ({self.size}) from {source}; "
            "confirm the download (CLI: answer yes or pass --yes; workspace: "
            "\"download and continue\"), or set [downloads].allow_model_downloads = true"
        )

    def as_dict(self) -> dict[str, str]:
        return {"engine": self.engine, "model": self.model, "size": self.size, "source": self.source}


def hf_source() -> str:
    return os.environ.get("HF_ENDPOINT") or "https://huggingface.co"


def hf_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    # huggingface_hub's own default: $XDG_CACHE_HOME/huggingface, else ~/.cache/huggingface
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(cache) / "huggingface" / "hub"


def hf_repo_cached(repo_id: str) -> bool:
    """True when a snapshot of *repo_id* is in the local Hugging Face cache."""
    snapshots = hf_cache_dir() / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    try:
        return any(any(snapshot.iterdir()) for snapshot in snapshots.iterdir() if snapshot.is_dir())
    except OSError:
        return False


def faster_whisper_repo(name: str) -> str:
    try:
        from faster_whisper.utils import _MODELS  # type: ignore[attr-defined]

        if name in _MODELS:
            return str(_MODELS[name])
    except Exception:
        pass
    return name if "/" in name else f"Systran/faster-whisper-{name}"


def _looks_like_local_path(model: str) -> bool:
    return (
        Path(model).is_absolute()
        or model.startswith((".", "~"))
        or os.sep in model
        or (os.altsep is not None and os.altsep in model)
    )


def whisper_cached(backend: str, model: str) -> bool:
    if _looks_like_local_path(model) and Path(model).expanduser().exists():
        return True
    repo = model if backend == "mlx-whisper" else faster_whisper_repo(model)
    return hf_repo_cached(repo)


def paddle_cache_dir() -> Path:
    """Where PaddleX (used by PaddleOCR 3) keeps downloaded models."""
    home = os.environ.get("PADDLE_PDX_CACHE_HOME")
    return (Path(home) if home else Path.home() / ".paddlex") / "official_models"


def paddle_models_cached() -> bool:
    """True when any PaddleOCR model is cached.

    Approximate on purpose: the model names change between PaddleOCR
    releases, so this only catches the first download (about 200 MB); a later
    small model for another language may still be fetched without asking.
    """
    try:
        return any(entry.is_dir() and any(entry.iterdir()) for entry in paddle_cache_dir().iterdir())
    except OSError:
        return False


def require_paddle(cfg: Config) -> None:
    """Raise ModelDownloadRequired unless PaddleOCR models are cached or downloads are allowed."""
    if cfg.downloads.allow_model_downloads or paddle_models_cached():
        return
    source = os.environ.get("PADDLE_PDX_MODEL_SOURCE") or "PaddleOCR's model hosts"
    raise ModelDownloadRequired("PaddleOCR", PADDLE_MODELS, source)


def require_whisper(cfg: Config, backend: str, model: str) -> None:
    """Raise ModelDownloadRequired unless *model* is cached or downloads are allowed."""
    if cfg.downloads.allow_model_downloads or whisper_cached(backend, model):
        return
    raise ModelDownloadRequired(backend, model, hf_source())
