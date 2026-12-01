"""User settings for the workspace settings page, and the API key store.

Settings are written to the file `Config.load` reads (``-c`` if given, else
``~/.mediagist.toml``, else ``./config.toml``; a new ``~/.mediagist.toml``
when none exists).  Only the fields in ``EDITABLE`` can be changed here;
other keys in the file are kept, comments are not, and the previous file is
saved next to it as ``.bak``.

A pasted API key never goes into that file.  It is stored alone in
``secrets.toml`` under the user config directory with mode 0600 and is never
returned by the API, written into projects or exports, or logged.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from .config import Config

try:
    import tomllib
except ImportError:  # pragma: no cover - Python < 3.11
    import tomli as tomllib  # type: ignore

ASR_PROVIDERS = ("auto", "course2md", "whisper", "mlx-whisper", "faster-whisper")
OCR_PROVIDERS = ("auto", "vision", "paddleocr")
ENRICH_BACKENDS = ("none", "local", "cloud")
PROFILES = ("slides", "talk")
HF_ENDPOINTS = ("", "https://hf-mirror.com")

# section -> field -> allowed values (tuple) or the expected type
EDITABLE: dict[str, dict[str, Any]] = {
    "": {"profile": PROFILES},
    "transcribe": {"provider": ASR_PROVIDERS, "language": str, "model": str},
    "course2md": {
        "binary": str, "asr_model": ("qwen3-1.7b", "qwen3-0.6b"), "asr_provider": str,
        "library_root": str,
    },
    "ocr": {"provider": OCR_PROVIDERS},
    "enrich": {
        "backend": ENRICH_BACKENDS, "base_url": str, "model": str, "api_key_env": str,
        "input_mode": ("text", "multimodal"),
    },
    "downloads": {"hf_endpoint": str, "allow_model_downloads": bool},
}

# The only cloud preset that has been run end to end; others are user-entered.
CLOUD_PRESETS = [
    {
        "id": "kimi",
        "label": "Kimi · tested",
        "base_url": "https://api.kimi.com/coding/v1",
        "model": "Kimi Latest",
        "tested": True,
    },
]


class SettingsError(ValueError):
    pass


def config_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "mediagist"


def secrets_path() -> Path:
    return config_dir() / "secrets.toml"


def load_api_key() -> str | None:
    path = secrets_path()
    if not path.is_file():
        return None
    try:
        with path.open("rb") as handle:
            value = tomllib.load(handle).get("api_key")
    except (OSError, ValueError):
        return None
    return value if isinstance(value, str) and value.strip() else None


def save_api_key(value: str | None) -> None:
    """Store (or with None/blank, remove) the pasted API key, readable by the user only."""
    path = secrets_path()
    if not value or not value.strip():
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    temporary = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(f"api_key = {_toml_value(value.strip())}\n")
        os.replace(temporary, path)
        try:
            os.chmod(path, 0o600)
        except OSError:  # pragma: no cover - Windows ignores POSIX modes
            pass
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def target_path(config_file: Path | None = None) -> Path:
    """An explicit ``-c`` file is always the target, even before it exists."""
    if config_file is not None:
        return config_file
    return Config.source_path(None) or Path.home() / ".mediagist.toml"


def read(cfg: Config, config_file: Path | None = None) -> dict:
    values: dict[str, dict[str, Any]] = {}
    for section, fields in EDITABLE.items():
        source = cfg if section == "" else getattr(cfg, section)
        values[section or "general"] = {name: getattr(source, name) for name in fields}
    env_name = cfg.enrich.api_key_env
    return {
        "values": values,
        "choices": {
            "transcribe.provider": list(ASR_PROVIDERS),
            "ocr.provider": list(OCR_PROVIDERS),
            "enrich.backend": list(ENRICH_BACKENDS),
            "general.profile": list(PROFILES),
            "downloads.hf_endpoint": list(HF_ENDPOINTS),
        },
        "cloud_presets": CLOUD_PRESETS,
        "config_path": str(target_path(config_file)),
        "api_key": {
            "saved": load_api_key() is not None,
            "env_name": env_name,
            "env_set": bool(env_name and os.environ.get(env_name)),
            "store": str(secrets_path()),
        },
        "hf_endpoint_env": user_hf_endpoint(),
    }


def _validated(changes: dict) -> dict[str, dict[str, Any]]:
    clean: dict[str, dict[str, Any]] = {}
    for raw_section, fields in changes.items():
        section = "" if raw_section == "general" else raw_section
        if section not in EDITABLE or not isinstance(fields, dict):
            raise SettingsError(f"unknown settings section {raw_section!r}")
        for name, value in fields.items():
            rule = EDITABLE[section].get(name)
            if rule is None:
                raise SettingsError(f"{raw_section}.{name} cannot be changed here")
            if isinstance(rule, tuple):
                if value not in rule:
                    raise SettingsError(f"{raw_section}.{name} must be one of {', '.join(map(str, rule))}")
            elif rule is bool:
                if not isinstance(value, bool):
                    raise SettingsError(f"{raw_section}.{name} must be true or false")
            elif not isinstance(value, str) or "\n" in value:
                raise SettingsError(f"{raw_section}.{name} must be a single-line string")
            clean.setdefault(section, {})[name] = value.strip() if isinstance(value, str) else value
    hf = clean.get("downloads", {}).get("hf_endpoint")
    if hf and not hf.startswith("https://"):
        raise SettingsError("downloads.hf_endpoint must be an https:// address")
    return clean


def save(changes: dict, config_file: Path | None = None) -> Path:
    """Merge validated *changes* into the user config file; return its path."""
    clean = _validated(changes)
    path = target_path(config_file)
    data: dict[str, Any] = {}
    if path.is_file():
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    for section, fields in clean.items():
        if section == "":
            data.update(fields)
        else:
            current = data.get(section)
            data[section] = {**(current if isinstance(current, dict) else {}), **fields}
    text = dumps(data)
    tomllib.loads(text)  # never write a file `Config.load` cannot read back
    path.parent.mkdir(parents=True, exist_ok=True)
    had_existing = path.is_file()
    if had_existing:
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    temporary = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        try:
            if had_existing:
                shutil.copymode(path, temporary)
            else:
                os.chmod(temporary, 0o644)
        except OSError:  # pragma: no cover - Windows ignores POSIX modes
            pass
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)  # a valid TOML basic string
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise SettingsError(f"cannot write {type(value).__name__} to TOML")


def dumps(data: dict[str, Any]) -> str:
    """Minimal TOML writer: top-level scalars, then one table per section."""
    lines: list[str] = []
    for key, value in data.items():
        if not isinstance(value, dict):
            lines.append(f"{key} = {_toml_value(value)}")
    for key, value in data.items():
        if isinstance(value, dict):
            if any(isinstance(item, dict) for item in value.values()):
                raise SettingsError(f"nested tables under [{key}] are not supported")
            lines.append("")
            lines.append(f"[{key}]")
            for name, item in value.items():
                lines.append(f"{name} = {_toml_value(item)}")
    return "\n".join(lines).lstrip("\n") + "\n"


# The HF_ENDPOINT value this process set itself, so a later change of the
# setting (including back to Hugging Face) can replace it; a value the user
# exported is never touched.
_applied_endpoint: str | None = None


def user_hf_endpoint() -> str | None:
    """HF_ENDPOINT as the user set it, ignoring the one applied from settings."""
    value = os.environ.get("HF_ENDPOINT") or None
    return None if value is not None and value == _applied_endpoint else value


def apply_download_source(cfg: Config) -> None:
    """Point Hugging Face downloads at the configured host unless the user set HF_ENDPOINT."""
    global _applied_endpoint
    if user_hf_endpoint() is not None:
        return
    endpoint = cfg.downloads.hf_endpoint.strip()
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint
        _applied_endpoint = endpoint
    elif _applied_endpoint is not None:
        os.environ.pop("HF_ENDPOINT", None)
        _applied_endpoint = None
