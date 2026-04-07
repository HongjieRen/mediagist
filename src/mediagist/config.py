"""Configuration management using Pydantic BaseSettings."""

from __future__ import annotations
from pathlib import Path
from pydantic import BaseModel
from pydantic_settings import BaseSettings

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore


class AudioConfig(BaseModel):
    bitrate: str = "64k"
    sample_rate: int = 16000
    vad_threshold: float = 0.5
    silence_duration: float = 3.0
    max_file_mb: int = 200


class SceneConfig(BaseModel):
    threshold: float = 0.3
    scale: int = 360
    fps_limit: int = 1


class DedupConfig(BaseModel):
    phash_distance: int = 8


class FilterConfig(BaseModel):
    edge_keep: float = 0.06
    edge_remove: float = 0.01
    laplacian_remove: float = 50.0
    contour_threshold: int = 20


class Config(BaseModel):
    audio: AudioConfig = AudioConfig()
    scenes: SceneConfig = SceneConfig()
    dedup: DedupConfig = DedupConfig()
    filter: FilterConfig = FilterConfig()

    @classmethod
    def load(cls, config_path: Path | None = None) -> "Config":
        """Load config from TOML file, falling back to defaults."""
        paths_to_try = []
        if config_path:
            paths_to_try.append(config_path)
        paths_to_try.append(Path.home() / ".mediagist.toml")
        paths_to_try.append(Path("config.toml"))

        for path in paths_to_try:
            if path.exists():
                with open(path, "rb") as f:
                    data = tomllib.load(f)
                return cls.model_validate(data)

        return cls()
