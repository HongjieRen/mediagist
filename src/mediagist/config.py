"""Configuration management using Pydantic."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

try:
    import tomllib
except ImportError:  # pragma: no cover - Python < 3.11
    import tomli as tomllib  # type: ignore


class Section(BaseModel):
    model_config = ConfigDict(extra="ignore")


class AudioConfig(Section):
    bitrate: str = "64k"
    sample_rate: int = 16000
    chunk_minutes: float = 10.0
    silence_db: float = -40.0
    min_silence_sec: float = 1.0
    # Legacy keys kept so old config files still load.
    vad_threshold: float = 0.5
    silence_duration: float = 3.0
    max_file_mb: int = 200


class SceneConfig(Section):
    threshold: float = 0.12
    scale: int = 360
    min_gap_ms: int = 500
    include_start: bool = True
    periodic_sec: int = 3
    # Legacy key.
    fps_limit: int = 1


class DedupConfig(Section):
    phash_distance: int = 8
    color_tolerance: float = 24.0
    changed_pixel_ratio: float = 0.005


class FilterConfig(Section):
    min_std: float = 10.0
    edge_remove: float = 0.002
    laplacian_remove: float = 12.0
    # Legacy keys.
    edge_keep: float = 0.06
    contour_threshold: int = 20


class TranscribeConfig(Section):
    provider: str = "auto"
    model: str = "mlx-community/whisper-large-v3-turbo"
    language: str = "auto"


# OCR lines that never become a section title or count as slide content:
# broadcaster watermarks and thank-you/contents pages.  Compared lowercased,
# without spaces or "·"/"•".  [ocr].ignore_lines adds to these.
BUILTIN_OCR_IGNORE_LINES = (
    "cmg", "cctv", "cctv1", "央视", "央视频", "中央广播电视总台", "中央广电",
    "致谢", "感谢聆听", "感谢观看", "谢谢聆听", "谢谢观看",
    "thankyou", "thankyouq&a", "q&a", "qa", "目录", "contents", "agenda",
)


def normalize_ocr_line(text: str) -> str:
    return "".join(text.split()).lower().replace("·", "").replace("•", "")


class OcrConfig(Section):
    provider: str = "auto"
    lang: str = "ch"
    max_slides: int = 0  # 0 = all; talk profile caps expensive OCR
    # Your own watermarks or program logos to skip, e.g. ["my channel"].
    ignore_lines: list[str] = Field(default_factory=list)

    def ignored_lines(self) -> frozenset[str]:
        extra = (normalize_ocr_line(line) for line in self.ignore_lines)
        return frozenset(BUILTIN_OCR_IGNORE_LINES) | frozenset(item for item in extra if item)


class ReadingConfig(Section):
    """Reading-view options.  ROI only crops the image-picking comparison
    matrix; every rendered output still references the uncropped originals."""

    roi: str | None = None  # "x1%,y1%-x2%,y2%" in percent of frame width/height


class EnrichConfig(Section):
    """One pipeline, two interchangeable backends.

    ``local`` and ``cloud`` speak the same OpenAI-compatible protocol.  The
    backend name only picks a default address and a stricter credential rule;
    the knowledge pipeline never branches on it.
    """

    backend: str = "none"  # none | local | cloud
    base_url: str = ""
    model: str = ""
    api_key_env: str = "MEDIAGIST_API_KEY"
    timeout_sec: float = 180.0
    max_retries: int = 2
    temperature: float = 0.2
    context_chars: int = 128000
    block_chars: int = 4000
    block_seconds: int = 60
    max_blocks_per_call: int = 6
    max_blocks: int = 0
    max_calls: int = 40
    language: str = "zh"
    input_mode: Literal["text", "multimodal"] = "text"
    max_images_per_call: int = 8
    max_image_px: int = 1280
    # Neighboring transcript context handed to the model alongside each block.
    # Context only disambiguates the topic; quotes must come from the block itself.
    context_seconds: int = 15
    neighbor_chars: int = 1200


class Course2mdConfig(Section):
    library_root: str = ""  # Optional directory of published course2md notes
    binary: str = ""  # course2md executable; empty = PATH or a usual install dir
    asr_model: str = "qwen3-1.7b"  # qwen3-1.7b or qwen3-0.6b
    asr_provider: str = ""  # course2md --provider; empty = its platform default
    download_models: bool = False  # pass --download-models (fetches models on first use)


class DownloadsConfig(Section):
    # Model host for Hugging Face downloads (Whisper; course2md reads HF_ENDPOINT too).
    # Empty = huggingface.co, or HF_ENDPOINT when it is already set; an
    # existing HF_ENDPOINT always wins.  e.g. "https://hf-mirror.com".
    hf_endpoint: str = ""
    # true = download missing ASR models without asking first.
    allow_model_downloads: bool = False


class Config(BaseModel):
    model_config = ConfigDict(extra="ignore")

    profile: str = "slides"
    audio: AudioConfig = AudioConfig()
    scenes: SceneConfig = SceneConfig()
    dedup: DedupConfig = DedupConfig()
    filter: FilterConfig = FilterConfig()
    transcribe: TranscribeConfig = TranscribeConfig()
    ocr: OcrConfig = OcrConfig()
    reading: ReadingConfig = ReadingConfig()
    course2md: Course2mdConfig = Course2mdConfig()
    enrich: EnrichConfig = EnrichConfig()
    downloads: DownloadsConfig = DownloadsConfig()

    def apply_profile(self, name: str) -> "Config":
        """Apply a preset for slide-heavy or talk/camera-heavy video.

        An explicit preset intentionally overrides the corresponding config
        sections.  Custom TOML values remain the default when no preset is given.
        """
        normalized = name.strip().lower()
        if normalized == "slides":
            self.profile = "slides"
            self.scenes.periodic_sec = 3
            self.scenes.threshold = 0.12
            self.scenes.min_gap_ms = 500
            self.dedup.changed_pixel_ratio = 0.005
            self.dedup.color_tolerance = 24.0
            self.ocr.max_slides = 0
            return self
        if normalized == "talk":
            self.profile = "talk"
            self.scenes.periodic_sec = 20
            self.scenes.threshold = 0.45
            self.scenes.min_gap_ms = 1500
            self.dedup.changed_pixel_ratio = 0.02
            self.dedup.color_tolerance = 30.0
            self.ocr.max_slides = 120
            return self
        raise ValueError(f"unknown profile {name!r}; expected slides or talk")

    @staticmethod
    def search_paths(config_path: Path | None = None) -> list[Path]:
        """Files `load` tries, in order; the first existing one is used."""
        paths: list[Path] = []
        if config_path:
            paths.append(config_path)
        paths.append(Path.home() / ".mediagist.toml")
        paths.append(Path("config.toml"))
        return paths

    @classmethod
    def source_path(cls, config_path: Path | None = None) -> Path | None:
        """The file `load` reads, or None when it falls back to defaults."""
        for path in cls.search_paths(config_path):
            if path.exists():
                return path
        return None

    @classmethod
    def load(cls, config_path: Path | None = None) -> "Config":
        """Load config from TOML, falling back to defaults."""
        for path in cls.search_paths(config_path):
            if path.exists():
                with path.open("rb") as handle:
                    data = tomllib.load(handle)
                defaults = cls().apply_profile(data.get("profile", "slides")).model_dump()
                for key, value in data.items():
                    if isinstance(value, dict) and isinstance(defaults.get(key), dict):
                        defaults[key].update(value)
                    else:
                        defaults[key] = value
                return cls.model_validate(defaults)
        return cls()

    def section(self, name: str) -> dict:
        value = getattr(self, name)
        return value.model_dump()
