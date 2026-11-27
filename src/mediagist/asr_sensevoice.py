"""Fast local Chinese/multilingual ASR via sherpa-onnx SenseVoiceSmall."""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config
from .fingerprint import file_hash

DEFAULT_SENSEVOICE_DIR = Path.home() / ".cache" / "mediagist" / "models" / "sensevoice"
SENSEVOICE_MODEL_DIRNAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
SENSEVOICE_ARCHIVE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    f"{SENSEVOICE_MODEL_DIRNAME}.tar.bz2"
)
SILERO_VAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
)

EXPECTED_SHA256 = {
    "silero_vad.onnx": "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
    "model.int8.onnx": "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
    "tokens.txt": "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
}
SUPPORTED_LANGUAGES = {"auto", "zh", "en", "ja", "ko", "yue"}
SAMPLE_RATE = 16000
VAD_WINDOW_SIZE = 512
DEFAULT_BATCH_SIZE = 16
_SPECIAL_TAG_RE = re.compile(r"<\|[^|]+\|>")


def _transcript_error(message: str) -> Exception:
    from .transcribe import TranscriptError

    return TranscriptError(message)


def has_sherpa_onnx() -> bool:
    if "sherpa_onnx" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("sherpa_onnx") is not None
    except ValueError:
        return True


def sensevoice_root(model_dir: str | Path | None = None) -> Path:
    """Resolve the SenseVoice model root directory without touching the network."""
    explicit = str(model_dir).strip() if model_dir is not None else ""
    if explicit:
        return Path(explicit).expanduser()
    env_dir = os.environ.get("MEDIAGIST_SENSEVOICE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return DEFAULT_SENSEVOICE_DIR


def find_sensevoice_files(
    model_dir: str | Path | None = None,
) -> tuple[Path, Path, Path] | None:
    """Return ``(model.int8.onnx, tokens.txt, silero_vad.onnx)`` when present."""
    root = sensevoice_root(model_dir)
    if not root.is_dir():
        return None
    vad = root / "silero_vad.onnx"
    if not vad.is_file() or vad.stat().st_size <= 0:
        return None

    candidates = [root, root / SENSEVOICE_MODEL_DIRNAME]
    candidates.extend(
        sorted(p for p in root.glob("sherpa-onnx-sense-voice*") if p.is_dir())
    )
    for folder in candidates:
        model = folder / "model.int8.onnx"
        tokens = folder / "tokens.txt"
        if (
            model.is_file()
            and model.stat().st_size > 0
            and tokens.is_file()
            and tokens.stat().st_size > 0
        ):
            return model, tokens, vad
    return None


def sensevoice_ready(model_dir: str | Path | None = None) -> bool:
    return has_sherpa_onnx() and find_sensevoice_files(model_dir) is not None


def sensevoice_status(model_dir: str | Path | None = None) -> dict[str, Any]:
    root = sensevoice_root(model_dir)
    files = find_sensevoice_files(root)
    return {
        "package_installed": has_sherpa_onnx(),
        "model_dir": str(root),
        "ready": has_sherpa_onnx() and files is not None,
        "files": {
            "model": str(files[0]) if files else None,
            "tokens": str(files[1]) if files else None,
            "vad": str(files[2]) if files else None,
        },
    }


def _verify_sha256(path: Path, expected: str, label: str) -> None:
    actual = file_hash(path)
    if actual != expected:
        raise _transcript_error(
            f"SHA-256 mismatch for {label}: expected {expected}, got {actual}"
        )


def _safe_extract_tar_bz2(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with tarfile.open(archive, "r:bz2") as tf:
        members = tf.getmembers()
        for member in members:
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise _transcript_error(
                    f"unsafe archive member path in {archive.name}: {member.name}"
                )
            if member.issym() or member.islnk():
                raise _transcript_error(
                    f"unsafe link member in {archive.name}: {member.name}"
                )
            target = (dest_resolved / member_path).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise _transcript_error(
                    f"archive member escapes destination: {member.name}"
                )
        tf.extractall(dest_resolved, members=members, filter="data")


def _download_to(url: str, dest: Path, opener: Any) -> None:
    with opener(url) as response, dest.open("wb") as out:
        shutil.copyfileobj(response, out)


def download_sensevoice(
    target_dir: Path | None = None,
    *,
    force: bool = False,
    opener: Any = None,
    vad_url: str = SILERO_VAD_URL,
    archive_url: str = SENSEVOICE_ARCHIVE_URL,
    expected_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Explicitly download and SHA-256-verify SenseVoiceSmall INT8 + Silero VAD."""
    root = sensevoice_root(target_dir).resolve()
    expected = dict(EXPECTED_SHA256 if expected_hashes is None else expected_hashes)

    if not force:
        existing = find_sensevoice_files(root)
        if existing is not None:
            model_path, tokens_path, vad_path = existing
            if (
                file_hash(model_path) == expected["model.int8.onnx"]
                and file_hash(tokens_path) == expected["tokens.txt"]
                and file_hash(vad_path) == expected["silero_vad.onnx"]
            ):
                return {
                    "model_dir": str(root),
                    "downloaded": False,
                    "files": {
                        "model": str(model_path),
                        "tokens": str(tokens_path),
                        "vad": str(vad_path),
                    },
                }

    root.mkdir(parents=True, exist_ok=True)
    fetch = opener or urllib.request.urlopen

    with tempfile.TemporaryDirectory(dir=root, prefix=".dl-") as tmp:
        tmp_dir = Path(tmp)
        vad_tmp = tmp_dir / "silero_vad.onnx"
        _download_to(vad_url, vad_tmp, fetch)
        _verify_sha256(vad_tmp, expected["silero_vad.onnx"], "silero_vad.onnx")

        archive_tmp = tmp_dir / "sensevoice.tar.bz2"
        _download_to(archive_url, archive_tmp, fetch)
        extract_dir = tmp_dir / "extracted"
        extract_dir.mkdir()
        _safe_extract_tar_bz2(archive_tmp, extract_dir)

        extracted_model = next(extract_dir.rglob("model.int8.onnx"), None)
        extracted_tokens = next(extract_dir.rglob("tokens.txt"), None)
        if extracted_model is None or extracted_tokens is None:
            raise _transcript_error(
                "downloaded SenseVoice archive is missing model.int8.onnx or tokens.txt"
            )
        _verify_sha256(extracted_model, expected["model.int8.onnx"], "model.int8.onnx")
        _verify_sha256(extracted_tokens, expected["tokens.txt"], "tokens.txt")

        vad_dest = root / "silero_vad.onnx"
        model_dest = root / "model.int8.onnx"
        tokens_dest = root / "tokens.txt"
        vad_tmp.replace(vad_dest)
        extracted_model.replace(model_dest)
        extracted_tokens.replace(tokens_dest)

    return {
        "model_dir": str(root),
        "downloaded": True,
        "files": {
            "model": str(model_dest),
            "tokens": str(tokens_dest),
            "vad": str(vad_dest),
        },
    }


def _decode_pcm16k(audio_path: Path) -> np.ndarray:
    import subprocess

    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-",
        ],
        capture_output=True,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise _transcript_error(f"ffmpeg PCM decode failed for {audio_path}: {detail}")
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _strip_tags(text: str) -> str:
    return _SPECIAL_TAG_RE.sub("", text).strip()


class SherpaSenseVoiceProvider:
    """Offline sherpa-onnx SenseVoiceSmall INT8 + Silero VAD provider."""

    name = "sensevoice"
    model = "sensevoice-small-int8"

    def __init__(self, cfg: Config, *, sherpa_module: Any = None) -> None:
        if sherpa_module is not None:
            self._sherpa = sherpa_module
        else:
            try:
                import sherpa_onnx
            except ImportError as exc:  # pragma: no cover - depends on host
                raise _transcript_error(
                    "sherpa-onnx is not installed. Install it with: "
                    "python -m pip install -e '.[asr-zh]'"
                ) from exc
            self._sherpa = sherpa_onnx

        files = find_sensevoice_files(cfg.sensevoice.model_dir)
        if files is None:
            target = sensevoice_root(cfg.sensevoice.model_dir)
            raise _transcript_error(
                f"SenseVoice model files not found under {target}. "
                "Run `mediagist models download sensevoice` or set sensevoice.model_dir."
            )
        self._model_path, self._tokens_path, self._vad_path = files
        self._threads = max(1, int(cfg.sensevoice.threads))
        self._vad_threshold = float(cfg.sensevoice.vad_threshold)
        self._vad_min_silence = float(cfg.sensevoice.vad_min_silence_sec)
        self._vad_min_speech = float(cfg.sensevoice.vad_min_speech_sec)
        self._vad_max_speech = float(cfg.sensevoice.vad_max_speech_sec)
        self._batch_size = DEFAULT_BATCH_SIZE
        self._model_sha256 = file_hash(self._model_path)
        self._vad_sha256 = file_hash(self._vad_path)
        self._recognizers: dict[str, Any] = {}

    def fingerprint_meta(self) -> dict[str, Any]:
        return {
            "resolved_provider": self.name,
            "threads": self._threads,
            "vad_threshold": self._vad_threshold,
            "vad_min_silence_sec": self._vad_min_silence,
            "vad_min_speech_sec": self._vad_min_speech,
            "vad_max_speech_sec": self._vad_max_speech,
            "model_sha256": self._model_sha256,
            "vad_sha256": self._vad_sha256,
        }

    def _recognizer(self, lang: str) -> Any:
        if lang not in self._recognizers:
            self._recognizers[lang] = self._sherpa.OfflineRecognizer.from_sense_voice(
                model=str(self._model_path),
                tokens=str(self._tokens_path),
                num_threads=self._threads,
                language=lang,
                use_itn=True,
                debug=False,
            )
        return self._recognizers[lang]

    def _vad_segments(self, samples: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
        vcfg = self._sherpa.VadModelConfig()
        vcfg.silero_vad.model = str(self._vad_path)
        vcfg.silero_vad.threshold = self._vad_threshold
        vcfg.silero_vad.min_silence_duration = self._vad_min_silence
        vcfg.silero_vad.min_speech_duration = self._vad_min_speech
        vcfg.silero_vad.max_speech_duration = self._vad_max_speech
        vcfg.silero_vad.window_size = VAD_WINDOW_SIZE
        vcfg.sample_rate = SAMPLE_RATE
        vad = self._sherpa.VoiceActivityDetector(vcfg, buffer_size_in_seconds=60)

        segments: list[tuple[int, int, np.ndarray]] = []

        def drain() -> None:
            while not vad.empty():
                seg = vad.front
                arr = np.asarray(seg.samples, dtype=np.float32)
                start_ms = round(seg.start / SAMPLE_RATE * 1000)
                end_ms = round((seg.start + len(arr)) / SAMPLE_RATE * 1000)
                segments.append((start_ms, end_ms, arr))
                vad.pop()

        for offset in range(0, len(samples), VAD_WINDOW_SIZE):
            chunk = samples[offset : offset + VAD_WINDOW_SIZE]
            if len(chunk) < VAD_WINDOW_SIZE:
                chunk = np.pad(chunk, (0, VAD_WINDOW_SIZE - len(chunk)))
            vad.accept_waveform(chunk)
            drain()
        vad.flush()
        drain()
        return segments

    def transcribe(
        self, path: Path, language: str | None
    ) -> tuple[list[dict], str | None]:
        lang = (language or "auto").strip().lower() or "auto"
        if lang not in SUPPORTED_LANGUAGES:
            supported = ", ".join(sorted(SUPPORTED_LANGUAGES))
            raise _transcript_error(
                f"SenseVoice does not support language {lang!r}; supported: {supported}"
            )

        samples = _decode_pcm16k(path)
        vad_segs = self._vad_segments(samples)
        if not vad_segs:
            return [], (None if lang == "auto" else lang)

        recognizer = self._recognizer(lang)
        # Length-sorted batching keeps padding overhead minimal inside attention.
        indexed = sorted(
            enumerate(vad_segs),
            key=lambda item: len(item[1][2]),
        )
        decoded: dict[int, tuple[int, int, str]] = {}
        for pos in range(0, len(indexed), self._batch_size):
            batch = indexed[pos : pos + self._batch_size]
            streams = []
            for _, (_, _, arr) in batch:
                stream = recognizer.create_stream()
                stream.accept_waveform(SAMPLE_RATE, arr)
                streams.append(stream)
            recognizer.decode_streams(streams)
            for (orig_idx, (start_ms, end_ms, _)), stream in zip(batch, streams):
                text = _strip_tags(str(stream.result.text))
                if text:
                    decoded[orig_idx] = (start_ms, end_ms, text)

        ordered = [
            {
                "start_ms": decoded[idx][0],
                "end_ms": decoded[idx][1],
                "text": decoded[idx][2],
            }
            for idx in sorted(decoded)
        ]
        return ordered, (None if lang == "auto" else lang)
