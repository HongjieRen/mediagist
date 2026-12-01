"""Speech recognition adapters and transcript generation.

The default provider is MLX Whisper on Apple Silicon.  A provider is never
fabricated: if its dependency or model is unavailable, the command fails with
actionable instructions and leaves existing evidence untouched.

Each chunk's recognition result is saved under ``transcript/chunks/`` as soon
as it returns.  A re-run after a failure, interruption or cancellation reuses a
saved chunk only when its key (stage fingerprint, chunk file hash and offsets,
provider and model) and its content digest both match; anything else is
recognized again.  ``--force`` and ``--no-resume`` ignore saved chunks.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Callable, Protocol

from . import asr_course2md, asr_sensevoice
from . import audio as audio_mod
from . import checkpoint, manifest, revisions
from .config import Config
from .fingerprint import file_hash, stable_hash, stage_fingerprint
from .models import (
    EvidenceManifest,
    QualityIssue,
    Transcript,
    TranscriptSegment,
)
from .timeutil import ms_to_hms


CHUNK_CACHE_DIR = Path("transcript") / "chunks"
CHUNK_CACHE_SCHEMA = 1


class TranscriptError(RuntimeError):
    pass


class TranscriptCancelled(TranscriptError):
    pass


class AsrProvider(Protocol):
    name: str
    model: str

    def transcribe(self, path: Path, language: str | None) -> tuple[list[dict], str | None]:
        """Return ``([{start_ms,end_ms,text}], detected_language)`` for one chunk."""


# Optional global extra decoding keyword arguments for ``mlx_whisper.transcribe(...)``.
# Empty keeps non-Chinese / auto MLX Whisper defaults and legacy fingerprints unchanged.
MLX_WHISPER_OPTIONS: dict[str, object] = {}

# M2-verified anti-hallucination decoding defaults scoped to Chinese (``zh``)
# where long-lecture loop hallucinations were observed (276.2s -> 0.0s).
MLX_WHISPER_ZH_OPTIONS: dict[str, object] = {
    "condition_on_previous_text": False,
    "compression_ratio_threshold": 2.2,
    "word_timestamps": True,
    "hallucination_silence_threshold": 2.0,
}


def default_mlx_whisper_options(language: str | None) -> dict[str, object]:
    """Return default MLX Whisper decode options for ``language``."""
    lang = (language or "").strip().lower()
    if lang == "zh" or lang.startswith("zh-"):
        return {**MLX_WHISPER_ZH_OPTIONS, **MLX_WHISPER_OPTIONS}
    return dict(MLX_WHISPER_OPTIONS)


class MlxWhisperProvider:
    name = "mlx-whisper"

    def __init__(self, model: str, options: dict[str, object] | None = None) -> None:
        try:
            import mlx_whisper  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on host
            raise TranscriptError(
                "mlx-whisper is not installed. Install it in an isolated environment "
                "with: python -m pip install mlx-whisper"
            ) from exc
        self.model = model
        self.options = dict(MLX_WHISPER_OPTIONS if options is None else options)
        if (
            self.options.get("hallucination_silence_threshold") is not None
            and not self.options.get("word_timestamps")
        ):
            raise TranscriptError(
                "hallucination_silence_threshold requires word_timestamps=True in mlx_whisper"
            )

    def fingerprint_meta(self) -> dict[str, object]:
        return {"decode_options": self.options} if self.options else {}

    def transcribe(self, path: Path, language: str | None) -> tuple[list[dict], str | None]:
        import mlx_whisper

        kwargs: dict[str, object] = {
            "path_or_hf_repo": self.model,
            "word_timestamps": False,
        }
        if self.options:
            kwargs.update(self.options)
        if language:
            kwargs["language"] = language
        result = mlx_whisper.transcribe(str(path), **kwargs)
        segments: list[dict] = []
        for segment in result.get("segments", []):
            text = str(segment.get("text", "")).strip()
            if not text:
                continue
            segments.append(
                {
                    "start_ms": int(round(float(segment.get("start", 0)) * 1000)),
                    "end_ms": int(round(float(segment.get("end", 0)) * 1000)),
                    "text": text,
                }
            )
        return segments, result.get("language")


def _has_mlx_whisper() -> bool:
    if "mlx_whisper" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("mlx_whisper") is not None
    except ValueError:
        return True


COURSE2MD_NAMES = {"course2md", "course2md-asr", "qwen3"}


def _will_use_course2md(cfg: Config) -> bool:
    return cfg.transcribe.provider.strip().lower() in COURSE2MD_NAMES


def _course2md_meta(cfg: Config) -> dict[str, object]:
    """Fingerprint keys of the course2md provider without starting it."""
    binary = asr_course2md.find_binary(cfg)
    version: str | None = None
    if binary is not None:
        try:
            version = asr_course2md.probe_version(binary)
        except asr_course2md.Course2mdError:
            version = None
    return {
        "resolved_provider": asr_course2md.PROVIDER_NAME,
        "course2md_version": version,
        "asr_model": cfg.course2md.asr_model.strip() or asr_course2md.ASR_MODELS[0],
        "asr_backend": cfg.course2md.asr_provider.strip() or "default",
    }


def _will_use_sensevoice(cfg: Config) -> bool:
    provider = cfg.transcribe.provider.strip().lower()
    if provider in {"sensevoice", "sherpa-onnx", "sherpa_onnx"}:
        return True
    if provider in {"mlx-whisper", "mlx_whisper"}:
        return False
    if provider == "auto":
        if _language(cfg) == "zh" and asr_sensevoice.sensevoice_ready(cfg.sensevoice.model_dir):
            return True
        if not _has_mlx_whisper() and asr_sensevoice.sensevoice_ready(cfg.sensevoice.model_dir):
            return True
    return False


def resolve_provider(cfg: Config) -> AsrProvider:
    provider = cfg.transcribe.provider.strip().lower()
    if provider in COURSE2MD_NAMES:
        try:
            return asr_course2md.Course2mdAsr(cfg)
        except asr_course2md.Course2mdError as exc:
            raise TranscriptError(str(exc)) from exc
    if provider in {"sensevoice", "sherpa-onnx", "sherpa_onnx"}:
        return asr_sensevoice.SherpaSenseVoiceProvider(cfg)
    if provider in {"mlx-whisper", "mlx_whisper"}:
        return MlxWhisperProvider(
            cfg.transcribe.model, options=default_mlx_whisper_options(_language(cfg))
        )
    if provider == "auto":
        if _will_use_sensevoice(cfg):
            return asr_sensevoice.SherpaSenseVoiceProvider(cfg)
        return MlxWhisperProvider(
            cfg.transcribe.model, options=default_mlx_whisper_options(_language(cfg))
        )
    raise TranscriptError(
        f"unsupported ASR provider {cfg.transcribe.provider!r}; "
        "supported: auto, course2md, mlx-whisper, sensevoice"
    )


def _stage_config_for_fingerprint(cfg: Config, provider: AsrProvider | None) -> dict:
    """Keep legacy mlx-whisper fingerprint keys unchanged while tracking SenseVoice config."""
    base = {
        "provider": cfg.transcribe.provider,
        "model": cfg.transcribe.model,
        "language": cfg.transcribe.language,
        "chunk_minutes": cfg.audio.chunk_minutes,
    }
    meta_fn = getattr(provider, "fingerprint_meta", None) if provider is not None else None
    if callable(meta_fn):
        meta = meta_fn()
        if isinstance(meta, dict):
            return {**base, **meta}
    if provider is None and _will_use_course2md(cfg):
        return {**base, **_course2md_meta(cfg)}
    if provider is None and _will_use_sensevoice(cfg):
        extra: dict[str, object] = {
            "resolved_provider": "sensevoice",
            "threads": max(1, int(cfg.sensevoice.threads)),
            "vad_threshold": float(cfg.sensevoice.vad_threshold),
            "vad_min_silence_sec": float(cfg.sensevoice.vad_min_silence_sec),
            "vad_min_speech_sec": float(cfg.sensevoice.vad_min_speech_sec),
            "vad_max_speech_sec": float(cfg.sensevoice.vad_max_speech_sec),
        }
        files = asr_sensevoice.find_sensevoice_files(cfg.sensevoice.model_dir)
        if files is not None:
            extra["model_sha256"] = file_hash(files[0])
            extra["vad_sha256"] = file_hash(files[2])
        return {**base, **extra}
    default_opts = default_mlx_whisper_options(_language(cfg))
    if default_opts:
        return {**base, "decode_options": default_opts}
    return base


def _language(cfg: Config) -> str | None:
    value = cfg.transcribe.language.strip()
    return None if value in {"", "auto"} else value


def _normalize_raw(raw_segments: list[dict]) -> list[dict]:
    """Chunk-relative segments in the exact shape that is cached and replayed."""
    return [
        {
            "start_ms": int(raw["start_ms"]),
            "end_ms": int(raw["end_ms"]),
            "text": str(raw["text"]).strip(),
        }
        for raw in raw_segments
    ]


def _chunk_digest(segments: list[dict], language: str | None) -> str:
    return stable_hash({"segments": segments, "language": language})


def _chunk_key(
    fingerprint: str,
    chunk: dict,
    chunk_hash: str,
    active: AsrProvider,
    language: str | None,
) -> str:
    return stable_hash({
        "schema": CHUNK_CACHE_SCHEMA,
        "stage": fingerprint,
        "file": chunk["file"],
        "start_ms": int(chunk["start_ms"]),
        "end_ms": int(chunk["end_ms"]),
        "content_hash": chunk_hash,
        "provider": active.name,
        "model": active.model,
        "language": language,
    })


def _load_chunk_cache(path: Path, key: str) -> tuple[list[dict], str | None] | None:
    """Return a saved chunk result, or None when it is missing or not trustworthy."""
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != CHUNK_CACHE_SCHEMA or payload.get("key") != key:
            return None
        language = payload.get("language")
        if language is not None and not isinstance(language, str):
            return None
        raw = payload["segments"]
        if not isinstance(raw, list) or not all(
            isinstance(item, dict)
            and type(item.get("start_ms")) is int
            and type(item.get("end_ms")) is int
            and isinstance(item.get("text"), str)
            for item in raw
        ):
            return None
        segments = _normalize_raw(raw)
        if payload.get("digest") != _chunk_digest(segments, language):
            return None
        return segments, language
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _write_chunk_cache(
    path: Path,
    key: str,
    chunk: dict,
    chunk_hash: str,
    active: AsrProvider,
    segments: list[dict],
    language: str | None,
) -> None:
    checkpoint.atomic_write_json(path, {
        "schema_version": CHUNK_CACHE_SCHEMA,
        "key": key,
        "chunk": {
            "file": chunk["file"],
            "start_ms": int(chunk["start_ms"]),
            "end_ms": int(chunk["end_ms"]),
            "content_hash": chunk_hash,
        },
        "provider": active.name,
        "model": active.model,
        "language": language,
        "segments": segments,
        "digest": _chunk_digest(segments, language),
    })


def _prune_chunk_cache(cache_dir: Path, keep: set[str]) -> None:
    """Drop saved results for chunk indexes that no longer exist."""
    if not cache_dir.is_dir():
        return
    for path in cache_dir.glob("chunk_*.json"):
        if path.name not in keep:
            path.unlink(missing_ok=True)


def _write_transcript_files(project_root: Path, transcript: Transcript) -> tuple[Path, Path]:
    """Write transcript.json atomically and render transcript.txt next to it."""
    transcript_path = project_root / "transcript" / "transcript.json"
    checkpoint.atomic_write_json(transcript_path, transcript.model_dump(mode="json"))
    plain_text_path = project_root / "transcript" / "transcript.txt"
    plain_text_path.parent.mkdir(parents=True, exist_ok=True)
    with plain_text_path.open("w", encoding="utf-8") as handle:
        for segment in transcript.segments:
            handle.write(
                f"[{ms_to_hms(segment.start_ms)} - {ms_to_hms(segment.end_ms)}] "
                f"{segment.text}\n"
            )
    return transcript_path, plain_text_path


def _protect_manual_edits(
    project_root: Path,
    transcript_path: Path,
    existing: Transcript,
    force: bool,
) -> None:
    """Refuse to overwrite manual edits that are not stored as revisions."""
    store = revisions.load(project_root, existing.source_hash)
    stored = {
        transcripted_key
        for transcripted_key in (
            revisions.transcript_key(
                existing.source_hash, segment.start_ms, segment.end_ms
            )
            for segment in existing.segments
            if segment.original_text is not None or segment.revision_note is not None
        )
    }
    covered = {
        revision.target.key
        for revision in store.revisions
        if revision.target.kind == "transcript" and revision.target.field == "text"
    }
    if not force and stored - covered:
        raise TranscriptError(
            "transcript contains manual edits that are not stored as revisions; "
            "save them as revisions, or use --force to back up and replace them."
        )
    if force or stored:
        checkpoint.backup(project_root, transcript_path, "transcript")


def transcribe_project(
    project_root: Path,
    cfg: Config,
    *,
    provider: AsrProvider | None = None,
    force: bool = False,
    resume: bool = True,
    cancelled: Callable[[], bool] | None = None,
    progress: Callable[[str], None] | None = None,
) -> Transcript:
    evidence: EvidenceManifest = manifest.load(project_root)
    if evidence.audio is None:
        raise TranscriptError("manifest has no audio track; run `mediagist process` first")

    audio_path = project_root / evidence.audio.file
    if not audio_path.is_file():
        raise TranscriptError(f"audio file missing: {audio_path}")

    fingerprint = stage_fingerprint(
        source=evidence.source,
        stage_config=_stage_config_for_fingerprint(cfg, provider),
        extra={"audio": file_hash(audio_path), "audio_info": evidence.audio.model_dump(mode="json")},
    )
    transcript_path = project_root / "transcript" / "transcript.json"
    state = checkpoint.load(project_root)
    if state is None:
        raise TranscriptError("run state missing; run `mediagist process` first")
    if resume and not force and checkpoint.is_complete(
        project_root, state, "transcribe", fingerprint
    ):
        return Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8"))

    if transcript_path.is_file():
        existing = Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8"))
        _protect_manual_edits(project_root, transcript_path, existing, force)

    checkpoint.begin(project_root, state, "transcribe", fingerprint)

    try:
        active = provider or resolve_provider(cfg)
        language = _language(cfg)
        if getattr(active, "whole_file", False):
            transcript, outputs = _transcribe_whole_file(
                project_root, evidence, cfg, active, cancelled=cancelled, progress=progress
            )
            transcript_path, plain_text_path = _write_transcript_files(project_root, transcript)
            outputs = [transcript_path, plain_text_path, *outputs]
    except Exception as exc:
        checkpoint.fail(project_root, state, "transcribe", fingerprint, str(exc))
        raise
    if getattr(active, "whole_file", False):
        checkpoint.complete(
            project_root, state, "transcribe", fingerprint, outputs,
            warnings=[issue.message for issue in transcript.quality],
        )
        return transcript

    try:
        chunks = audio_mod.make_chunks(
            project_root,
            evidence.audio,
            cfg.audio,
            force=force,
        )
        segments: list[TranscriptSegment] = []
        detected_language: str | None = None
        quality: list[QualityIssue] = []
        cache_dir = project_root / CHUNK_CACHE_DIR
        reuse_chunks = resume and not force
        cache_names: set[str] = set()
        reused = 0

        for index, chunk in enumerate(chunks):
            if cancelled is not None and cancelled():
                raise TranscriptCancelled(
                    f"transcription cancelled before chunk {index + 1}/{len(chunks)}; "
                    "finished chunks are kept and reused on the next run"
                )
            chunk_path = project_root / chunk["file"]
            cache_path = cache_dir / f"chunk_{index:04d}.json"
            cache_names.add(cache_path.name)
            chunk_hash = file_hash(chunk_path)
            key = _chunk_key(fingerprint, chunk, chunk_hash, active, language)
            cached = _load_chunk_cache(cache_path, key) if reuse_chunks else None
            if cached is not None:
                raw_segments, chunk_language = cached
                reused += 1
            else:
                if progress is not None:
                    progress(f"transcribing audio {index + 1}/{len(chunks)}")
                try:
                    returned, chunk_language = active.transcribe(chunk_path, language)
                    raw_segments = _normalize_raw(returned)
                except Exception as exc:
                    raise TranscriptError(
                        f"transcription failed for chunk {index} ({chunk['file']}): {exc}"
                    ) from exc
                _write_chunk_cache(
                    cache_path, key, chunk, chunk_hash, active, raw_segments, chunk_language
                )
            detected_language = detected_language or chunk_language
            offset = int(chunk["start_ms"])
            for raw in raw_segments:
                start = max(0, offset + raw["start_ms"])
                end = max(start, offset + raw["end_ms"])
                text = raw["text"]
                if not text:
                    continue
                if start >= evidence.duration_ms:
                    quality.append(
                        QualityIssue(
                            code="transcript_range",
                            message=f"segment beyond source duration dropped at {start} ms",
                            severity="warning",
                        )
                    )
                    continue
                end = min(end, evidence.duration_ms)
                segments.append(
                    TranscriptSegment(
                        id=f"seg_{len(segments) + 1:05d}",
                        start_ms=start,
                        end_ms=end,
                        text=text,
                    )
                )

        if not segments:
            quality.append(
                QualityIssue(
                    code="transcript_empty",
                    message="transcription returned no speech segments",
                    severity="warning",
                )
            )
        request_config = {
            "provider": cfg.transcribe.provider,
            "model": active.model if active.name == "sensevoice" else cfg.transcribe.model,
            "language": cfg.transcribe.language,
        }
        transcript = Transcript(
            source_hash=evidence.source.content_hash,
            provider=active.name,
            model=active.model,
            language=detected_language,
            request_config=request_config,
            segments=segments,
            quality=quality,
        )
        transcript_path, plain_text_path = _write_transcript_files(project_root, transcript)
        _prune_chunk_cache(cache_dir, cache_names)
        if progress is not None and reused:
            progress(f"reused {reused}/{len(chunks)} saved chunks")
    except Exception as exc:
        checkpoint.fail(project_root, state, "transcribe", fingerprint, str(exc))
        raise

    checkpoint.complete(
        project_root,
        state,
        "transcribe",
        fingerprint,
        [
            transcript_path,
            plain_text_path,
            project_root / "audio" / "chunks.json",
            *[project_root / chunk["file"] for chunk in chunks],
        ],
        warnings=[issue.message for issue in quality],
    )
    return transcript


def _transcribe_whole_file(
    project_root: Path,
    evidence: EvidenceManifest,
    cfg: Config,
    active: AsrProvider,
    *,
    cancelled: Callable[[], bool] | None,
    progress: Callable[[str], None] | None,
) -> tuple[Transcript, list[Path]]:
    """Run a provider that reads the original video once (course2md)."""
    from .importers.course2md import _clamp_tail, _speech_cues
    from .subtitles import SubtitleError, segments_from_cues

    video = Path(evidence.source.path)
    if not video.is_file():
        raise TranscriptError(
            f"original video not found at {video}; {active.name} reads the video itself. "
            "Move it back or re-run `mediagist process` with its new path"
        )
    if video.stat().st_size != evidence.source.size_bytes:
        raise TranscriptError(
            f"original video changed since `mediagist process`: {video}"
        )
    if progress is not None:
        progress(f"transcribing with {active.name} ({active.model}); this runs in one pass")
    try:
        timeline, _ = active.run(  # type: ignore[attr-defined]
            video, project_root / "transcript", cancelled=cancelled
        )
    except asr_course2md.Course2mdCancelled as exc:
        raise TranscriptCancelled(str(exc)) from exc
    except asr_course2md.Course2mdError as exc:
        raise TranscriptError(str(exc)) from exc
    cues, tail_issue = _clamp_tail(_speech_cues(timeline), evidence.duration_ms)
    try:
        segments = segments_from_cues(cues, evidence.duration_ms)
    except SubtitleError as exc:
        raise TranscriptError(f"invalid {active.name} timeline: {exc}") from exc
    meta_fn = getattr(active, "fingerprint_meta", None)
    meta = meta_fn() if callable(meta_fn) else {}
    request_config = {
        "provider": cfg.transcribe.provider,
        "model": active.model,
        "language": cfg.transcribe.language,
        **{key: value for key, value in meta.items() if key != "resolved_provider"},
        "timeline_sha256": file_hash(timeline),
    }
    transcript = Transcript(
        source_hash=evidence.source.content_hash,
        provider=active.name,
        model=active.model,
        language=_language(cfg),
        request_config=request_config,
        segments=segments,
        quality=[tail_issue] if tail_issue is not None else [],
    )
    return transcript, [timeline]


def save_external_transcript(
    project_root: Path,
    transcript: Transcript,
    *,
    input_sha256: str,
    force: bool = False,
    resume: bool = True,
) -> Transcript:
    """Persist a transcript produced outside the ASR workflow.

    The same overwrite protections as ASR apply: an identical re-import is
    returned from disk byte-for-byte, unsaved manual edits refuse replacement
    unless forced (with a backup), and the run checkpoint records the external
    inputs.  Audio is not required and ``transcript/chunks/`` belongs to the
    ASR workflow, so saved chunks are never touched here.
    """
    evidence: EvidenceManifest = manifest.load(project_root)
    state = checkpoint.load(project_root)
    if state is None:
        raise TranscriptError("run state missing; run `mediagist process` first")
    if transcript.source_hash != evidence.source.content_hash:
        raise TranscriptError(
            "external transcript source hash does not match the project source"
        )
    if not transcript.segments:
        raise TranscriptError("external transcript has no segments")

    fingerprint = stage_fingerprint(
        source=evidence.source,
        stage_config={
            "external": True,
            "provider": transcript.provider,
            "model": transcript.model,
            "language": transcript.language,
            "input_sha256": input_sha256,
        },
        extra={
            "segments": stable_hash(
                [
                    {
                        "start": segment.start_ms,
                        "end": segment.end_ms,
                        "text": segment.text,
                    }
                    for segment in transcript.segments
                ]
            ),
            "request_config": transcript.request_config,
        },
    )
    transcript_path = project_root / "transcript" / "transcript.json"
    if resume and not force and checkpoint.is_complete(
        project_root, state, "transcribe", fingerprint
    ):
        return Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8"))

    if transcript_path.is_file():
        existing = Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8"))
        _protect_manual_edits(project_root, transcript_path, existing, force)

    checkpoint.begin(project_root, state, "transcribe", fingerprint)
    try:
        transcript_path, plain_text_path = _write_transcript_files(project_root, transcript)
    except Exception as exc:
        checkpoint.fail(project_root, state, "transcribe", fingerprint, str(exc))
        raise
    checkpoint.complete(
        project_root,
        state,
        "transcribe",
        fingerprint,
        [transcript_path, plain_text_path],
    )
    return transcript
