"""Speech recognition adapters and transcript generation.

The default provider is MLX Whisper on Apple Silicon.  A provider is never
fabricated: if its dependency or model is unavailable, the command fails with
actionable instructions and leaves existing evidence untouched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from . import audio as audio_mod
from . import checkpoint, manifest, revisions
from .config import Config
from .fingerprint import file_hash, stage_fingerprint
from .models import (
    EvidenceManifest,
    QualityIssue,
    Transcript,
    TranscriptSegment,
)
from .timeutil import ms_to_hms


class TranscriptError(RuntimeError):
    pass


class AsrProvider(Protocol):
    name: str
    model: str

    def transcribe(self, path: Path, language: str | None) -> tuple[list[dict], str | None]:
        """Return ``([{start_ms,end_ms,text}], detected_language)`` for one chunk."""


class MlxWhisperProvider:
    name = "mlx-whisper"

    def __init__(self, model: str) -> None:
        try:
            import mlx_whisper  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on host
            raise TranscriptError(
                "mlx-whisper is not installed. Install it in an isolated environment "
                "with: python -m pip install mlx-whisper"
            ) from exc
        self.model = model

    def transcribe(self, path: Path, language: str | None) -> tuple[list[dict], str | None]:
        import mlx_whisper

        kwargs = {
            "path_or_hf_repo": self.model,
            "word_timestamps": False,
        }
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


def resolve_provider(cfg: Config) -> AsrProvider:
    provider = cfg.transcribe.provider.lower()
    if provider in {"auto", "mlx-whisper", "mlx_whisper"}:
        return MlxWhisperProvider(cfg.transcribe.model)
    raise TranscriptError(
        f"unsupported ASR provider {cfg.transcribe.provider!r}; "
        "supported: auto, mlx-whisper"
    )


def _language(cfg: Config) -> str | None:
    value = cfg.transcribe.language.strip()
    return None if value in {"", "auto"} else value


def transcribe_project(
    project_root: Path,
    cfg: Config,
    *,
    provider: AsrProvider | None = None,
    force: bool = False,
    resume: bool = True,
) -> Transcript:
    evidence: EvidenceManifest = manifest.load(project_root)
    if evidence.audio is None:
        raise TranscriptError("manifest has no audio track; run `mediagist process` first")

    audio_path = project_root / evidence.audio.file
    if not audio_path.is_file():
        raise TranscriptError(f"audio file missing: {audio_path}")

    fingerprint = stage_fingerprint(
        source=evidence.source,
        stage_config={**cfg.section("transcribe"), "chunk_minutes": cfg.audio.chunk_minutes},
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

    checkpoint.begin(project_root, state, "transcribe", fingerprint)

    try:
        active = provider or resolve_provider(cfg)
        language = _language(cfg)
        chunks = audio_mod.make_chunks(
            project_root,
            evidence.audio,
            cfg.audio,
            force=force,
        )
        segments: list[TranscriptSegment] = []
        detected_language: str | None = None
        quality: list[QualityIssue] = []

        for index, chunk in enumerate(chunks):
            chunk_path = project_root / chunk["file"]
            try:
                raw_segments, chunk_language = active.transcribe(chunk_path, language)
            except Exception as exc:
                raise TranscriptError(
                    f"transcription failed for chunk {index} ({chunk['file']}): {exc}"
                ) from exc
            detected_language = detected_language or chunk_language
            offset = int(chunk["start_ms"])
            for raw in raw_segments:
                start = max(0, offset + int(raw["start_ms"]))
                end = max(start, offset + int(raw["end_ms"]))
                text = str(raw["text"]).strip()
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
        transcript = Transcript(
            source_hash=evidence.source.content_hash,
            provider=active.name,
            model=active.model,
            language=detected_language,
            request_config={
                "provider": cfg.transcribe.provider,
                "model": cfg.transcribe.model,
                "language": cfg.transcribe.language,
            },
            segments=segments,
            quality=quality,
        )
        checkpoint.atomic_write_json(
            transcript_path, transcript.model_dump(mode="json")
        )
        plain_text_path = project_root / "transcript" / "transcript.txt"
        plain_text_path.parent.mkdir(parents=True, exist_ok=True)
        with plain_text_path.open("w", encoding="utf-8") as handle:
            for segment in segments:
                handle.write(
                    f"[{ms_to_hms(segment.start_ms)} - {ms_to_hms(segment.end_ms)}] "
                    f"{segment.text}\n"
                )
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
