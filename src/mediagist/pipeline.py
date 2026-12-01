"""One processing flow shared by `mediagist run` and the workspace import job.

process -> transcript (ASR, local subtitles, or none) -> OCR -> knowledge ->
exports -> verify.  Every stage keeps its own checkpoint, so a re-run after a
failure or cancellation resumes instead of starting over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import export, knowledge, manifest, project
from . import ocr as ocr_mod
from . import transcribe as transcribe_mod
from . import verify as verify_mod
from .config import Config
from .fingerprint import file_hash
from .models import EvidenceManifest, Transcript

ASR_NONE = "none"


class PipelineCancelled(RuntimeError):
    pass


class PipelineError(RuntimeError):
    pass


@dataclass
class PipelineOptions:
    asr: str = "auto"  # an ASR provider name, or "none" (also used with subtitles)
    language: str | None = None
    subtitles: Path | None = None
    rolling_vtt: bool = False
    ocr: bool | None = None  # None: run when an OCR engine is available
    ocr_provider: str | None = None
    profile: str | None = None
    force: bool = False  # rebuild a directory made from another source (process --force)


@dataclass
class PipelineResult:
    evidence: EvidenceManifest
    exports: dict[str, str]
    warnings: list[str] = field(default_factory=list)


def import_subtitles(
    project_dir: Path,
    subtitle_path: Path,
    *,
    rolling_vtt: bool = False,
    force: bool = False,
    resume: bool = True,
) -> Transcript:
    """Store a local VTT/SRT file as the project transcript (no ASR)."""
    from .subtitles import load_subtitles

    subtitle_path = subtitle_path.expanduser()
    evidence = manifest.load(project_dir)
    # One logical read: hash before and after parsing; a file that changes
    # mid-import is rejected instead of imported half-seen.
    before = file_hash(subtitle_path)
    segments = load_subtitles(subtitle_path, evidence.duration_ms, rolling_vtt=rolling_vtt)
    if file_hash(subtitle_path) != before:
        raise transcribe_mod.TranscriptError("subtitle file changed while it was being imported")
    request_config: dict[str, object] = {
        "subtitle_file": subtitle_path.name,
        "subtitle_sha256": before,
    }
    if rolling_vtt:
        # Part of the resume fingerprint: toggling the flag re-imports.
        request_config["subtitle_rolling_vtt"] = True
    transcript = Transcript(
        source_hash=evidence.source.content_hash,
        provider="subtitle",
        model="本地字幕",
        language=None,
        request_config=request_config,
        segments=segments,
    )
    return transcribe_mod.save_external_transcript(
        project_dir, transcript, input_sha256=before, force=force, resume=resume
    )


def _ocr_engine(cfg: Config) -> Any | None:
    try:
        return ocr_mod.resolve_provider(cfg)
    except ocr_mod.OcrError:
        return None


def run_pipeline(
    video: Path,
    output_dir: Path,
    cfg: Config,
    options: PipelineOptions,
    *,
    enrich_provider: Any = None,
    progress: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> PipelineResult:
    """Run every stage for *video* into *output_dir*; resumes finished stages.

    ``enrich_provider`` is the cloud/local model backend for semantic
    chapters, resolved by the caller (who owns the consent to upload);
    ``None`` builds the evidence-only skeleton.
    """
    cfg = cfg.model_copy(deep=True)
    warnings: list[str] = []

    def say(message: str) -> None:
        if progress is not None:
            progress(message)

    def check() -> None:
        if cancelled is not None and cancelled():
            raise PipelineCancelled("processing cancelled; finished stages are kept")

    if options.profile:
        cfg.apply_profile(options.profile)
    asr = (options.asr or "auto").strip().lower()
    if asr != ASR_NONE:
        cfg.transcribe.provider = asr
    if options.language:
        cfg.transcribe.language = options.language
    if options.ocr_provider:
        cfg.ocr.provider = options.ocr_provider
    output_dir = output_dir.expanduser().resolve()

    say("extracting evidence")
    evidence = project.process(video, output_dir, cfg, force=options.force, progress=say)
    check()

    if options.subtitles is not None:
        say("importing subtitles")
        import_subtitles(
            output_dir, options.subtitles,
            rolling_vtt=options.rolling_vtt, force=options.force,
        )
    elif asr != ASR_NONE:
        if evidence.audio is None:
            warnings.append("no audio track; transcription skipped")
        else:
            say("transcribing audio")
            transcribe_mod.transcribe_project(
                output_dir, cfg, cancelled=cancelled, progress=say,
            )
    check()

    visible = [slide for slide in evidence.slides if slide.status != "filtered"]
    if options.ocr is not False and visible:
        explicit_ocr = (
            bool(options.ocr)
            or options.ocr_provider is not None
            or cfg.ocr.provider.strip().lower() != "auto"
        )
        engine = ocr_mod.resolve_provider(cfg) if explicit_ocr else _ocr_engine(cfg)
        if engine is None:
            warnings.append(
                "no OCR engine installed; slide text was not read "
                "(install the ocr extra, or use Apple Vision on macOS)"
            )
        else:
            say("reading slides")
            ocr_mod.ocr_project(output_dir, cfg, provider=engine)
    check()

    say("organizing knowledge")
    knowledge.build(output_dir, provider=enrich_provider, cfg=cfg, cancelled=cancelled)
    check()
    say("writing exports")
    paths = export.export_all(output_dir)

    say("verifying")
    report = verify_mod.verify(output_dir)
    if not report.ok:
        raise PipelineError("verification failed: " + "; ".join(report.errors[:5]))
    return PipelineResult(
        evidence=manifest.load(output_dir),
        exports=paths,
        warnings=warnings + list(report.warnings),
    )


def inherit_project_config(
    cfg: Config, project_dir: Path, sections: tuple[str, ...] = ("audio", "transcribe", "ocr")
) -> Config:
    """Overlay the choices `process` saved for *project_dir* onto *cfg* (in place).

    A later stage then keeps the project's chunking, ASR and OCR settings
    instead of silently switching to the current defaults.
    """
    try:
        evidence = manifest.load(project_dir)
    except Exception:
        return cfg
    for section in sections:
        saved = evidence.config.get(section, {})
        current = getattr(cfg, section)
        for key, value in saved.items():
            if hasattr(current, key):
                setattr(current, key, value)
    return cfg


def refresh_reading(project_dir: Path) -> dict[str, str] | None:
    """Rebuild the reading view after a transcript/OCR change; None if not built yet."""
    if not (project_dir / "knowledge" / "reading.html").is_file():
        return None
    return export.export_reading(project_dir)
