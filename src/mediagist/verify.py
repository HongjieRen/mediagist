"""Read-only integrity checks for a mediagist project."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from . import checkpoint, knowledge as knowledge_mod, manifest, ocr as ocr_mod, revisions
from .fingerprint import source_matches
from .models import EvidenceManifest, KnowledgePackage, Transcript


@dataclass
class VerifyReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "errors": self.errors,
            "warnings": self.warnings,
            "checks": self.checks,
        }


def _check_manifest(root: Path, report: VerifyReport) -> EvidenceManifest | None:
    try:
        evidence = manifest.load(root)
    except Exception as exc:
        report.errors.append(f"manifest: {exc}")
        return None
    report.checks.append("manifest schema")

    if evidence.schema_version != 2:
        report.errors.append(f"manifest schema is {evidence.schema_version}, expected 2")

    source = Path(evidence.source.path)
    if not source.is_file():
        report.errors.append(f"source video is missing: {source}")
    else:
        matches, message = source_matches(evidence.source, source)
        if not matches:
            report.errors.append(f"source changed since processing: {message}")
        else:
            report.checks.append("source fingerprint")
    return evidence


def _check_audio(evidence: EvidenceManifest, root: Path, report: VerifyReport) -> None:
    if evidence.audio is None:
        report.warnings.append("no audio artifact recorded")
        return
    audio_path = root / evidence.audio.file
    if not audio_path.is_file():
        report.errors.append(f"audio file missing: {evidence.audio.file}")
        return
    if audio_path.stat().st_size == 0:
        report.errors.append(f"audio file is empty: {evidence.audio.file}")
    if abs(evidence.audio.duration_ms - evidence.source.duration_ms) > 2000:
        report.warnings.append(
            "audio duration differs from source by more than 2 seconds"
        )
    for interval in evidence.audio.speech_intervals:
        if interval.end_ms > evidence.audio.duration_ms + 1000:
            report.errors.append("speech interval extends beyond the audio track")
            break
    report.checks.append("audio artifact")


def _check_slides(evidence: EvidenceManifest, root: Path, report: VerifyReport) -> None:
    seen: set[str] = set()
    previous = -1
    for slide in evidence.slides:
        if slide.slide_id in seen:
            report.errors.append(f"duplicate slide id: {slide.slide_id}")
        seen.add(slide.slide_id)
        path = root / slide.file
        if not path.is_file():
            report.errors.append(f"slide image missing: {slide.file}")
        elif path.stat().st_size == 0:
            report.errors.append(f"slide image is empty: {slide.file}")
        if slide.ts_ms < previous:
            report.warnings.append(f"slides are not ordered at {slide.slide_id}")
        previous = slide.ts_ms
        if slide.ts_ms > evidence.duration_ms + 1000:
            report.errors.append(f"slide {slide.slide_id} is beyond source duration")
        if slide.status == "missing":
            report.warnings.append(
                f"slide {slide.slide_id} uses a low-resolution fallback"
            )
        if not slide.occurrences:
            report.warnings.append(f"slide {slide.slide_id} has no occurrences")
        occurrence_times = [item.ts_ms for item in slide.occurrences]
        if occurrence_times != sorted(occurrence_times):
            report.warnings.append(f"occurrences not sorted for {slide.slide_id}")
        for occurrence in slide.occurrences:
            if occurrence.ts_ms > evidence.duration_ms + 1000:
                report.errors.append(
                    f"occurrence of {slide.slide_id} is beyond source duration"
                )
            thumbnail = root / occurrence.thumbnail
            if not thumbnail.is_file():
                report.warnings.append(
                    f"occurrence thumbnail missing: {occurrence.thumbnail}"
                )
    report.checks.append(f"slides ({len(evidence.slides)})")


def _check_transcript(
    evidence: EvidenceManifest, root: Path, report: VerifyReport
) -> Transcript | None:
    path = root / "transcript" / "transcript.json"
    if not path.is_file():
        report.warnings.append("transcript not found; run `mediagist transcribe`")
        return None
    try:
        transcript = Transcript.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception as exc:
        report.errors.append(f"transcript: {exc}")
        return None
    if transcript.source_hash != evidence.source.content_hash:
        report.errors.append("transcript belongs to a different source")
    seen: set[str] = set()
    previous = -1
    for segment in transcript.segments:
        if segment.id in seen:
            report.errors.append(f"duplicate transcript id: {segment.id}")
        seen.add(segment.id)
        if segment.start_ms < previous:
            report.warnings.append(f"transcript is not ordered at {segment.id}")
        previous = segment.start_ms
        if segment.end_ms > evidence.duration_ms + 1000:
            report.errors.append(f"transcript {segment.id} is beyond source duration")
        if not segment.text.strip():
            report.warnings.append(f"transcript {segment.id} is empty")
    report.checks.append(f"transcript ({len(transcript.segments)} segments)")
    return transcript


def _check_knowledge(
    evidence: EvidenceManifest,
    transcript: Transcript | None,
    root: Path,
    report: VerifyReport,
    *,
    allow_stale_knowledge: bool = False,
) -> KnowledgePackage | None:
    path = root / "knowledge" / "knowledge.json"
    if not path.is_file():
        report.warnings.append("knowledge package not found; run `mediagist knowledge`")
        return None
    try:
        package = knowledge_mod.load(root)
    except Exception as exc:
        report.errors.append(f"knowledge: {exc}")
        return None
    if package.source_hash != evidence.source.content_hash:
        report.errors.append("knowledge package belongs to a different source")
    try:
        knowledge_mod.validate_current(root, package, evidence, transcript)
    except knowledge_mod.KnowledgeError as exc:
        if allow_stale_knowledge and package.mode == "enriched":
            report.checks.append("knowledge (kept stale semantic notes)")
            return None
        report.errors.append(f"knowledge: {exc}")
        return None
    if not package.units:
        report.warnings.append("knowledge package contains no units")
    report.checks.append(
        f"knowledge ({len(package.chapters)} chapters, {len(package.units)} units)"
    )
    return package


def _check_revisions(
    evidence: EvidenceManifest,
    transcript: Transcript | None,
    root: Path,
    report: VerifyReport,
) -> None:
    store = revisions.load(root, evidence.source.content_hash)
    if not store.revisions:
        return
    package = None
    if (root / "knowledge/knowledge.json").is_file():
        try:
            package = knowledge_mod.load(root)
        except Exception:
            package = None
    items = revisions.statuses(store, transcript, package)
    for item in items:
        if item.status == "orphaned":
            report.errors.append(
                f"revision {item.id} no longer matches rebuilt content: {item.value[:60]}"
            )
        elif item.status == "stale":
            report.warnings.append(
                f"revision {item.id} no longer matches the current transcript "
                f"text and was not applied: {item.value[:60]}"
            )
    if package is not None:
        for unit_id in revisions.uncovered_edits(package, store):
            report.errors.append(
                f"{unit_id} has manual edits that are not stored as revisions"
            )
    report.checks.append(f"revisions ({len(items)})")


def _check_run(root: Path, report: VerifyReport):
    try:
        state = checkpoint.load(root)
    except Exception as exc:
        report.errors.append(f"run state: {exc}")
        return None
    if state is None:
        report.errors.append("run.json is missing")
        return None
    for name, stage in state.stages.items():
        if stage.status == "failed":
            report.errors.append(f"stage {name} failed: {stage.error}")
        if stage.status == "running":
            report.errors.append(f"stage {name} is incomplete (running/interrupted)")
        if stage.status == "complete":
            for artifact in stage.outputs:
                path = root / artifact.path
                if not path.is_file() or path.stat().st_size == 0:
                    report.errors.append(f"stage {name} output missing or empty: {artifact.path}")
    report.checks.append(f"run state ({len(state.stages)} stages)")
    return state


def verify(project_root: Path, *, allow_stale_knowledge: bool = False) -> VerifyReport:
    report = VerifyReport()
    project_root = project_root.expanduser().resolve()
    if not project_root.is_dir():
        report.errors.append(f"project directory not found: {project_root}")
        return report

    state = _check_run(project_root, report)
    evidence = _check_manifest(project_root, report)
    if evidence is None:
        return report
    if state is not None and state.source.content_hash != evidence.source.content_hash:
        report.errors.append("run state belongs to a different source than manifest.json")
    _check_audio(evidence, project_root, report)
    _check_slides(evidence, project_root, report)
    transcript = _check_transcript(evidence, project_root, report)
    _check_revisions(evidence, transcript, project_root, report)
    if (project_root / "ocr/index.json").is_file():
        try:
            pages, quality = knowledge_mod._load_ocr(project_root, evidence)
            for issue in quality:
                if issue.code in {"ocr_source_mismatch", "ocr_image_mismatch", "ocr_artifact_missing"}:
                    report.errors.append(issue.message)
            report.checks.append(f"OCR ({len(pages)} pages)")
        except Exception as exc:
            report.errors.append(f"OCR: {exc}")
    if (project_root / ocr_mod.FRAME_OCR_DIR).is_dir():
        try:
            frame_pages, frame_quality = ocr_mod.load_frame_ocr(project_root, evidence)
            for issue in frame_quality:
                report.errors.append(issue.message)
            report.checks.append(f"HD frame OCR ({len(frame_pages)} frames)")
        except Exception as exc:
            report.errors.append(f"HD frame OCR: {exc}")
    package = _check_knowledge(
        evidence, transcript, project_root, report,
        allow_stale_knowledge=allow_stale_knowledge,
    )

    if package is not None:
        for name in ("notes.md", "index.html"):
            if not (project_root / "knowledge" / name).is_file():
                report.warnings.append(
                    f"export missing: knowledge/{name}; run `mediagist export`"
                )
    return report
