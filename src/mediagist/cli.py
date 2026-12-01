"""Typer CLI for evidence extraction and the study workspace."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional, cast

import typer
from rich.console import Console
from rich.table import Table

from . import __version__, export, knowledge, manifest, ocr as ocr_mod, revisions, transcribe as transcribe_mod
from . import enrich as enrich_mod
from . import project, verify as verify_mod
from .config import Config
from .models import Transcript
from .timeutil import ms_to_hms

app = typer.Typer(
    name="mediagist",
    help="Evidence-grounded learning material from long videos.",
    add_completion=False,
)
console = Console()


def _config(path: Optional[Path]) -> Config:
    return Config.load(path)


def _project_config(project_dir: Path, path: Optional[Path]) -> Config:
    """Load config, inheriting model/OCR choices saved by `process`.

    Explicit --config still wins; otherwise a later `transcribe`/`ocr` command
    should not silently switch models or re-enable OCR on every slide.
    """
    cfg = _config(path)
    if path is not None:
        return cfg
    try:
        evidence = manifest.load(project_dir)
    except Exception:
        return cfg
    for section in ("audio", "transcribe", "ocr"):
        saved = evidence.config.get(section, {})
        current = getattr(cfg, section)
        for key, value in saved.items():
            if hasattr(current, key):
                setattr(current, key, value)
    return cfg


def _handle(exc: Exception) -> None:
    console.print(f"[red]Error:[/red] {exc}")
    raise typer.Exit(1)


def _import_subtitles(
    project_dir: Path,
    subtitle_path: Path,
    *,
    force: bool,
    resume: bool,
    rolling_vtt: bool = False,
) -> None:
    """Import a local VTT/SRT file as the project transcript (no ASR)."""
    from .fingerprint import file_hash
    from .subtitles import load_subtitles

    try:
        evidence = manifest.load(project_dir)
        # One logical read: hash before and after parsing; a file that changes
        # mid-import is rejected instead of imported half-seen.
        before = file_hash(subtitle_path)
        segments = load_subtitles(
            subtitle_path, evidence.duration_ms, rolling_vtt=rolling_vtt
        )
        if file_hash(subtitle_path) != before:
            raise transcribe_mod.TranscriptError(
                "subtitle file changed while it was being imported"
            )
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
        transcript = transcribe_mod.save_external_transcript(
            project_dir, transcript, input_sha256=before, force=force, resume=resume
        )
    except Exception as exc:
        _handle(exc)
        return
    console.print(
        f"[green]✓[/green] {len(transcript.segments)} segments · "
        f"{transcript.provider} / {transcript.model}"
    )
    console.print(f"  {project_dir / 'transcript' / 'transcript.json'}")


import_app = typer.Typer(help="Import externally produced transcripts.")
app.add_typer(import_app, name="import")


terms_app = typer.Typer(help="OCR-backed term suggestions; every change needs review.")
app.add_typer(terms_app, name="terms")

models_app = typer.Typer(help="Inspect and download optional local models.")
app.add_typer(models_app, name="models")


@models_app.command("status")
def models_status(
    model_dir: Optional[Path] = typer.Option(None, "--model-dir", help="SenseVoice model directory"),
) -> None:
    """Show local optional ASR model readiness."""
    from . import asr_sensevoice

    status = asr_sensevoice.sensevoice_status(model_dir)
    table = Table(title="Optional local ASR models")
    table.add_column("Item")
    table.add_column("Value")
    table.add_row(
        "sherpa-onnx",
        "[green]installed[/green]" if status["package_installed"] else "[yellow]not installed[/yellow]",
    )
    table.add_row("SenseVoice dir", status["model_dir"])
    table.add_row(
        "SenseVoiceSmall",
        "[green]ready[/green]" if status["ready"] else "[yellow]missing[/yellow]",
    )
    console.print(table)


@models_app.command("download")
def models_download(
    target: str = typer.Argument(..., help="Model bundle to download: sensevoice"),
    model_dir: Optional[Path] = typer.Option(None, "--dir", help="Destination directory"),
    force: bool = typer.Option(False, "--force", help="Re-download even if checksum matches"),
) -> None:
    """Explicitly download and SHA-256-verify an optional local model bundle."""
    if target.strip().lower() != "sensevoice":
        _handle(ValueError(f"unknown model bundle {target!r}; supported: sensevoice"))
        return
    from . import asr_sensevoice

    try:
        result = asr_sensevoice.download_sensevoice(model_dir, force=force)
    except Exception as exc:
        _handle(exc)
        return
    verb = "downloaded" if result["downloaded"] else "already verified"
    console.print(f"[green]✓[/green] sensevoice {verb}")
    console.print(f"  {result['model_dir']}")


@terms_app.command("suggest")
def terms_suggest(
    project_dir: Path = typer.Argument(..., help="Output directory from `process`"),
) -> None:
    """Generate or refresh OCR-backed term suggestions."""
    from . import suggest as suggest_mod

    try:
        items = suggest_mod.refresh(project_dir)
    except Exception as exc:
        _handle(exc)
        return
    console.print(f"[green]✓[/green] {len(items)} suggestions")
    for item in items[:10]:
        console.print(
            f"  [{item.risk}] {ms_to_hms(item.at_ms)} "
            f"{item.before} → {item.after} · {item.slide_id}"
        )
    if len(items) > 10:
        console.print(f"  … {len(items) - 10} more in the workspace")


@import_app.command("course2md")
def import_course2md_cmd(
    note_dir: Path = typer.Argument(..., help="course2md published note directory"),
    media: Path = typer.Option(..., "--media", help="Source video the note belongs to"),
    output_dir: Path = typer.Option(..., "--output", "-o", help="mediagist project directory"),
    receipt: Optional[Path] = typer.Option(
        None, "--receipt", help="Task run.json used to verify the media binding"
    ),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Import a course2md raw timeline as the project transcript."""
    from .importers import course2md as course2md_importer

    cfg = _config(config_file)
    try:
        transcript = course2md_importer.import_course2md(
            note_dir, media, output_dir, cfg, receipt=receipt
        )
    except Exception as exc:
        _handle(exc)
        return
    console.print(
        f"[green]✓[/green] {len(transcript.segments)} segments · "
        f"{transcript.provider} / {transcript.model}"
    )
    console.print(f"  {output_dir / 'transcript' / 'transcript.json'}")


@app.command()
def info(video: Path = typer.Argument(..., help="Input video file")) -> None:
    """Show source stream information."""
    if not video.exists():
        _handle(FileNotFoundError(f"video not found: {video}"))
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        _handle(RuntimeError(result.stderr.strip() or "ffprobe failed"))
    import json

    data = json.loads(result.stdout)
    fmt = data.get("format", {})
    duration = float(fmt.get("duration", 0) or 0)
    size_gb = int(fmt.get("size", 0) or 0) / 1024**3
    console.print(f"\n[bold]{video.name}[/bold]")
    console.print(f"  Duration: {ms_to_hms(int(duration * 1000))} ({duration:.1f}s)")
    console.print(f"  Size:     {size_gb:.2f} GB")
    for stream in data.get("streams", []):
        console.print(
            f"  Stream:   [{stream.get('codec_type', '?')}] "
            f"{stream.get('codec_name', '?')} "
            f"start={stream.get('start_time', '?')}"
        )


@app.command()
def process(
    video: Path = typer.Argument(..., help="Input video file"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o"),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c"),
    resume: bool = typer.Option(True, "--resume/--no-resume", help="Reuse valid stages"),
    force: bool = typer.Option(False, "--force", help="Allow rebuilding a legacy/other-source directory"),
    skip_audio: bool = typer.Option(False, "--skip-audio"),
    skip_slides: bool = typer.Option(False, "--skip-slides"),
    profile: Optional[str] = typer.Option(
        None, "--profile", help="slides (PPT-heavy) or talk (camera/TV-heavy)"
    ),
) -> None:
    """Extract continuous audio, speech intervals, slides and evidence manifest."""
    cfg = _config(config_file)
    if profile:
        try:
            cfg.apply_profile(profile)
        except ValueError as exc:
            _handle(exc)
            return
    out = output_dir or video.parent / f"{video.stem}_extracted"
    try:
        evidence = project.process(
            video,
            out,
            cfg,
            resume=resume,
            force=force,
            skip_audio=skip_audio,
            skip_slides=skip_slides,
            progress=lambda message: console.print(f"[cyan]▶[/cyan] {message}"),
        )
    except Exception as exc:
        _handle(exc)
        return

    table = Table(title="Evidence extracted")
    table.add_column("Item")
    table.add_column("Value")
    table.add_row("Output", str(out))
    table.add_row("Duration", ms_to_hms(evidence.duration_ms))
    if evidence.audio:
        table.add_row(
            "Audio",
            f"{evidence.audio.file} · speech {evidence.audio.speech_ratio:.1%}",
        )
    table.add_row("Slides", str(len(evidence.slides)))
    table.add_row("Manifest", str(out / "manifest.json"))
    console.print(table)
    for issue in evidence.quality:
        style = "red" if issue.severity == "error" else "yellow"
        console.print(f"[{style}]{issue.severity}:[/{style}] {issue.message}")


@app.command()
def transcribe(
    project_dir: Path = typer.Argument(..., help="Output directory from `process`"),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c"),
    provider: Optional[str] = typer.Option(
        None, "--provider", help="auto, course2md, mlx-whisper, or sensevoice"
    ),
    model: Optional[str] = typer.Option(None, "--model", help="MLX Whisper model or local path"),
    model_dir: Optional[Path] = typer.Option(
        None, "--model-dir", help="Local directory for SenseVoiceSmall ONNX + silero_vad.onnx"
    ),
    language: Optional[str] = typer.Option(None, "--language", help="zh, en, ja, ko, yue, or auto"),
    from_subtitles: Optional[Path] = typer.Option(
        None, "--from-subtitles", help="Import a local VTT/SRT file instead of running ASR"
    ),
    rolling_vtt: bool = typer.Option(
        False,
        "--rolling-vtt",
        help="Deduplicate rolling YouTube-style auto captions (VTT only, with --from-subtitles)",
    ),
    force: bool = typer.Option(False, "--force"),
    resume: bool = typer.Option(True, "--resume/--no-resume"),
) -> None:
    """Transcribe the continuous audio into timestamped segments."""
    if from_subtitles is not None:
        if provider or model or model_dir or language:
            _handle(transcribe_mod.TranscriptError(
                "--from-subtitles cannot be combined with --provider/--model/--model-dir/--language"
            ))
            return
        _import_subtitles(
            project_dir, from_subtitles,
            force=force, resume=resume, rolling_vtt=rolling_vtt,
        )
        return
    if rolling_vtt:
        _handle(transcribe_mod.TranscriptError("--rolling-vtt requires --from-subtitles"))
        return
    cfg = _project_config(project_dir, config_file)
    if config_file is None:
        transcript_path = project_dir / "transcript" / "transcript.json"
        if transcript_path.is_file():
            try:
                existing = Transcript.model_validate_json(
                    transcript_path.read_text(encoding="utf-8")
                )
                # Inherit saved choices only from an earlier ASR run; an
                # external import (subtitle/course2md) must not turn into an
                # ASR provider/model default.
                if existing.provider in {
                    "auto",
                    "course2md-asr",
                    "mlx-whisper",
                    "mlx_whisper",
                    "sensevoice",
                    "sherpa-onnx",
                    "sherpa_onnx",
                }:
                    saved = existing.request_config or {}
                    if provider is None and saved.get("provider"):
                        cfg.transcribe.provider = saved["provider"]
                    if model is None and existing.provider in {"auto", "mlx-whisper", "mlx_whisper"}:
                        cfg.transcribe.model = saved.get("model", existing.model)
                    if language is None:
                        cfg.transcribe.language = saved.get("language", existing.language or "auto")
            except Exception:
                pass
    if provider:
        cfg.transcribe.provider = provider
    if model:
        cfg.transcribe.model = model
    if model_dir is not None:
        cfg.sensevoice.model_dir = str(model_dir)
    if language:
        cfg.transcribe.language = language
    try:
        transcript = transcribe_mod.transcribe_project(
            project_dir, cfg, force=force, resume=resume,
            progress=lambda message: console.print(f"[dim]{message}[/dim]"),
        )
    except Exception as exc:
        _handle(exc)
        return
    console.print(
        f"[green]✓[/green] {len(transcript.segments)} segments · "
        f"{transcript.provider} / {transcript.model} · "
        f"language={transcript.language or 'unknown'}"
    )
    console.print(f"  {project_dir / 'transcript' / 'transcript.json'}")


@app.command()
def ocr(
    project_dir: Path = typer.Argument(..., help="Output directory from `process`"),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c"),
    provider: Optional[str] = typer.Option(None, "--provider", help="auto, vision, or paddleocr"),
    max_slides: Optional[int] = typer.Option(
        None, "--max-slides", help="Limit OCR to the most visible N slides (0 = all)"
    ),
    reading_hd: bool = typer.Option(
        False, "--reading-hd", help="Extract HD frames and run OCR for reading-view images"
    ),
    scope: Optional[str] = typer.Option(
        None, "--scope", help="primary or shown (requires --reading-hd; default primary)"
    ),
    at_ms: Optional[int] = typer.Option(
        None, "--at-ms", help="Extract one HD frame at this measured sample timestamp (ms) and run OCR"
    ),
    slide_id: Optional[str] = typer.Option(
        None, "--slide-id", help="Optional slide ID to pair with --at-ms"
    ),
    force: bool = typer.Option(False, "--force"),
    resume: bool = typer.Option(True, "--resume/--no-resume"),
) -> None:
    """Recognize text on representative slides or on-demand HD reading frames."""
    if reading_hd and at_ms is not None:
        _handle(ocr_mod.OcrError("--reading-hd cannot be combined with --at-ms"))
        return
    if scope is not None and not reading_hd:
        _handle(ocr_mod.OcrError("--scope requires --reading-hd"))
        return
    if slide_id is not None and at_ms is None:
        _handle(ocr_mod.OcrError("--slide-id requires --at-ms"))
        return
    cfg = _project_config(project_dir, config_file)
    if provider:
        cfg.ocr.provider = provider
    if max_slides is not None:
        cfg.ocr.max_slides = max_slides
    try:
        if reading_hd:
            result = ocr_mod.ocr_reading_hd(
                project_dir,
                cfg,
                scope=scope or "primary",
                force=force,
                progress=lambda msg: console.print(f"[dim]{msg}[/dim]"),
            )
            console.print(
                f"[green]✓[/green] HD OCR ({result.get('scope', 'primary')}) processed "
                f"{result['processed']}/{result['total']} "
                f"reading images ({result['cached']} cached, engine={result['engine']})"
            )
            for item in result.get("rejected", []):
                console.print(
                    f"[yellow]skipped:[/yellow] {item['slide_id']} @ {item['at_ms']}ms "
                    "— re-extracted frame differs from the measured sample"
                )
            return
        if at_ms is not None:
            frame = ocr_mod.ocr_frame(
                project_dir, cfg, at_ms=at_ms, slide_id=slide_id, force=force
            )
            from . import reading as reading_mod

            reading_mod.build(project_dir)
            console.print(
                f"[green]✓[/green] HD frame OCR {frame['slide_id']} @ {frame['at_ms']}ms "
                f"({len(frame['lines'])} lines, engine={frame['engine']}, "
                f"{'cached' if frame.get('cached') else 'fresh'})"
            )
            return
        result = ocr_mod.ocr_project(project_dir, cfg, force=force, resume=resume)
    except Exception as exc:
        _handle(exc)
        return
    console.print(f"[green]✓[/green] OCR wrote {result['slides']} slide files")
    for warning in result["warnings"]:
        console.print(f"[yellow]warning:[/yellow] {warning['message']}")


@app.command(name="knowledge")
def knowledge_cmd(
    project_dir: Path = typer.Argument(..., help="Output directory from `process`"),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c"),
    enrich: bool = typer.Option(
        False, "--enrich/--skeleton", help="Use the configured model backend for semantic chapters"
    ),
    backend: Optional[str] = typer.Option(None, "--backend", help="local or cloud"),
    model: Optional[str] = typer.Option(None, "--model"),
    base_url: Optional[str] = typer.Option(None, "--base-url"),
    max_calls: Optional[int] = typer.Option(None, "--max-calls"),
    input_mode: Optional[str] = typer.Option(
        None, "--input-mode", help="text (transcript+OCR) or multimodal (with keyframe images)"
    ),
    force: bool = typer.Option(False, "--force"),
) -> None:
    """Build the study manual: evidence-only skeleton, or model-enriched chapters."""
    cfg = _config(config_file)
    if backend:
        cfg.enrich.backend = backend
    if model:
        cfg.enrich.model = model
    if base_url:
        cfg.enrich.base_url = base_url
    if max_calls is not None:
        cfg.enrich.max_calls = max_calls
    if input_mode is not None:
        normalized = input_mode.strip().lower()
        if normalized not in {"text", "multimodal"}:
            _handle(ValueError(f"invalid --input-mode {input_mode!r}; expected text or multimodal"))
            return
        cfg.enrich.input_mode = normalized  # type: ignore[assignment]
    provider = None
    if enrich:
        try:
            provider = enrich_mod.resolve_provider(cfg)
        except Exception as exc:
            _handle(exc)
            return
    try:
        package = knowledge.build(
            project_dir, force=force, provider=provider, cfg=cfg
        )
    except Exception as exc:
        _handle(exc)
        return
    console.print(
        f"[green]✓[/green] {len(package.chapters)} chapters · "
        f"{len(package.units)} units · mode={package.mode}"
    )
    console.print(f"  {project_dir / 'knowledge' / 'knowledge.json'}")


revisions_app = typer.Typer(help="List, add, delete or prune stable-identity corrections.")
app.add_typer(revisions_app, name="revisions")


@revisions_app.command("list")
def revisions_list(project_dir: Path = typer.Argument(...)) -> None:
    """Show every correction and whether it still matches current content."""
    store = revisions.load(project_dir)
    transcript = revisions._read_transcript(project_dir)
    package = revisions._read_package(project_dir)
    for item in revisions.statuses(store, transcript, package):
        console.print(
            f"[bold]{item.id}[/bold] {item.kind}/{item.field} "
            f"[{'green' if item.status == 'active' else 'yellow'}]{item.status}"
            f"[/] → {item.value[:60]}"
        )


@revisions_app.command("add")
def revisions_add(
    project_dir: Path = typer.Argument(...),
    kind: str = typer.Option(..., "--kind", help="transcript | unit | chapter | bookmark"),
    key: str = typer.Option(..., "--key"),
    field: str = typer.Option(..., "--field", help="text | title | summary | detail | note"),
    value: str = typer.Option(..., "--value"),
    note: Optional[str] = typer.Option(None, "--note"),
    expected_base: Optional[str] = typer.Option(
        None, "--expected-base",
        help="Refuse the edit unless the current transcript base text matches exactly",
    ),
) -> None:
    """Store a correction against current content."""
    try:
        revision = revisions.add_edit(
            project_dir,
            kind=cast(revisions.TargetKind, kind),
            key=key,
            field=cast(revisions.TargetField, field),
            value=value,
            note=note,
            expected_base=expected_base,
        )
    except Exception as exc:
        _handle(exc)
        return
    console.print(f"[green]✓[/green] {revision.id} stored")


@revisions_app.command("delete")
def revisions_delete(
    project_dir: Path = typer.Argument(...),
    revision_id: str = typer.Option(..., "--id"),
) -> None:
    """Remove a stored correction."""
    if revisions.delete_edit(project_dir, revision_id):
        console.print(f"[green]✓[/green] removed {revision_id}")
    else:
        _handle(KeyError(f"revision not found: {revision_id}"))


@revisions_app.command("prune")
def revisions_prune(
    project_dir: Path = typer.Argument(...),
    yes: bool = typer.Option(False, "--yes", help="Remove orphaned corrections"),
) -> None:
    """Remove corrections that no longer match rebuilt content."""
    store = revisions.load(project_dir)
    items = revisions.statuses(
        store, revisions._read_transcript(project_dir), revisions._read_package(project_dir)
    )
    orphans = [item for item in items if item.status == "orphaned"]
    if not orphans:
        console.print("no orphaned corrections")
        return
    if not yes:
        for item in orphans:
            console.print(f"orphaned: {item.id} → {item.value[:60]}")
        console.print("rerun with --yes to remove them")
        return
    for item in orphans:
        revisions.remove(store, item.id)
    revisions.save(project_dir, store)
    console.print(f"[green]✓[/green] removed {len(orphans)} orphaned corrections")


@revisions_app.command("replace")
def revisions_replace(
    project_dir: Path = typer.Argument(...),
    find: str = typer.Option(..., "--find", help="Exact text to search across transcript"),
    replace: str = typer.Option(..., "--replace", help="Replacement text"),
    ignore_case: bool = typer.Option(False, "--ignore-case", help="Case-insensitive match"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview matches without saving"),
    note: Optional[str] = typer.Option(None, "--note"),
) -> None:
    """Preview or apply a batch term replacement across all transcript segments."""
    try:
        if dry_run:
            preview = revisions.preview_transcript_replace(
                project_dir, find, replace, case_sensitive=not ignore_case
            )
            console.print(f"{preview['count']} segments matched")
            for item in preview["matches"][:20]:
                console.print(f"  {item['segment_id']}: {item['before']} -> {item['after']}")
            return
        res = revisions.apply_transcript_replace(
            project_dir, find, replace, case_sensitive=not ignore_case, note=note
        )
    except Exception as exc:
        _handle(exc)
        return
    console.print(f"[green]✓[/green] {res['applied']} segments updated (batch={res['batch_id']})")


@revisions_app.command("undo-batch")
def revisions_undo_batch(
    project_dir: Path = typer.Argument(...),
    batch_id: str = typer.Argument(..., help="Batch id returned by `revisions replace`"),
) -> None:
    """Undo all corrections created in one batch."""
    try:
        removed = revisions.delete_batch(project_dir, batch_id)
    except Exception as exc:
        _handle(exc)
        return
    console.print(f"[green]✓[/green] removed {removed} revisions from {batch_id}")


@app.command()
def serve(
    root: Path = typer.Option(Path("."), "--root", help="Directory containing project folders"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port"),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c"),
    course2md_root: Optional[Path] = typer.Option(
        None, "--course2md-root", help="Optional course2md notes folder to browse in the workspace"
    ),
    no_open: bool = typer.Option(False, "--no-open"),
) -> None:
    """Open the local study workspace (import, read, correct, export)."""
    from . import serve as serve_mod

    try:
        serve_mod.run(
            root, host=host, port=port, config_file=config_file,
            course2md_root=course2md_root,
            open_browser=not no_open,
        )
    except Exception as exc:
        _handle(exc)


@app.command(name="export")
def export_cmd(
    project_dir: Path = typer.Argument(..., help="Output directory from `process`"),
    reading_only: bool = typer.Option(
        False, "--reading-only", help="Rebuild only the reading view (no knowledge package needed)"
    ),
) -> None:
    """Write Markdown notes and the offline HTML evidence viewer."""
    try:
        if reading_only:
            paths = export.export_reading(project_dir)
        else:
            paths = export.export_all(project_dir)
    except Exception as exc:
        _handle(exc)
        return
    console.print("[green]✓[/green] exports written")
    for name, path in paths.items():
        console.print(f"  {name}: {path}")


@app.command()
def verify(project_dir: Path = typer.Argument(..., help="Output directory to check")) -> None:
    """Check schema, evidence references, time ranges and artifacts."""
    report = verify_mod.verify(project_dir)
    for check in report.checks:
        console.print(f"[green]ok[/green] {check}")
    for warning in report.warnings:
        console.print(f"[yellow]warning[/yellow] {warning}")
    for error in report.errors:
        console.print(f"[red]error[/red] {error}")
    if not report.ok:
        raise typer.Exit(1)
    console.print("[green]verification passed[/green]")


@app.command()
def doctor() -> None:
    """Report available media tools and optional model providers."""
    table = Table(title=f"mediagist {__version__} · environment")
    table.add_column("Check")
    table.add_column("Status")
    for name in ("ffmpeg", "ffprobe"):
        path = shutil.which(name)
        table.add_row(name, path or "[red]missing[/red]")
    for module, label in (
        ("cv2", "opencv"),
        ("numpy", "numpy"),
        ("pydantic", "pydantic"),
        ("mlx_whisper", "mlx-whisper (ASR)"),
        ("sherpa_onnx", "sherpa-onnx (SenseVoice ASR)"),
        ("paddleocr", "paddleocr (OCR)"),
        ("paddle", "paddlepaddle (OCR engine)"),
    ):
        try:
            imported = __import__(module)
            version = getattr(imported, "__version__", "installed")
            table.add_row(label, f"ok ({version})")
        except Exception:
            table.add_row(label, "[yellow]not installed[/yellow]")
    from . import asr_sensevoice, ocr_vision

    sv = asr_sensevoice.sensevoice_status()
    table.add_row(
        "SenseVoiceSmall weights",
        f"[green]ready[/green] ({sv['model_dir']})"
        if sv["files"]["model"]
        else f"[yellow]missing[/yellow] ({sv['model_dir']})",
    )
    vs = ocr_vision.vision_status()
    table.add_row(
        "Apple Vision (OCR)",
        f"[green]ready[/green] ({'cached' if vs['binary_cached'] else 'swiftc'})"
        if vs["available"]
        else f"[yellow]unavailable[/yellow] ({vs['platform']})",
    )
    console.print(table)


if __name__ == "__main__":
    app()
