"""Typer CLI for evidence extraction and the study workspace."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional, TypeVar, cast

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from . import __version__, export, knowledge, ocr as ocr_mod, revisions, transcribe as transcribe_mod
from . import enrich as enrich_mod
from . import manifest, pipeline, project, verify as verify_mod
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
    return pipeline.inherit_project_config(cfg, project_dir)


T = TypeVar("T")
YES_OPTION = typer.Option(False, "--yes", "-y", help="Download missing models without asking")


def _with_download_consent(action: Callable[[], T], cfg: Config, yes: bool) -> T:
    """Run *action*; if it needs a model download, ask once and run it again."""
    from .downloads import ModelDownloadRequired

    try:
        return action()
    except ModelDownloadRequired as exc:
        info = exc.as_dict()
        console.print(
            f"[yellow]{escape(info['engine'])} needs the model {escape(info['model'])} "
            f"({escape(info['size'])}) from {escape(info['source'])}.[/yellow]"
        )
        if not yes:
            if not sys.stdin.isatty():
                raise RuntimeError("not downloading without consent; re-run with --yes") from exc
            if not typer.confirm("Download it now?", default=False):
                raise RuntimeError("model download declined") from exc
        cfg.downloads.allow_model_downloads = True
        return action()


def _handle(exc: Exception) -> None:
    # escape(): messages name extras and config tables such as [asr] or [course2md].
    console.print(f"[red]Error:[/red] {escape(str(exc))}")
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
    try:
        transcript = pipeline.import_subtitles(
            project_dir, subtitle_path, rolling_vtt=rolling_vtt, force=force, resume=resume
        )
    except Exception as exc:
        _handle(exc)
        return
    console.print(
        f"[green]✓[/green] {len(transcript.segments)} segments · "
        f"{transcript.provider} / {transcript.model}"
    )
    console.print(f"  {project_dir / 'transcript' / 'transcript.json'}")
    _refresh_reading(project_dir)


def _refresh_reading(project_dir: Path) -> None:
    """Keep the reading view in step with a new transcript or OCR result."""
    try:
        paths = pipeline.refresh_reading(project_dir)
    except Exception as exc:  # the stage itself succeeded; say so and move on
        console.print(f"[yellow]warning:[/yellow] reading view not refreshed: {escape(str(exc))}")
        return
    if paths is not None:
        console.print(
            f"[dim]reading view refreshed: {paths['reading_html']} "
            "(run `mediagist knowledge` to update the notes)[/dim]"
        )


import_app = typer.Typer(help="Import externally produced transcripts.")
app.add_typer(import_app, name="import")


terms_app = typer.Typer(help="OCR-backed term suggestions; every change needs review.")
app.add_typer(terms_app, name="terms")

models_app = typer.Typer(help="Inspect the local speech recognition engines.")
app.add_typer(models_app, name="models")


@models_app.command("status")
def models_status(
    config_file: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Show which ASR engines `auto` can use. Nothing is downloaded."""
    from . import asr_course2md

    cfg = Config.load(config_file)
    from .settings import apply_download_source

    apply_download_source(cfg)
    c2m = asr_course2md.status(cfg)
    backend = transcribe_mod.whisper_backend()
    table = Table(title="Speech recognition engines")
    table.add_column("Engine")
    table.add_column("Status")
    table.add_row(
        "course2md (Qwen3-ASR, Chinese)",
        f"[green]ready[/green] {c2m['version']} ({c2m['binary']}, model {cfg.course2md.asr_model})"
        if c2m["ready"]
        else f"[yellow]unavailable[/yellow] ({escape(str(c2m['error']))})",
    )
    if backend:
        from . import downloads

        name = (
            cfg.transcribe.model if backend == "mlx-whisper"
            else transcribe_mod.faster_whisper_model_name(cfg.transcribe.model)
        )
        cached = downloads.whisper_cached(backend, name)
        whisper_status = f"[green]ready[/green] ({backend}, {name}" + (
            ", model cached)" if cached
            else f", model not downloaded yet: {downloads.KNOWN_SIZES.get(name, 'size unknown')} "
            f"from {downloads.hf_source()}, asked before first use)"
        )
    else:
        whisper_status = "[yellow]not installed[/yellow] " + escape("(python -m pip install 'mediagist[asr]')")
    table.add_row("Whisper turbo (other languages)", whisper_status)
    console.print(table)
    console.print(
        "[dim]course2md downloads its model only with `course2md models prepare` "
        "or [course2md].download_models = true.[/dim]"
    )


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
def run(
    video: Path = typer.Argument(..., help="Input video file (local; download links first)"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o"),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c"),
    asr: str = typer.Option(
        "auto", "--asr",
        help="auto, course2md, whisper, mlx-whisper, faster-whisper, or none",
    ),
    language: Optional[str] = typer.Option(None, "--language", help="zh, en, ... or auto"),
    subtitles: Optional[Path] = typer.Option(
        None, "--subtitles", help="Use a local VTT/SRT file instead of ASR"
    ),
    rolling_vtt: bool = typer.Option(False, "--rolling-vtt", help="With --subtitles: dedupe rolling captions"),
    ocr_flag: Optional[bool] = typer.Option(
        None, "--ocr/--no-ocr", help="Read slide text (default: when an OCR engine is installed)"
    ),
    ocr_provider: Optional[str] = typer.Option(None, "--ocr-provider", help="auto, vision or paddleocr"),
    enrich: bool = typer.Option(
        False, "--enrich",
        help="Experimental: semantic chapters from the configured model backend "
        "(a cloud backend uploads transcript/OCR text)",
    ),
    profile: Optional[str] = typer.Option(None, "--profile", help="slides (default) or talk"),
    force: bool = typer.Option(False, "--force", help="Allow rebuilding a directory made from another source"),
    yes: bool = YES_OPTION,
) -> None:
    """Run every stage: evidence, transcript, OCR, notes, reading view, verify."""
    if subtitles is not None and asr not in {"auto", "none"}:
        _handle(ValueError("--subtitles replaces ASR; drop --asr"))
        return
    if rolling_vtt and subtitles is None:
        _handle(ValueError("--rolling-vtt requires --subtitles"))
        return
    cfg = _config(config_file)
    provider = None
    if enrich:
        try:
            provider = enrich_mod.resolve_provider(cfg)
        except Exception as exc:
            _handle(exc)
            return
    out = output_dir or video.parent / f"{video.stem}_mediagist"
    options = pipeline.PipelineOptions(
        asr=asr, language=language, subtitles=subtitles, rolling_vtt=rolling_vtt,
        ocr=ocr_flag, ocr_provider=ocr_provider, profile=profile, force=force,
    )
    try:
        result = _with_download_consent(
            lambda: pipeline.run_pipeline(
                video, out, cfg, options, enrich_provider=provider,
                progress=lambda message: console.print(f"[cyan]▶[/cyan] {escape(message)}"),
            ),
            cfg, yes,
        )
    except Exception as exc:
        _handle(exc)
        return
    for warning in result.warnings:
        console.print(f"[yellow]warning:[/yellow] {escape(warning)}")
    console.print(f"[green]✓[/green] done · {ms_to_hms(result.evidence.duration_ms)} · {out}")
    reading_html = result.exports.get("reading_html")
    if reading_html:
        console.print(f"  reading view: {reading_html}")
    console.print(f"  open it in the workspace: mediagist serve --root {out.parent}")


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
        text=True, encoding="utf-8", errors="replace",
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
            progress=lambda message: console.print(f"[cyan]▶[/cyan] {escape(message)}"),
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
        console.print(f"[{style}]{issue.severity}:[/{style}] {escape(issue.message)}")


@app.command()
def transcribe(
    project_dir: Path = typer.Argument(..., help="Output directory from `process`"),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c"),
    provider: Optional[str] = typer.Option(
        None, "--provider", help="auto, course2md, whisper, mlx-whisper, or faster-whisper"
    ),
    model: Optional[str] = typer.Option(None, "--model", help="Whisper model or local path"),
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
    yes: bool = YES_OPTION,
) -> None:
    """Transcribe the continuous audio into timestamped segments."""
    if from_subtitles is not None:
        if provider or model or language:
            _handle(transcribe_mod.TranscriptError(
                "--from-subtitles cannot be combined with --provider/--model/--language"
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
                    "faster-whisper",
                }:
                    saved = existing.request_config or {}
                    if provider is None and saved.get("provider"):
                        cfg.transcribe.provider = saved["provider"]
                    if model is None and existing.provider in {
                        "auto", "mlx-whisper", "mlx_whisper", "faster-whisper",
                    }:
                        cfg.transcribe.model = saved.get("model", existing.model)
                    if language is None:
                        cfg.transcribe.language = saved.get("language", existing.language or "auto")
            except Exception:
                pass
    if provider:
        cfg.transcribe.provider = provider
    if model:
        cfg.transcribe.model = model
    if language:
        cfg.transcribe.language = language
    try:
        transcript = _with_download_consent(
            lambda: transcribe_mod.transcribe_project(
                project_dir, cfg, force=force, resume=resume,
                progress=lambda message: console.print(f"[dim]{escape(message)}[/dim]"),
            ),
            cfg, yes,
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
    _refresh_reading(project_dir)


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
    yes: bool = YES_OPTION,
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
            result = _with_download_consent(
                lambda: ocr_mod.ocr_reading_hd(
                    project_dir,
                    cfg,
                    scope=scope or "primary",
                    force=force,
                    progress=lambda msg: console.print(f"[dim]{escape(msg)}[/dim]"),
                ),
                cfg,
                yes,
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
            frame = _with_download_consent(
                lambda: ocr_mod.ocr_frame(
                    project_dir, cfg, at_ms=at_ms, slide_id=slide_id, force=force
                ),
                cfg,
                yes,
            )
            from . import reading as reading_mod

            reading_mod.build(project_dir)
            console.print(
                f"[green]✓[/green] HD frame OCR {frame['slide_id']} @ {frame['at_ms']}ms "
                f"({len(frame['lines'])} lines, engine={frame['engine']}, "
                f"{'cached' if frame.get('cached') else 'fresh'})"
            )
            return
        result = _with_download_consent(
            lambda: ocr_mod.ocr_project(project_dir, cfg, force=force, resume=resume),
            cfg,
            yes,
        )
    except Exception as exc:
        _handle(exc)
        return
    console.print(f"[green]✓[/green] OCR wrote {result['slides']} slide files")
    for warning in result["warnings"]:
        console.print(f"[yellow]warning:[/yellow] {escape(warning['message'])}")
    _refresh_reading(project_dir)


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
    cfg = _project_config(project_dir, config_file)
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


def _after_edit(project_dir: Path) -> None:
    """Bring notes and exports up to date after a correction, like the workspace.

    Evidence-only notes are rebuilt.  Semantic notes are only reported as out
    of date: rebuilding them calls the model again, which needs --enrich.
    """
    try:
        if not (project_dir / "knowledge" / "knowledge.json").is_file():
            _refresh_reading(project_dir)
            return
        package = knowledge.load(project_dir)
        try:
            knowledge.validate_current(
                project_dir, package, manifest.load(project_dir),
                knowledge.load_transcript(project_dir),
            )
            stale = False
        except knowledge.KnowledgeError:
            stale = True
        if stale and package.mode == "skeleton":
            knowledge.build(project_dir, cfg=_project_config(project_dir, None))
            paths = export.export_all(project_dir)
            console.print(f"[dim]notes and exports rebuilt: {paths['reading_html']}[/dim]")
            return
        _refresh_reading(project_dir)
        if stale:
            console.print(
                "[yellow]semantic notes are now out of date;[/yellow] rebuild them with "
                "`mediagist knowledge --enrich` (calls the model again)"
            )
    except Exception as exc:  # the correction itself is saved
        console.print(f"[yellow]warning:[/yellow] notes not rebuilt: {escape(str(exc))}")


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
            f"[/] → {escape(item.value[:60])}"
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
    _after_edit(project_dir)


@revisions_app.command("delete")
def revisions_delete(
    project_dir: Path = typer.Argument(...),
    revision_id: str = typer.Option(..., "--id"),
) -> None:
    """Remove a stored correction."""
    if revisions.delete_edit(project_dir, revision_id):
        console.print(f"[green]✓[/green] removed {revision_id}")
        _after_edit(project_dir)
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
            console.print(f"orphaned: {item.id} → {escape(item.value[:60])}")
        console.print("rerun with --yes to remove them")
        return
    for item in orphans:
        revisions.remove(store, item.id)
    revisions.save(project_dir, store)
    console.print(f"[green]✓[/green] removed {len(orphans)} orphaned corrections")
    _after_edit(project_dir)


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
                console.print(f"  {item['segment_id']}: {escape(item['before'])} -> {escape(item['after'])}")
            return
        res = revisions.apply_transcript_replace(
            project_dir, find, replace, case_sensitive=not ignore_case, note=note
        )
    except Exception as exc:
        _handle(exc)
        return
    console.print(f"[green]✓[/green] {res['applied']} segments updated (batch={res['batch_id']})")
    if res["applied"]:
        _after_edit(project_dir)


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
    if removed:
        _after_edit(project_dir)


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
        console.print(f"[yellow]warning[/yellow] {escape(warning)}")
    for error in report.errors:
        console.print(f"[red]error[/red] {escape(error)}")
    if not report.ok:
        raise typer.Exit(1)
    console.print("[green]verification passed[/green]")


def _package_version(module: str, distributions: tuple[str, ...]) -> str | None:
    """Inspect an optional package without importing it (avoids loading ML runtimes)."""
    if module in sys.modules:
        return str(getattr(sys.modules[module], "__version__", "installed"))
    try:
        if importlib.util.find_spec(module) is None:
            return None
    except (ImportError, ValueError):
        return None
    for dist in distributions:
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "installed"


@app.command()
def doctor(config_file: Optional[Path] = typer.Option(None, "--config", "-c")) -> None:
    """Report available media tools and optional model providers."""
    table = Table(title=f"mediagist {__version__} · environment")
    table.add_column("Check")
    table.add_column("Status")
    for name in ("ffmpeg", "ffprobe"):
        path = shutil.which(name)
        table.add_row(name, path or "[red]missing[/red]")
    for module, distributions, label in (
        ("cv2", ("opencv-contrib-python", "opencv-python", "opencv-python-headless"), "opencv"),
        ("numpy", ("numpy",), "numpy"),
        ("pydantic", ("pydantic",), "pydantic"),
        ("mlx_whisper", ("mlx-whisper",), "mlx-whisper (ASR, Apple Silicon)"),
        ("faster_whisper", ("faster-whisper",), "faster-whisper (ASR, Linux/Windows)"),
        ("paddleocr", ("paddleocr",), "paddleocr (OCR)"),
        ("paddle", ("paddlepaddle", "paddlepaddle-gpu"), "paddlepaddle (OCR engine)"),
    ):
        version = _package_version(module, distributions)
        if version is not None:
            table.add_row(label, f"ok ({escape(version)})")
        else:
            table.add_row(label, "[yellow]not installed[/yellow]")
    console.print(table)

    from . import doctor as doctor_mod
    from .settings import apply_download_source

    cfg = Config.load(config_file)
    apply_download_source(cfg)
    report = doctor_mod.summary(doctor_mod.checks(cfg))
    ready = Table(title="Readiness (same checks as the workspace first-run guide)")
    ready.add_column("Check")
    ready.add_column("Status")
    ready.add_column("How to fix")
    colors = {"required": "red", "recommended": "yellow", "optional": "dim"}
    for item in report["checks"]:
        if item["ok"]:
            status = f"[green]ok[/green] {escape(item['detail'])}"
        else:
            color = colors[item["level"]]
            status = f"[{color}]{item['level']}: {escape(item['detail'])}[/{color}]"
        ready.add_row(escape(item["label"]), status, escape(item["hint"]))
    console.print(ready)
    if not report["ready"]:
        console.print("[red]Missing required tools: " + ", ".join(report["required_missing"]) + "[/red]")


if __name__ == "__main__":
    app()
