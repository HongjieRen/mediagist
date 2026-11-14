"""Typer CLI for evidence extraction and the study workspace."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from . import __version__, export, knowledge, manifest, ocr as ocr_mod, transcribe as transcribe_mod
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
    for section in ("transcribe", "ocr"):
        saved = evidence.config.get(section, {})
        current = getattr(cfg, section)
        for key, value in saved.items():
            if hasattr(current, key):
                setattr(current, key, value)
    return cfg


def _handle(exc: Exception) -> None:
    console.print(f"[red]Error:[/red] {exc}")
    raise typer.Exit(1)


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
    provider: Optional[str] = typer.Option(None, "--provider", help="auto or mlx-whisper"),
    model: Optional[str] = typer.Option(None, "--model", help="MLX Whisper model or local path"),
    language: Optional[str] = typer.Option(None, "--language", help="zh, en, or auto"),
    force: bool = typer.Option(False, "--force"),
    resume: bool = typer.Option(True, "--resume/--no-resume"),
) -> None:
    """Transcribe the continuous audio into timestamped segments."""
    cfg = _project_config(project_dir, config_file)
    if config_file is None:
        transcript_path = project_dir / "transcript" / "transcript.json"
        if transcript_path.is_file():
            try:
                existing = Transcript.model_validate_json(
                    transcript_path.read_text(encoding="utf-8")
                )
                saved = existing.request_config or {}
                if provider is None and saved.get("provider"):
                    cfg.transcribe.provider = saved["provider"]
                if model is None:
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
        transcript = transcribe_mod.transcribe_project(
            project_dir, cfg, force=force, resume=resume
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
    provider: Optional[str] = typer.Option(None, "--provider", help="auto or paddleocr"),
    max_slides: Optional[int] = typer.Option(
        None, "--max-slides", help="Limit OCR to the most visible N slides (0 = all)"
    ),
    force: bool = typer.Option(False, "--force"),
    resume: bool = typer.Option(True, "--resume/--no-resume"),
) -> None:
    """Recognize text on representative slides."""
    cfg = _project_config(project_dir, config_file)
    if provider:
        cfg.ocr.provider = provider
    if max_slides is not None:
        cfg.ocr.max_slides = max_slides
    try:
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
    force: bool = typer.Option(False, "--force"),
) -> None:
    """Build the traceable knowledge skeleton from evidence."""
    try:
        package = knowledge.build(project_dir, force=force)
    except Exception as exc:
        _handle(exc)
        return
    console.print(
        f"[green]✓[/green] {len(package.chapters)} chapters · "
        f"{len(package.units)} units · mode={package.mode}"
    )
    console.print(f"  {project_dir / 'knowledge' / 'knowledge.json'}")


@app.command(name="export")
def export_cmd(
    project_dir: Path = typer.Argument(..., help="Output directory from `process`"),
) -> None:
    """Write Markdown notes and the offline HTML evidence viewer."""
    try:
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
        ("paddleocr", "paddleocr (OCR)"),
    ):
        try:
            imported = __import__(module)
            version = getattr(imported, "__version__", "installed")
            table.add_row(label, f"ok ({version})")
        except Exception:
            table.add_row(label, "[yellow]not installed[/yellow]")
    console.print(table)


if __name__ == "__main__":
    app()
