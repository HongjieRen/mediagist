"""Typer CLI entry point for mediagist."""

from __future__ import annotations
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from . import checkpoint, manifest
from .config import Config

app = typer.Typer(
    name="mediagist",
    help="Extract audio and slides from seminar/lecture videos.",
    add_completion=False,
)
console = Console()


@app.command()
def process(
    video: Path = typer.Argument(..., help="Input video file"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o", help="Output directory"),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c", help="TOML config file"),
    resume: bool = typer.Option(False, "--resume", help="Resume from checkpoint if available"),
    skip_audio: bool = typer.Option(False, "--skip-audio", help="Skip audio processing"),
    skip_slides: bool = typer.Option(False, "--skip-slides", help="Skip slide extraction"),
):
    """Process a video file: extract speech audio and unique slide images."""
    if not video.exists():
        console.print(f"[red]Error:[/red] Video not found: {video}")
        raise typer.Exit(1)

    cfg = Config.load(config_file)
    out = output_dir or video.parent / f"{video.stem}_extracted"
    out.mkdir(parents=True, exist_ok=True)

    stem = video.stem
    console.print(f"\n[bold]mediagist[/bold] → {out}")
    console.print(f"Video: {video.name} | Config: bitrate={cfg.audio.bitrate}, scene_threshold={cfg.scenes.threshold}, phash={cfg.dedup.phash_distance}\n")

    audio_data, scene_data, dedup_data, filter_data = {}, {}, {}, {}

    # ── Audio pipeline ──────────────────────────────────────────────
    if not skip_audio:
        if resume and checkpoint.is_done(out, stem, "vad"):
            console.print("[green]✓[/green] Audio: loaded from checkpoint")
            audio_data = checkpoint.get_stage_data(out, stem, "vad")
        else:
            from . import audio as audio_mod
            console.print("[cyan]▶[/cyan] Audio: extracting + VAD...")
            audio_data = audio_mod.process(video, out / "audio", cfg.audio, console)
            checkpoint.save(out, stem, "vad", audio_data)
            size = audio_data.get("size_mb", 0)
            speech = audio_data.get("speech_min", 0)
            console.print(f"[green]✓[/green] Audio: {size} MB | {speech} min speech | {out / 'audio'}")

    # ── Scene detection ──────────────────────────────────────────────
    if not skip_slides:
        slides_raw = out / "slides" / "raw"

        if resume and checkpoint.is_done(out, stem, "scene_detect"):
            console.print("[green]✓[/green] Scenes: loaded from checkpoint")
            scene_data = checkpoint.get_stage_data(out, stem, "scene_detect")
        else:
            from . import scenes as scenes_mod
            console.print("[cyan]▶[/cyan] Scenes: detecting...")
            scene_data = scenes_mod.process(video, slides_raw, cfg.scenes, console)
            checkpoint.save(out, stem, "scene_detect", scene_data)
            console.print(f"[green]✓[/green] Scenes: {scene_data['count']} frames extracted")

        # ── Deduplication ────────────────────────────────────────────
        slides_deduped = out / "slides" / "deduped"

        if resume and checkpoint.is_done(out, stem, "dedup"):
            console.print("[green]✓[/green] Dedup: loaded from checkpoint")
            dedup_data = checkpoint.get_stage_data(out, stem, "dedup")
        else:
            from . import dedup as dedup_mod
            console.print("[cyan]▶[/cyan] Dedup: removing duplicates...")
            dedup_data = dedup_mod.process(slides_raw, slides_deduped, cfg.dedup, console)
            checkpoint.save(out, stem, "dedup", dedup_data)
            console.print(f"[green]✓[/green] Dedup: {dedup_data['kept']} kept, {dedup_data['removed']} removed")

        # ── Filter ───────────────────────────────────────────────────
        slides_unique = out / "slides" / "unique"

        if resume and checkpoint.is_done(out, stem, "filter"):
            console.print("[green]✓[/green] Filter: loaded from checkpoint")
            filter_data = checkpoint.get_stage_data(out, stem, "filter")
        else:
            from . import filter as filter_mod
            console.print("[cyan]▶[/cyan] Filter: removing non-slide images...")
            filter_data = filter_mod.process(slides_deduped, slides_unique, cfg.filter, console)
            checkpoint.save(out, stem, "filter", filter_data)
            console.print(f"[green]✓[/green] Filter: {filter_data['kept']} slides kept, {filter_data['removed']} removed")

    # ── Manifest ─────────────────────────────────────────────────────
    manifest_path = manifest.generate(video, out, audio_data, scene_data, dedup_data, filter_data)
    checkpoint.save(out, stem, "manifest", {"path": str(manifest_path)})

    # ── Summary table ─────────────────────────────────────────────────
    console.print()
    table = Table(title="Results", show_header=True)
    table.add_column("Output", style="cyan")
    table.add_column("Details")
    if audio_data:
        files = audio_data.get("files", [])
        table.add_row("Audio", f"{audio_data.get('size_mb')} MB | {audio_data.get('speech_min')} min speech | {len(files)} file(s)")
    if filter_data:
        table.add_row("Slides", f"{filter_data.get('kept')} unique slides → {out / 'slides' / 'unique'}")
    table.add_row("Manifest", str(manifest_path))
    console.print(table)


@app.command()
def info(
    video: Path = typer.Argument(..., help="Input video file"),
):
    """Show video information (duration, size, streams)."""
    import subprocess, json as _json
    if not video.exists():
        console.print(f"[red]Error:[/red] File not found: {video}")
        raise typer.Exit(1)

    result = subprocess.run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(video),
    ], capture_output=True, text=True)
    data = _json.loads(result.stdout)
    fmt = data.get("format", {})
    duration = float(fmt.get("duration", 0))
    size_gb = int(fmt.get("size", 0)) / 1024**3

    console.print(f"\n[bold]{video.name}[/bold]")
    console.print(f"  Duration: {duration/3600:.1f}h ({duration:.0f}s)")
    console.print(f"  Size:     {size_gb:.2f} GB")
    for s in data.get("streams", []):
        codec = s.get("codec_type", "?")
        name = s.get("codec_name", "?")
        console.print(f"  Stream:   [{codec}] {name}")
