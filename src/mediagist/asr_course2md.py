"""Whole-file speech recognition through the course2md CLI (Qwen3-ASR).

course2md (https://github.com/mizorewww/course2md, MIT) runs Qwen3-ASR locally
and writes a raw ``timeline.jsonl``.  mediagist calls it as a subprocess on the
original video, reads only the speech events from that timeline, and stores
them as an ordinary ASR transcript.  Notes, summaries and screenshots made by
course2md are discarded; the LLM stage is disabled with ``--no-llm``.

Models are never downloaded until the user agrees: a ``model_required``
exit becomes ``downloads.ModelDownloadRequired``, and ``--download-models`` is
passed only after consent (or with ``[course2md].download_models`` /
``[downloads].allow_model_downloads`` set).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

from .config import Config

PROVIDER_NAME = "course2md-asr"
SUPPORTED_MAJOR = 3
ASR_MODELS = ("qwen3-1.7b", "qwen3-0.6b")
# Screenshot sampling cannot be turned off; sample rarely so the run stays cheap.
_SAMPLE_SECONDS = "600"
_POLL_SECONDS = 0.5
_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")
_EXTRA_DIRS = ("/opt/homebrew/bin", "/usr/local/bin", "~/.local/bin", "~/.cargo/bin")


class Course2mdError(RuntimeError):
    pass


class Course2mdCancelled(Course2mdError):
    pass


def find_binary(cfg: Config) -> Path | None:
    """The configured binary, else ``course2md`` on PATH or a usual install dir."""
    configured = cfg.course2md.binary.strip()
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_file() else None
    found = shutil.which("course2md")
    if found:
        return Path(found)
    names = ("course2md.exe", "course2md") if os.name == "nt" else ("course2md",)
    for directory in _EXTRA_DIRS:
        for name in names:
            candidate = Path(directory).expanduser() / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
    return None


def probe_version(binary: Path) -> str:
    """Return ``X.Y.Z`` from ``course2md --version``; reject unsupported majors."""
    try:
        proc = subprocess.run(
            [str(binary), "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise Course2mdError(f"cannot run {binary} --version: {exc}") from exc
    match = _VERSION_RE.search(proc.stdout + " " + proc.stderr)
    if proc.returncode != 0 or match is None:
        raise Course2mdError(
            f"{binary} --version did not report a version (exit {proc.returncode})"
        )
    if int(match.group(1)) != SUPPORTED_MAJOR:
        raise Course2mdError(
            f"course2md {match.group(0)} is not supported; "
            f"mediagist needs course2md {SUPPORTED_MAJOR}.x"
        )
    return match.group(0)


def status(cfg: Config) -> dict:
    """Readiness for doctor and the workspace; never raises."""
    binary = find_binary(cfg)
    result: dict = {
        "binary": str(binary) if binary else None,
        "version": None,
        "ready": False,
        "error": None,
    }
    if binary is None:
        result["error"] = "course2md not found (set [course2md].binary or add it to PATH)"
        return result
    try:
        result["version"] = probe_version(binary)
        result["ready"] = True
    except Course2mdError as exc:
        result["error"] = str(exc)
    return result


def _model_required(stdout: str) -> str | None:
    """The message of a ``model_required`` NDJSON event, if course2md emitted one."""
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{") or "model_required" not in line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            message = event.get("message") or event.get("error") or event.get("detail")
            return str(message) if message else "model_required"
    return None


def _tail(text: str, lines: int = 8) -> str:
    return " | ".join(line for line in text.strip().splitlines()[-lines:] if line.strip())


class Course2mdAsr:
    """Runs course2md once per video; not a chunk provider."""

    name = PROVIDER_NAME
    whole_file = True

    def __init__(self, cfg: Config) -> None:
        binary = find_binary(cfg)
        if binary is None:
            raise Course2mdError(
                "course2md is not installed. Install it (brew install mizorewww/tap/course2md, "
                "or a release binary from github.com/mizorewww/course2md) and put it on PATH, "
                "or set [course2md].binary"
            )
        model = cfg.course2md.asr_model.strip() or ASR_MODELS[0]
        if model not in ASR_MODELS:
            raise Course2mdError(
                f"unsupported course2md ASR model {model!r}; supported: {', '.join(ASR_MODELS)}"
            )
        self.binary = binary
        self.version = probe_version(binary)
        self.model = model
        self.backend = cfg.course2md.asr_provider.strip()
        self.download_models = bool(
            cfg.course2md.download_models or cfg.downloads.allow_model_downloads
        )

    def fingerprint_meta(self) -> dict[str, object]:
        return {
            "resolved_provider": PROVIDER_NAME,
            "course2md_version": self.version,
            "asr_model": self.model,
            "asr_backend": self.backend or "default",
        }

    def transcribe(self, path: Path, language: str | None) -> tuple[list[dict], str | None]:
        raise Course2mdError("course2md reads the whole video; it is not a chunk provider")

    def command(self, video: Path, out_dir: Path) -> list[str]:
        cmd = [
            str(self.binary), str(video), "-o", str(out_dir),
            "--transcript-source", "asr",
            "--asr-model", self.model,
            "--no-llm", "--no-resume", "--json",
            "--sample-interval", _SAMPLE_SECONDS, "--cooldown", _SAMPLE_SECONDS,
        ]
        if self.backend:
            cmd += ["--provider", self.backend]
        if self.download_models:
            cmd.append("--download-models")
        return cmd

    def run(
        self,
        video: Path,
        work_parent: Path,
        *,
        cancelled: Callable[[], bool] | None = None,
    ) -> tuple[Path, str]:
        """Run course2md on *video*; return ``(timeline copy, raw NDJSON log)``.

        The timeline is copied to ``work_parent/course2md-timeline.jsonl``; the
        rest of course2md's output is deleted.
        """
        work_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="course2md-", dir=work_parent) as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "out"
            stdout_path = tmp_path / "stdout.ndjson"
            stderr_path = tmp_path / "stderr.log"
            with stdout_path.open("w", encoding="utf-8") as out, stderr_path.open(
                "w", encoding="utf-8"
            ) as err:
                try:
                    proc = subprocess.Popen(
                        self.command(video, out_dir), stdout=out, stderr=err,
                        stdin=subprocess.DEVNULL,
                    )
                except OSError as exc:
                    raise Course2mdError(f"cannot start course2md: {exc}") from exc
                while proc.poll() is None:
                    if cancelled is not None and cancelled():
                        proc.terminate()
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        raise Course2mdCancelled("course2md transcription cancelled")
                    time.sleep(_POLL_SECONDS)
            stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
            stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
            if proc.returncode != 0:
                missing = _model_required(stdout)
                if missing is not None and not self.download_models:
                    from .downloads import ModelDownloadRequired, hf_source

                    raise ModelDownloadRequired("course2md", self.model, hf_source())
                if missing is not None:
                    raise Course2mdError(
                        f"course2md could not get the {self.model} model ({missing}); "
                        "try `course2md models prepare` to see why"
                    )
                raise Course2mdError(
                    f"course2md exited {proc.returncode}: {_tail(stderr) or _tail(stdout)}"
                )
            timelines = sorted(out_dir.rglob("timeline.jsonl")) if out_dir.is_dir() else []
            if len(timelines) != 1:
                raise Course2mdError(
                    f"expected one timeline.jsonl from course2md, found {len(timelines)}"
                )
            kept = work_parent / "course2md-timeline.jsonl"
            shutil.copyfile(timelines[0], kept)
            return kept, stdout
