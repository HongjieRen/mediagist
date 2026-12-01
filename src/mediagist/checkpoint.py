"""Resumable stage checkpoints with input/config fingerprint validation.

A stage is reusable only when all of these hold:

1. its fingerprint matches the current source, config and tool version;
2. it finished successfully;
3. every recorded output still exists, is non-empty and matches its full digest.

Anything else is re-run.  This prevents stale artifacts from being mistaken for
fresh results after a video, model or config change.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from uuid import uuid4

from .models import OutputArtifact, RunState, SourceInfo, StageState, utc_now
from .fingerprint import file_hash, stable_hash

RUN_FILE = "run.json"


class ProjectConflictError(RuntimeError):
    pass


def run_path(root: Path) -> Path:
    return root / RUN_FILE


def atomic_write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def backup(root: Path, path: Path, label: str) -> Path:
    """Keep an immutable, byte-for-byte copy before an explicit overwrite."""
    target = root / "backups" / f"{label}-{uuid4().hex}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:
        handle.write(path.read_bytes())
        handle.flush()
        os.fsync(handle.fileno())
    return target


def load(root: Path) -> RunState | None:
    path = run_path(root)
    if not path.is_file():
        return None
    try:
        return RunState.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception as exc:  # corrupted run state must be visible, not ignored
        raise ProjectConflictError(f"cannot read {path}: {exc}") from exc


def save(root: Path, state: RunState) -> None:
    state.updated_at = utc_now()
    atomic_write_json(run_path(root), state.model_dump(mode="json"))


def open_run(
    root: Path,
    source: SourceInfo,
    config: dict,
    *,
    force: bool = False,
) -> RunState:
    """Load an existing run or create one.

    Refuses to mix outputs from a different video.  Legacy output directories
    without ``run.json`` are also refused unless ``force`` is explicit.
    """
    existing = load(root)
    if existing is not None:
        if existing.source.content_hash != source.content_hash and not force:
            raise ProjectConflictError(
                "output directory belongs to a different source video; "
                "choose a new output directory or pass --force"
            )
        if existing.source.content_hash != source.content_hash and force:
            backup = root / "run.previous.json"
            atomic_write_json(backup, existing.model_dump(mode="json"))
            existing = None
        if existing is not None:
            existing.source = source
            existing.config_hash = stable_hash(config)
            return existing

    manifest = root / "manifest.json"
    if manifest.exists() and not force:
        raise ProjectConflictError(
            "output directory contains mediagist results without run.json "
            "(likely an older version). Choose a new output directory, or pass "
            "--force to back up manifest.json and rebuild."
        )
    if manifest.exists() and force:
        atomic_write_json(root / "manifest.previous.json", json.loads(manifest.read_text(encoding="utf-8")))

    state = RunState(source=source, config_hash=stable_hash(config))
    save(root, state)
    return state


def _validate_output(root: Path, artifact: OutputArtifact) -> bool:
    path = root / artifact.path
    if not path.exists():
        return False
    if path.is_file():
        return (
            path.stat().st_size > 0
            and path.stat().st_size == artifact.size_bytes
            and artifact.content_hash is not None
            and file_hash(path) == artifact.content_hash
        )
    if path.is_dir():
        return any(child.is_file() for child in path.rglob("*"))
    return False


def is_complete(root: Path, state: RunState, stage: str, fingerprint: str) -> bool:
    record = state.stages.get(stage)
    if record is None or record.status != "complete":
        return False
    if record.fingerprint != fingerprint:
        return False
    if not record.outputs:
        return False
    return all(_validate_output(root, artifact) for artifact in record.outputs)


def artifacts_for(root: Path, paths: list[Path]) -> list[OutputArtifact]:
    artifacts: list[OutputArtifact] = []
    for path in paths:
        if not path.exists():
            continue
        if path.is_file():
            stat = path.stat()
            artifacts.append(
                OutputArtifact(
                    path=path.relative_to(root).as_posix(),
                    size_bytes=stat.st_size,
                    mtime_ns=stat.st_mtime_ns,
                    content_hash=file_hash(path),
                )
            )
        else:
            for child in sorted(path.rglob("*")):
                if child.is_file():
                    stat = child.stat()
                    artifacts.append(
                        OutputArtifact(
                            path=child.relative_to(root).as_posix(),
                            size_bytes=stat.st_size,
                            mtime_ns=stat.st_mtime_ns,
                            content_hash=file_hash(child),
                        )
                    )
    return artifacts


def begin(root: Path, state: RunState, stage: str, fingerprint: str) -> None:
    state.stages[stage] = StageState(
        status="running",
        fingerprint=fingerprint,
        started_at=utc_now(),
        outputs=state.stages.get(stage, StageState()).outputs,
    )
    save(root, state)


def complete(
    root: Path,
    state: RunState,
    stage: str,
    fingerprint: str,
    outputs: list[Path],
    warnings: list[str] | None = None,
) -> None:
    state.stages[stage] = StageState(
        status="complete",
        fingerprint=fingerprint,
        started_at=state.stages.get(stage, StageState()).started_at,
        finished_at=utc_now(),
        outputs=artifacts_for(root, outputs),
        warnings=warnings or [],
    )
    save(root, state)


def fail(root: Path, state: RunState, stage: str, fingerprint: str, error: str) -> None:
    state.stages[stage] = StageState(
        status="failed",
        fingerprint=fingerprint,
        started_at=state.stages.get(stage, StageState()).started_at,
        finished_at=utc_now(),
        error=error,
        outputs=state.stages.get(stage, StageState()).outputs,
    )
    save(root, state)


def skip(root: Path, state: RunState, stage: str, reason: str) -> None:
    state.stages[stage] = StageState(status="skipped", fingerprint="", error=reason)
    save(root, state)
