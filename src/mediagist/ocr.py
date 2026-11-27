"""Slide OCR adapters.

OCR output is stored as machine recognition, with confidence and bounding boxes.
It never overwrites the image or the transcript.  If PaddleOCR is unavailable,
the command fails instead of inventing text.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from pathlib import Path
from typing import Protocol

from . import checkpoint, manifest
from .config import Config
from .fingerprint import file_hash, stable_hash, stage_fingerprint
from .models import EvidenceManifest, QualityIssue, SlideInfo


class OcrError(RuntimeError):
    pass


class OcrProvider(Protocol):
    name: str

    def read(self, path: Path) -> list[dict]:
        """Return ``[{text, score, box}]`` for one image."""


# Extra keyword arguments for ``PaddleOCR(...)``.  Empty keeps Paddle's own
# pipeline defaults.  When non-empty they are recorded in every OCR page and
# in the OCR stage fingerprint, so results from different pipelines never mix.
PADDLE_OPTIONS: dict[str, object] = {}


class PaddleOcrProvider:
    name = "paddleocr"

    def __init__(self, lang: str, options: dict[str, object] | None = None) -> None:
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:  # pragma: no cover - host dependent
            raise OcrError(
                "paddleocr is not installed. Install it in an isolated environment "
                "with: python -m pip install paddleocr"
            ) from exc
        self.lang = lang
        self.options = dict(PADDLE_OPTIONS if options is None else options)
        self.engine = PaddleOCR(lang=lang, **self.options)

    def read(self, path: Path) -> list[dict]:
        raw = None
        if hasattr(self.engine, "predict"):
            try:
                raw = self.engine.predict(str(path))
            except Exception:
                raw = None
        if raw is None:
            raw = self.engine.ocr(str(path), cls=True)
        return _normalize(raw)


def _normalize(raw) -> list[dict]:
    lines: list[dict] = []

    def plain(value):
        if hasattr(value, "tolist"):
            return value.tolist()
        return value

    def add_box(text: str, score: float | None, box) -> None:
        text = str(text).strip()
        if text:
            lines.append(
                {
                    "text": text,
                    "score": round(float(score), 4) if score is not None else None,
                    "box": plain(box),
                }
            )

    if not isinstance(raw, list):
        return lines

    for page in raw:
        if hasattr(page, "json"):
            page = page.json
        if isinstance(page, dict) and isinstance(page.get("res"), dict):
            page = page["res"]
        if isinstance(page, dict):
            texts = page.get("rec_texts") or page.get("texts") or []
            scores = page.get("rec_scores") or page.get("scores") or []
            boxes = page.get("rec_polys") or page.get("dt_polys") or []
            for index, text in enumerate(texts):
                add_box(
                    text,
                    scores[index] if index < len(scores) else None,
                    boxes[index] if index < len(boxes) else None,
                )
            continue
        if not isinstance(page, list):
            continue
        for item in page:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            box, payload = item[0], item[1]
            if isinstance(payload, (list, tuple)) and payload:
                add_box(payload[0], payload[1] if len(payload) > 1 else None, box)
            elif isinstance(payload, str):
                add_box(payload, None, box)
    return lines


def _select_slides(
    slides: list[SlideInfo], duration_ms: int, max_slides: int
) -> tuple[list[SlideInfo], int]:
    """Pick the most visible slides when OCR is capped.

    Visibility is the sum of how long each appearance stays on screen.  The
    selected set is returned in timeline order so the knowledge layer remains
    chronological.
    """
    if max_slides <= 0 or len(slides) <= max_slides:
        return slides, 0
    all_times = sorted({occ.ts_ms for slide in slides for occ in slide.occurrences})

    def weight(slide) -> int:
        total = 0
        for occurrence in slide.occurrences:
            index = bisect_right(all_times, occurrence.ts_ms)
            next_ts = all_times[index] if index < len(all_times) else duration_ms
            total += max(0, next_ts - occurrence.ts_ms)
        return total

    chosen = sorted(slides, key=lambda slide: (-weight(slide), slide.ts_ms))[:max_slides]
    chosen.sort(key=lambda slide: slide.ts_ms)
    return chosen, len(slides) - len(chosen)


def _engine_options(provider: OcrProvider | None) -> dict[str, object]:
    """Pipeline options the run will use: the injected provider's own
    ``options`` if it has any, otherwise what ``resolve_provider`` passes."""
    if provider is None:
        return dict(PADDLE_OPTIONS)
    return dict(getattr(provider, "options", {}) or {})


def resolve_provider(cfg: Config) -> OcrProvider:
    provider = cfg.ocr.provider.lower()
    if provider in {"auto", "paddleocr", "paddle"}:
        return PaddleOcrProvider(cfg.ocr.lang)
    raise OcrError(
        f"unsupported OCR provider {cfg.ocr.provider!r}; supported: auto, paddleocr"
    )


def ocr_project(
    project_root: Path,
    cfg: Config,
    *,
    provider: OcrProvider | None = None,
    force: bool = False,
    resume: bool = True,
) -> dict:
    evidence: EvidenceManifest = manifest.load(project_root)
    slides = [slide for slide in evidence.slides if slide.status != "filtered"]
    if not slides:
        raise OcrError("no slides available for OCR")

    selected, skipped = _select_slides(slides, evidence.duration_ms, cfg.ocr.max_slides)
    engine_options = _engine_options(provider)
    extra: dict = {
        "slides": stable_hash([slide.model_dump(mode="json") for slide in slides]),
        "selected": [
            (slide.slide_id, file_hash(project_root / slide.file))
            for slide in selected if (project_root / slide.file).is_file()
        ],
    }
    if engine_options:
        # Only present when set, so existing default-pipeline results stay current.
        extra["engine_options"] = engine_options
    fingerprint = stage_fingerprint(
        source=evidence.source,
        stage_config=cfg.section("ocr"),
        extra=extra,
    )
    index_path = project_root / "ocr" / "index.json"
    state = checkpoint.load(project_root)
    if state is None:
        raise OcrError("run state missing; run `mediagist process` first")
    if resume and not force and checkpoint.is_complete(project_root, state, "ocr", fingerprint):
        existing = json.loads(index_path.read_text(encoding="utf-8"))
        return {
            "slides": len(existing.get("slides", {})),
            "warnings": existing.get("warnings", []),
        }

    # Preflight the entire selection before writing any page, not halfway through a run.
    for slide in selected:
        path = project_root / "ocr" / f"{slide.slide_id}.json"
        if path.is_file():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if not force and (
                existing.get("user_edited") or existing.get("revision_note")
                or any(line.get("original_text") is not None for line in existing.get("lines", []))
            ):
                raise OcrError("OCR contains user edits; use --force to back up and replace them")
            checkpoint.backup(project_root, path, f"ocr-{slide.slide_id}")

    checkpoint.begin(project_root, state, "ocr", fingerprint)
    output_dir = project_root / "ocr"
    output_dir.mkdir(parents=True, exist_ok=True)
    index: dict[str, str] = {}
    warnings: list[QualityIssue] = []
    active: OcrProvider | None = None
    if skipped:
        warnings.append(
            QualityIssue(
                code="ocr_limited",
                message=(
                    f"OCR limited to the {len(selected)} most visible slides "
                    f"({skipped} skipped); rerun with --max-slides 0 to process all"
                ),
                severity="info",
            )
        )

    try:
        active = provider or resolve_provider(cfg)
        for slide in selected:
            source = project_root / slide.file
            if not source.is_file():
                warnings.append(
                    QualityIssue(
                        code="ocr_missing_image",
                        message=f"slide image missing: {slide.file}",
                        severity="warning",
                        ref=slide.slide_id,
                    )
                )
                continue
            lines = active.read(source)
            text = "\n".join(line["text"] for line in lines)
            payload = {
                "schema_version": 2,
                "source_hash": evidence.source.content_hash,
                "slide_id": slide.slide_id,
                "file": slide.file,
                "image_hash": file_hash(source),
                "engine": active.name,
                "language": cfg.ocr.lang,
                "lines": lines,
                "text": text,
            }
            if engine_options:
                payload["engine_options"] = engine_options
            target = output_dir / f"{slide.slide_id}.json"
            checkpoint.atomic_write_json(target, payload)
            index[slide.slide_id] = str(target.relative_to(project_root))
            if not text:
                warnings.append(
                    QualityIssue(
                        code="ocr_empty",
                        message=f"no text recognized on {slide.slide_id}",
                        severity="info",
                        ref=slide.slide_id,
                    )
                )

        index_payload: dict = {
            "schema_version": 2,
            "source_hash": evidence.source.content_hash,
            "engine": active.name,
            "language": cfg.ocr.lang,
            "total_slides": len(slides),
            "selected_slides": len(selected),
            "skipped_slides": skipped,
            "warnings": [issue.model_dump(mode="json") for issue in warnings],
            "slides": index,
        }
        if engine_options:
            index_payload["engine_options"] = engine_options
        checkpoint.atomic_write_json(index_path, index_payload)
    except Exception as exc:
        checkpoint.fail(project_root, state, "ocr", fingerprint, str(exc))
        raise OcrError(f"OCR failed: {exc}") from exc
    checkpoint.complete(
        project_root,
        state,
        "ocr",
        fingerprint,
        [output_dir, index_path],
        warnings=[issue.message for issue in warnings],
    )
    return {"slides": len(index), "warnings": [issue.model_dump() for issue in warnings]}
