"""Slide OCR adapters.

OCR output is stored as machine recognition, with confidence and bounding boxes.
It never overwrites the image or the transcript.  If PaddleOCR is unavailable,
the command fails instead of inventing text.
"""

from __future__ import annotations

import json
import os
from bisect import bisect_right
from pathlib import Path
from typing import Callable, Protocol

from . import checkpoint, downloads, manifest, scenes
from .config import Config
from .fingerprint import file_hash, stable_hash, stage_fingerprint
from .models import EvidenceManifest, QualityIssue, SlideInfo

FRAME_OCR_DIR = Path("ocr") / "frames"
HD_SLIDES_DIR = Path("slides") / "hd"
# v2: every re-extracted frame is checked against the measured sample image
# at the same moment before its OCR may stand in for that moment (``match``).
FRAME_OCR_SCHEMA_VERSION = 2


class OcrError(RuntimeError):
    pass


class HdFrameMismatch(OcrError):
    """A re-extracted frame is not the picture measured at that moment."""


class OcrProvider(Protocol):
    name: str

    def read(self, path: Path) -> list[dict]:
        """Return ``[{text, score, box}]`` for one image."""


# Extra keyword arguments for ``PaddleOCR(...)``.  Empty keeps Paddle's own
# pipeline defaults.  When non-empty they are recorded in every OCR page and
# in the OCR stage fingerprint, so results from different pipelines never mix.
PADDLE_OPTIONS: dict[str, object] = {}

# PaddleOCR's default is 10 inference threads.  More threads than CPUs crashed
# Paddle Inference (SIGSEGV) on a 4-core aarch64 Linux host, so never ask for
# more than this process may use.  Threads do not change the text read, so
# this is not part of ``options`` or any fingerprint.
PADDLE_MAX_THREADS = 10


def paddle_cpu_threads() -> int:
    try:
        available = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        available = os.cpu_count() or 1
    return max(1, min(PADDLE_MAX_THREADS, available))


class PaddleOcrProvider:
    name = "paddleocr"

    def __init__(
        self, lang: str, options: dict[str, object] | None = None, *, cfg: Config | None = None,
    ) -> None:
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:  # pragma: no cover - host dependent
            raise OcrError(
                "paddleocr is not installed. Install it in an isolated environment "
                "with: python -m pip install paddleocr"
            ) from exc
        if cfg is not None:  # PaddleOCR(...) downloads its models on first use
            downloads.require_paddle(cfg)
        self.lang = lang
        self.options = dict(PADDLE_OPTIONS if options is None else options)
        runtime: dict[str, object] = {"cpu_threads": paddle_cpu_threads()}
        runtime.update(self.options)
        self.engine = PaddleOCR(lang=lang, **runtime)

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
    """Resolve the configured OCR provider.

    ``auto`` prefers ``PaddleOcrProvider`` (because Apple Vision missed 2/14
    frozen terms in offline A/B testing), falling back to ``AppleVisionOcrProvider``
    on macOS only when ``paddleocr`` is not installed.  Explicit ``vision`` or
    ``paddleocr`` never falls back silently.
    """
    provider = cfg.ocr.provider.lower().strip()
    if provider in {"vision", "apple-vision", "apple_vision"}:
        from .ocr_vision import AppleVisionOcrProvider

        return AppleVisionOcrProvider(cfg.ocr.lang)
    if provider in {"paddleocr", "paddle"}:
        return PaddleOcrProvider(cfg.ocr.lang, cfg=cfg)
    if provider == "auto":
        try:
            return PaddleOcrProvider(cfg.ocr.lang, cfg=cfg)
        except OcrError:
            from .ocr_vision import AppleVisionOcrProvider, vision_available

            if vision_available():
                return AppleVisionOcrProvider(cfg.ocr.lang)
            raise
    raise OcrError(
        f"unsupported OCR provider {cfg.ocr.provider!r}; supported: auto, vision, paddleocr"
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
    if provider is not None and getattr(provider, "name", "paddleocr") != "paddleocr":
        extra["engine"] = provider.name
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
            index[slide.slide_id] = target.relative_to(project_root).as_posix()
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
    finally:
        if active is not None and provider is None and hasattr(active, "close"):
            active.close()
    checkpoint.complete(
        project_root,
        state,
        "ocr",
        fingerprint,
        [output_dir, index_path],
        warnings=[issue.message for issue in warnings],
    )
    return {"slides": len(index), "warnings": [issue.model_dump() for issue in warnings]}


def _valid_moments(slide: SlideInfo) -> set[int]:
    return {slide.ts_ms, *(occ.ts_ms for occ in slide.occurrences)}


def _find_slide_for_moment(
    evidence: EvidenceManifest, at_ms: int, slide_id: str | None = None
) -> SlideInfo:
    if at_ms < 0:
        raise OcrError(f"at_ms must be non-negative, got {at_ms}")
    active_slides = [slide for slide in evidence.slides if slide.status != "filtered"]
    if slide_id is not None:
        slide = next((item for item in active_slides if item.slide_id == slide_id), None)
        if slide is None:
            raise OcrError(f"slide {slide_id!r} not found or filtered")
        if at_ms not in _valid_moments(slide):
            raise OcrError(f"{at_ms}ms is not a measured sample of {slide_id}")
        return slide
    matches = [item for item in active_slides if at_ms in _valid_moments(item)]
    if not matches:
        raise OcrError(f"no measured slide sample at {at_ms}ms")
    if len(matches) > 1:
        ids = ", ".join(item.slide_id for item in matches)
        raise OcrError(f"multiple slides claim {at_ms}ms ({ids}); pass slide_id")
    return matches[0]


def _is_representative(project_root: Path, slide: SlideInfo, at_ms: int) -> bool:
    rep_path = project_root / slide.file
    return (
        at_ms == slide.ts_ms
        and slide.status != "missing"
        and rep_path.is_file()
        and rep_path.stat().st_size > 0
    )


def _measured_sample_path(project_root: Path, slide: SlideInfo, at_ms: int) -> Path | None:
    """The image the evidence layer measured at ``at_ms``: the occurrence
    thumbnail, or the representative file at exactly ``slide.ts_ms``."""
    for occurrence in slide.occurrences:
        if occurrence.ts_ms == at_ms and (project_root / occurrence.thumbnail).is_file():
            return project_root / occurrence.thumbnail
    if at_ms == slide.ts_ms and (project_root / slide.file).is_file():
        return project_root / slide.file
    return None


def _changed_ratio_threshold(evidence: EvidenceManifest) -> float:
    dedup_config = evidence.config.get("dedup") or {}
    if not isinstance(dedup_config, dict):
        return 0.005
    return float(dedup_config.get("changed_pixel_ratio", 0.005))


def _sample_match(
    project_root: Path,
    evidence: EvidenceManifest,
    slide: SlideInfo,
    at_ms: int,
    frame_path: Path,
) -> dict:
    """Compare a re-extracted frame with the measured sample at the same moment.

    The frame is first scaled to the sample's own size so both go through the
    same 160x90 signature path; the decision is the reading view's change rule
    (manifest ``changed_pixel_ratio`` plus the 32px tile rule).  The
    representative file at ``slide.ts_ms`` is the measured frame itself and is
    accepted by construction.
    """
    if (
        _is_representative(project_root, slide, at_ms)
        and frame_path.resolve() == (project_root / slide.file).resolve()
    ):
        return {"reference": slide.file, "ratio": 0.0, "tile_changed": False,
                "same": True, "by": "representative"}
    reference = _measured_sample_path(project_root, slide, at_ms)
    if reference is None:
        raise OcrError(f"no measured sample image at {at_ms}ms to verify the HD frame against")
    import cv2
    import numpy as np

    from . import dedup
    from .reading import _has_changed_tile

    ref_gray = cv2.imread(str(reference), cv2.IMREAD_GRAYSCALE)
    hd_gray = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
    if ref_gray is None or hd_gray is None or ref_gray.size == 0 or hd_gray.size == 0:
        raise OcrError(f"cannot decode images to verify the HD frame at {at_ms}ms")
    height, width = ref_gray.shape
    scaled = cv2.resize(hd_gray, (width, height), interpolation=cv2.INTER_AREA)
    ref_sig = np.asarray(cv2.resize(ref_gray, (160, 90), interpolation=cv2.INTER_AREA), dtype=np.uint8)
    hd_sig = np.asarray(cv2.resize(scaled, (160, 90), interpolation=cv2.INTER_AREA), dtype=np.uint8)
    ratio = dedup.changed_pixel_ratio(ref_sig, hd_sig)
    tile_changed = _has_changed_tile(ref_sig, hd_sig)
    same = ratio <= _changed_ratio_threshold(evidence) and not tile_changed
    return {
        "reference": reference.relative_to(project_root).as_posix(),
        "ratio": round(ratio, 6),
        "tile_changed": tile_changed,
        "same": same,
        "by": "signature",
    }


def _ensure_hd_frame(
    project_root: Path, evidence: EvidenceManifest, slide: SlideInfo, at_ms: int
) -> tuple[Path, dict]:
    """Return a full-resolution frame for a measured moment plus its match
    record.  A re-extracted frame that differs from the measured sample is
    deleted and rejected, so another picture can never stand in for it."""
    if _is_representative(project_root, slide, at_ms):
        rep_path = project_root / slide.file
        return rep_path, _sample_match(project_root, evidence, slide, at_ms, rep_path)
    target = project_root / HD_SLIDES_DIR / f"frame_{at_ms:08d}.jpg"
    if target.is_file() and target.stat().st_size > 0:
        match = _sample_match(project_root, evidence, slide, at_ms, target)
        if match["same"]:
            return target, match
        target.unlink()
    source_path = Path(evidence.source.path)
    if not source_path.is_file():
        raise OcrError(f"source video is missing: {source_path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.jpg")
    try:
        ok = scenes.extract_frame(source_path, at_ms, tmp_path, accurate=True)
        if not ok or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            raise OcrError(f"failed to extract HD frame at {at_ms}ms")
        match = _sample_match(project_root, evidence, slide, at_ms, tmp_path)
        if not match["same"]:
            raise HdFrameMismatch(
                f"HD frame does not match the measured sample at {at_ms}ms "
                f"(changed ratio {match['ratio']}, tile changed {match['tile_changed']})"
            )
        tmp_path.replace(target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return target, match


def _expected_engine_name(cfg: Config) -> str | None:
    provider = cfg.ocr.provider.lower().strip()
    if provider in {"vision", "apple-vision", "apple_vision"}:
        return "apple-vision"
    if provider in {"paddleocr", "paddle"}:
        return "paddleocr"
    return None


def ocr_frame(
    project_root: Path,
    cfg: Config,
    *,
    at_ms: int,
    slide_id: str | None = None,
    provider: OcrProvider | None = None,
    force: bool = False,
) -> dict:
    """Extract an HD frame at a measured sample moment and run OCR on it."""
    evidence: EvidenceManifest = manifest.load(project_root)
    slide = _find_slide_for_moment(evidence, at_ms, slide_id)
    frame_path, match = _ensure_hd_frame(project_root, evidence, slide, at_ms)
    rel_file = frame_path.relative_to(project_root).as_posix()
    image_hash = file_hash(frame_path)
    target = project_root / FRAME_OCR_DIR / f"frame_{at_ms:08d}.json"
    expected_engine = provider.name if provider is not None else _expected_engine_name(cfg)
    engine_options = _engine_options(provider)

    if not force and target.is_file():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            existing = None
        if (
            isinstance(existing, dict)
            and existing.get("schema_version") == FRAME_OCR_SCHEMA_VERSION
            and existing.get("source_hash") == evidence.source.content_hash
            and existing.get("slide_id") == slide.slide_id
            and existing.get("at_ms") == at_ms
            and existing.get("file") == rel_file
            and existing.get("image_hash") == image_hash
            and existing.get("language") == cfg.ocr.lang
            and (expected_engine is None or existing.get("engine") == expected_engine)
            and existing.get("engine_options", {}) == engine_options
            and existing.get("match") == match
        ):
            return {**existing, "cached": True}

    active = provider
    owns_provider = False
    try:
        if active is None:
            active = resolve_provider(cfg)
            owns_provider = True
        lines = active.read(frame_path)
    finally:
        if owns_provider and active is not None and hasattr(active, "close"):
            active.close()

    text = "\n".join(line["text"] for line in lines)
    payload: dict = {
        "schema_version": FRAME_OCR_SCHEMA_VERSION,
        "source_hash": evidence.source.content_hash,
        "slide_id": slide.slide_id,
        "at_ms": at_ms,
        "file": rel_file,
        "image_hash": image_hash,
        "match": match,
        "engine": active.name,
        "language": cfg.ocr.lang,
        "lines": lines,
        "text": text,
    }
    if engine_options:
        payload["engine_options"] = engine_options
    checkpoint.atomic_write_json(target, payload)
    return {**payload, "cached": False}


def ocr_reading_hd(
    project_root: Path,
    cfg: Config,
    *,
    scope: str = "primary",
    provider: OcrProvider | None = None,
    force: bool = False,
    progress: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    """Run on-demand HD frame OCR for reading-view images.

    ``scope="primary"`` processes only each section's primary slide;
    ``scope="shown"`` processes every shown image (primary + additional).
    """
    normalized_scope = scope.strip().lower()
    if normalized_scope not in {"primary", "shown"}:
        raise OcrError(
            f"unsupported reading HD OCR scope {scope!r}; supported: primary, shown"
        )
    from . import reading as reading_mod

    doc = reading_mod.build(project_root)
    targets: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for section in doc.sections:
        images = [section.primary] if section.primary is not None else []
        if normalized_scope == "shown":
            images.extend(section.additional)
        for image in images:
            key = (image.slide_id, image.at_ms)
            if key not in seen:
                seen.add(key)
                targets.append(key)

    if not targets:
        return {
            "total": 0,
            "processed": 0,
            "cached": 0,
            "rejected": [],
            "cancelled": False,
            "engine": None,
            "scope": normalized_scope,
        }

    active = provider or resolve_provider(cfg)
    processed = 0
    cached = 0
    rejected: list[dict] = []
    was_cancelled = False
    try:
        for index, (slide_id, at_ms) in enumerate(targets, start=1):
            if cancelled is not None and cancelled():
                was_cancelled = True
                break
            if progress is not None:
                progress(f"HD OCR {index}/{len(targets)} ({slide_id})")
            try:
                result = ocr_frame(
                    project_root,
                    cfg,
                    at_ms=at_ms,
                    slide_id=slide_id,
                    provider=active,
                    force=force,
                )
            except HdFrameMismatch as exc:
                # The measured thumbnail stays on display; no OCR for this moment.
                rejected.append({"slide_id": slide_id, "at_ms": at_ms, "reason": str(exc)})
                continue
            processed += 1
            if result.get("cached"):
                cached += 1
    finally:
        if provider is None and hasattr(active, "close"):
            active.close()

    reading_mod.build(project_root)
    return {
        "total": len(targets),
        "processed": processed,
        "cached": cached,
        "rejected": rejected,
        "cancelled": was_cancelled,
        "engine": active.name,
        "scope": normalized_scope,
    }


def load_frame_ocr(
    project_root: Path, evidence: EvidenceManifest
) -> tuple[dict[tuple[str, int], dict], list[QualityIssue]]:
    """Load validated per-frame HD OCR payloads keyed by ``(slide_id, at_ms)``."""
    frame_dir = project_root / FRAME_OCR_DIR
    if not frame_dir.is_dir():
        return {}, []
    slides = {
        slide.slide_id: slide
        for slide in evidence.slides
        if slide.status != "filtered"
    }
    root = project_root.resolve()
    pages: dict[tuple[str, int], dict] = {}
    issues: list[QualityIssue] = []

    for path in sorted(frame_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            issues.append(
                QualityIssue(
                    code="ocr_frame_corrupt",
                    message=f"corrupt HD frame OCR file {path.name}: {exc}",
                    severity="warning",
                    ref=path.name,
                )
            )
            continue
        if not isinstance(payload, dict) or payload.get("schema_version") != FRAME_OCR_SCHEMA_VERSION:
            issues.append(
                QualityIssue(
                    code="ocr_frame_schema_mismatch",
                    message=f"unsupported HD frame OCR schema in {path.name}",
                    severity="warning",
                    ref=path.name,
                )
            )
            continue
        if payload.get("source_hash") != evidence.source.content_hash:
            issues.append(
                QualityIssue(
                    code="ocr_frame_source_mismatch",
                    message=f"HD frame OCR {path.name} belongs to a different source",
                    severity="warning",
                    ref=path.name,
                )
            )
            continue
        slide_id = str(payload.get("slide_id") or "")
        at_ms = payload.get("at_ms")
        slide = slides.get(slide_id)
        if slide is None or not isinstance(at_ms, int) or at_ms not in _valid_moments(slide):
            issues.append(
                QualityIssue(
                    code="ocr_frame_slide_mismatch",
                    message=f"HD frame OCR {path.name} does not match an active slide moment",
                    severity="warning",
                    ref=path.name,
                )
            )
            continue
        rel_file = str(payload.get("file") or "")
        try:
            image_path = (project_root / rel_file).resolve()
        except OSError:
            image_path = Path()
        if not rel_file or not image_path.is_relative_to(root) or not image_path.is_file():
            issues.append(
                QualityIssue(
                    code="ocr_frame_artifact_missing",
                    message=f"HD frame image missing for {path.name}: {rel_file}",
                    severity="warning",
                    ref=path.name,
                )
            )
            continue
        if file_hash(image_path) != payload.get("image_hash"):
            issues.append(
                QualityIssue(
                    code="ocr_frame_image_mismatch",
                    message=f"HD frame image hash mismatch for {path.name}",
                    severity="warning",
                    ref=path.name,
                )
            )
            continue
        try:
            match = _sample_match(project_root, evidence, slide, at_ms, image_path)
        except OcrError as exc:
            match = {"same": False, "error": str(exc)}
        if not match.get("same"):
            issues.append(
                QualityIssue(
                    code="ocr_frame_sample_mismatch",
                    message=(
                        f"HD frame {rel_file} does not match the measured sample at "
                        f"{at_ms}ms; rerun `mediagist ocr --at-ms {at_ms}`"
                    ),
                    severity="warning",
                    ref=path.name,
                )
            )
            continue
        pages[(slide_id, at_ms)] = payload
    return pages, issues
