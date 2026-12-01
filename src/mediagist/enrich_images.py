"""Image preparation helpers for optional multimodal semantic enrichment."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2

if TYPE_CHECKING:
    from .enrich import Block

_VISION_ERROR_MARKERS = (
    "image_url",
    "image",
    "vision",
    "multimodal",
    "content must be a string",
    "expected string",
    "array",
    "does not support",
    "unsupported",
)


@dataclass(frozen=True)
class PreparedImage:
    slide_id: str
    file: str
    width: int
    height: int
    size_bytes: int
    data_url: str

    def audit_meta(self) -> dict[str, Any]:
        return {
            "slide_id": self.slide_id,
            "file": self.file,
            "width": self.width,
            "height": self.height,
            "bytes": self.size_bytes,
        }


def looks_like_vision_unsupported(detail: str) -> bool:
    """Return True when an HTTP 400/422 detail indicates images are unsupported."""
    lowered = detail.lower()
    return any(marker in lowered for marker in _VISION_ERROR_MARKERS)


def _sample_indices(total: int, limit: int) -> list[int]:
    if total <= limit:
        return list(range(total))
    if limit <= 1:
        return [0]
    return sorted({int(round(i * (total - 1) / (limit - 1))) for i in range(limit)})


def _encode_slide(path: Path, max_px: int) -> tuple[int, int, int, str] | None:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        return None
    longest = max(width, height)
    if max_px > 0 and longest > max_px:
        scale = max_px / float(longest)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        height, width = image.shape[:2]
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return None
    raw = buf.tobytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return width, height, len(raw), f"data:image/jpeg;base64,{b64}"


def prepare_group_images(
    blocks: list["Block"],
    root: Path,
    *,
    max_images: int = 8,
    max_px: int = 1280,
) -> list[PreparedImage]:
    """Deduplicate slides across blocks, cap with even sampling, and resize."""
    if max_images <= 0:
        return []
    ordered: list[tuple[str, str]] = []
    seen: set[str] = set()
    for block in blocks:
        for slide, _start, _end in block.slides:
            if slide.slide_id in seen:
                continue
            seen.add(slide.slide_id)
            ordered.append((slide.slide_id, slide.file))

    chosen = [ordered[i] for i in _sample_indices(len(ordered), max_images)]
    prepared: list[PreparedImage] = []
    for slide_id, rel_file in chosen:
        path = (root / rel_file).resolve()
        if not path.is_file():
            continue
        encoded = _encode_slide(path, max_px)
        if encoded is None:
            continue
        width, height, size_bytes, data_url = encoded
        prepared.append(
            PreparedImage(
                slide_id=slide_id,
                file=rel_file,
                width=width,
                height=height,
                size_bytes=size_bytes,
                data_url=data_url,
            )
        )
    return prepared


def build_multimodal_content(
    user_text: str, images: list[PreparedImage]
) -> list[dict[str, Any]]:
    """Build an OpenAI-compatible multimodal user content array."""
    parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for img in images:
        parts.append({"type": "text", "text": f"[{img.slide_id}]"})
        parts.append({"type": "image_url", "image_url": {"url": img.data_url}})
    return parts
