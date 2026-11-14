from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from mediagist import dedup
from mediagist.config import DedupConfig


FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"


def _slide(path: Path, text: str) -> None:
    image = Image.new("RGB", (640, 360), "#f7f5ef")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT, 48)
    small = ImageFont.truetype(FONT, 24)
    draw.rectangle((0, 0, 640, 8), fill="#0b6b5d")
    draw.text((50, 120), text, font=font, fill="#1d2329")
    draw.text((50, 260), "same footer", font=small, fill="#555")
    image.save(path, quality=95)


def test_same_template_different_text_is_not_merged(tmp_path: Path) -> None:
    raw = tmp_path / "slides" / "raw"
    raw.mkdir(parents=True)
    _slide(raw / "a.jpg", "First page: extract")
    _slide(raw / "b.jpg", "Second page: organize")

    candidates = [
        {"ts_ms": 0, "thumbnail": "slides/raw/a.jpg"},
        {"ts_ms": 3000, "thumbnail": "slides/raw/b.jpg"},
    ]
    slides, _ = dedup.cluster(candidates, tmp_path, DedupConfig())
    assert len(slides) == 2


def test_identical_frames_are_merged_with_occurrences(tmp_path: Path) -> None:
    raw = tmp_path / "slides" / "raw"
    raw.mkdir(parents=True)
    _slide(raw / "a.jpg", "First page: extract")
    _slide(raw / "a2.jpg", "First page: extract")

    candidates = [
        {"ts_ms": 0, "thumbnail": "slides/raw/a.jpg"},
        {"ts_ms": 5000, "thumbnail": "slides/raw/a2.jpg"},
    ]
    slides, _ = dedup.cluster(candidates, tmp_path, DedupConfig())
    assert len(slides) == 1
    assert [item["ts_ms"] for item in slides[0]["occurrences"]] == [0, 5000]
