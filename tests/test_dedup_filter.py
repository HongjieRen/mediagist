from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from mediagist import dedup, filter as filter_mod
from mediagist.config import DedupConfig, FilterConfig


def _pattern(path: Path, offset: int) -> None:
    image = Image.new("L", (320, 240), 0)
    draw = ImageDraw.Draw(image)
    draw.rectangle((offset, 40, offset + 90, 200), fill=255)
    draw.line((0, 120, 320, 120), fill=180, width=3)
    image.save(path)


def _blank(path: Path) -> None:
    Image.new("L", (320, 240), 0).save(path)


def test_dedup_keeps_every_occurrence(tmp_path: Path) -> None:
    raw = tmp_path / "slides" / "raw"
    raw.mkdir(parents=True)
    _pattern(raw / "000000000000_0000.jpg", 20)
    _pattern(raw / "000003000000_0001.jpg", 200)
    _pattern(raw / "000006000000_0002.jpg", 20)

    candidates = [
        {"ts_ms": 0, "thumbnail": "slides/raw/000000000000_0000.jpg"},
        {"ts_ms": 3000, "thumbnail": "slides/raw/000003000000_0001.jpg"},
        {"ts_ms": 6000, "thumbnail": "slides/raw/000006000000_0002.jpg"},
    ]
    slides, warnings = dedup.cluster(candidates, tmp_path, DedupConfig())
    assert warnings == []
    assert len(slides) == 2

    first = slides[0]
    assert first["ts_ms"] == 0
    assert [item["ts_ms"] for item in first["occurrences"]] == [0, 6000]
    assert (tmp_path / first["thumbnail"]).is_file()
    assert (tmp_path / "slides" / "deduped.json").is_file()


def test_filter_moves_blank_but_keeps_content(tmp_path: Path) -> None:
    raw = tmp_path / "slides" / "raw"
    raw.mkdir(parents=True)
    _blank(raw / "blank.jpg")
    _pattern(raw / "content.jpg", 30)
    slides = [
        {
            "slide_id": "slide_0001",
            "ts_ms": 0,
            "thumbnail": "slides/raw/blank.jpg",
            "occurrences": [{"ts_ms": 0, "thumbnail": "slides/raw/blank.jpg"}],
        },
        {
            "slide_id": "slide_0002",
            "ts_ms": 1000,
            "thumbnail": "slides/raw/content.jpg",
            "occurrences": [{"ts_ms": 1000, "thumbnail": "slides/raw/content.jpg"}],
        },
    ]
    kept, warnings = filter_mod.process(tmp_path, slides, FilterConfig())
    assert [slide["slide_id"] for slide in kept] == ["slide_0002"]
    assert (tmp_path / "slides" / "removed" / "blank.jpg").is_file()
    assert warnings == []


def test_filter_never_publishes_zero_slides(tmp_path: Path) -> None:
    raw = tmp_path / "slides" / "raw"
    raw.mkdir(parents=True)
    _blank(raw / "one.jpg")
    _blank(raw / "two.jpg")
    slides = [
        {
            "slide_id": f"slide_{index:04d}",
            "ts_ms": index * 1000,
            "thumbnail": f"slides/raw/{name}.jpg",
            "occurrences": [],
        }
        for index, name in enumerate(["one", "two"], start=1)
    ]
    kept, warnings = filter_mod.process(tmp_path, slides, FilterConfig())
    assert len(kept) == 2
    assert any("all slides looked blank" in warning for warning in warnings)
