from __future__ import annotations

import pytest

from mediagist.config import Config
from mediagist.knowledge import _title_candidate
from mediagist.models import SlideInfo, SlideOccurrence
from mediagist.ocr import _select_slides


def test_talk_profile_reduces_sampling_and_caps_ocr() -> None:
    cfg = Config().apply_profile("talk")
    assert cfg.scenes.periodic_sec == 20
    assert cfg.scenes.threshold == 0.45
    assert cfg.scenes.min_gap_ms == 1500
    assert cfg.ocr.max_slides == 120
    assert cfg.dedup.changed_pixel_ratio == 0.02


def test_slides_profile_sensitive_scene_threshold_for_fast_flips() -> None:
    cfg = Config().apply_profile("slides")
    assert cfg.scenes.periodic_sec == 3
    assert cfg.scenes.threshold == 0.12
    assert cfg.scenes.min_gap_ms == 500
    assert Config().scenes.threshold == 0.12
    assert Config().scenes.min_gap_ms == 500


def test_bare_defaults_equal_slides_profile() -> None:
    # `slides` is the default profile; Config() and Config.load() with a TOML file
    # (which applies the profile first) must start from the same values.
    bare = Config()
    slides = Config().apply_profile("slides")
    assert bare.profile == "slides"
    for section in ("scenes", "dedup", "ocr"):
        assert bare.section(section) == slides.section(section), section


def test_unknown_profile_rejected() -> None:
    with pytest.raises(ValueError):
        Config().apply_profile("unknown")


def test_title_candidate_rejects_station_logos() -> None:
    assert _title_candidate("CMG\n央视\nAgentic Factory") == "Agentic Factory"
    assert _title_candidate("CMG\n央视\n央视频") == ""
    assert _title_candidate("大优须") == ""


def test_ocr_selects_most_visible_slides_in_time_order() -> None:
    slides = [
        SlideInfo(
            slide_id="slide_0001",
            file="a.jpg",
            ts_ms=0,
            occurrences=[SlideOccurrence(ts_ms=0, thumbnail="a.jpg")],
        ),
        SlideInfo(
            slide_id="slide_0002",
            file="b.jpg",
            ts_ms=10_000,
            occurrences=[
                SlideOccurrence(ts_ms=10_000, thumbnail="b.jpg"),
                SlideOccurrence(ts_ms=20_000, thumbnail="b.jpg"),
            ],
        ),
        SlideInfo(
            slide_id="slide_0003",
            file="c.jpg",
            ts_ms=30_000,
            occurrences=[SlideOccurrence(ts_ms=30_000, thumbnail="c.jpg")],
        ),
    ]
    selected, skipped = _select_slides(slides, 60_000, 2)
    assert skipped == 1
    assert [slide.slide_id for slide in selected] == ["slide_0002", "slide_0003"]
