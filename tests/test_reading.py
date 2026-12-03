from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from mediagist import dedup, reading, revisions
from mediagist.config import Config
from mediagist.fingerprint import file_hash, sha256_content
from mediagist.models import Transcript


def _png(path: Path, marks: tuple = (), noise: int = 0, seed: int = 0) -> None:
    """320x180 white frame; marks are (x0, y0, x1, y1) black rectangles.
    Coordinates stay even so the 2:1 signature downscale is exact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (320, 180), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    for x0, y0, x1, y1 in marks:
        draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
    if noise:
        array = np.asarray(image).astype(np.int16)
        rng = np.random.default_rng(seed)
        array = array + rng.integers(-noise, noise + 1, array.shape)
        image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))
    image.save(path)


# sig-scale effects (160x90): 60 px -> global 0.42% but one 32x32 tile at 5.9%
LINE = ((4, 80, 63, 83),)
# sig-scale 13x1 px -> one tile at ~1.3%: the frozen MIT circle-annotation scale
THIN_LINE = ((4, 80, 29, 81),)
# sig-scale 8x8 block -> global 0.44% but one tile at 6.25%
SQUARE = ((16, 80, 31, 95),)
# sig-scale 16x16 block in the left half -> global 1.78%
BIG_SQUARE = ((16, 80, 47, 111),)


def _write_project(
    root: Path,
    *,
    slides: list[dict] | None = None,
    segments: list[tuple[str, int, int, str]] | None = None,
    duration_ms: int = 20000,
    config_edit=None,
    request_config: dict | None = None,
    provider: str = "fixture",
) -> Path:
    from mediagist import checkpoint
    from mediagist.models import (
        EvidenceManifest,
        SlideInfo,
        SlideOccurrence,
        SourceInfo,
        TranscriptSegment,
    )

    source_file = root / "source.fixture"
    root.mkdir(parents=True, exist_ok=True)
    source_file.write_bytes(b"reading fixture source")
    source = SourceInfo(
        path=str(source_file),
        size_bytes=source_file.stat().st_size,
        mtime_ns=source_file.stat().st_mtime_ns,
        content_hash=sha256_content(source_file),
        duration_ms=duration_ms,
    )
    config = Config().model_dump()
    if config_edit is not None:
        config_edit(config)
    slide_models = [
        SlideInfo(
            slide_id=item["slide_id"],
            file=item["file"],
            ts_ms=item["ts_ms"],
            occurrences=[
                SlideOccurrence(ts_ms=ts, thumbnail=thumb)
                for ts, thumb in item["occurrences"]
            ],
            status=item.get("status", "ok"),
        )
        for item in (slides or [])
    ]
    manifest = EvidenceManifest(source=source, slides=slide_models, config=config)
    checkpoint.atomic_write_json(root / "manifest.json", manifest.model_dump(mode="json"))
    if segments is not None:
        transcript = Transcript(
            source_hash=source.content_hash,
            provider=provider,
            model="fixture",
            request_config=request_config or {},
            segments=[
                TranscriptSegment(id=i, start_ms=s, end_ms=e, text=t)
                for i, s, e, t in segments
            ],
        )
        checkpoint.atomic_write_json(
            root / "transcript/transcript.json", transcript.model_dump(mode="json")
        )
    return root


def _slide(slide_id: str, ts_ms: int, occurrences: list[tuple[int, str]], file: str | None = None) -> dict:
    return {
        "slide_id": slide_id,
        "file": file or occurrences[0][1],
        "ts_ms": ts_ms,
        "occurrences": occurrences,
    }


@pytest.mark.parametrize(
    ("section", "option", "value"),
    [("scenes", "periodic_sec", 8), ("dedup", "changed_pixel_ratio", 0.03)],
)
def test_selection_config_change_invalidates_reading(
    tmp_path: Path, section: str, option: str, value: float
) -> None:
    _png(tmp_path / "frame.jpg")
    root = _write_project(tmp_path, slides=[_slide("a", 1000, [(1000, "frame.jpg")])])
    reading.build(root)
    path = root / "manifest.json"
    evidence = json.loads(path.read_text(encoding="utf-8"))
    evidence["config"][section][option] = value
    path.write_text(json.dumps(evidence), encoding="utf-8")

    with pytest.raises(reading.ReadingError, match="out of date"):
        reading.load_current(root)


def _all_images(document: reading.ReadingDocument) -> list[reading.ReadingImage]:
    images = []
    for section in document.sections:
        if section.primary is not None:
            images.append(section.primary)
        images.extend(section.additional)
    return images


def test_a_b_a_is_three_runs(tmp_path: Path) -> None:
    _png(tmp_path / "a0.jpg")
    _png(tmp_path / "a1.jpg")
    _png(tmp_path / "a2.jpg")
    _png(tmp_path / "a3.jpg")
    _png(tmp_path / "b0.jpg", marks=BIG_SQUARE)
    _png(tmp_path / "b1.jpg", marks=BIG_SQUARE)
    root = _write_project(
        tmp_path,
        slides=[
            _slide("slide_a", 0, [(0, "a0.jpg"), (1000, "a1.jpg"), (4000, "a2.jpg"), (5000, "a3.jpg")]),
            _slide("slide_b", 2000, [(2000, "b0.jpg"), (3000, "b1.jpg")]),
        ],
    )
    document = reading.build(root)
    assert len(document.sections) == 3
    primaries = [section.primary for section in document.sections]
    assert [image.slide_id for image in primaries if image] == ["slide_a", "slide_b", "slide_a"]
    assert [section.start_ms for section in document.sections] == [0, 2000, 4000]
    assert primaries[0].at_ms == 0 and primaries[2].at_ms == 4000  # type: ignore[union-attr]


def test_single_fast_page_has_no_stable_primary(tmp_path: Path) -> None:
    _png(tmp_path / "fast.jpg")
    root = _write_project(
        tmp_path,
        slides=[_slide("slide_a", 1000, [(1000, "fast.jpg")])],
        duration_ms=10000,
    )
    document = reading.build(root)
    assert len(document.sections) == 1
    section = document.sections[0]
    assert section.primary is None
    assert [image.at_ms for image in section.additional] == [1000]
    assert section.end_ms == 4000  # one sampling period past the only sample


def test_tile_rule_catches_thin_line_change(tmp_path: Path) -> None:
    _png(tmp_path / "t0.jpg")
    _png(tmp_path / "t1.jpg", marks=LINE)
    _png(tmp_path / "t2.jpg", noise=8, seed=7)
    base = dedup.pixel_signature(tmp_path / "t0.jpg")
    line = dedup.pixel_signature(tmp_path / "t1.jpg")
    noise = dedup.pixel_signature(tmp_path / "t2.jpg")
    assert base is not None and line is not None and noise is not None
    # the line stays below the global ratio; only the tile rule can catch it
    assert dedup.changed_pixel_ratio(base, line) < 0.005
    assert dedup.changed_pixel_ratio(base, noise) == 0.0  # pure compression noise
    root = _write_project(
        tmp_path,
        slides=[_slide("slide_a", 0, [(0, "t0.jpg"), (1000, "t1.jpg"), (2000, "t2.jpg")])],
    )
    document = reading.build(root)
    assert len(document.sections) == 1
    section = document.sections[0]
    assert section.primary is not None and section.primary.at_ms == 0
    assert [image.at_ms for image in section.additional] == [1000]  # line kept
    assert all(image.at_ms != 2000 for image in _all_images(document))  # noise suppressed


def test_annotation_block_below_global_ratio_kept_as_alternate(tmp_path: Path) -> None:
    _png(tmp_path / "t0.jpg")
    _png(tmp_path / "t1.jpg", marks=SQUARE)
    _png(tmp_path / "t2.jpg")
    base = dedup.pixel_signature(tmp_path / "t0.jpg")
    marked = dedup.pixel_signature(tmp_path / "t1.jpg")
    assert base is not None and marked is not None
    assert dedup.changed_pixel_ratio(base, marked) < 0.005
    root = _write_project(
        tmp_path,
        slides=[_slide("slide_a", 0, [(0, "t0.jpg"), (1000, "t1.jpg"), (2000, "t2.jpg")])],
    )
    section = reading.build(root).sections[0]
    assert section.primary is not None and section.primary.at_ms == 0
    assert [image.at_ms for image in section.additional] == [1000]


def test_annotation_at_frozen_mit_scale_kept_as_alternate(tmp_path: Path) -> None:
    """A mark at the frozen MIT circle scale (~1.3% of one tile) must surface."""
    _png(tmp_path / "t0.jpg")
    _png(tmp_path / "t1.jpg", marks=THIN_LINE)
    _png(tmp_path / "t2.jpg", noise=8, seed=11)
    base = dedup.pixel_signature(tmp_path / "t0.jpg")
    marked = dedup.pixel_signature(tmp_path / "t1.jpg")
    noise = dedup.pixel_signature(tmp_path / "t2.jpg")
    assert base is not None and marked is not None and noise is not None
    assert dedup.changed_pixel_ratio(base, marked) < 0.005
    assert not reading._has_changed_tile(base, noise)  # noise stays suppressed
    assert reading._has_changed_tile(base, marked)
    root = _write_project(
        tmp_path,
        slides=[_slide("slide_a", 0, [(0, "t0.jpg"), (1000, "t1.jpg"), (2000, "t2.jpg")])],
    )
    section = reading.build(root).sections[0]
    assert [image.at_ms for image in section.additional] == [1000]


def test_pure_text_section_when_no_run_qualifies(tmp_path: Path) -> None:
    for name in ("p0.jpg", "p1.jpg", "p2.jpg"):
        _png(tmp_path / name)
    root = _write_project(
        tmp_path,
        slides=[
            _slide("slide_a", 0, [(0, "p0.jpg")]),
            _slide("slide_b", 1000, [(1000, "p1.jpg")]),
            _slide("slide_c", 2000, [(2000, "p2.jpg")]),
        ],
        segments=[("s1", 0, 1500, "第一段"), ("s2", 1600, 2500, "第二段")],
    )
    document = reading.build(root)
    assert len(document.sections) == 1
    section = document.sections[0]
    assert section.primary is None
    assert [image.at_ms for image in section.additional] == [0, 1000, 2000]
    assert [member.id for paragraph in section.paragraphs for member in paragraph.segments] == [
        "s1",
        "s2",
    ]


def test_paragraph_breaks_on_pause_length_and_overlong(tmp_path: Path) -> None:
    root = _write_project(
        tmp_path,
        segments=[
            ("s1", 0, 1000, "Hello"),
            ("s2", 1200, 2000, "world"),
            ("s3", 6000, 7000, "y" * 200),  # pause 4000ms breaks before this
            ("s4", 7000, 8000, "z" * 300),  # merge 200+1+300 > 420 breaks
            ("s5", 8100, 9000, "w" * 500),  # overlong single stays whole
        ],
    )
    document = reading.build(root)
    assert len(document.sections) == 1
    paragraphs = document.sections[0].paragraphs
    assert [[member.id for member in paragraph.segments] for paragraph in paragraphs] == [
        ["s1", "s2"],
        ["s3"],
        ["s4"],
        ["s5"],
    ]
    assert paragraphs[0].start_ms == 0 and paragraphs[0].end_ms == 2000
    assert len(paragraphs[3].segments[0].text) == 500


def test_paragraph_breaks_on_section_change(tmp_path: Path) -> None:
    _png(tmp_path / "a0.jpg")
    _png(tmp_path / "a1.jpg")
    _png(tmp_path / "b0.jpg", marks=BIG_SQUARE)
    _png(tmp_path / "b1.jpg", marks=BIG_SQUARE)
    root = _write_project(
        tmp_path,
        slides=[
            _slide("slide_a", 0, [(0, "a0.jpg"), (1000, "a1.jpg")]),
            _slide("slide_b", 5000, [(5000, "b0.jpg"), (6000, "b1.jpg")]),
        ],
        segments=[("s1", 1000, 2000, "第一部分"), ("s2", 5100, 6000, "第二部分")],
    )
    document = reading.build(root)
    assert len(document.sections) == 2
    first, second = document.sections
    assert [[m.id for m in p.segments] for p in first.paragraphs] == [["s1"]]
    assert [[m.id for m in p.segments] for p in second.paragraphs] == [["s2"]]


def test_tail_window_extends_exactly_one_periodic_sec(tmp_path: Path) -> None:
    _png(tmp_path / "t0.jpg")
    _png(tmp_path / "t1.jpg")
    root = _write_project(
        tmp_path,
        slides=[_slide("slide_a", 0, [(0, "t0.jpg"), (1000, "t1.jpg")])],
        segments=[("late", 5000, 6000, "尾窗之后的文字")],
    )
    document = reading.build(root)
    assert document.sections[0].end_ms == 4000  # 1000 + one 3s sampling period
    trailing = document.sections[1]
    assert trailing.primary is None and trailing.additional == []
    assert trailing.start_ms == 5000
    assert [m.id for p in trailing.paragraphs for m in p.segments] == ["late"]

    def five_seconds(config: dict) -> None:
        config["scenes"]["periodic_sec"] = 5

    other = _write_project(
        tmp_path / "other",
        slides=[_slide("slide_a", 0, [(0, "t0.jpg"), (1000, "t1.jpg")])],
        config_edit=five_seconds,
    )
    for name in ("t0.jpg", "t1.jpg"):
        _png(other / name)
    document = reading.build(other)
    assert document.sections[0].end_ms == 6000  # 1000 + one 5s sampling period


def test_missing_image_omitted_and_representative_only_at_its_ts(tmp_path: Path) -> None:
    _png(tmp_path / "rep_a.jpg")
    _png(tmp_path / "a0.jpg")
    _png(tmp_path / "a1.jpg")
    # a2.jpg intentionally not created
    _png(tmp_path / "rep_b.jpg", marks=SQUARE)
    _png(tmp_path / "b1.jpg", marks=SQUARE)
    # b0.jpg (occurrence at ts_ms) intentionally not created
    root = _write_project(
        tmp_path,
        slides=[
            _slide(
                "slide_a",
                0,
                [(0, "a0.jpg"), (1000, "a1.jpg"), (2000, "a2.jpg")],
                file="rep_a.jpg",
            ),
            _slide("slide_b", 5000, [(5000, "b0.jpg"), (6000, "b1.jpg")], file="rep_b.jpg"),
        ],
    )
    document = reading.build(root)
    assert all(image.at_ms != 2000 for image in _all_images(document))
    first, second = document.sections
    assert first.primary is not None and first.primary.file == "a0.jpg"  # real occurrence
    # the representative frame stands in only at exactly slide.ts_ms
    assert second.primary is not None
    assert second.primary.at_ms == 5000 and second.primary.file == "rep_b.jpg"


def test_same_time_different_slide_conflict(tmp_path: Path) -> None:
    _png(tmp_path / "x.jpg")
    _png(tmp_path / "y.jpg")
    root = _write_project(
        tmp_path,
        slides=[
            _slide("slide_a", 1000, [(1000, "x.jpg")]),
            _slide("slide_b", 1000, [(1000, "y.jpg")]),
        ],
    )
    with pytest.raises(reading.ReadingError):
        reading.build(root)


@pytest.mark.parametrize(
    "roi",
    ["hello", "10%,10%-5%,90%", "0%,0%-100%,101%", "0%,0%-100.5%,100%", "50%,50%-50%,60%"],
)
def test_invalid_roi_rejected(tmp_path: Path, roi: str) -> None:
    _png(tmp_path / "t0.jpg")
    _png(tmp_path / "t1.jpg")

    def edit(config: dict) -> None:
        config["reading"]["roi"] = roi

    root = _write_project(
        tmp_path,
        slides=[_slide("slide_a", 0, [(0, "t0.jpg"), (1000, "t1.jpg")])],
        config_edit=edit,
    )
    with pytest.raises(reading.ReadingError):
        reading.build(root)


def test_roi_changes_comparison_but_paths_stay_original(tmp_path: Path) -> None:
    def make(root: Path, roi: str | None) -> Path:
        _png(root / "r0.jpg")
        _png(root / "r1.jpg", marks=BIG_SQUARE)  # change only in the left half

        def edit(config: dict) -> None:
            config["reading"]["roi"] = roi

        return _write_project(
            root,
            slides=[_slide("slide_a", 0, [(0, "r0.jpg"), (1000, "r1.jpg")])],
            config_edit=edit if roi is not None else None,
        )

    without = reading.build(make(tmp_path / "without", None))
    assert without.sections[0].primary is None  # change visible -> no stable primary
    assert [image.at_ms for image in without.sections[0].additional] == [0, 1000]

    with_roi = reading.build(make(tmp_path / "with", "50%,0%-100%,100%"))
    section = with_roi.sections[0]
    assert section.primary is not None and section.primary.at_ms == 0  # change cropped away
    assert section.additional == []
    assert section.primary.file == "r0.jpg"  # original uncropped path
    with Image.open(tmp_path / "with" / "r0.jpg") as image:
        assert image.size == (320, 180)  # never rewrote a cropped file


def test_double_build_byte_identical(tmp_path: Path) -> None:
    _png(tmp_path / "t0.jpg")
    _png(tmp_path / "t1.jpg", marks=LINE)
    _png(tmp_path / "t2.jpg")
    root = _write_project(
        tmp_path,
        slides=[_slide("slide_a", 0, [(0, "t0.jpg"), (1000, "t1.jpg"), (2000, "t2.jpg")])],
        segments=[("s1", 0, 1500, "文字")],
    )
    first = reading.build(root)
    path = root / "knowledge" / "reading.json"
    first_bytes = path.read_bytes()
    second = reading.build(root)
    assert path.read_bytes() == first_bytes
    assert first.model_dump(mode="json") == second.model_dump(mode="json")
    assert reading.load_current(root).model_dump(mode="json") == first.model_dump(mode="json")


def test_load_current_roundtrip_and_missing(tmp_path: Path) -> None:
    root = _write_project(tmp_path, segments=[("s1", 0, 1000, "你好")])
    with pytest.raises(reading.ReadingError):
        reading.load_current(root)  # not built yet
    built = reading.build(root)
    loaded = reading.load_current(root)
    assert loaded.model_dump(mode="json") == built.model_dump(mode="json")
    (root / "knowledge" / "reading.json").unlink()
    with pytest.raises(reading.ReadingError):
        reading.load_current(root)


def test_load_current_corrupt(tmp_path: Path) -> None:
    root = _write_project(tmp_path, segments=[("s1", 0, 1000, "你好")])
    reading.build(root)
    (root / "knowledge" / "reading.json").write_text("not json{{", encoding="utf-8")
    with pytest.raises(reading.ReadingError):
        reading.load_current(root)


def test_load_current_stale_after_transcript_edit(tmp_path: Path) -> None:
    root = _write_project(tmp_path, segments=[("s1", 0, 1000, "原始识别")])
    reading.build(root)
    payload = json.loads((root / "transcript/transcript.json").read_text(encoding="utf-8"))
    payload["segments"][0]["text"] = "重新导入的识别"
    (root / "transcript/transcript.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(reading.ReadingError):
        reading.load_current(root)


def test_load_current_stale_after_image_delete(tmp_path: Path) -> None:
    _png(tmp_path / "t0.jpg")
    _png(tmp_path / "t1.jpg")
    root = _write_project(
        tmp_path, slides=[_slide("slide_a", 0, [(0, "t0.jpg"), (1000, "t1.jpg")])]
    )
    reading.build(root)
    (tmp_path / "t1.jpg").unlink()
    with pytest.raises(reading.ReadingError):
        reading.load_current(root)


def test_load_current_rejects_path_outside_project(tmp_path: Path) -> None:
    _png(tmp_path / "t0.jpg")
    _png(tmp_path / "t1.jpg")
    root = _write_project(
        tmp_path, slides=[_slide("slide_a", 0, [(0, "t0.jpg"), (1000, "t1.jpg")])]
    )
    reading.build(root)
    path = root / "knowledge" / "reading.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["sections"][0]["primary"]["file"] = "../escape.jpg"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(reading.ReadingError):
        reading.load_current(root)


def test_empty_project_zero_sections(tmp_path: Path) -> None:
    root = _write_project(tmp_path)
    document = reading.build(root)
    assert document.sections == []
    assert document.transcript_label == "还没有转写"
    assert document.title == "source"  # source file stem fallback
    assert document.author is None and document.origin_url is None
    assert reading.load_current(root).sections == []


def test_transcript_only_and_slides_only(tmp_path: Path) -> None:
    text_root = _write_project(tmp_path / "text", segments=[("s1", 0, 2000, "只有文字")])
    document = reading.build(text_root)
    assert len(document.sections) == 1
    assert document.sections[0].primary is None
    assert document.sections[0].additional == []
    assert [m.id for p in document.sections[0].paragraphs for m in p.segments] == ["s1"]

    slides_root = tmp_path / "slides"
    _png(slides_root / "t0.jpg")
    _png(slides_root / "t1.jpg")
    only_slides = _write_project(
        slides_root, slides=[_slide("slide_a", 0, [(0, "t0.jpg"), (1000, "t1.jpg")])]
    )
    document = reading.build(only_slides)
    assert len(document.sections) == 1
    assert document.sections[0].primary is not None
    assert document.sections[0].paragraphs == []
    assert document.transcript_label == "还没有转写"


def test_ocr_attached_to_validated_representative_only(tmp_path: Path) -> None:
    _png(tmp_path / "rep.jpg")  # representative frame of slide_0001
    _png(tmp_path / "same.jpg")  # unchanged repeat of the representative content
    _png(tmp_path / "alt.jpg", marks=BIG_SQUARE)  # changed occurrence frame
    _png(tmp_path / "rep_b.jpg")  # representative of slide_0002 (never a candidate)
    _png(tmp_path / "b0.jpg")
    _png(tmp_path / "b1.jpg")
    root = _write_project(
        tmp_path,
        slides=[
            _slide(
                "slide_0001",
                0,
                [(0, "missing_occ.jpg"), (1000, "alt.jpg"), (2000, "same.jpg")],
                file="rep.jpg",
            ),
            _slide("slide_0002", 5000, [(5000, "b0.jpg"), (6000, "b1.jpg")], file="rep_b.jpg"),
        ],
    )
    source_hash = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["source"][
        "content_hash"
    ]
    ocr_dir = root / "ocr"
    ocr_dir.mkdir()
    for slide_id, file, text in (
        ("slide_0001", "rep.jpg", "目录 第一节"),
        ("slide_0002", "rep_b.jpg", "不应出现的文字"),
    ):
        (ocr_dir / f"{slide_id}.json").write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "source_hash": source_hash,
                    "slide_id": slide_id,
                    "file": file,
                    "image_hash": file_hash(root / file),
                    "lines": [],
                    "text": text,
                }
            ),
            encoding="utf-8",
        )
    (ocr_dir / "index.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "source_hash": source_hash,
                "slides": {
                    "slide_0001": "ocr/slide_0001.json",
                    "slide_0002": "ocr/slide_0002.json",
                },
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )
    document = reading.build(root)
    first, second = document.sections
    assert first.primary is not None and first.primary.file == "rep.jpg"
    assert first.primary.ocr_text == "目录 第一节"  # validated representative identity
    assert [image.ocr_text for image in first.additional] == [None]  # alternate is not OCR
    # occurrence thumbnails are never the OCR original, even with a valid payload
    assert second.primary is not None and second.primary.file == "b0.jpg"
    assert second.primary.ocr_text is None


def test_crossing_segment_not_split_low_coverage_text_only(tmp_path: Path) -> None:
    _png(tmp_path / "a0.jpg")
    _png(tmp_path / "a1.jpg")
    _png(tmp_path / "b0.jpg", marks=BIG_SQUARE)
    _png(tmp_path / "b1.jpg", marks=BIG_SQUARE)
    crossing = "跨页的一句完整的话不应该被拆开"
    root = _write_project(
        tmp_path,
        slides=[
            _slide("slide_a", 0, [(0, "a0.jpg"), (1000, "a1.jpg")]),
            _slide("slide_b", 5000, [(5000, "b0.jpg"), (6000, "b1.jpg")]),
        ],
        segments=[("inside", 1000, 3000, "完全在第一节内"), ("cross", 4500, 6000, crossing)],
    )
    document = reading.build(root)
    assert len(document.sections) == 3
    first, overflow, second = document.sections
    assert first.primary is not None and first.primary.slide_id == "slide_a"
    assert [m.id for p in first.paragraphs for m in p.segments] == ["inside"]
    # 500ms of 1500ms covered < half -> pure-text section, image not borrowed
    assert overflow.primary is None and overflow.additional == []
    members = [m for p in overflow.paragraphs for m in p.segments]
    assert [m.id for m in members] == ["cross"]
    assert members[0].text == crossing  # never split
    assert second.primary is not None and second.primary.slide_id == "slide_b"
    assert second.paragraphs == []


def test_revision_member_fields(tmp_path: Path) -> None:
    root = _write_project(tmp_path, segments=[("s1", 0, 6000, "原始转写")])
    source_hash = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["source"][
        "content_hash"
    ]
    key = revisions.transcript_key(source_hash, 0, 6000)
    revisions.add_edit(
        root, kind="transcript", key=key, field="text", value="修订后", note="听写纠错"
    )
    document = reading.build(root)
    member = document.sections[0].paragraphs[0].segments[0]
    assert member.text == "修订后"
    assert member.original_text == "原始转写"
    assert member.revision_note == "听写纠错"
    assert reading.load_current(root).sections[0].paragraphs[0].segments[0].text == "修订后"


def test_title_author_origin(tmp_path: Path) -> None:
    root = _write_project(
        tmp_path,
        segments=[("s1", 0, 1000, "你好")],
        request_config={
            "title": "课程标题",
            "author": "讲者",
            "origin_url": "https://example.com/lecture",
        },
    )
    document = reading.build(root)
    assert document.title == "课程标题"
    assert document.author == "讲者"
    assert document.origin_url == "https://example.com/lecture"


def _label(provider: str | None, request_config: dict | None = None) -> str:
    if provider is None:
        return reading.source_label(None)
    return reading.source_label(
        Transcript(
            source_hash="fixturehash1234",
            provider=provider,
            model="fixture",
            request_config=request_config or {},
        )
    )


def test_source_label_mapping() -> None:
    assert _label(None) == "还没有转写"
    assert _label("subtitle") == "本地字幕"
    assert (
        _label("course2md", {"attribution": "course2md 原始时间线（人工字幕）"})
        == "course2md 原始时间线（人工字幕）"
    )
    assert _label("course2md", {"transcript_source": "subtitle"}) == "course2md 原始时间线（subtitle）"
    assert _label("course2md") == "course2md 原始时间线"
    assert _label("auto") == "语音识别稿（ASR）"
    assert _label("mlx-whisper") == "语音识别稿（ASR）"
    assert _label("mlx_whisper") == "语音识别稿（ASR）"
    assert _label("fixture") == "转写（fixture）"


def _member_keys(document: reading.ReadingDocument) -> list[tuple]:
    return sorted(
        (m.id, m.start_ms, m.end_ms, m.text, m.original_text, m.revision_note)
        for section in document.sections
        for paragraph in section.paragraphs
        for m in paragraph.segments
    )


def _image_keys(document: reading.ReadingDocument) -> list[tuple]:
    return sorted(
        (image.slide_id, image.file, image.at_ms, image.ocr_text)
        for image in _all_images(document)
    )


def test_long_text_section_prefers_pause_cut(tmp_path: Path) -> None:
    segments = [(f"a{t}", t, t + 10_000, f"稀疏{t}") for t in range(0, 300_000, 30_000)]
    segments += [(f"b{t}", t, t + 1_000, f"密{t}") for t in range(320_000, 360_000, 2_000)]
    segments += [(f"c{t}", t, t + 1_000, f"后{t}") for t in range(360_000, 401_000, 2_000)]
    root = _write_project(tmp_path, segments=segments, duration_ms=500_000)
    document = reading.build(root)
    assert [(s.start_ms, s.end_ms) for s in document.sections] == [
        (0, 320_000),  # pause of 40s before the dense tail, not the 360s deadline
        (320_000, 401_000),
    ]
    assert _member_keys(document) == sorted(
        (i, s, e, t, None, None) for i, s, e, t in segments
    )
    assert reading.load_current(root).model_dump(mode="json") == document.model_dump(
        mode="json"
    )


def test_long_text_section_hard_cut_without_pause(tmp_path: Path) -> None:
    segments = [(f"s{t}", t, t + 1_000, f"句{t}") for t in range(0, 401_000, 2_000)]
    root = _write_project(tmp_path, segments=segments, duration_ms=500_000)
    document = reading.build(root)
    assert [(s.start_ms, s.end_ms) for s in document.sections] == [
        (0, 360_000),
        (360_000, 401_000),
    ]
    # speech starting exactly at the cut opens the next window
    first_members = [
        m.id for p in document.sections[0].paragraphs for m in p.segments
    ]
    second_members = [
        m.id for p in document.sections[1].paragraphs for m in p.segments
    ]
    assert "s358000" in first_members and "s360000" not in first_members
    assert second_members[0] == "s360000"
    assert _member_keys(document) == sorted(
        (i, s, e, t, None, None) for i, s, e, t in segments
    )


def test_cross_window_sentence_stays_whole(tmp_path: Path) -> None:
    crossing = "跨窗的长句保持完整不裁也不复写"
    segments = [(f"s{t}", t, t + 1_000, f"句{t}") for t in range(0, 358_000, 2_000)]
    segments.append(("long", 358_000, 370_000, crossing))
    segments += [(f"t{t}", t, t + 1_000, f"尾{t}") for t in range(372_000, 401_000, 2_000)]
    root = _write_project(tmp_path, segments=segments, duration_ms=500_000)
    document = reading.build(root)
    assert [(s.start_ms, s.end_ms) for s in document.sections] == [
        (0, 360_000),
        (360_000, 401_000),
    ]
    first_members = [
        m for p in document.sections[0].paragraphs for m in p.segments
    ]
    assert first_members[-1].id == "long"
    assert first_members[-1].text == crossing
    assert all(
        m.id != "long"
        for p in document.sections[1].paragraphs
        for m in p.segments
    )
    assert _member_keys(document) == sorted(
        (i, s, e, t, None, None) for i, s, e, t in segments
    )


def test_long_silence_produces_no_empty_window(tmp_path: Path) -> None:
    segments = [(f"a{t}", t, t + 1_000, f"前{t}") for t in range(0, 100_000, 2_000)]
    segments += [(f"b{t}", t, t + 1_000, f"后{t}") for t in range(800_000, 809_000, 2_000)]
    root = _write_project(tmp_path, segments=segments, duration_ms=900_000)
    document = reading.build(root)
    assert [(s.start_ms, s.end_ms) for s in document.sections] == [
        (0, 360_000),
        (800_000, 809_000),  # silent span skipped, no empty sections
    ]
    assert _member_keys(document) == sorted(
        (i, s, e, t, None, None) for i, s, e, t in segments
    )


def test_window_boundaries_for_attributed_images(tmp_path: Path) -> None:
    _png(tmp_path / "w0.jpg")
    _png(tmp_path / "w1.jpg", marks=LINE)
    _png(tmp_path / "w2.jpg", marks=SQUARE)
    root = _write_project(
        tmp_path,
        slides=[
            _slide(
                "slide_a",
                0,
                [(0, "w0.jpg"), (360_000, "w1.jpg"), (363_000, "w2.jpg")],
            )
        ],
        duration_ms=363_000,
    )
    document = reading.build(root)
    assert [(s.start_ms, s.end_ms) for s in document.sections] == [
        (0, 360_000),
        (360_000, 363_000),
    ]
    first, second = document.sections
    assert [image.at_ms for image in first.additional] == [0]
    # an image exactly at the internal cut opens the next window; one exactly
    # at the original section end closes the final window
    assert [image.at_ms for image in second.additional] == [360_000, 363_000]
    assert _image_keys(document) == sorted(
        [
            ("slide_a", "w0.jpg", 0, None),
            ("slide_a", "w1.jpg", 360_000, None),
            ("slide_a", "w2.jpg", 363_000, None),
        ]
    )


def test_short_text_section_stays_single(tmp_path: Path) -> None:
    segments = [(f"s{t}", t, t + 1_000, f"句{t}") for t in range(0, 200_000, 2_000)]
    root = _write_project(tmp_path, segments=segments, duration_ms=300_000)
    document = reading.build(root)
    assert len(document.sections) == 1
    section = document.sections[0]
    assert (section.start_ms, section.end_ms) == (0, 199_000)
    assert _member_keys(document) == sorted(
        (i, s, e, t, None, None) for i, s, e, t in segments
    )


def test_reading_2_cache_is_stale(tmp_path: Path, monkeypatch) -> None:
    root = _write_project(tmp_path, segments=[("s1", 0, 1000, "你好")])
    with monkeypatch.context() as patch:
        patch.setattr(reading, "RULES_VERSION", "reading-2")
        reading.build(root)
    with pytest.raises(reading.ReadingError, match="out of date"):
        reading.load_current(root)


def test_reading_3_cache_is_stale(tmp_path: Path, monkeypatch) -> None:
    root = _write_project(tmp_path, segments=[("s1", 0, 1000, "你好")])
    with monkeypatch.context() as patch:
        patch.setattr(reading, "RULES_VERSION", "reading-3")
        reading.build(root)
    with pytest.raises(reading.ReadingError, match="out of date"):
        reading.load_current(root)


def test_reading_4_cache_is_stale(tmp_path: Path, monkeypatch) -> None:
    root = _write_project(tmp_path, segments=[("s1", 0, 1000, "你好")])
    with monkeypatch.context() as patch:
        patch.setattr(reading, "RULES_VERSION", "reading-4")
        reading.build(root)
    with pytest.raises(reading.ReadingError, match="out of date"):
        reading.load_current(root)


def test_reading_5_cache_is_stale(tmp_path: Path, monkeypatch) -> None:
    root = _write_project(tmp_path, segments=[("s1", 0, 1000, "你好")])
    with monkeypatch.context() as patch:
        patch.setattr(reading, "RULES_VERSION", "reading-5")
        reading.build(root)
    with pytest.raises(reading.ReadingError, match="out of date"):
        reading.load_current(root)


def test_no_slides_reading_preserves_bookmarks(tmp_path: Path) -> None:
    root = _write_project(
        tmp_path,
        slides=[],
        segments=[("s1", 0, 2000, "第一句"), ("s2", 2000, 4000, "第二句")],
    )
    source_hash = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["source"]["content_hash"]
    bm1 = revisions.add_edit(
        root,
        kind="bookmark",
        key=revisions.transcript_key(source_hash, 0, 2000),
        field="note",
        value="重要结论",
    )
    bm2 = revisions.add_edit(
        root,
        kind="bookmark",
        key=revisions.transcript_key(source_hash, 2000, 4000),
        field="note",
        value="",
    )
    document = reading.build(root)
    members = [m for s in document.sections for p in s.paragraphs for m in p.segments]
    assert [(m.id, m.starred, m.bookmark_note, m.bookmark_id) for m in members] == [
        ("s1", True, "重要结论", bm1.id),
        ("s2", True, None, bm2.id),
    ]


def test_static_alternates_deduplicated_against_previous_alternate(tmp_path: Path) -> None:
    # sample[0] & [1] are identical (stable primary), sample[2..5] are identical
    # toolbar-moved frames (should collapse to 1 alternate), sample[6] adds a new mark.
    _png(tmp_path / "base.jpg", marks=((20, 20, 50, 50),))
    _png(tmp_path / "alt1.jpg", marks=((20, 20, 50, 50), (200, 100, 240, 140)))
    _png(tmp_path / "alt2.jpg", marks=((20, 20, 50, 50), (200, 100, 240, 140), (80, 120, 120, 150)))
    root = _write_project(
        tmp_path,
        slides=[
            {
                "slide_id": "slide_0001",
                "file": "base.jpg",
                "ts_ms": 0,
                "occurrences": [
                    (0, "base.jpg"),
                    (3000, "base.jpg"),
                    (6000, "alt1.jpg"),
                    (9000, "alt1.jpg"),
                    (12000, "alt1.jpg"),
                    (15000, "alt1.jpg"),
                    (18000, "alt2.jpg"),
                ],
            }
        ],
        segments=[("s1", 0, 20_000, "讲解")],
    )
    doc = reading.build(root)
    assert len(doc.sections) == 1
    sec = doc.sections[0]
    assert sec.primary is not None and sec.primary.at_ms == 0
    assert [img.at_ms for img in sec.additional] == [6000, 18000]


def test_text_section_with_many_images_windows_to_two_minutes(tmp_path: Path) -> None:
    _png(tmp_path / "f.jpg")
    # 12 non-primary 20s-spaced slides across 260s -> > 6 images => split into ~120s windows
    imgs = [
        reading.ReadingImage(slide_id=f"s{i}", file="f.jpg", at_ms=i * 20_000)
        for i in range(13)
    ]
    segs = [
        reading.TranscriptSegment(id=f"seg_{i}", start_ms=i * 20_000, end_ms=i * 20_000 + 5_000, text=f"段{i}")
        for i in range(13)
    ]
    windows = reading._text_sections(0, 260_000, segs, imgs)
    assert len(windows) >= 2
    assert all(w.end_ms - w.start_ms <= 120_000 for w in windows)
    assert sum(len(w.additional) for w in windows) == len(imgs)
    assert sum(len(p.segments) for w in windows for p in w.paragraphs) == len(segs)

    # <= 6 images within MAX_CHAPTER_MS stays a single section
    small_windows = reading._text_sections(0, 260_000, segs[:6], imgs[:6])
    assert len(small_windows) == 1


def _text_lines_png(path: Path, rows: tuple[int, ...]) -> None:
    """Fixed spec-P fixture: 320x180 white, rows of 3x5 black blocks at
    x=48,56,...,144; two rows (y=36,74) score 2, three rows score 3."""
    marks = tuple(
        (x, y, x + 2, y + 4) for y in rows for x in range(48, 145, 8)
    )
    _png(path, marks=marks)


def _talk_period(config) -> None:
    config["scenes"]["periodic_sec"] = 20


def _two_row_slide(tmp_path: Path, times: list[int]) -> list[dict]:
    files = []
    for index, ts in enumerate(times):
        name = f"s{index}.jpg"
        _text_lines_png(tmp_path / name, rows=(36, 74))
        files.append((ts, name))
    return [_slide("slide_a", times[0], files)]


def test_fixed_line_score_fixture(tmp_path: Path) -> None:
    _text_lines_png(tmp_path / "two.jpg", rows=(36, 74))
    _text_lines_png(tmp_path / "three.jpg", rows=(36, 74, 112))
    assert reading._primary_text_line_score(tmp_path / "two.jpg") == 2
    assert reading._primary_text_line_score(tmp_path / "three.jpg") == 3


def test_coarse_short_span_low_text_primary_is_demoted(tmp_path: Path) -> None:
    root = _write_project(
        tmp_path,
        slides=_two_row_slide(tmp_path, [0, 4_000]),
        segments=[("seg1", 500, 3_500, "同窗文本")],
        config_edit=_talk_period,
    )
    document = reading.build(root)
    assert len(document.sections) == 1
    section = document.sections[0]
    assert section.primary is None
    # the former first frame survives once as a collapsed contemporaneous image
    assert [(img.slide_id, img.file, img.at_ms) for img in section.additional] == [
        ("slide_a", "s0.jpg", 0)
    ]
    members = [m for p in section.paragraphs for m in p.segments]
    assert [(m.id, m.start_ms, m.end_ms, m.text) for m in members] == [
        ("seg1", 500, 3_500, "同窗文本")
    ]


def test_half_period_span_keeps_primary(tmp_path: Path) -> None:
    root = _write_project(
        tmp_path,
        slides=_two_row_slide(tmp_path, [0, 10_000]),  # 2*span == periodic: kept
        config_edit=_talk_period,
    )
    document = reading.build(root)
    assert [s.primary.at_ms if s.primary else None for s in document.sections] == [0]


def test_fine_sampling_not_vetoed(tmp_path: Path) -> None:
    root = _write_project(tmp_path, slides=_two_row_slide(tmp_path, [0, 1_000]))
    document = reading.build(root)  # default 3s period: veto gate stays closed
    assert [s.primary.at_ms if s.primary else None for s in document.sections] == [0]


def test_third_sample_not_vetoed(tmp_path: Path) -> None:
    root = _write_project(
        tmp_path,
        slides=_two_row_slide(tmp_path, [0, 2_000, 4_000]),
        config_edit=_talk_period,
    )
    document = reading.build(root)
    assert [s.primary.at_ms if s.primary else None for s in document.sections] == [0]


def test_high_text_score_not_vetoed(tmp_path: Path) -> None:
    _text_lines_png(tmp_path / "s0.jpg", rows=(36, 74, 112))
    _text_lines_png(tmp_path / "s1.jpg", rows=(36, 74, 112))
    root = _write_project(
        tmp_path,
        slides=[_slide("slide_a", 0, [(0, "s0.jpg"), (4_000, "s1.jpg")])],
        config_edit=_talk_period,
    )
    document = reading.build(root)
    assert [s.primary.at_ms if s.primary else None for s in document.sections] == [0]
