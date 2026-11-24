"""Frozen same-picture OCR suggestion fixtures.

Not a real-world accuracy statement: each window below is a hand-written
60-second fixture whose OCR representative frame sits in the middle of its
speech segment.  The frozen positive recall is 2/2 (windows 1-2), window 3
must not borrow the previous page's word, and window 4 is deliberately an
explainable false positive (OCR "制" vs a correct ASR "治") that may be
suggested but changes nothing until a person accepts it.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
from PIL import Image

from mediagist import checkpoint, knowledge, manifest, revisions, suggest
from mediagist.config import Config
from mediagist.fingerprint import file_hash, sha256_content
from mediagist.models import (
    EvidenceManifest,
    SlideInfo,
    SlideOccurrence,
    SourceInfo,
    Transcript,
    TranscriptSegment,
)

# The terms acceptance runs in an isolated environment with pypinyin installed
# (`pip install 'mediagist[terms]'`); the base suite skips it.
pytest.importorskip("pypinyin")


def _png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), (255, 255, 255)).save(path)


def _write_ocr(root: Path, texts: dict[str, str]) -> None:
    evidence = manifest.load(root)
    index: dict[str, str] = {}
    for slide in evidence.slides:
        text = texts.get(slide.slide_id)
        if text is None:
            continue
        relative = f"ocr/{slide.slide_id}.json"
        checkpoint.atomic_write_json(
            root / relative,
            {
                "schema_version": 2,
                "source_hash": evidence.source.content_hash,
                "slide_id": slide.slide_id,
                "file": slide.file,
                "image_hash": file_hash(root / slide.file),
                "engine": "fixture",
                "language": "ch",
                "lines": [{"text": line} for line in text.splitlines()],
                "text": text,
            },
        )
        index[slide.slide_id] = relative
    checkpoint.atomic_write_json(
        root / "ocr/index.json",
        {
            "schema_version": 2,
            "source_hash": evidence.source.content_hash,
            "slides": index,
        },
    )


def _project(
    root: Path,
    *,
    segments: list[tuple[str, int, int, str]],
    slides: list[tuple[str, int, str]],
    duration_ms: int = 60000,
    periodic_sec: int = 3,
) -> Path:
    """Slides are ``(slide_id, ts_ms, ocr_text)``; one real PNG per slide."""
    root.mkdir(parents=True, exist_ok=True)
    source = root / "source.fixture"
    source.write_bytes(b"suggest fixture source")
    config = Config().model_dump()
    config["scenes"]["periodic_sec"] = periodic_sec
    models = []
    for slide_id, ts_ms, _text in slides:
        name = f"{slide_id}.png"
        _png(root / name)
        models.append(
            SlideInfo(
                slide_id=slide_id,
                file=name,
                ts_ms=ts_ms,
                occurrences=[SlideOccurrence(ts_ms=ts_ms, thumbnail=name)],
            )
        )
    evidence = EvidenceManifest(
        source=SourceInfo(
            path=str(source),
            size_bytes=source.stat().st_size,
            mtime_ns=source.stat().st_mtime_ns,
            content_hash=sha256_content(source),
            duration_ms=duration_ms,
        ),
        slides=models,
        config=config,
    )
    checkpoint.atomic_write_json(
        root / "manifest.json", evidence.model_dump(mode="json")
    )
    transcript = Transcript(
        source_hash=evidence.source.content_hash,
        provider="fixture",
        model="fixture",
        segments=[
            TranscriptSegment(id=i, start_ms=s, end_ms=e, text=t)
            for i, s, e, t in segments
        ],
    )
    checkpoint.atomic_write_json(
        root / "transcript/transcript.json", transcript.model_dump(mode="json")
    )
    _write_ocr(root, {slide_id: text for slide_id, _ts, text in slides})
    return root


FROZEN_SEGMENTS = [
    ("seg_1", 0, 15000, "程序调式"),
    ("seg_2", 15000, 30000, "矩阵成法"),
    ("seg_3", 30000, 45000, "矩阵成法"),
    ("seg_4", 45000, 60000, "以静治动"),
]
FROZEN_SLIDES = [
    ("slide_1", 7500, "程序调试"),
    ("slide_2", 22500, "矩阵乘法"),
    ("slide_3", 37500, "控制流程"),
    ("slide_4", 52500, "以静制动"),
]


def _frozen(root: Path) -> Path:
    return _project(root, segments=FROZEN_SEGMENTS, slides=FROZEN_SLIDES)


def _single(root: Path, segment: str, ocr: str) -> Path:
    return _project(
        root,
        segments=[("seg_1", 0, 15000, segment)],
        slides=[("slide_1", 7000, ocr)],
        duration_ms=15000,
    )


def _evidence_bytes(root: Path) -> dict[str, bytes | None]:
    paths = [
        root / "transcript/transcript.json",
        root / "revisions/revisions.json",
        root / "revisions/suggestions.json",
    ]
    return {str(path): path.read_bytes() if path.is_file() else None for path in paths}


def _replace_transcript(root: Path, **updates) -> None:
    path = root / "transcript/transcript.json"
    transcript = Transcript.model_validate_json(path.read_text(encoding="utf-8"))
    for segment in transcript.segments:
        for field, value in updates.items():
            setattr(segment, field, value)
    checkpoint.atomic_write_json(path, transcript.model_dump(mode="json"))


def test_frozen_windows_hit_without_cross_page_borrowing(tmp_path: Path) -> None:
    root = _frozen(tmp_path / "frozen")
    before = (root / "transcript/transcript.json").read_bytes()
    items = suggest.refresh(root)
    assert [
        (item.segment_id, item.start_char, item.end_char, item.before, item.after)
        for item in items
    ] == [
        ("seg_1", 3, 4, "式", "试"),
        ("seg_2", 2, 3, "成", "乘"),
        ("seg_4", 2, 3, "治", "制"),
    ]
    assert [item.at_ms for item in items] == [7500, 22500, 52500]
    assert [item.slide_id for item in items] == ["slide_1", "slide_2", "slide_4"]
    assert [item.ocr_text for item in items] == ["程序调试", "矩阵乘法", "以静制动"]
    assert all(item.risk == "review" for item in items)
    # Window 3's OCR is unrelated; the previous page's "矩阵乘法" must not leak.
    assert all(item.segment_id != "seg_3" for item in items)
    # 3 suggestions over a 1-minute fixture.
    assert len(items) == 3
    assert (root / "transcript/transcript.json").read_bytes() == before
    assert not (root / "revisions/revisions.json").exists()


def test_store_shape_refresh_idempotence_and_list_current(tmp_path: Path) -> None:
    root = _frozen(tmp_path / "frozen")
    first = suggest.refresh(root)
    second = suggest.refresh(root)
    assert [item.id for item in first] == [item.id for item in second]
    assert [item.id for item in suggest.list_current(root)] == [
        item.id for item in first
    ]
    payload = json.loads(
        (root / "revisions/suggestions.json").read_text(encoding="utf-8")
    )
    assert set(payload) == {
        "schema_version",
        "source_hash",
        "rejected_ids",
        "suggestions",
    }
    assert payload["schema_version"] == 1
    assert payload["rejected_ids"] == []
    assert suggest.RULES_VERSION and suggest.SUGGESTIONS_FILE.name == "suggestions.json"


def test_list_current_never_writes(tmp_path: Path) -> None:
    root = _frozen(tmp_path / "frozen")
    suggest.refresh(root)
    path = root / "revisions/suggestions.json"
    before = path.read_bytes()
    assert len(suggest.list_current(root)) == 3
    assert path.read_bytes() == before


def test_accept_applies_two_changes_in_one_revision(tmp_path: Path) -> None:
    root = _project(
        tmp_path / "atomic",
        segments=[("seg_1", 0, 10000, "先说程序调式，再说矩阵成法")],
        slides=[("slide_1", 5000, "先说程序调试，再说矩阵乘法")],
        duration_ms=10000,
    )
    items = suggest.refresh(root)
    assert [
        (item.start_char, item.end_char, item.before, item.after) for item in items
    ] == [(5, 6, "式", "试"), (11, 12, "成", "乘")]
    revision = suggest.accept(root, [item.id for item in items])
    assert revision.value == "先说程序调试，再说矩阵乘法"
    assert revision.original_value == "先说程序调式，再说矩阵成法"
    store = revisions.load(root, manifest.load(root).source.content_hash)
    assert len(store.revisions) == 1
    assert store.revisions[0].id == revision.id
    note = revision.note or ""
    assert "程序调试" in note and "矩阵乘法" in note
    assert "00:00:05" in note and "式→试" in note and "成→乘" in note
    effective, _issues = revisions.apply_transcript(
        knowledge.load_transcript(root), store  # type: ignore[arg-type]
    )
    assert effective.segments[0].text == "先说程序调试，再说矩阵乘法"


def test_accept_rejects_empty_unknown_and_duplicate_ids(tmp_path: Path) -> None:
    root = _frozen(tmp_path / "frozen")
    items = suggest.refresh(root)
    snapshot = _evidence_bytes(root)
    with pytest.raises(suggest.SuggestError, match="at least one"):
        suggest.accept(root, [])
    with pytest.raises(suggest.SuggestError, match="unknown"):
        suggest.accept(root, ["nope"])
    with pytest.raises(suggest.SuggestError, match="duplicate"):
        suggest.accept(root, [items[0].id, items[0].id])
    assert _evidence_bytes(root) == snapshot


def test_accept_rejects_two_segments(tmp_path: Path) -> None:
    root = _frozen(tmp_path / "frozen")
    items = suggest.refresh(root)
    snapshot = _evidence_bytes(root)
    with pytest.raises(suggest.SuggestError, match="one transcript segment"):
        suggest.accept(root, [items[0].id, items[1].id])
    assert _evidence_bytes(root) == snapshot


def test_accept_refuses_overlapping_selection(tmp_path: Path) -> None:
    root = _project(
        tmp_path / "overlap",
        segments=[("seg_1", 0, 15000, "调式成")],
        slides=[("slide_1", 7000, "调试乘")],
        duration_ms=15000,
    )
    items = suggest.refresh(root)
    assert {
        (item.start_char, item.end_char, item.before, item.after) for item in items
    } == {(1, 2, "式", "试"), (1, 3, "式成", "试乘")}
    snapshot = _evidence_bytes(root)
    with pytest.raises(suggest.SuggestError, match="overlap"):
        suggest.accept(root, [item.id for item in items])
    assert _evidence_bytes(root) == snapshot
    single = next(item for item in items if item.end_char == 2)
    revision = suggest.accept(root, [single.id])
    assert revision.value == "调试成"


def test_accept_refuses_unresolved_stale_revision(tmp_path: Path) -> None:
    root = _single(tmp_path / "stale", "程序调式", "程序调试")
    items = suggest.refresh(root)
    source_hash = manifest.load(root).source.content_hash
    revisions.save(
        root,
        revisions.RevisionStore(
            source_hash=source_hash,
            revisions=[
                revisions.Revision(
                    id="rev_stale",
                    target=revisions.RevisionTarget(
                        kind="transcript", key=items[0].segment_key, field="text"
                    ),
                    value="程序调式",
                    original_value="另一份底文",
                )
            ],
        ),
    )
    snapshot = _evidence_bytes(root)
    with pytest.raises(suggest.SuggestError, match="stale"):
        suggest.accept(root, [items[0].id])
    assert _evidence_bytes(root) == snapshot


def test_reimport_at_same_times_invalidates(tmp_path: Path) -> None:
    root = _single(tmp_path / "reimport", "程序调式", "程序调试")
    items = suggest.refresh(root)
    _replace_transcript(root, text="程序调适")
    assert suggest.list_current(root) == []
    snapshot = _evidence_bytes(root)
    with pytest.raises(suggest.SuggestError):
        suggest.accept(root, [items[0].id])
    assert _evidence_bytes(root) == snapshot


def test_missing_segment_is_omitted_not_rewritten(tmp_path: Path) -> None:
    root = _single(tmp_path / "moved", "程序调式", "程序调试")
    suggest.refresh(root)
    path = root / "revisions/suggestions.json"
    before = path.read_bytes()
    _replace_transcript(root, start_ms=1000, end_ms=14000)
    assert suggest.list_current(root) == []
    assert path.read_bytes() == before


def test_changed_ocr_payload_invalidates(tmp_path: Path) -> None:
    root = _single(tmp_path / "changed-ocr", "程序调式", "程序调试")
    items = suggest.refresh(root)
    _write_ocr(root, {"slide_1": "程序调适"})
    assert suggest.list_current(root) == []
    snapshot = _evidence_bytes(root)
    with pytest.raises(suggest.SuggestError, match="stale"):
        suggest.accept(root, [items[0].id])
    assert _evidence_bytes(root) == snapshot


def test_reject_suppresses_verbatim_and_new_evidence_resuggests(
    tmp_path: Path,
) -> None:
    root = _single(tmp_path / "reject", "程序调式", "程序调试")
    items = suggest.refresh(root)
    suggest.reject(root, [items[0].id])
    assert suggest.list_current(root) == []
    assert suggest.refresh(root) == []
    payload = json.loads(
        (root / "revisions/suggestions.json").read_text(encoding="utf-8")
    )
    assert payload["rejected_ids"] == [items[0].id]
    assert payload["suggestions"] == []
    assert not (root / "revisions/revisions.json").exists()
    # New OCR evidence is a new id; the rejected one never resurfaces.
    _write_ocr(root, {"slide_1": "程序调适"})
    fresh = suggest.refresh(root)
    assert [item.after for item in fresh] == ["适"]
    assert fresh[0].id != items[0].id
    assert items[0].id not in {item.id for item in suggest.list_current(root)}


def test_reject_validates_ids_without_writing(tmp_path: Path) -> None:
    root = _single(tmp_path / "reject-guard", "程序调式", "程序调试")
    items = suggest.refresh(root)
    snapshot = _evidence_bytes(root)
    with pytest.raises(suggest.SuggestError, match="at least one"):
        suggest.reject(root, [])
    with pytest.raises(suggest.SuggestError, match="duplicate"):
        suggest.reject(root, [items[0].id, items[0].id])
    with pytest.raises(suggest.SuggestError, match="stale or unknown"):
        suggest.reject(root, ["nope"])
    assert _evidence_bytes(root) == snapshot


def test_accept_extends_existing_manual_note(tmp_path: Path) -> None:
    root = _single(tmp_path / "note", "程序调式", "程序调试")
    items = suggest.refresh(root)
    revisions.add_edit(
        root,
        kind="transcript",
        key=items[0].segment_key,
        field="text",
        value="程序调式",
        note="人工确认",
        expected_base="程序调式",
    )
    revision = suggest.accept(root, [items[0].id])
    store = revisions.load(root, manifest.load(root).source.content_hash)
    assert len(store.revisions) == 1
    note = revision.note or ""
    assert note.startswith("人工确认")
    assert "程序调试" in note and "式→试" in note and "00:00:07" in note


@pytest.mark.parametrize(
    ("segment", "ocr"),
    [
        ("程序调式7%", "程序调试"),
        ("不要程序调式", "不要程序调试"),
        ("速度是3米程序调式", "速度是3米程序调试"),
    ],
)
def test_risk_marks_numeric_unit_and_negation_context(
    tmp_path: Path, segment: str, ocr: str
) -> None:
    root = _single(tmp_path / "risk", segment, ocr)
    items = suggest.refresh(root)
    assert items
    assert all(item.risk == "high" for item in items)


@pytest.mark.parametrize(
    ("segment", "ocr"),
    [
        ("准确率7盆", "准确率7%"),
        ("使用A方案", "使用B方案"),
        ("参数是7", "参数是8"),
    ],
)
def test_digits_and_latin_never_become_machine_replacements(
    tmp_path: Path, segment: str, ocr: str
) -> None:
    root = _single(tmp_path / "digits", segment, ocr)
    assert suggest.refresh(root) == []


@pytest.mark.parametrize(
    ("segment", "ocr"), [("沈阳", "生阳"), ("申请", "声请")]
)
def test_near_sounds_are_not_guessed(
    tmp_path: Path, segment: str, ocr: str
) -> None:
    root = _single(tmp_path / "near", segment, ocr)
    assert suggest.refresh(root) == []


def test_same_change_from_two_slides_keeps_earliest(tmp_path: Path) -> None:
    root = _project(
        tmp_path / "two-slides",
        segments=[("seg_1", 0, 15000, "程序调式")],
        slides=[("slide_1", 7000, "程序调试"), ("slide_2", 10000, "程序调试")],
        duration_ms=15000,
    )
    items = suggest.refresh(root)
    assert len(items) == 1
    assert items[0].at_ms == 7000
    assert items[0].slide_id == "slide_1"


def test_same_slot_different_after_is_a_conflict(tmp_path: Path) -> None:
    root = _project(
        tmp_path / "conflict",
        segments=[("seg_1", 0, 15000, "程序调式")],
        slides=[("slide_1", 7000, "程序调试"), ("slide_2", 10000, "程序调适")],
        duration_ms=15000,
    )
    assert suggest.refresh(root) == []


def test_no_ocr_or_no_transcript_is_an_explicit_empty_state(tmp_path: Path) -> None:
    root = _single(tmp_path / "no-ocr", "程序调式", "程序调试")
    shutil.rmtree(root / "ocr")
    assert suggest.refresh(root) == []
    payload = json.loads(
        (root / "revisions/suggestions.json").read_text(encoding="utf-8")
    )
    assert payload["suggestions"] == []
    shutil.rmtree(root / "transcript")
    assert suggest.refresh(root) == []
    assert suggest.list_current(root) == []


def test_missing_pypinyin_is_a_clear_error(tmp_path: Path, monkeypatch) -> None:
    root = _single(tmp_path / "no-pinyin", "程序调式", "程序调试")
    monkeypatch.setitem(sys.modules, "pypinyin", None)
    with pytest.raises(suggest.SuggestError, match="mediagist\\[terms\\]"):
        suggest.refresh(root)
    with pytest.raises(suggest.SuggestError, match="mediagist\\[terms\\]"):
        suggest.accept(root, ["unknown"])
