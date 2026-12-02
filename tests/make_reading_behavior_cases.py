"""Write the reading-view behavior cases shared with mediagist-desktop.

Run: .venv/bin/python -B tests/make_reading_behavior_cases.py

Each case is a small project folder (manifest, transcript, revisions, PNG
frames) under ``tests/fixtures/reading_behavior/<case>/`` plus
``expected.json``: this engine's reading view for it, reduced to the fields
both products must agree on (``normalize``).  ``tests/test_reading_behavior.py``
checks that the current Python rules still produce ``expected.json``; the Rust
engine runs the same folders in
``mediagist-desktop/crates/mediagist-core/tests/reading_behavior.rs``.

Regenerate only when a reading rule changes on purpose, then copy the whole
directory into mediagist-desktop (``crates/mediagist-core/tests/fixtures/
reading-behavior/``) and make the Rust engine pass.  The output is
deterministic: same code, same bytes.
"""
from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mediagist import reading, revisions  # noqa: E402
from mediagist.config import Config  # noqa: E402
from mediagist.fingerprint import stable_hash  # noqa: E402
from mediagist.models import (  # noqa: E402
    EvidenceManifest,
    SlideInfo,
    SlideOccurrence,
    SourceInfo,
    Transcript,
    TranscriptSegment,
)

OUT = Path(__file__).resolve().parent / "fixtures" / "reading_behavior"
CREATED_AT = "2026-12-02T00:00:00+00:00"

# Marks are (x0, y0, x1, y1) black rectangles on a 320x180 white frame.  At the
# 160x90 signature scale: LINE is 30x2 px (global 0.42%, one tile 5.9%),
# THIN_LINE 13x1 px (one tile ~1.3%, just over the 1% tile rule), SQUARE 8x8,
# BIG_SQUARE 16x16 (global 1.78%).
LINE = ((4, 80, 63, 83),)
THIN_LINE = ((4, 80, 29, 81),)
SQUARE = ((16, 80, 31, 95),)
BIG_SQUARE = ((16, 80, 47, 111),)
RIGHT_BLOCK = ((220, 40, 299, 139),)
# One signature pixel every 13 px: 91 changed pixels (global 0.63%, above the
# 0.5% default ratio) but at most 9 per 32x32 tile (0.88%, under the tile rule).
DOTS = tuple((2 * x, 2 * y, 2 * x + 1, 2 * y + 1) for x in range(0, 160, 13) for y in range(0, 90, 13))
LOGO = ((140, 20, 179, 59),)

Frames = dict[str, dict]


def frame(marks: tuple = (), *, noise: int = 0, seed: int = 0, text: tuple[str, ...] = ()) -> dict:
    return {"marks": marks, "noise": noise, "seed": seed, "text": text}


def _draw(path: Path, spec: dict) -> None:
    image = Image.new("RGB", (320, 180), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    for x0, y0, x1, y1 in spec["marks"]:
        draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
    if spec["text"]:
        font = ImageFont.load_default(size=11)
        for line, row in enumerate(spec["text"]):
            draw.text((40, 30 + 22 * line), row, fill=(0, 0, 0), font=font)
    if spec["noise"]:
        # Deterministic, platform-independent noise (no RNG library state).
        pixels = image.load()
        assert pixels is not None
        state = spec["seed"] * 7919 + 17
        for y in range(180):
            for x in range(320):
                state = (state * 1103515245 + 12345) % 2**31
                delta = state % (2 * spec["noise"] + 1) - spec["noise"]
                r, g, b = pixels[x, y]
                pixels[x, y] = tuple(min(255, max(0, c + delta)) for c in (r, g, b))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=False)


def slide(slide_id: str, occurrences: list[tuple[int, str]], *, ts_ms: int | None = None,
          file: str | None = None, status: str = "ok") -> SlideInfo:
    return SlideInfo(
        slide_id=slide_id,
        file=file or occurrences[0][1],
        ts_ms=occurrences[0][0] if ts_ms is None else ts_ms,
        occurrences=[SlideOccurrence(ts_ms=ts, thumbnail=thumb) for ts, thumb in occurrences],
        status=status,
    )


def write_case(
    name: str,
    *,
    duration_ms: int,
    frames: Frames,
    slides: list[SlideInfo],
    segments: list[tuple[str, int, int, str]],
    config_edit: Callable[[dict], None] | None = None,
    edits: Sequence[tuple[str, str, str]] = (),
    bookmarks: Sequence[tuple[str, str]] = (),
) -> Path:
    """``edits`` are (segment id, new text, note); ``bookmarks`` (segment id, note)."""
    root = OUT / name
    for file, spec in frames.items():
        _draw(root / file, spec)
    source_hash = stable_hash({"reading_behavior_case": name})
    source = SourceInfo(
        path=f"/videos/{name}.mp4",
        size_bytes=1000,
        mtime_ns=1,
        content_hash=source_hash,
        duration_ms=duration_ms,
    )
    config = Config().model_dump(mode="json")
    if config_edit is not None:
        config_edit(config)
    evidence = EvidenceManifest(
        source=source, slides=slides, config=config, generated_at=CREATED_AT
    )
    _write_json(root / "manifest.json", evidence.model_dump(mode="json"))
    transcript = Transcript(
        source_hash=source_hash,
        provider="subtitle",
        model="srt",
        generated_at=CREATED_AT,
        segments=[TranscriptSegment(id=i, start_ms=s, end_ms=e, text=t) for i, s, e, t in segments],
    )
    _write_json(root / "transcript" / "transcript.json", transcript.model_dump(mode="json"))
    by_id = {seg.id: seg for seg in transcript.segments}
    items: list[revisions.Revision] = []
    for seg_id, value, note in edits:
        seg = by_id[seg_id]
        items.append(_revision(len(items), "transcript", source_hash, seg, "text", value, seg.text, note))
    for seg_id, note in bookmarks:
        seg = by_id[seg_id]
        items.append(_revision(len(items), "bookmark", source_hash, seg, "note", note, "", None))
    if items:
        store = revisions.RevisionStore(source_hash=source_hash, revisions=items)
        _write_json(root / "revisions" / "revisions.json", store.model_dump(mode="json"))
    return root


def _revision(index: int, kind: str, source_hash: str, seg: TranscriptSegment, field: str,
              value: str, original: str, note: str | None) -> revisions.Revision:
    return revisions.Revision(
        id=f"rev-{index + 1:02d}",
        target=revisions.RevisionTarget(
            kind=kind,  # type: ignore[arg-type]
            key=revisions.transcript_key(source_hash, seg.start_ms, seg.end_ms),
            field=field,  # type: ignore[arg-type]
        ),
        value=value,
        original_value=original,
        note=note,
        created_at=CREATED_AT,
    )


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def normalize(document: reading.ReadingDocument) -> dict:
    """The part of the reading view both products must produce identically.

    Left out on purpose: ``schema_version`` and ``input_fingerprint`` (each
    engine's own cache key), and ``title``/``author``/``origin_url`` (each
    product takes project metadata from its own place).
    """
    data = document.model_dump(mode="json")
    return {
        "source_hash": data["source_hash"],
        "duration_ms": data["duration_ms"],
        "transcript_label": data["transcript_label"],
        "sections": data["sections"],
    }


def expected_for(root: Path) -> dict:
    try:
        return normalize(reading._compute(root))
    except reading.ReadingError as exc:
        return {"error": str(exc)}


def _set(path: str, value: object) -> Callable[[dict], None]:
    def edit(config: dict) -> None:
        section, key = path.split(".")
        config.setdefault(section, {})[key] = value

    return edit


def _ticks(start_s: int, end_s: int, step_s: int, length_s: int, label: str) -> list[tuple[str, int, int, str]]:
    return [
        (f"{label}{n:03d}", t * 1000, (t + length_s) * 1000, f"{label} line {n}.")
        for n, t in enumerate(range(start_s, end_s, step_s))
    ]


CHINESE_200 = "这一段讲稿用来测试段落合并的字数上限，按 Unicode 字符计数。" * 7  # 217 chars


def build_cases() -> list[Path]:
    cases: list[Path] = []

    # 1. Stable primaries, alternates (with a repeat that is not added twice),
    #    leading speech, an overflow segment and trailing speech.
    cases.append(write_case(
        "stable-alternates-overflow",
        duration_ms=20000,
        frames={
            "frames/a0.png": frame(), "frames/a1.png": frame(), "frames/a2.png": frame(LINE),
            "frames/a3.png": frame(LINE), "frames/a4.png": frame(LINE + BIG_SQUARE),
            "frames/b0.png": frame(LOGO), "frames/b1.png": frame(LOGO),
        },
        slides=[
            slide("slide_a", [(1000, "frames/a0.png"), (2000, "frames/a1.png"), (3000, "frames/a2.png"),
                              (4000, "frames/a3.png"), (5000, "frames/a4.png")]),
            slide("slide_b", [(8000, "frames/b0.png"), (9000, "frames/b1.png")]),
        ],
        segments=[
            ("s0", 200, 800, "Before the first slide."),
            ("s1", 1000, 2500, "Opening line."),
            ("s2", 2600, 4000, "Same paragraph."),
            ("s3", 7000, 9500, "Crosses into the next slide."),
            ("s4", 9600, 11000, "On slide b."),
            ("s5", 13000, 14000, "After the last section."),
        ],
    ))

    # 2. Unstable runs collapse into one text section; A->B->A is three runs.
    cases.append(write_case(
        "unstable-collapse-and-aba",
        duration_ms=22000,
        frames={
            "frames/u1.png": frame(SQUARE), "frames/u2.png": frame(LOGO), "frames/u3.png": frame(LINE),
            "frames/c0.png": frame(BIG_SQUARE), "frames/c1.png": frame(BIG_SQUARE),
            "frames/q0.png": frame(RIGHT_BLOCK), "frames/q1.png": frame(RIGHT_BLOCK),
            "frames/d0.png": frame(), "frames/d1.png": frame(),
            "frames/e0.png": frame(LOGO + LINE), "frames/e1.png": frame(LOGO + LINE),
            "frames/d2.png": frame(), "frames/d3.png": frame(),
        },
        slides=[
            slide("slide_u1", [(1000, "frames/u1.png")]),
            slide("slide_u2", [(2000, "frames/u2.png")]),
            slide("slide_u3", [(3000, "frames/u3.png")]),
            slide("slide_c", [(6000, "frames/c0.png"), (7000, "frames/c1.png")]),
            slide("slide_q", [(10000, "frames/q0.png"), (10500, "frames/q1.png")]),
            slide("slide_d", [(12000, "frames/d0.png"), (13000, "frames/d1.png"),
                              (16000, "frames/d2.png"), (17000, "frames/d3.png")]),
            slide("slide_e", [(14000, "frames/e0.png"), (15000, "frames/e1.png")]),
        ],
        segments=[
            ("s1", 1000, 2000, "Quick flips."),
            ("s2", 6100, 7000, "Stable slide c."),
            ("s3", 10000, 11000, "Too short to be stable."),
            ("s4", 12100, 13000, "Slide d."),
            ("s5", 14100, 15000, "Slide e."),
            ("s6", 16100, 18000, "Back to d."),
        ],
    ))

    # 3. Change-detection sensitivity: a thin line just over the tile rule, a
    #    small square, light noise that must not count, and a 2.5 s period.
    cases.append(write_case(
        "tile-sensitivity",
        duration_ms=12000,
        frames={
            "frames/t0.png": frame(), "frames/t1.png": frame(THIN_LINE), "frames/t2.png": frame(SQUARE),
            "frames/t3.png": frame(noise=8, seed=3), "frames/t4.png": frame(),
        },
        slides=[slide("slide_t", [(1000, "frames/t0.png"), (2000, "frames/t1.png"), (3000, "frames/t2.png"),
                                  (4000, "frames/t3.png"), (5000, "frames/t4.png")])],
        segments=[("s1", 1000, 6000, "Annotations appear one by one.")],
        config_edit=_set("scenes.periodic_sec", 2.5),
    ))

    # 4. No frames: long speech becomes navigation windows cut at a pause
    #    inside the look-back; edits and bookmarks still apply.
    # Windows are 6 min; the 7 s gap before 335 s lies in the first window's
    # 60 s look-back, so that window is cut there instead of at 360 s.
    long_segments = _ticks(0, 325, 10, 8, "a") + _ticks(335, 1450, 10, 8, "b")
    long_segments[3] = ("a003", 30000, 38000, "原文：这里有一个错别字。")
    cases.append(write_case(
        "long-text-windows",
        duration_ms=1_500_000,
        frames={},
        slides=[],
        segments=long_segments,
        edits=[("a003", "原文：这里没有错别字了。", "typo")],
        bookmarks=[("a001", "key point"), ("b010", "")],
    ))

    # 5. A text section with more than six images is windowed every 120 s.
    many = {f"frames/m{n:02d}.png": frame(((8 + 18 * n, 20, 15 + 18 * n, 27),)) for n in range(15)}
    cases.append(write_case(
        "many-images-window",
        duration_ms=320_000,
        frames=many,
        slides=[slide(f"slide_m{n:02d}", [(n * 20_000, f"frames/m{n:02d}.png")]) for n in range(15)],
        segments=_ticks(0, 300, 7, 5, "m"),
    ))

    # 6. Paragraph limits: 420 code points, an overlong segment kept whole,
    #    and the pause boundary (3500 ms merges, 3501 ms breaks).
    cases.append(write_case(
        "paragraph-limits",
        duration_ms=60000,
        frames={},
        slides=[],
        segments=[
            ("p1", 0, 2000, CHINESE_200[:200]),
            ("p2", 2000, 4000, CHINESE_200[:200]),
            ("p3", 4000, 6000, CHINESE_200[:30]),
            ("p4", 6000, 8000, CHINESE_200 * 3),
            ("p5", 9000, 10000, "short."),
            ("p6", 13500, 14000, "exactly 3500 ms after p5."),
            ("p7", 17501, 18000, "3501 ms after p6."),
        ],
    ))

    # 7. Reading ROI: a change outside the region is ignored, one inside counts.
    cases.append(write_case(
        "roi",
        duration_ms=10000,
        frames={
            "frames/r0.png": frame(), "frames/r1.png": frame(RIGHT_BLOCK),
            "frames/r2.png": frame(BIG_SQUARE), "frames/r3.png": frame(),
        },
        slides=[slide("slide_r", [(1000, "frames/r0.png"), (2000, "frames/r1.png"),
                                  (3000, "frames/r2.png"), (4000, "frames/r3.png")])],
        segments=[("s1", 1000, 5000, "Only the left half matters.")],
        config_edit=_set("reading.roi", "0%,0%-50%,100%"),
    ))

    # 8. Coarse sampling (30 s): a two-sample primary spanning less than half
    #    a period is dropped when its image has no text lines, kept when it has.
    text_rows = ("Quarterly revenue grew", "Operating margin held", "Next steps for launch",
                 "Questions and answers")
    cases.append(write_case(
        "coarse-veto",
        duration_ms=140_000,
        frames={
            "frames/v0.png": frame(), "frames/v1.png": frame(),
            "frames/w0.png": frame(text=text_rows), "frames/w1.png": frame(text=text_rows),
            "frames/x0.png": frame(LOGO), "frames/x1.png": frame(LOGO),
        },
        slides=[
            slide("slide_v", [(0, "frames/v0.png"), (5000, "frames/v1.png")]),
            slide("slide_w", [(40000, "frames/w0.png"), (45000, "frames/w1.png")]),
            slide("slide_x", [(80000, "frames/x0.png"), (100000, "frames/x1.png")]),
        ],
        segments=[("s1", 1000, 4000, "Blank frame."), ("s2", 41000, 44000, "Text slide."),
                  ("s3", 81000, 99000, "Logo held long enough.")],
        config_edit=_set("scenes.periodic_sec", 30),
    ))

    # 9. Filtered slides are skipped; a missing thumbnail falls back to the
    #    representative file only at the slide's own timestamp.
    cases.append(write_case(
        "filtered-and-fallback",
        duration_ms=10000,
        frames={"frames/f0.png": frame(LOGO), "frames/g_full.png": frame(SQUARE),
                "frames/g3.png": frame(SQUARE)},
        slides=[
            slide("slide_f", [(500, "frames/f0.png"), (900, "frames/f0.png")], status="filtered"),
            slide("slide_g", [(1000, "frames/g1_missing.png"), (2000, "frames/g2_missing.png"),
                              (3000, "frames/g3.png")], ts_ms=1000, file="frames/g_full.png"),
        ],
        segments=[("s1", 1000, 4000, "Fallback frame.")],
    ))

    # 10. A diffuse change caught only by the global ratio (dedup.changed_pixel_ratio).
    cases.append(write_case(
        "diffuse-change",
        duration_ms=8000,
        frames={"frames/z0.png": frame(), "frames/z1.png": frame(DOTS), "frames/z2.png": frame(),
                "frames/z3.png": frame()},
        slides=[slide("slide_z", [(1000, "frames/z0.png"), (2000, "frames/z1.png"),
                                  (3000, "frames/z2.png"), (4000, "frames/z3.png")])],
        segments=[("s1", 1000, 5000, "Faint grid appears.")],
    ))

    # 11. Two slides claiming the same instant is an error, not a guess.
    cases.append(write_case(
        "conflict-same-time",
        duration_ms=5000,
        frames={"frames/k0.png": frame(), "frames/k1.png": frame(LOGO)},
        slides=[slide("slide_k0", [(2000, "frames/k0.png")]), slide("slide_k1", [(2000, "frames/k1.png")])],
        segments=[("s1", 1000, 3000, "Ambiguous.")],
    ))
    return cases


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    names = []
    for root in build_cases():
        _write_json(root / "expected.json", expected_for(root))
        names.append(root.name)
    (OUT / "README.md").write_text(
        "Reading-view behavior cases shared by the Python and Rust engines.\n"
        "Generated by `tests/make_reading_behavior_cases.py` in the `mediagist`\n"
        "repository; do not edit by hand. `expected.json` is the Python result.\n",
        encoding="utf-8",
    )
    print("\n".join(names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
