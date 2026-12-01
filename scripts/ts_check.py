"""Timestamp accuracy of ASR transcripts against human subtitles (M1 step 5).

Usage (from the repo root, after transcribing the same video with each engine):

    python scripts/ts_check.py captions.srt proj-course2md/ proj-whisper/ [--json out.json]

Each PROJECT is a mediagist project directory with transcript/transcript.json.
REFERENCE is a human-made SRT/VTT of the same video, never ASR output.

Segmentation differs between engines and subtitles, so only clear matches
are measured: for each reference cue, the transcript segment that starts
within ``--window`` seconds and has the most similar text (character
bigrams, punctuation and spaces ignored), kept if the similarity is at
least ``--min-similarity``.  The offset is segment start minus cue start.

A project passes when the median absolute start offset is at most
``--max-median`` seconds (0.5 s, the bar for recommending an engine) and at
least ``--min-matched`` of the cues were matched.  Exit code 1 if any
project fails.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

_DROP = re.compile(r"[\s\W_]+", re.UNICODE)


@dataclass
class Cue:
    start_ms: int
    end_ms: int
    text: str


def _bigrams(text: str) -> set[str]:
    clean = _DROP.sub("", text.lower())
    if len(clean) < 2:
        return {clean} if clean else set()
    return {clean[i : i + 2] for i in range(len(clean) - 1)}


def similarity(a: str, b: str) -> float:
    """Dice coefficient of character bigrams; 0..1."""
    left, right = _bigrams(a), _bigrams(b)
    if not left or not right:
        return 0.0
    return 2 * len(left & right) / (len(left) + len(right))


def measure(
    reference: list[Cue],
    segments: list[Cue],
    *,
    window_ms: int = 3000,
    min_similarity: float = 0.6,
) -> dict:
    offsets: list[int] = []
    for cue in reference:
        best: tuple[float, Cue] | None = None
        for segment in segments:
            if abs(segment.start_ms - cue.start_ms) > window_ms:
                continue
            score = similarity(cue.text, segment.text)
            if best is None or score > best[0]:
                best = (score, segment)
        if best is not None and best[0] >= min_similarity:
            offsets.append(best[1].start_ms - cue.start_ms)
    absolute = sorted(abs(value) for value in offsets)

    def pct(q: float) -> float | None:
        if not absolute:
            return None
        return absolute[min(len(absolute) - 1, int(round(q * (len(absolute) - 1))))] / 1000

    return {
        "cues": len(reference),
        "matched": len(offsets),
        "matched_share": round(len(offsets) / len(reference), 3) if reference else 0.0,
        "median_abs_s": round(statistics.median(absolute) / 1000, 3) if absolute else None,
        "p90_abs_s": pct(0.9),
        "mean_signed_s": round(statistics.fmean(offsets) / 1000, 3) if offsets else None,
    }


def _load_reference(path: Path) -> list[Cue]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from mediagist.subtitles import load_subtitles

    return [Cue(s.start_ms, s.end_ms, s.text) for s in load_subtitles(path, 10**9)]


def _load_project(project: Path) -> tuple[list[Cue], str]:
    payload = json.loads((project / "transcript" / "transcript.json").read_text(encoding="utf-8"))
    segments = [
        Cue(int(s["start_ms"]), int(s["end_ms"]), str(s.get("original_text") or s["text"]))
        for s in payload.get("segments", [])
    ]
    engine = f"{payload.get('provider', '?')} {payload.get('model', '')}".strip()
    return segments, engine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("reference", type=Path, help="human SRT/VTT of the same video")
    parser.add_argument("projects", type=Path, nargs="+", help="mediagist project directories")
    parser.add_argument("--window", type=float, default=3.0, help="seconds (default 3)")
    parser.add_argument("--min-similarity", type=float, default=0.6)
    parser.add_argument("--max-median", type=float, default=0.5, help="seconds (default 0.5)")
    parser.add_argument("--min-matched", type=float, default=0.5, help="share of cues (default 0.5)")
    parser.add_argument("--json", type=Path, help="also write the results here")
    args = parser.parse_args(argv)

    reference = _load_reference(args.reference)
    results = []
    failed = False
    for project in args.projects:
        segments, engine = _load_project(project)
        result = measure(
            reference, segments,
            window_ms=int(args.window * 1000), min_similarity=args.min_similarity,
        )
        ok = (
            result["median_abs_s"] is not None
            and result["median_abs_s"] <= args.max_median
            and result["matched_share"] >= args.min_matched
        )
        failed |= not ok
        results.append({"project": str(project), "engine": engine, "pass": ok, **result})
        print(
            f"{'PASS' if ok else 'FAIL'}  {engine:<40} matched {result['matched']}/{result['cues']}"
            f"  median |Δstart| {result['median_abs_s']} s  p90 {result['p90_abs_s']} s"
            f"  mean Δstart {result['mean_signed_s']} s"
        )
    if args.json:
        args.json.write_text(json.dumps({"reference": str(args.reference), "results": results},
                                        ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
