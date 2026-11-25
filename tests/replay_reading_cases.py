"""Replay frozen reading cases against the current rules (1b gate).

Run: .venv/bin/python -B tests/replay_reading_cases.py --archive-root PATH

Read-only: never writes into the archive. Every selected project's fixture
and archive identity is validated up front: fixture shape (field types,
half-open non-overlapping windows, unique ids, expected primaries strictly
increasing by ``at_ms`` inside their window with 64-hex sha256), fixture
``source_hash`` vs the manifest, the actual source media via
``fingerprint.source_matches``, and every registered image via
``reading._expand_candidates`` identities plus full-file hashes.  Any
structural problem is reported per project/object with a restore hint and
exits 2 before any comparison runs and without writing ``--baseline``.

With valid inputs, rebuilds the reading view via ``reading._compute`` once
per project on the *full* project (never a trimmed manifest), takes the
primaries whose ``at_ms`` falls in each frozen half-open window in ``at_ms``
order, and compares the exact identity sequence ``(slide_id, file, at_ms,
sha256)``.  ``missing``/``unexpected`` are Counter differences emitted in
the original sequence order, so one extra occurrence of an already-expected
identity still appears once in ``unexpected``.

Exit codes: 0 = all windows equal; 1 = measured mismatch (a valid
measurement, never "fix the labels" to clear it); 2 = structural error
(no cases, missing files, invalid JSON/manifest, hash or identity
conflicts — restore the matching archive).

``--baseline PATH`` writes the observed per-window primaries (the current
rules' actual identities, not truth) for rule-candidate diffs.
Baseline output must be a new file outside the archive.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mediagist import manifest, reading  # noqa: E402
from mediagist.fingerprint import source_matches  # noqa: E402

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "reading_cases"
PROJECTS = ["mit-skeleton", "pitch-second-pass", "full-roadshow"]

_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")

# (slide_id, file, at_ms, sha256)
_Identity = tuple[str, str, int, str]


class StructuralError(Exception):
    pass


def load_cases(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise StructuralError(f"cannot read fixture {path}: {exc}") from exc
    except ValueError as exc:
        raise StructuralError(f"fixture not valid JSON: {path}: {exc}") from exc
    if not isinstance(data, list) or not data:
        raise StructuralError(f"fixture has no cases: {path}")
    return data


def validate_cases(cases: list[dict], *, path: Path) -> None:
    required = {
        "id": str,
        "source_hash": str,
        "split": str,
        "start_ms": int,
        "end_ms": int,
        "tags": list,
        "expected_primaries": list,
        "note": str,
    }
    seen_ids: set[str] = set()
    windows: list[tuple[int, int, str]] = []
    for case in cases:
        if not isinstance(case, dict):
            raise StructuralError(f"{path}: case must be an object, got {type(case).__name__}")
        for key, kind in required.items():
            if key not in case:
                raise StructuralError(f"{path}: case missing {key!r}")
            if key in {"start_ms", "end_ms"}:
                if not isinstance(case[key], int) or isinstance(case[key], bool):
                    raise StructuralError(f"{path}: {key} must be int")
            elif not isinstance(case[key], kind):
                raise StructuralError(f"{path}: {key} must be {kind.__name__}")
        if case["split"] not in {"calibration", "holdout"}:
            raise StructuralError(f"{path}: split must be calibration/holdout")
        if not all(isinstance(tag, str) for tag in case["tags"]):
            raise StructuralError(f"{path}: tags must be strings")
        if not (0 <= case["start_ms"] < case["end_ms"]):
            raise StructuralError(f"{path}: need 0 <= start_ms < end_ms (half-open window)")
        if case["id"] in seen_ids:
            raise StructuralError(f"{path}: duplicate case id {case['id']!r}")
        seen_ids.add(case["id"])
        windows.append((case["start_ms"], case["end_ms"], case["id"]))
        times: list[int] = []
        for primary in case["expected_primaries"]:
            if not isinstance(primary, dict):
                raise StructuralError(f"{path}: expected primary must be an object")
            for key, kind in (("slide_id", str), ("file", str), ("at_ms", int), ("sha256", str)):
                if key not in primary:
                    raise StructuralError(f"{path}: expected primary missing {key!r}")
                if not isinstance(primary[key], kind) or (
                    kind is int and isinstance(primary[key], bool)
                ):
                    raise StructuralError(f"{path}: expected primary {key} must be {kind.__name__}")
            if not _SHA256_RE.fullmatch(primary["sha256"]):
                raise StructuralError(f"{path}: expected primary sha256 must be 64 hex chars")
            if not (case["start_ms"] <= primary["at_ms"] < case["end_ms"]):
                raise StructuralError(
                    f"{path}: expected primary at_ms {primary['at_ms']} outside "
                    f"[{case['start_ms']}, {case['end_ms']})"
                )
            times.append(primary["at_ms"])
        if any(later <= earlier for earlier, later in zip(times, times[1:])):
            raise StructuralError(f"{path}: expected_primaries must be strictly increasing by at_ms")
    ordered = sorted(windows)
    for (_, prev_end, prev_id), (next_start, _, next_id) in zip(ordered, ordered[1:]):
        if next_start < prev_end:
            raise StructuralError(
                f"{path}: windows {prev_id!r} and {next_id!r} overlap (half-open [start_ms, end_ms))"
            )


def validate_project(
    archive_root: Path, project: str, cases: list[dict]
) -> tuple[list[str], dict[str, str] | None]:
    """Check archive identity for *project*; return (errors, path->hash map)."""
    project_root = archive_root / project
    errors: list[str] = []
    try:
        evidence = manifest.load(project_root)
    except (OSError, ValueError) as exc:
        return [f"{project}: cannot load {project_root / 'manifest.json'}: {exc}; "
                "restore the matching archive"], None

    source_hash = evidence.source.content_hash
    for case in cases:
        if case["source_hash"] != source_hash:
            errors.append(
                f"{project}/{case['id']}: source_hash mismatch: fixture "
                f"{case['source_hash'][:16]}... vs manifest {source_hash[:16]}...; "
                "restore the matching archive"
            )
    try:
        ok, reason = source_matches(evidence.source, Path(evidence.source.path))
        if not ok:
            errors.append(f"{project}: source media mismatch: {reason}; restore the matching archive")
            return errors, None
        candidates, images = reading._expand_candidates(project_root, evidence)
    except (OSError, ValueError, reading.ReadingError) as exc:
        errors.append(f"{project}: cannot validate evidence: {exc}; restore the matching archive")
        return errors, None
    # A missing support frame can change stability even when it is not
    # itself a labeled primary (including in windows expecting no primary).
    for rel in sorted(path for path, digest in images.items() if digest == "missing"):
        errors.append(f"{project}: missing image file: {project_root / rel}; restore the matching archive")
    candidate_keys = {(c.slide_id, c.file, c.at_ms) for c in candidates}
    for case in cases:
        for primary in case["expected_primaries"]:
            key = (primary["slide_id"], primary["file"], primary["at_ms"])
            if key not in candidate_keys:
                errors.append(
                    f"{project}/{case['id']}: {key} is not a measured candidate; "
                    "restore the matching archive"
                )
            actual = images.get(primary["file"])
            if key in candidate_keys and actual != primary["sha256"].lower():
                errors.append(
                    f"{project}/{case['id']}: candidate sha256 conflict for {primary['file']}: "
                    f"fixture {primary['sha256'][:16]}... vs file {actual[:16]}...; "
                    "restore the matching archive"
                )
    return errors, images


def compare_case(
    case: dict, actual_primaries: list[tuple[str, str, int]], images: dict[str, str]
) -> tuple[dict, list[dict]]:
    """Compare one window; return (report row, observed baseline rows)."""
    expected: list[_Identity] = [
        (p["slide_id"], p["file"], p["at_ms"], p["sha256"].lower())
        for p in case["expected_primaries"]
    ]
    window: list[_Identity] = sorted(
        (
            (slide_id, rel, at_ms, images[rel])
            for slide_id, rel, at_ms in actual_primaries
            if case["start_ms"] <= at_ms < case["end_ms"]
        ),
        key=lambda item: item[2],
    )
    matched = window == expected
    missing = Counter(expected) - Counter(window)
    unexpected = Counter(window) - Counter(expected)

    def rows(counter: Counter[_Identity]) -> list[dict]:
        return [
            {"slide_id": slide_id, "file": rel, "at_ms": at_ms, "sha256": sha}
            for (slide_id, rel, at_ms, sha), count in counter.items()
            for _ in range(count)
        ]

    observed = [
        {"slide_id": slide_id, "file": rel, "at_ms": at_ms, "sha256": sha}
        for slide_id, rel, at_ms, sha in window
    ]
    row = {
        "id": case["id"],
        "split": case["split"],
        "matched": matched,
        "missing": rows(missing),
        "unexpected": rows(unexpected),
    }
    return row, observed


def _compare_project(
    document: reading.ReadingDocument, cases: list[dict], images: dict[str, str]
) -> tuple[list[dict], dict[str, list[dict]]]:
    actual_primaries = [
        (section.primary.slide_id, section.primary.file, section.primary.at_ms)
        for section in document.sections
        if section.primary is not None
    ]
    results: list[dict] = []
    baseline: dict[str, list[dict]] = {}
    for case in cases:
        row, observed = compare_case(case, actual_primaries, images)
        results.append(row)
        baseline[case["id"]] = observed
    return results, baseline


def run(
    archive_root: Path, projects: list[str], fixtures_dir: Path
) -> tuple[dict, dict[str, dict[str, list[dict]]], int]:
    """Validate everything first; compare only when every input is valid."""
    structural: list[str] = []
    validated: dict[str, tuple[list[dict], dict[str, str]]] = {}
    for project in projects:
        fixture = fixtures_dir / f"{project}.json"
        try:
            cases = load_cases(fixture)
            validate_cases(cases, path=fixture)
        except StructuralError as exc:
            structural.append(str(exc))
            continue
        errors, images = validate_project(archive_root, project, cases)
        structural.extend(errors)
        if not errors and images is not None:
            validated[project] = (cases, images)

    report: dict = {
        "archive_root": str(archive_root),
        "rules": reading.RULES_VERSION,
        "projects": {},
        "structural_errors": structural,
        "summary": {"windows": 0, "mismatched": 0},
    }
    if structural:
        return report, {}, 2

    documents = {}
    for project in validated:
        try:
            documents[project] = reading._compute(archive_root / project)
        except (OSError, ValueError, TypeError, AttributeError, OverflowError, reading.ReadingError) as exc:
            structural.append(
                f"{project}: cannot compute reading from {archive_root / project}: "
                f"{type(exc).__name__}: {exc}; restore the matching archive"
            )
    if structural:
        return report, {}, 2

    baseline_dump: dict[str, dict[str, list[dict]]] = {}
    total = mismatch = 0
    for project, (cases, images) in validated.items():
        results, baseline = _compare_project(documents[project], cases, images)
        report["projects"][project] = results
        baseline_dump[project] = baseline
        for row in results:
            total += 1
            if not row["matched"]:
                mismatch += 1
    report["summary"] = {"windows": total, "mismatched": mismatch}
    return report, baseline_dump, (1 if mismatch else 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="write observed per-window primaries to a new file outside the archive",
    )
    parser.add_argument(
        "--project", action="append", choices=PROJECTS, help="restrict to these projects"
    )
    args = parser.parse_args(argv)

    archive_root = args.archive_root.resolve()
    if not archive_root.is_dir():
        print(f"archive root not found: {archive_root}", file=sys.stderr)
        return 2

    baseline = None
    if args.baseline is not None:
        try:
            baseline = args.baseline.resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"invalid --baseline path: {exc}", file=sys.stderr)
            return 2
        if baseline.is_relative_to(archive_root):
            print(f"--baseline must be outside the archive: {baseline}", file=sys.stderr)
            return 2
        if baseline.exists():
            print(f"--baseline must be a new file: {baseline}", file=sys.stderr)
            return 2

    projects = args.project or PROJECTS
    report, baseline_dump, code = run(archive_root, projects, FIXTURE_DIR)
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if code != 2 and baseline is not None:
        try:
            baseline.parent.mkdir(parents=True, exist_ok=True)
            with baseline.open("x", encoding="utf-8") as stream:
                json.dump(
                    {"rules": reading.RULES_VERSION, "archive_root": str(archive_root),
                     "windows": baseline_dump},
                    stream, ensure_ascii=False, indent=2,
                )
                stream.write("\n")
        except OSError as exc:
            print(f"cannot write --baseline {baseline}: {exc}", file=sys.stderr)
            return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
