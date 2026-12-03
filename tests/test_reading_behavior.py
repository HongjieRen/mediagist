"""The reading-view behavior cases shared with mediagist-desktop.

``tests/fixtures/reading_behavior/<case>/expected.json`` is what these rules
produce; the Rust engine must produce the same (its test is
``crates/mediagist-core/tests/reading_behavior.rs``).  A failure here means a
reading rule changed: if on purpose, regenerate with
``tests/make_reading_behavior_cases.py`` and copy the directory to
mediagist-desktop.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.make_reading_behavior_cases import OUT, expected_for

CASES = sorted(path for path in OUT.iterdir() if path.is_dir())


def test_cases_exist() -> None:
    assert len(CASES) >= 11


def test_case_fixture_images_present() -> None:
    pngs = list(OUT.glob("*/frames/*.png"))
    assert len(pngs) >= 50
    for case in CASES:
        manifest = json.loads((case / "manifest.json").read_text(encoding="utf-8"))
        for slide in manifest.get("slides", []):
            paths = [slide["file"], *(occ["thumbnail"] for occ in slide.get("occurrences", []))]
            for rel in paths:
                if "missing" in Path(rel).name:
                    continue
                assert (case / rel).is_file(), f"missing fixture image: {case.name}/{rel}"


@pytest.mark.parametrize("case", CASES, ids=[path.name for path in CASES])
def test_reading_matches_shared_expectation(case: Path) -> None:
    expected = json.loads((case / "expected.json").read_text(encoding="utf-8"))
    assert expected_for(case) == expected
