"""Tests for the frozen-case replay gate (tests/replay_reading_cases.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_reading import _png, _slide, _write_project

import replay_reading_cases as replay
from mediagist import reading
from mediagist.fingerprint import file_hash

SHA_A = "aa" * 32
SHA_B = "bb" * 32


def _case(case_id: str, source_hash: str, expected: list[dict]) -> dict:
    return {
        "id": case_id,
        "source_hash": source_hash,
        "split": "calibration",
        "start_ms": 0,
        "end_ms": 10000,
        "tags": [],
        "expected_primaries": expected,
        "note": "",
    }


def _expected(slide_id: str, file: str, at_ms: int, sha256: str) -> dict:
    return {"slide_id": slide_id, "file": file, "at_ms": at_ms, "sha256": sha256}


def _project(tmp_path: Path) -> tuple[Path, Path, dict]:
    """Archive root with one project: a single stable-primary slide_b run."""
    archive = tmp_path / "archive"
    root = archive / "proj"
    _png(root / "s0.jpg")
    _png(root / "s1.jpg")
    _write_project(
        root, slides=[_slide("slide_b", 1000, [(1000, "s0.jpg"), (2000, "s1.jpg")])]
    )
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    case = _case(
        "W1",
        manifest["source"]["content_hash"],
        [_expected("slide_b", "s0.jpg", 1000, file_hash(root / "s0.jpg"))],
    )
    return archive, root, case


def _write_fixture(tmp_path: Path, cases: list[dict]) -> Path:
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir(exist_ok=True)
    (fixtures / "proj.json").write_text(json.dumps(cases), encoding="utf-8")
    return fixtures


def _forbid_compute(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def spy(project_root: Path) -> None:
        calls.append(str(project_root))
        raise AssertionError("_compute must not run on structural errors")

    monkeypatch.setattr(reading, "_compute", spy)
    return calls


def _main(
    monkeypatch: pytest.MonkeyPatch, archive: Path, fixtures: Path, baseline: Path
) -> int:
    monkeypatch.setattr(replay, "PROJECTS", ["proj"])
    monkeypatch.setattr(replay, "FIXTURE_DIR", fixtures)
    return replay.main(
        ["--archive-root", str(archive), "--project", "proj", "--baseline", str(baseline)]
    )


def test_all_equal_returns_zero(tmp_path: Path) -> None:
    archive, _root, case = _project(tmp_path)
    fixtures = _write_fixture(tmp_path, [case])
    report, baseline, code = replay.run(archive, ["proj"], fixtures)
    assert code == 0
    assert report["structural_errors"] == []
    assert report["summary"] == {"windows": 1, "mismatched": 0}
    row = report["projects"]["proj"][0]
    assert row["matched"] is True
    assert row["missing"] == [] and row["unexpected"] == []
    assert baseline["proj"]["W1"] == case["expected_primaries"]


def test_duplicate_actual_identity_reports_single_unexpected() -> None:
    identity = ("slide_b", "s0.jpg", 1000, SHA_A)
    case = _case("W1", "x" * 64, [_expected("slide_b", "s0.jpg", 1000, SHA_A)])
    row, observed = replay.compare_case(
        case, [identity[:3], identity[:3]], {"s0.jpg": SHA_A}
    )
    assert row["matched"] is False
    assert row["missing"] == []
    assert row["unexpected"] == [_expected("slide_b", "s0.jpg", 1000, SHA_A)]
    assert len(observed) == 2  # both occurrences stay visible in the baseline


def test_window_orders_by_at_ms_not_slide_id(tmp_path: Path) -> None:
    """slide_b plays before slide_a; string-id order must not leak into the
    window sequence (the frozen expectation is strictly by at_ms)."""
    archive = tmp_path / "archive"
    root = archive / "proj"
    _png(root / "b0.jpg")
    _png(root / "b1.jpg")
    _png(root / "a0.jpg", marks=((4, 80, 63, 83),))
    _png(root / "a1.jpg", marks=((4, 80, 63, 83),))
    _write_project(
        root,
        slides=[
            _slide("slide_b", 1000, [(1000, "b0.jpg"), (1900, "b1.jpg")]),
            _slide("slide_a", 2000, [(2000, "a0.jpg"), (2900, "a1.jpg")]),
        ],
    )
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    case = _case(
        "W1",
        manifest["source"]["content_hash"],
        [
            _expected("slide_b", "b0.jpg", 1000, file_hash(root / "b0.jpg")),
            _expected("slide_a", "a0.jpg", 2000, file_hash(root / "a0.jpg")),
        ],
    )
    fixtures = _write_fixture(tmp_path, [case])
    report, _baseline, code = replay.run(archive, ["proj"], fixtures)
    assert code == 0
    assert report["projects"]["proj"][0]["matched"] is True


def test_missing_registered_image_is_structural(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, root, case = _project(tmp_path)
    (root / "s0.jpg").unlink()
    fixtures = _write_fixture(tmp_path, [case])
    calls = _forbid_compute(monkeypatch)
    baseline = tmp_path / "baseline.json"
    assert _main(monkeypatch, archive, fixtures, baseline) == 2
    assert calls == []
    assert not baseline.exists()


def test_changed_image_sha_is_structural(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, root, case = _project(tmp_path)
    _png(root / "s0.jpg", marks=((16, 80, 47, 111),))  # same path, new bytes
    fixtures = _write_fixture(tmp_path, [case])
    calls = _forbid_compute(monkeypatch)
    baseline = tmp_path / "baseline.json"
    assert _main(monkeypatch, archive, fixtures, baseline) == 2
    assert calls == []
    assert not baseline.exists()


def test_source_media_mismatch_is_structural(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, root, case = _project(tmp_path)
    (root / "source.fixture").write_bytes(b"tampered source bytes")
    fixtures = _write_fixture(tmp_path, [case])
    calls = _forbid_compute(monkeypatch)
    baseline = tmp_path / "baseline.json"
    assert _main(monkeypatch, archive, fixtures, baseline) == 2
    assert calls == []
    assert not baseline.exists()


@pytest.mark.parametrize("alias", [False, True], ids=["direct", "symlink-parent"])
def test_baseline_cannot_write_into_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    alias: bool,
) -> None:
    archive, root, case = _project(tmp_path)
    fixtures = _write_fixture(tmp_path, [case])
    manifest = root / "manifest.json"
    original = manifest.read_bytes()
    if alias:
        link = tmp_path / "linked-project"
        link.symlink_to(root, target_is_directory=True)
        baseline = link / "new" / "baseline.json"
    else:
        baseline = manifest
    _forbid_compute(monkeypatch)
    assert _main(monkeypatch, archive, fixtures, baseline) == 2
    assert "outside the archive" in capsys.readouterr().err
    assert manifest.read_bytes() == original
    assert not (root / "new").exists()


def test_baseline_never_overwrites_external_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    archive, root, case = _project(tmp_path)
    fixtures = _write_fixture(tmp_path, [case])
    source = (root / "source.fixture").rename(tmp_path / "external-source.fixture")
    manifest = root / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["source"]["path"] = str(source)
    manifest.write_text(json.dumps(data), encoding="utf-8")
    original = source.read_bytes()
    assert _main(monkeypatch, archive, fixtures, source) == 2
    assert "must be a new file" in capsys.readouterr().err
    assert source.read_bytes() == original


def test_missing_support_frame_does_not_pass_negative_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    archive, root, case = _project(tmp_path)
    fixtures = _write_fixture(tmp_path, [{**case, "expected_primaries": []}])
    before, _, code = replay.run(archive, ["proj"], fixtures)
    assert code == 1
    assert before["projects"]["proj"][0]["unexpected"] == case["expected_primaries"]
    (root / "s1.jpg").unlink()
    _forbid_compute(monkeypatch)
    baseline = tmp_path / "baseline.json"
    assert _main(monkeypatch, archive, fixtures, baseline) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["projects"] == {}
    assert any("proj" in e and "s1.jpg" in e for e in report["structural_errors"])
    assert not baseline.exists()


def test_bad_manifest_config_is_structural(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    archive, root, case = _project(tmp_path)
    path = root / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["config"]["scenes"]["periodic_sec"] = "invalid"
    path.write_text(json.dumps(data), encoding="utf-8")
    fixtures = _write_fixture(tmp_path, [case])
    baseline = tmp_path / "baseline.json"
    assert _main(monkeypatch, archive, fixtures, baseline) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["projects"] == {}
    assert any("proj" in e and "invalid" in e for e in report["structural_errors"])
    assert not baseline.exists()
