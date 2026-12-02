"""The project-folder contract shared with mediagist-desktop (docs/dev/PROJECT_FORMAT.md).

The same vectors are asserted in mediagist-desktop's Rust tests
(crates/mediagist-core/src/compat.rs); change both together.
"""

from __future__ import annotations

import json
from pathlib import Path

from mediagist import checkpoint, manifest, revisions
from mediagist.fingerprint import HASH_WINDOW, sha256_content, stable_hash
from mediagist.models import RunState, SourceInfo, Transcript

FIXTURES = Path(__file__).parent / "fixtures" / "project_format"


def _big_file(path: Path) -> Path:
    with path.open("wb") as handle:
        for i in range(HASH_WINDOW * 2 // 65536 + 3):
            handle.write(bytes((i * 7 + j) % 251 for j in range(256)) * 256)
    return path


def test_source_hash_vectors(tmp_path: Path) -> None:
    small = tmp_path / "small.bin"
    small.write_bytes(bytes(range(256)) * 4)
    assert sha256_content(small) == "f83d9fde760e5d466c81615c3bad4b5327db2e202f51ff3afa94e4d31c015fe9"
    big = _big_file(tmp_path / "big.bin")
    assert big.stat().st_size == 16973824
    assert sha256_content(big) == "be895a4605c90d4cbd66e6d309be300b9355256c9642ca58a82041e59a398ea9"


def test_identity_key_vectors() -> None:
    assert revisions.transcript_key("482a68a3a5f83a780b1af8e90760d186", 1500, 4250) == "5c9e0f85bc3adab54483"
    assert stable_hash({"kind": "transcript", "source": "中文", "start": 0, "end": 10}) == (
        "5a21a7f372b041aa5a932dbc5e1098487cfd7967593412d3d600b948e037860f"
    )


def test_run_json_keeps_desktop_metadata(tmp_path: Path) -> None:
    payload = json.loads((FIXTURES / "desktop" / "run.json").read_text(encoding="utf-8"))
    (tmp_path / "run.json").write_text(json.dumps(payload), encoding="utf-8")
    state = checkpoint.load(tmp_path)
    assert state is not None and state.source.content_hash == payload["source"]["content_hash"]
    source = SourceInfo.model_validate(payload["source"])
    state = checkpoint.open_run(tmp_path, source, {"profile": "slides"})
    checkpoint.save(tmp_path, state)
    written = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    for key in ("title", "profile", "created_at"):
        assert written[key] == payload[key]


def test_desktop_project_files_load() -> None:
    root = FIXTURES / "desktop"
    evidence = manifest.load(root)
    assert evidence.schema_version == 2 and evidence.slides
    transcript = Transcript.model_validate_json((root / "transcript" / "transcript.json").read_text(encoding="utf-8"))
    assert transcript.source_hash == evidence.source.content_hash
    store = revisions.load(root, evidence.source.content_hash)
    assert store.revisions
    segment = transcript.segments[0]
    key = revisions.transcript_key(transcript.source_hash, segment.start_ms, segment.end_ms)
    assert any(item.target.key == key for item in store.revisions)
    assert RunState.model_validate_json((root / "run.json").read_text(encoding="utf-8")).stages == {}
