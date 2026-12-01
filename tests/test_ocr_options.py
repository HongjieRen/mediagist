from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from mediagist import ocr
from mediagist.config import Config


class _RecordingPaddle:
    calls: list[dict] = []

    def __init__(self, **kwargs) -> None:
        type(self).calls.append(kwargs)


def _fake_paddleocr(monkeypatch) -> type[_RecordingPaddle]:
    _RecordingPaddle.calls = []
    module = types.ModuleType("paddleocr")
    module.PaddleOCR = _RecordingPaddle  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "paddleocr", module)
    return _RecordingPaddle


def test_default_provider_keeps_paddle_defaults(monkeypatch) -> None:
    recorder = _fake_paddleocr(monkeypatch)
    monkeypatch.setattr(ocr, "PADDLE_OPTIONS", {})
    monkeypatch.setattr(ocr, "paddle_cpu_threads", lambda: 4)
    provider = ocr.PaddleOcrProvider("ch")
    assert recorder.calls == [{"lang": "ch", "cpu_threads": 4}]
    assert provider.options == {}  # threads are runtime only, never fingerprinted


def test_provider_passes_pipeline_options(monkeypatch) -> None:
    recorder = _fake_paddleocr(monkeypatch)
    options = {"use_doc_unwarping": False, "use_textline_orientation": False}
    monkeypatch.setattr(ocr, "PADDLE_OPTIONS", options)
    monkeypatch.setattr(ocr, "paddle_cpu_threads", lambda: 4)
    provider = ocr.PaddleOcrProvider("ch")
    assert recorder.calls == [{"lang": "ch", "cpu_threads": 4, **options}]
    assert provider.options == options
    explicit = ocr.PaddleOcrProvider("en", {"use_doc_unwarping": True})
    assert recorder.calls[-1] == {"lang": "en", "cpu_threads": 4, "use_doc_unwarping": True}
    assert explicit.options == {"use_doc_unwarping": True}


class _OptionOcr:
    name = "option-fixture"

    def __init__(self, options: dict) -> None:
        self.options = options
        self.calls = 0

    def read(self, path: Path) -> list[dict]:
        self.calls += 1
        return [{"text": "slide text", "score": 1.0, "box": None}]


class _PlainOcr(_OptionOcr):
    def __init__(self) -> None:
        super().__init__({})
        del self.options


def test_options_are_recorded_and_invalidate_previous_ocr(evidence_project: Path) -> None:
    root = evidence_project
    plain = _PlainOcr()
    ocr.ocr_project(root, Config(), provider=plain)
    first_page = sorted((root / "ocr").glob("slide_*.json"))[0]
    assert "engine_options" not in json.loads(first_page.read_text(encoding="utf-8"))
    assert "engine_options" not in json.loads((root / "ocr/index.json").read_text(encoding="utf-8"))

    # Same (empty) options: the completed stage is reused.
    again = _PlainOcr()
    ocr.ocr_project(root, Config(), provider=again)
    assert again.calls == 0

    # Different pipeline options: the stage is stale and recomputed and recorded.
    options = {"use_doc_unwarping": False}
    tuned = _OptionOcr(options)
    ocr.ocr_project(root, Config(), provider=tuned)
    assert tuned.calls > 0
    assert json.loads(first_page.read_text(encoding="utf-8"))["engine_options"] == options
    index = json.loads((root / "ocr/index.json").read_text(encoding="utf-8"))
    assert index["engine_options"] == options

    # Re-running with the same options reuses the result.
    same = _OptionOcr(dict(options))
    ocr.ocr_project(root, Config(), provider=same)
    assert same.calls == 0


def test_paddle_asks_before_its_first_model_download(monkeypatch, tmp_path) -> None:
    from mediagist import downloads

    recorder = _fake_paddleocr(monkeypatch)
    monkeypatch.setenv("PADDLE_PDX_CACHE_HOME", str(tmp_path / "pdx"))
    cfg = Config()
    with pytest.raises(downloads.ModelDownloadRequired) as info:
        ocr.PaddleOcrProvider("ch", cfg=cfg)
    assert recorder.calls == []  # PaddleOCR was not constructed, so nothing downloaded
    assert info.value.as_dict()["size"] == "about 200 MB"
    cfg.downloads.allow_model_downloads = True
    ocr.PaddleOcrProvider("ch", cfg=cfg)
    assert len(recorder.calls) == 1
    cached = tmp_path / "pdx" / "official_models" / "PP-OCRv5_server_det"
    cached.mkdir(parents=True)
    (cached / "inference.yml").write_text("x", encoding="utf-8")
    ocr.PaddleOcrProvider("ch", cfg=Config())
    assert len(recorder.calls) == 2


def test_paddle_threads_never_exceed_the_cpus(monkeypatch) -> None:
    monkeypatch.setattr(ocr.os, "sched_getaffinity", lambda pid: {0, 1, 2, 3}, raising=False)
    assert ocr.paddle_cpu_threads() == 4
    monkeypatch.setattr(ocr.os, "sched_getaffinity", lambda pid: set(range(64)), raising=False)
    assert ocr.paddle_cpu_threads() == ocr.PADDLE_MAX_THREADS
    monkeypatch.delattr(ocr.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(ocr.os, "cpu_count", lambda: None)
    assert ocr.paddle_cpu_threads() == 1
