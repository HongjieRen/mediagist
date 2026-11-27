from __future__ import annotations

import json
import sys
import types
from pathlib import Path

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
    provider = ocr.PaddleOcrProvider("ch")
    assert recorder.calls == [{"lang": "ch"}]
    assert provider.options == {}


def test_provider_passes_pipeline_options(monkeypatch) -> None:
    recorder = _fake_paddleocr(monkeypatch)
    options = {"use_doc_unwarping": False, "use_textline_orientation": False}
    monkeypatch.setattr(ocr, "PADDLE_OPTIONS", options)
    provider = ocr.PaddleOcrProvider("ch")
    assert recorder.calls == [{"lang": "ch", **options}]
    assert provider.options == options
    explicit = ocr.PaddleOcrProvider("en", {"use_doc_unwarping": True})
    assert recorder.calls[-1] == {"lang": "en", "use_doc_unwarping": True}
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
