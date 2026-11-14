from __future__ import annotations

from mediagist.ocr import _normalize


def test_normalize_paddle_v3_result() -> None:
    raw = [
        {
            "res": {
                "rec_texts": ["第一行", "第二行"],
                "rec_scores": [0.98, 0.91],
                "rec_polys": [[[0, 0], [10, 0], [10, 5], [0, 5]]],
            }
        }
    ]
    lines = _normalize(raw)
    assert [line["text"] for line in lines] == ["第一行", "第二行"]
    assert lines[0]["score"] == 0.98
    assert lines[1]["box"] is None


def test_normalize_paddle_v2_result() -> None:
    raw = [[[[[0, 0], [1, 0], [1, 1], [0, 1]], ("文字", 0.9)]]]
    lines = _normalize(raw)
    assert lines[0]["text"] == "文字"
    assert lines[0]["score"] == 0.9
