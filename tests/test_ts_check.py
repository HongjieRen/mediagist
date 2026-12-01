"""scripts/ts_check.py: ASR start offsets against human subtitles."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "ts_check", Path(__file__).resolve().parents[1] / "scripts" / "ts_check.py"
)
assert _spec and _spec.loader
ts_check = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("ts_check", ts_check)  # dataclasses look the module up
_spec.loader.exec_module(ts_check)


def _project(root: Path, segments: list[tuple[int, int, str]]) -> Path:
    (root / "transcript").mkdir(parents=True)
    (root / "transcript/transcript.json").write_text(json.dumps({
        "provider": "fake-asr", "model": "m",
        "segments": [{"start_ms": a, "end_ms": b, "text": t} for a, b, t in segments],
    }, ensure_ascii=False), encoding="utf-8")
    return root


def test_similarity_ignores_punctuation_and_case() -> None:
    assert ts_check.similarity("今天讲梯度下降。", "今天讲 梯度下降") == 1.0
    assert ts_check.similarity("Hello, world", "hello world!") == 1.0
    assert ts_check.similarity("完全不同", "something else") == 0.0


def test_measure_matches_by_text_within_the_window() -> None:
    Cue = ts_check.Cue
    reference = [Cue(1000, 3000, "今天讲梯度下降"), Cue(5000, 7000, "步长决定走多远"), Cue(9000, 11000, "最后检查收敛")]
    segments = [Cue(1200, 3000, "今天讲梯度下降"), Cue(4400, 7000, "步长决定走多远"), Cue(9100, 11000, "别的内容")]
    result = ts_check.measure(reference, segments)
    assert result["matched"] == 2 and result["cues"] == 3
    assert result["median_abs_s"] == 0.4  # |+0.2| and |-0.6|
    assert result["mean_signed_s"] == -0.2


def test_cli_pass_and_fail(tmp_path: Path) -> None:
    ref = tmp_path / "ref.srt"
    ref.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\n今天讲梯度下降\n\n"
        "2\n00:00:05,000 --> 00:00:07,000\n步长决定走多远\n", encoding="utf-8",
    )
    good = _project(tmp_path / "good", [(1100, 3000, "今天讲梯度下降。"), (5200, 7000, "步长决定走多远")])
    late = _project(tmp_path / "late", [(2500, 3500, "今天讲梯度下降"), (6900, 7500, "步长决定走多远")])
    out = tmp_path / "result.json"
    assert ts_check.main([str(ref), str(good), "--json", str(out)]) == 0
    assert ts_check.main([str(ref), str(good), str(late)]) == 1
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["results"][0]["pass"] is True and data["results"][0]["median_abs_s"] == 0.15
