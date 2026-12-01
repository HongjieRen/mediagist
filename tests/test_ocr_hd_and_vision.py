"""Tests for Apple Vision OCR provider and on-demand HD frame OCR."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

from mediagist import checkpoint, manifest, ocr as ocr_mod, ocr_vision, reading, suggest, verify
from mediagist.cli import app
from mediagist.config import Config
from mediagist.fingerprint import file_hash, sha256_content
from mediagist.models import (
    EvidenceManifest,
    SlideInfo,
    SlideOccurrence,
    SourceInfo,
    Transcript,
    TranscriptSegment,
)


def _make_hd_project(
    tmp_path: Path, video_path: Path | None = None, middle_ms: int = 2000
) -> Path:
    root = tmp_path / "proj"
    (root / "slides/raw").mkdir(parents=True)
    (root / "slides/thumbs").mkdir(parents=True)
    (root / "transcript").mkdir(parents=True)

    rep_img = root / "slides/raw/000000000000_0001.jpg"
    thumb_0 = root / "slides/thumbs/000000000000.jpg"
    thumb_1 = root / f"slides/thumbs/{middle_ms:012d}.jpg"
    thumb_2 = root / "slides/thumbs/000000004000.jpg"
    # Measured samples: blue at 0/2000ms (a stable run), yellow at 4000ms.
    # `synthetic_video` is red 0-2s, blue 2-4s, green 4-6s, so a re-extracted
    # frame at 2000ms matches its sample and one at 4000ms does not.
    for p in (rep_img, thumb_0, thumb_1):
        Image.new("RGB", (320, 180), color=(0, 0, 255)).save(p)
    Image.new("RGB", (320, 180), color=(255, 255, 0)).save(thumb_2)

    if video_path is None:
        video_path = tmp_path / "source.mp4"
        video_path.write_bytes(b"fake video bytes")

    stat = video_path.stat()
    src = SourceInfo(
        path=str(video_path),
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        content_hash=sha256_content(video_path),
        duration_ms=6000,
    )
    slide = SlideInfo(
        slide_id="slide_0001",
        file="slides/raw/000000000000_0001.jpg",
        ts_ms=0,
        status="ok",
        occurrences=[
            SlideOccurrence(ts_ms=0, thumbnail="slides/thumbs/000000000000.jpg"),
            SlideOccurrence(ts_ms=middle_ms, thumbnail=f"slides/thumbs/{middle_ms:012d}.jpg"),
            SlideOccurrence(ts_ms=4000, thumbnail="slides/thumbs/000000004000.jpg"),
        ],
    )
    ev = EvidenceManifest(
        source=src,
        duration_ms=6000,
        config={"scenes": {"periodic_sec": 3}, "dedup": {"changed_pixel_ratio": 0.005}},
        slides=[slide],
    )
    checkpoint.open_run(root, src, Config().model_dump())
    checkpoint.atomic_write_json(root / "manifest.json", ev.model_dump(mode="json"))

    tr = Transcript(
        source_hash=src.content_hash,
        provider="subtitle",
        model="本地字幕",
        segments=[
            TranscriptSegment(
                id="seg_0001",
                start_ms=1800,
                end_ms=3800,
                text="今天我们讲解算力调度的问题",
            )
        ],
    )
    checkpoint.atomic_write_json(root / "transcript/transcript.json", tr.model_dump(mode="json"))
    return root


class _FakeProvider:
    name = "fake-vision"

    def __init__(self, mapping: dict[str, list[dict]] | None = None) -> None:
        self.mapping = mapping or {}
        self.calls: list[Path] = []
        self.closed = False

    def read(self, path: Path) -> list[dict]:
        self.calls.append(path)
        for key, value in self.mapping.items():
            if key in path.name:
                return value
        return [{"text": "算力调度", "score": 0.99, "box": [[1, 1], [10, 1], [10, 10], [1, 10]]}]

    def close(self) -> None:
        self.closed = True


def test_vision_status_and_unavailable_non_darwin(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert ocr_vision.vision_available() is False
    with pytest.raises(ocr_mod.OcrError, match="only supported on macOS"):
        ocr_vision.ensure_vision_binary()
    with pytest.raises(ocr_mod.OcrError, match="only supported on macOS"):
        ocr_vision.AppleVisionOcrProvider("ch")


def test_apple_vision_provider_queries_worker_and_parses_lines(monkeypatch, tmp_path: Path) -> None:
    fake_bin = tmp_path / "vision-ocr"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("MEDIAGIST_VISION_BIN", str(fake_bin))

    class _FakeProc:
        def __init__(self) -> None:
            self.stdin = _MemStream()
            self.stdout = _MemOut(
                json.dumps(
                    {
                        "ok": True,
                        "lines": [
                            {"text": "  第一行  ", "score": 0.95, "box": [[0, 0], [10, 0], [10, 5], [0, 5]]},
                            {"text": "", "score": 0.1, "box": None},
                        ],
                    }
                )
                + "\n"
            )
            self.stderr = _MemOut("")
            self.returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

        def kill(self):
            self.returncode = -9

    class _MemStream:
        def __init__(self) -> None:
            self.written: list[str] = []
            self.closed = False

        def write(self, data: str) -> None:
            self.written.append(data)

        def flush(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    class _MemOut:
        def __init__(self, content: str) -> None:
            self.lines = content.splitlines(keepends=True)
            self.idx = 0

        def readline(self) -> str:
            if self.idx >= len(self.lines):
                return ""
            val = self.lines[self.idx]
            self.idx += 1
            return val

        def read(self) -> str:
            return "".join(self.lines[self.idx:])

    monkeypatch.setattr(ocr_vision.subprocess, "Popen", lambda *a, **kw: _FakeProc())
    provider = ocr_vision.AppleVisionOcrProvider("ch")
    lines = provider.read(tmp_path / "a.jpg")
    assert lines == [{"text": "第一行", "score": 0.95, "box": [[0, 0], [10, 0], [10, 5], [0, 5]]}]
    provider.close()


def test_resolve_provider_explicit_and_fallback(monkeypatch) -> None:
    cfg = Config()
    cfg.ocr.provider = "bogus"
    with pytest.raises(ocr_mod.OcrError, match="unsupported OCR provider"):
        ocr_mod.resolve_provider(cfg)

    sentinel_vision = object()
    sentinel_paddle = object()
    monkeypatch.setattr(ocr_vision, "AppleVisionOcrProvider", lambda lang: sentinel_vision)
    monkeypatch.setattr(ocr_mod, "PaddleOcrProvider", lambda lang, **kw: sentinel_paddle)

    cfg.ocr.provider = "vision"
    assert ocr_mod.resolve_provider(cfg) is sentinel_vision
    cfg.ocr.provider = "paddleocr"
    assert ocr_mod.resolve_provider(cfg) is sentinel_paddle
    cfg.ocr.provider = "auto"
    assert ocr_mod.resolve_provider(cfg) is sentinel_paddle

    # Fallback to Apple Vision when paddleocr is unavailable on macOS.
    def _missing_paddle(lang, **kw):
        raise ocr_mod.OcrError("paddleocr is not installed")

    monkeypatch.setattr(ocr_mod, "PaddleOcrProvider", _missing_paddle)
    monkeypatch.setattr(ocr_vision, "vision_available", lambda: True)
    assert ocr_mod.resolve_provider(cfg) is sentinel_vision


def test_ocr_frame_reuses_rep_extracts_hd_caches_and_integrates_reading_suggest_verify(
    tmp_path: Path, synthetic_video: Path
) -> None:
    root = _make_hd_project(tmp_path, synthetic_video)
    cfg = Config()

    # Baseline reading view without frame HD OCR keeps hd=False.
    doc_before = reading.build(root)
    old_fp = doc_before.input_fingerprint
    assert doc_before.sections[0].primary is not None
    assert doc_before.sections[0].primary.hd is False

    provider = _FakeProvider({"frame_": [{"text": "算力调度框架", "score": 0.99, "box": None}]})

    # Non-representative moment (2000ms) extracts HD frame from synthetic_video.
    res = ocr_mod.ocr_frame(root, cfg, at_ms=2000, slide_id="slide_0001", provider=provider)
    assert res["cached"] is False
    assert res["file"] == "slides/hd/frame_00002000.jpg"
    assert (root / "slides/hd/frame_00002000.jpg").is_file()
    assert (root / "ocr/frames/frame_00002000.json").is_file()
    assert len(provider.calls) == 1

    # Second call hits cache without calling provider.read again.
    res_cached = ocr_mod.ocr_frame(root, cfg, at_ms=2000, slide_id="slide_0001", provider=provider)
    assert res_cached["cached"] is True
    assert len(provider.calls) == 1

    # Representative moment (0ms) reuses slide.file without creating slides/hd/frame_00000000.jpg.
    res_rep = ocr_mod.ocr_frame(root, cfg, at_ms=0, provider=provider)
    assert res_rep["file"] == "slides/raw/000000000000_0001.jpg"
    assert not (root / "slides/hd/frame_00000000.jpg").exists()

    # reading.build upgrades primary at 0ms to hd=True and changes fingerprint;
    # load_frame_ocr returns both 0ms and 2000ms validated frames.
    doc_after = reading.build(root)
    assert doc_after.input_fingerprint != old_fp
    assert doc_after.sections[0].primary is not None
    assert doc_after.sections[0].primary.hd is True
    loaded_frames, frame_issues = ocr_mod.load_frame_ocr(root, manifest.load(root))
    assert not frame_issues
    assert ("slide_0001", 0) in loaded_frames
    assert ("slide_0001", 2000) in loaded_frames
    assert "算力调度框架" in loaded_frames[("slide_0001", 2000)]["text"]

    # verify passes with HD frame OCR present.
    report = verify.verify(root)
    assert report.ok, report.errors
    assert any("HD frame OCR (2 frames)" in c for c in report.checks)

    # Tampering the HD frame image triggers reading stale and verify error.
    hd_file = root / "slides/hd/frame_00002000.jpg"
    hd_file.write_bytes(b"corrupted")
    with pytest.raises(reading.ReadingError, match="out of date"):
        reading.load_current(root)
    bad_report = verify.verify(root)
    assert not bad_report.ok
    assert any("hash mismatch" in err for err in bad_report.errors)


def test_suggest_consumes_hd_frame_ocr_at_non_rep_moment(tmp_path: Path, synthetic_video: Path) -> None:
    pytest.importorskip("pypinyin")
    root = _make_hd_project(tmp_path, synthetic_video)
    ev = manifest.load(root)
    # Segment at 1800..3800 says "今天我们讲解算力调度的问题"; replace text with homophone "算例"
    tr = Transcript(
        source_hash=ev.source.content_hash,
        provider="subtitle",
        model="本地字幕",
        segments=[
            TranscriptSegment(
                id="seg_0001",
                start_ms=1800,
                end_ms=3800,
                text="今天我们讲解算例调度的问题",
            )
        ],
    )
    checkpoint.atomic_write_json(root / "transcript/transcript.json", tr.model_dump(mode="json"))

    provider = _FakeProvider({"frame_": [{"text": "算力调度系统", "score": 0.99, "box": None}]})
    ocr_mod.ocr_frame(root, Config(), at_ms=2000, slide_id="slide_0001", provider=provider)

    items = suggest.refresh(root)
    assert len(items) == 1
    assert items[0].before == "例"
    assert items[0].after == "力"
    assert items[0].at_ms == 2000

    # Accepting works cleanly on frame-level suggestion.
    rev = suggest.accept(root, [items[0].id])
    assert "算力调度" in rev.value
    assert suggest.list_current(root) == []


def test_ocr_reading_hd_and_cli_flags(tmp_path: Path, synthetic_video: Path, monkeypatch) -> None:
    root = _make_hd_project(tmp_path, synthetic_video)
    provider = _FakeProvider()
    monkeypatch.setattr(ocr_mod, "resolve_provider", lambda cfg: provider)

    runner = CliRunner()
    res_bad = runner.invoke(app, ["ocr", str(root), "--reading-hd", "--at-ms", "2000"])
    assert res_bad.exit_code != 0

    res_bad2 = runner.invoke(app, ["ocr", str(root), "--slide-id", "slide_0001"])
    assert res_bad2.exit_code != 0

    res_hd = runner.invoke(app, ["ocr", str(root), "--reading-hd"])
    assert res_hd.exit_code == 0, res_hd.output
    assert "HD OCR (primary) processed" in res_hd.output

    res_one = runner.invoke(app, ["ocr", str(root), "--at-ms", "2000"])
    assert res_one.exit_code == 0, res_one.output
    assert "HD frame OCR" in res_one.output

    res_doc = runner.invoke(app, ["doctor"])
    assert res_doc.exit_code == 0
    assert "Slide text (OCR)" in res_doc.output


def test_ocr_frame_edge_cases_and_cancel(tmp_path: Path, synthetic_video: Path) -> None:
    root = _make_hd_project(tmp_path, synthetic_video)
    cfg = Config()
    provider = _FakeProvider()

    # Invalid at_ms and negative at_ms
    with pytest.raises(ocr_mod.OcrError, match="non-negative"):
        ocr_mod.ocr_frame(root, cfg, at_ms=-1, provider=provider)
    with pytest.raises(ocr_mod.OcrError, match="no measured slide sample"):
        ocr_mod.ocr_frame(root, cfg, at_ms=1234, provider=provider)
    with pytest.raises(ocr_mod.OcrError, match="not a measured sample"):
        ocr_mod.ocr_frame(root, cfg, at_ms=1234, slide_id="slide_0001", provider=provider)

    # force=True bypasses cache
    first = ocr_mod.ocr_frame(root, cfg, at_ms=2000, provider=provider)
    assert first["cached"] is False
    forced = ocr_mod.ocr_frame(root, cfg, at_ms=2000, provider=provider, force=True)
    assert forced["cached"] is False
    assert len(provider.calls) == 2

    # Missing source video raises OcrError for uncached non-rep frame
    synthetic_video.unlink()
    with pytest.raises(ocr_mod.OcrError, match="source video is missing"):
        ocr_mod.ocr_frame(root, cfg, at_ms=4000, provider=provider)

    # ocr_reading_hd respects cancelled()
    res_cancel = ocr_mod.ocr_reading_hd(
        root, cfg, provider=provider, cancelled=lambda: True
    )
    assert res_cancel["cancelled"] is True
    assert res_cancel["processed"] == 0

    # Invalid scope raises OcrError; CLI --scope without --reading-hd fails.
    with pytest.raises(ocr_mod.OcrError, match="unsupported reading HD OCR scope"):
        ocr_mod.ocr_reading_hd(root, cfg, scope="invalid", provider=provider)
    runner = CliRunner()
    bad_cli = runner.invoke(app, ["ocr", str(root), "--scope", "shown"])
    assert bad_cli.exit_code != 0


def test_ocr_reading_hd_scope_shown_includes_additional(
    tmp_path: Path, synthetic_video: Path
) -> None:
    root = _make_hd_project(tmp_path, synthetic_video)
    # Give 2000ms thumbnail a distinct color so reading.build puts it in additional.
    Image.new("RGB", (320, 180), color=(220, 220, 220)).save(
        root / "slides/thumbs/000000002000.jpg"
    )
    cfg = Config()
    provider = _FakeProvider()

    res_primary = ocr_mod.ocr_reading_hd(root, cfg, scope="primary", provider=provider)
    assert res_primary["scope"] == "primary"
    count_primary = res_primary["total"]

    res_shown = ocr_mod.ocr_reading_hd(root, cfg, scope="shown", provider=provider)
    assert res_shown["scope"] == "shown"
    assert res_shown["total"] >= count_primary


def test_mlx_whisper_decode_options_and_fingerprint(monkeypatch) -> None:
    import types
    from mediagist import transcribe

    fake_mlx = types.ModuleType("mlx_whisper")
    calls: list[dict] = []

    def _fake_transcribe(audio_path: str, **kwargs):
        calls.append({"audio": audio_path, **kwargs})
        return {"segments": [{"start": 0.0, "end": 1.0, "text": "测试"}], "language": "zh"}

    fake_mlx.transcribe = _fake_transcribe  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake_mlx)

    with pytest.raises(transcribe.TranscriptError, match="word_timestamps=True"):
        transcribe.MlxWhisperProvider(
            "demo-model", options={"hallucination_silence_threshold": 2.0}
        )

    opts = {"condition_on_previous_text": False, "compression_ratio_threshold": 2.2}
    prov = transcribe.MlxWhisperProvider("demo-model", options=opts)
    segs, lang = prov.transcribe(Path("/tmp/a.wav"), "zh")
    assert lang == "zh" and len(segs) == 1
    assert calls[0]["condition_on_previous_text"] is False
    assert calls[0]["compression_ratio_threshold"] == 2.2
    assert prov.fingerprint_meta() == {"decode_options": opts}
    assert transcribe._stage_config_for_fingerprint(Config(), prov)["decode_options"] == opts
    assert "decode_options" not in transcribe._stage_config_for_fingerprint(Config(), None)

    assert transcribe.MLX_WHISPER_OPTIONS == {}
    assert transcribe.default_mlx_whisper_options("zh") == transcribe.MLX_WHISPER_ZH_OPTIONS
    assert transcribe.default_mlx_whisper_options("en") == {}
    assert transcribe.default_mlx_whisper_options(None) == {}

    cfg_zh = Config()
    cfg_zh.transcribe.provider = "mlx-whisper"
    cfg_zh.transcribe.language = "zh"
    zh_prov = transcribe.resolve_provider(cfg_zh)
    assert zh_prov.fingerprint_meta() == {"decode_options": transcribe.MLX_WHISPER_ZH_OPTIONS}
    assert (
        transcribe._stage_config_for_fingerprint(cfg_zh, zh_prov, "zh")["decode_options"]
        == transcribe.MLX_WHISPER_ZH_OPTIONS
    )
    zh_prov.transcribe(Path("/tmp/a.wav"), "zh")
    assert calls[-1]["word_timestamps"] is True
    assert calls[-1]["hallucination_silence_threshold"] == 2.0

    cfg_en = Config()
    cfg_en.transcribe.provider = "mlx-whisper"
    cfg_en.transcribe.language = "en"
    en_prov = transcribe.resolve_provider(cfg_en)
    assert en_prov.fingerprint_meta() == {}
    en_prov.transcribe(Path("/tmp/a.wav"), "en")
    assert calls[-1]["word_timestamps"] is False

    legacy_prov = transcribe.MlxWhisperProvider("demo-model", options={})
    assert legacy_prov.fingerprint_meta() == {}
    legacy_prov.transcribe(Path("/tmp/a.wav"), "zh")
    assert calls[-1]["word_timestamps"] is False


def test_hd_frame_rejected_when_it_differs_from_measured_sample(
    tmp_path: Path, synthetic_video: Path
) -> None:
    root = _make_hd_project(tmp_path, synthetic_video)
    provider = _FakeProvider()
    # The measured sample at 4000ms is yellow; the video shows green there.
    with pytest.raises(ocr_mod.HdFrameMismatch, match="does not match the measured sample"):
        ocr_mod.ocr_frame(root, Config(), at_ms=4000, slide_id="slide_0001", provider=provider)
    assert provider.calls == []
    assert not (root / "slides/hd/frame_00004000.jpg").exists()
    assert not list((root / "slides/hd").glob(".*tmp*"))
    assert not (root / "ocr/frames/frame_00004000.json").exists()

    # A batch run skips the mismatching moment instead of failing.
    result = ocr_mod.ocr_reading_hd(root, Config(), provider=provider)
    assert result["rejected"] == []  # the reading primary (0ms) is the representative

    # The matching moment is accepted and records how it was checked.
    ok = ocr_mod.ocr_frame(root, Config(), at_ms=2000, slide_id="slide_0001", provider=provider)
    assert ok["match"]["same"] is True
    assert ok["match"]["by"] == "signature"
    assert ok["match"]["reference"] == "slides/thumbs/000000002000.jpg"


def test_load_frame_ocr_rejects_frame_that_no_longer_matches(
    tmp_path: Path, synthetic_video: Path
) -> None:
    root = _make_hd_project(tmp_path, synthetic_video)
    provider = _FakeProvider({"frame_": [{"text": "错页文字", "score": 0.9, "box": None}]})
    ocr_mod.ocr_frame(root, Config(), at_ms=2000, slide_id="slide_0001", provider=provider)

    # Simulate a frame extracted before the check existed: wrong picture, valid hash.
    hd_file = root / "slides/hd/frame_00002000.jpg"
    Image.new("RGB", (320, 240), color=(255, 255, 0)).save(hd_file)
    page_path = root / "ocr/frames/frame_00002000.json"
    page = json.loads(page_path.read_text(encoding="utf-8"))
    page["image_hash"] = file_hash(hd_file)
    page_path.write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8")

    pages, issues = ocr_mod.load_frame_ocr(root, manifest.load(root))
    assert ("slide_0001", 2000) not in pages
    assert [issue.code for issue in issues] == ["ocr_frame_sample_mismatch"]
    doc = reading.build(root)
    shown = [img for s in doc.sections for img in ([s.primary] if s.primary else []) + s.additional]
    assert all(img.file != "slides/hd/frame_00002000.jpg" for img in shown)
    assert all(img.ocr_text != "错页文字" for img in shown)
    assert not verify.verify(root).ok


def test_old_schema_frame_ocr_is_not_loaded(tmp_path: Path, synthetic_video: Path) -> None:
    root = _make_hd_project(tmp_path, synthetic_video)
    provider = _FakeProvider()
    ocr_mod.ocr_frame(root, Config(), at_ms=2000, slide_id="slide_0001", provider=provider)
    page_path = root / "ocr/frames/frame_00002000.json"
    page = json.loads(page_path.read_text(encoding="utf-8"))
    page["schema_version"] = 1
    page.pop("match", None)
    page_path.write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8")

    pages, issues = ocr_mod.load_frame_ocr(root, manifest.load(root))
    assert pages == {}
    assert [issue.code for issue in issues] == ["ocr_frame_schema_mismatch"]
    # Re-running regenerates a current page instead of reusing the old one.
    again = ocr_mod.ocr_frame(root, Config(), at_ms=2000, slide_id="slide_0001", provider=provider)
    assert again["cached"] is False
    assert again["schema_version"] == ocr_mod.FRAME_OCR_SCHEMA_VERSION


def test_hd_frame_extraction_honours_container_start_offset(
    tmp_path: Path, synthetic_video: Path
) -> None:
    """On an offset container (format start 4.936s from AAC priming, video
    start 5.0s) playback time is ``pts - format start``: the blue page starts at
    ~2064ms there, so the measured blue sample sits at 3000ms."""
    import subprocess

    shifted = tmp_path / "shifted.mp4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(synthetic_video),
         "-c", "copy", "-output_ts_offset", "5", str(shifted)],
        check=True,
    )
    root = _make_hd_project(tmp_path, shifted, middle_ms=3000)
    provider = _FakeProvider()
    result = ocr_mod.ocr_frame(root, Config(), at_ms=3000, slide_id="slide_0001", provider=provider)
    assert result["match"]["same"] is True
    # Video is still blue at playback 4000ms here; the yellow "sample" is rejected.
    with pytest.raises(ocr_mod.HdFrameMismatch):
        ocr_mod.ocr_frame(root, Config(), at_ms=4000, slide_id="slide_0001", provider=provider)


@pytest.mark.parametrize("offset", [None, "5"])
def test_extract_frame_agrees_with_scene_cut_labels(
    tmp_path: Path, synthetic_video: Path, offset: str | None
) -> None:
    """The time a scene cut is labelled with must re-extract that same picture,
    with or without a container start offset."""
    import subprocess

    import cv2

    from mediagist import scenes
    from mediagist.config import SceneConfig

    video = synthetic_video
    if offset is not None:
        video = tmp_path / "shifted.mp4"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(synthetic_video),
             "-c", "copy", "-output_ts_offset", offset, str(video)],
            check=True,
        )
    pairs, mismatch = scenes._detection_pass(video, tmp_path / "scenes", SceneConfig())
    assert not mismatch
    assert len(pairs) == 2  # red->blue and blue->green cuts
    for ts_ms, thumbnail in pairs:
        extracted = tmp_path / f"extracted_{ts_ms}.jpg"
        assert scenes.extract_frame(video, ts_ms, extracted)
        labelled = cv2.imread(str(thumbnail))
        again = cv2.imread(str(extracted))
        assert labelled is not None and again is not None
        assert int(labelled.reshape(-1, 3).mean(axis=0).argmax()) == int(
            again.reshape(-1, 3).mean(axis=0).argmax()
        ), f"cut labelled {ts_ms}ms re-extracts a different picture"
