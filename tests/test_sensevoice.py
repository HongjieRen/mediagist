"""Unit tests for sherpa-onnx SenseVoiceSmall provider, downloader, and CLI wiring."""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from mediagist import asr_sensevoice, reading, transcribe
from mediagist.cli import app
from mediagist.config import Config
from mediagist.models import Transcript, TranscriptSegment


def _make_model_dir(root: Path, nested: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "silero_vad.onnx").write_bytes(b"vad-bytes")
    target = (
        root / asr_sensevoice.SENSEVOICE_MODEL_DIRNAME if nested else root
    )
    target.mkdir(parents=True, exist_ok=True)
    (target / "model.int8.onnx").write_bytes(b"model-bytes")
    (target / "tokens.txt").write_text("a 0\n", encoding="utf-8")
    return root


class _FakeStream:
    def __init__(self) -> None:
        self.samples: np.ndarray | None = None
        self.result = SimpleNamespace(text="")

    def accept_waveform(self, sample_rate: int, samples: np.ndarray) -> None:
        assert sample_rate == asr_sensevoice.SAMPLE_RATE
        self.samples = samples


class _FakeRecognizer:
    def __init__(self, batch_lengths: list[list[int]]) -> None:
        self._batch_lengths = batch_lengths

    def create_stream(self) -> _FakeStream:
        return _FakeStream()

    def decode_streams(self, streams: list[_FakeStream]) -> None:
        lengths = []
        for s in streams:
            assert s.samples is not None
            n = len(s.samples)
            lengths.append(n)
            s.result.text = f"<|zh|><|NEUTRAL|><|Speech|><|withitn|>seg-{n}"
        self._batch_lengths.append(lengths)


class _FakeVad:
    def __init__(self, segments: list[tuple[int, int]]) -> None:
        self._queue: list[SimpleNamespace] = []
        self._pending = list(segments)
        self.flushed = False

    def accept_waveform(self, chunk: np.ndarray) -> None:
        assert len(chunk) == asr_sensevoice.VAD_WINDOW_SIZE
        if self._pending:
            start, count = self._pending.pop(0)
            self._queue.append(
                SimpleNamespace(start=start, samples=np.zeros(count, dtype=np.float32))
            )

    def flush(self) -> None:
        self.flushed = True

    def empty(self) -> bool:
        return not self._queue

    @property
    def front(self) -> SimpleNamespace:
        return self._queue[0]

    def pop(self) -> None:
        self._queue.pop(0)


def _fake_sherpa_module(
    vad_segments: list[tuple[int, int]],
    batch_lengths: list[list[int]],
    recognizer_calls: list[dict],
) -> SimpleNamespace:
    def from_sense_voice(**kwargs):
        recognizer_calls.append(kwargs)
        return _FakeRecognizer(batch_lengths)

    def vad_cfg():
        return SimpleNamespace(
            silero_vad=SimpleNamespace(
                model="",
                threshold=0.0,
                min_silence_duration=0.0,
                min_speech_duration=0.0,
                max_speech_duration=0.0,
                window_size=0,
            ),
            sample_rate=0,
        )

    return SimpleNamespace(
        OfflineRecognizer=SimpleNamespace(from_sense_voice=from_sense_voice),
        VadModelConfig=vad_cfg,
        VoiceActivityDetector=lambda cfg, buffer_size_in_seconds=60: _FakeVad(
            vad_segments
        ),
    )


def test_mlx_whisper_fingerprint_unchanged(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MEDIAGIST_SENSEVOICE_DIR", str(tmp_path / "missing"))
    cfg = Config()
    assert transcribe._stage_config_for_fingerprint(cfg, None) == {
        "provider": "auto",
        "model": cfg.transcribe.model,
        "language": "auto",
        "chunk_minutes": cfg.audio.chunk_minutes,
        "decode_options": transcribe.MLX_WHISPER_OPTIONS,
    }
    monkeypatch.setattr(transcribe, "MLX_WHISPER_OPTIONS", {})
    assert transcribe._stage_config_for_fingerprint(cfg, None) == {
        "provider": "auto",
        "model": cfg.transcribe.model,
        "language": "auto",
        "chunk_minutes": cfg.audio.chunk_minutes,
    }


def test_resolve_provider_auto_prefers_sensevoice_for_zh_when_ready(
    monkeypatch, tmp_path: Path
) -> None:
    model_root = _make_model_dir(tmp_path / "sv", nested=True)
    monkeypatch.setattr(asr_sensevoice, "has_sherpa_onnx", lambda: True)
    monkeypatch.setattr(transcribe, "_has_mlx_whisper", lambda: True)

    cfg = Config()
    cfg.sensevoice.model_dir = str(model_root)
    cfg.transcribe.language = "zh"
    assert transcribe._will_use_sensevoice(cfg) is True

    cfg_en = Config()
    cfg_en.sensevoice.model_dir = str(model_root)
    cfg_en.transcribe.language = "en"
    assert transcribe._will_use_sensevoice(cfg_en) is False

    # Falls back to SenseVoice if mlx-whisper is missing.
    monkeypatch.setattr(transcribe, "_has_mlx_whisper", lambda: False)
    assert transcribe._will_use_sensevoice(cfg_en) is True


def test_sensevoice_missing_files_raises_actionable_error(
    monkeypatch, tmp_path: Path
) -> None:
    cfg = Config()
    cfg.sensevoice.model_dir = str(tmp_path / "empty-sv")
    fake = SimpleNamespace()
    with pytest.raises(transcribe.TranscriptError) as exc_info:
        asr_sensevoice.SherpaSenseVoiceProvider(cfg, sherpa_module=fake)
    assert "mediagist models download sensevoice" in str(exc_info.value)


def test_sensevoice_length_sorted_batching_preserves_order_and_strips_tags(
    monkeypatch, tmp_path: Path
) -> None:
    model_root = _make_model_dir(tmp_path / "sv")
    cfg = Config()
    cfg.transcribe.provider = "sensevoice"
    cfg.sensevoice.model_dir = str(model_root)

    # Segments in chronological order with unsorted lengths: 3200, 800, 1600.
    vad_segments = [(1600, 3200), (8000, 800), (16000, 1600)]
    batch_lengths: list[list[int]] = []
    rec_calls: list[dict] = []
    fake = _fake_sherpa_module(vad_segments, batch_lengths, rec_calls)

    monkeypatch.setattr(
        asr_sensevoice,
        "_decode_pcm16k",
        lambda path: np.zeros(asr_sensevoice.VAD_WINDOW_SIZE * 4, dtype=np.float32),
    )

    provider = asr_sensevoice.SherpaSenseVoiceProvider(cfg, sherpa_module=fake)
    provider._batch_size = 2
    segments, detected_lang = provider.transcribe(tmp_path / "chunk.mp3", "zh")

    # Sorted by length ascending across batches of 2: [800, 1600], [3200]
    assert batch_lengths == [[800, 1600], [3200]]
    assert detected_lang == "zh"
    # Output restored to chronological order with tags stripped.
    assert [s["text"] for s in segments] == ["seg-3200", "seg-800", "seg-1600"]
    assert [s["start_ms"] for s in segments] == [100, 500, 1000]
    assert rec_calls[0]["use_itn"] is True
    assert rec_calls[0]["language"] == "zh"


def test_sensevoice_chunk_resume_and_vad_fingerprint_invalidation(
    synthetic_video: Path, tmp_path: Path
) -> None:
    from mediagist import project as project_mod

    proj = tmp_path / "proj"
    project_mod.process(synthetic_video, proj, Config())
    model_root = _make_model_dir(tmp_path / "sv")

    class _CountingSenseVoice:
        name = "sensevoice"
        model = "sensevoice-small-int8"

        def __init__(self, cfg: Config) -> None:
            self.cfg = cfg
            self.calls = 0

        def fingerprint_meta(self) -> dict:
            return {
                "resolved_provider": "sensevoice",
                "vad_threshold": self.cfg.sensevoice.vad_threshold,
                "vad_max_speech_sec": self.cfg.sensevoice.vad_max_speech_sec,
            }

        def transcribe(self, path: Path, language: str | None) -> tuple[list[dict], str | None]:
            self.calls += 1
            return [{"start_ms": 100, "end_ms": 900, "text": "测试句子。"}], "zh"

    cfg1 = Config()
    cfg1.transcribe.provider = "sensevoice"
    cfg1.sensevoice.model_dir = str(model_root)
    p1 = _CountingSenseVoice(cfg1)
    t1 = transcribe.transcribe_project(proj, cfg1, provider=p1)
    assert p1.calls > 0
    assert t1.provider == "sensevoice"
    assert reading.source_label(t1) == "语音识别稿（SenseVoice）"

    # Identical config reuses completed stage (0 transcribe calls).
    p2 = _CountingSenseVoice(cfg1)
    transcribe.transcribe_project(proj, cfg1, provider=p2)
    assert p2.calls == 0

    # Changing vad_threshold invalidates stage & chunk cache.
    cfg2 = Config()
    cfg2.transcribe.provider = "sensevoice"
    cfg2.sensevoice.model_dir = str(model_root)
    cfg2.sensevoice.vad_threshold = 0.25
    p3 = _CountingSenseVoice(cfg2)
    transcribe.transcribe_project(proj, cfg2, provider=p3)
    assert p3.calls > 0


def _build_tar_bz2(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tf:
        for name, data in entries.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_download_sensevoice_verifies_sha256_and_rejects_bad_or_traversal(
    tmp_path: Path,
) -> None:
    vad_bytes = b"vad-binary-content"
    model_bytes = b"model-int8-binary-content"
    tokens_bytes = b"token 0\n"
    expected = {
        "silero_vad.onnx": hashlib.sha256(vad_bytes).hexdigest(),
        "model.int8.onnx": hashlib.sha256(model_bytes).hexdigest(),
        "tokens.txt": hashlib.sha256(tokens_bytes).hexdigest(),
    }
    archive_bytes = _build_tar_bz2(
        {
            "pkg/model.int8.onnx": model_bytes,
            "pkg/tokens.txt": tokens_bytes,
        }
    )

    def opener(url: str):
        data = vad_bytes if url.endswith("silero_vad.onnx") else archive_bytes
        return io.BytesIO(data)

    dest = tmp_path / "dl"
    res1 = asr_sensevoice.download_sensevoice(
        dest, opener=opener, expected_hashes=expected
    )
    assert res1["downloaded"] is True
    assert (dest / "model.int8.onnx").read_bytes() == model_bytes

    # Second call skips download when checksums match.
    res2 = asr_sensevoice.download_sensevoice(
        dest, opener=lambda url: (_ for _ in ()).throw(AssertionError("should not fetch")),
        expected_hashes=expected,
    )
    assert res2["downloaded"] is False

    # Bad checksum raises TranscriptError.
    bad_expected = {**expected, "silero_vad.onnx": "0" * 64}
    with pytest.raises(transcribe.TranscriptError, match="SHA-256 mismatch"):
        asr_sensevoice.download_sensevoice(
            tmp_path / "bad", opener=opener, expected_hashes=bad_expected
        )

    # Tar path traversal is rejected.
    bad_archive = _build_tar_bz2({"../escape.txt": b"evil"})
    with pytest.raises(transcribe.TranscriptError, match="unsafe archive member"):
        asr_sensevoice.download_sensevoice(
            tmp_path / "trav",
            opener=lambda url: io.BytesIO(
                vad_bytes if url.endswith("silero_vad.onnx") else bad_archive
            ),
            expected_hashes=expected,
        )


def test_cli_models_status_and_transcribe_provider_flag(
    evidence_project: Path, monkeypatch, tmp_path: Path
) -> None:
    runner = CliRunner()
    model_root = _make_model_dir(tmp_path / "sv")
    res = runner.invoke(app, ["models", "status", "--model-dir", str(model_root)])
    assert res.exit_code == 0
    assert "SenseVoiceSmall" in res.stdout

    called: dict[str, object] = {}

    def fake_transcribe_project(project_dir: Path, cfg: Config, **kwargs) -> Transcript:
        called["provider"] = cfg.transcribe.provider
        called["model_dir"] = cfg.sensevoice.model_dir
        called["language"] = cfg.transcribe.language
        return Transcript(
            source_hash="abc",
            provider="sensevoice",
            model="sensevoice-small-int8",
            language="zh",
            segments=[TranscriptSegment(id="seg_00001", start_ms=0, end_ms=500, text="你好。")],
        )

    monkeypatch.setattr(transcribe, "transcribe_project", fake_transcribe_project)
    res2 = runner.invoke(
        app,
        [
            "transcribe",
            str(evidence_project),
            "--provider",
            "sensevoice",
            "--model-dir",
            str(model_root),
            "--language",
            "zh",
        ],
    )
    assert res2.exit_code == 0, res2.stdout
    assert called == {
        "provider": "sensevoice",
        "model_dir": str(model_root),
        "language": "zh",
    }
