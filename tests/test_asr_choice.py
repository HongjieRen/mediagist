"""Which ASR engine `auto` picks, and the faster-whisper wrapper (no models loaded)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mediagist import asr_course2md, audio, transcribe
from mediagist.config import Config


class FakeWhisper:
    name = "fake-whisper"
    model = "turbo"

    def __init__(self, language, backend, detected) -> None:
        self.language = language
        self.backend = backend
        self.detected = detected
        self.samples: list[Path] = []

    def detect_language(self, sample: Path):
        self.samples.append(sample)
        return self.detected

    def transcribe(self, path, language):
        return [], language


class Host:
    """Installed engines on a pretend machine."""

    def __init__(self, monkeypatch, *, whisper: str | None, c2m: bool, detected=None) -> None:
        self.whisper_calls: list[tuple] = []
        self.status_calls = 0
        self.cuts: list[tuple] = []
        self.detected = detected
        monkeypatch.setattr(transcribe, "whisper_backend", lambda: whisper)

        def fake_whisper(cfg, language, backend=None):
            chosen = backend or whisper
            if chosen is None:
                raise transcribe.TranscriptError("no local Whisper backend is installed")
            made = FakeWhisper(language, chosen, self.detected)
            self.whisper_calls.append((language, chosen))
            return made

        def fake_status(cfg):
            self.status_calls += 1
            return {"ready": c2m, "binary": None, "version": None, "error": None}

        def fake_cut(source, dest, start, seconds):
            self.cuts.append((source, start, seconds))
            return dest

        monkeypatch.setattr(transcribe, "_whisper", fake_whisper)
        monkeypatch.setattr(transcribe, "_course2md", lambda cfg: SimpleNamespace(name="c2m"))
        monkeypatch.setattr(asr_course2md, "status", fake_status)
        monkeypatch.setattr(audio, "cut_sample", fake_cut)


def _cfg(provider: str = "auto", language: str = "auto") -> Config:
    cfg = Config()
    cfg.transcribe.provider = provider
    cfg.transcribe.language = language
    return cfg


def test_sensevoice_is_removed_with_a_pointer(monkeypatch) -> None:
    Host(monkeypatch, whisper="mlx-whisper", c2m=True)
    with pytest.raises(transcribe.TranscriptError, match="SenseVoice was removed"):
        transcribe.choose_provider(_cfg("sensevoice"))


def test_chinese_prefers_whisper_over_course2md(monkeypatch) -> None:
    host = Host(monkeypatch, whisper="mlx-whisper", c2m=True)
    active, language = transcribe.choose_provider(_cfg(language="zh"))
    assert isinstance(active, FakeWhisper) and language == "zh"
    assert host.whisper_calls == [("zh", "mlx-whisper")]
    assert host.status_calls == 0


def test_explicit_course2md_uses_course2md(monkeypatch) -> None:
    Host(monkeypatch, whisper="mlx-whisper", c2m=True)
    active, language = transcribe.choose_provider(_cfg("course2md", "zh"))
    assert active.name == "c2m" and language == "zh"


def test_chinese_without_course2md_uses_whisper_with_zh_options(monkeypatch) -> None:
    host = Host(monkeypatch, whisper="faster-whisper", c2m=False)
    active, language = transcribe.choose_provider(_cfg(language="zh"))
    assert host.whisper_calls == [("zh", "faster-whisper")] and language == "zh"


def test_other_languages_use_whisper_without_probing_course2md(monkeypatch) -> None:
    host = Host(monkeypatch, whisper="mlx-whisper", c2m=True)
    active, language = transcribe.choose_provider(_cfg(language="en"))
    assert host.whisper_calls == [("en", "mlx-whisper")] and language == "en"
    assert host.status_calls == 0


def test_detected_chinese_uses_whisper_with_zh_options(monkeypatch, tmp_path: Path) -> None:
    host = Host(monkeypatch, whisper="mlx-whisper", c2m=True, detected="zh")
    messages: list[str] = []
    active, language = transcribe.choose_provider(
        _cfg(), tmp_path / "full.mp3", 600_000, progress=messages.append
    )
    assert isinstance(active, FakeWhisper) and active.language == "zh" and language == "zh"
    assert host.status_calls == 0
    assert host.cuts == [(tmp_path / "full.mp3", 60.0, 30.0)]  # past the intro
    assert "detecting the spoken language" in messages


def test_detected_chinese_without_course2md_switches_whisper_to_zh(monkeypatch, tmp_path) -> None:
    host = Host(monkeypatch, whisper="mlx-whisper", c2m=False, detected="zh")
    active, language = transcribe.choose_provider(_cfg(), tmp_path / "a.mp3", 40_000)
    assert host.cuts[0][1] == 0.0  # short clip: sample from the start
    assert host.whisper_calls == [(None, "mlx-whisper"), ("zh", "mlx-whisper")]
    assert language == "zh" and active.language == "zh"


def test_detected_english_keeps_the_detector_and_auto_language(monkeypatch, tmp_path) -> None:
    host = Host(monkeypatch, whisper="faster-whisper", c2m=True, detected="en")
    active, language = transcribe.choose_provider(_cfg(), tmp_path / "a.mp3", 600_000)
    assert isinstance(active, FakeWhisper) and active.language is None and language is None
    assert host.status_calls == 0


def test_detected_language_is_reused_for_the_same_audio(monkeypatch, tmp_path) -> None:
    host = Host(monkeypatch, whisper="mlx-whisper", c2m=True, detected="zh")
    audio_file = tmp_path / "a.wav"
    audio_file.write_bytes(b"audio")
    cache = tmp_path / "transcript" / "language-detection.json"
    first = transcribe.choose_provider(_cfg(), audio_file, 600_000, detection_cache=cache)
    assert isinstance(first[0], FakeWhisper) and first[0].language == "zh"
    assert first[1] == "zh" and len(host.cuts) == 1 and cache.is_file()
    assert host.whisper_calls == [(None, "mlx-whisper"), ("zh", "mlx-whisper")]
    again = transcribe.choose_provider(_cfg(), audio_file, 600_000, detection_cache=cache)
    assert isinstance(again[0], FakeWhisper) and again[0].language == "zh" and again[1] == "zh"
    assert len(host.cuts) == 1
    assert host.whisper_calls == [(None, "mlx-whisper"), ("zh", "mlx-whisper"), ("zh", "mlx-whisper")]
    audio_file.write_bytes(b"other audio")  # new audio: detect again
    transcribe.choose_provider(_cfg(), audio_file, 600_000, detection_cache=cache)
    assert len(host.cuts) == 2
    host.detected = "en"
    audio_file.write_bytes(b"english audio")
    active, language = transcribe.choose_provider(_cfg(), audio_file, 600_000, detection_cache=cache)
    assert isinstance(active, FakeWhisper) and language is None
    active, language = transcribe.choose_provider(_cfg(), audio_file, 600_000, detection_cache=cache)
    assert isinstance(active, FakeWhisper) and language is None and len(host.cuts) == 3


def test_only_course2md_installed_takes_everything(monkeypatch) -> None:
    Host(monkeypatch, whisper=None, c2m=True)
    assert transcribe.choose_provider(_cfg())[0].name == "c2m"
    assert transcribe.choose_provider(_cfg(language="en"))[0].name == "c2m"


def test_nothing_installed_names_the_extra(monkeypatch) -> None:
    Host(monkeypatch, whisper=None, c2m=False)
    with pytest.raises(transcribe.TranscriptError, match="no local Whisper backend"):
        transcribe.choose_provider(_cfg())


def test_explicit_whisper_uses_the_host_backend(monkeypatch) -> None:
    host = Host(monkeypatch, whisper="faster-whisper", c2m=True)
    transcribe.choose_provider(_cfg("whisper", "zh"))
    assert host.whisper_calls == [("zh", "faster-whisper")]


def test_faster_whisper_model_names() -> None:
    assert transcribe.faster_whisper_model_name(Config().transcribe.model) == "large-v3-turbo"
    assert transcribe.faster_whisper_model_name("mlx-community/whisper-small-mlx") == "small"
    assert transcribe.faster_whisper_model_name("/models/ct2-turbo") == "/models/ct2-turbo"


def test_faster_whisper_wrapper_passes_zh_options(monkeypatch) -> None:
    calls: list[dict] = []

    class WhisperModel:
        def __init__(self, model, **kwargs) -> None:
            calls.append({"model": model, **kwargs})

        def transcribe(self, audio, **kwargs):
            calls.append({"audio": audio, **kwargs})
            segments = iter([
                SimpleNamespace(start=0.25, end=1.5, text=" 你好 "),
                SimpleNamespace(start=2.0, end=2.5, text=" "),
            ])
            return segments, SimpleNamespace(language="zh")

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=WhisperModel))
    monkeypatch.setattr(transcribe, "_samples", lambda path: f"pcm:{path.name}")
    options = transcribe.default_mlx_whisper_options("zh")
    prov = transcribe.FasterWhisperProvider(Config().transcribe.model, options=options)
    assert calls == []  # the model loads on first use, not when the engine is chosen
    segments, language = prov.transcribe(Path("chunk.mp3"), "zh")
    assert calls[0]["model"] == "large-v3-turbo"
    assert segments == [{"start_ms": 250, "end_ms": 1500, "text": "你好"}] and language == "zh"
    assert calls[-1]["language"] == "zh" and calls[-1]["audio"] == "pcm:chunk.mp3"
    assert calls[-1]["hallucination_silence_threshold"] == 2.0
    assert calls[-1]["word_timestamps"] is True
    assert prov.fingerprint_meta() == {"backend": "faster-whisper", "decode_options": options}
    assert prov.detect_language(Path("sample.wav")) == "zh"
    with pytest.raises(transcribe.TranscriptError, match="word_timestamps=True"):
        transcribe.FasterWhisperProvider("m", options={"hallucination_silence_threshold": 2.0})


def test_faster_whisper_gets_ffmpeg_decoded_samples(tmp_path) -> None:
    # faster-whisper's PyAV decoder breaks on new PyAV; mediagist decodes with ffmpeg.
    import shutil
    import subprocess

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    wav = tmp_path / "tone.wav"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5",
         "-ar", "44100", str(wav)],
        check=True,
    )
    samples = transcribe._samples(wav)
    assert samples.dtype.name == "float32" and abs(len(samples) - 8000) <= 160
    assert 0.1 < float(abs(samples).max()) <= 1.0
    with pytest.raises(transcribe.TranscriptError, match="could not decode"):
        transcribe._samples(tmp_path / "missing.wav")
