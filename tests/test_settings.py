"""Workspace settings, the API key store, and asking before model downloads."""

from __future__ import annotations

import os
import stat
import threading
from pathlib import Path

import pytest

from mediagist import downloads, enrich, serve, settings
from mediagist.config import Config
from tests.test_serve import _call

# Bound at import, before the autouse fixture stubs it out for other tests.
REAL_WHISPER_CACHED = downloads.whisper_cached

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib  # type: ignore


def test_save_merges_into_the_explicit_file_and_keeps_a_backup(tmp_path: Path) -> None:
    path = tmp_path / "mediagist.toml"
    path.write_text('# my notes\nprofile = "talk"\n[audio]\nchunk_minutes = 5.0\n', encoding="utf-8")
    written = settings.save({
        "general": {"profile": "slides"},
        "transcribe": {"provider": "course2md", "language": "zh"},
        "downloads": {"hf_endpoint": "https://hf-mirror.com", "allow_model_downloads": True},
        "enrich": {"base_url": "https://api.kimi.com/coding/v1", "model": "Kimi \"Latest\" 名称"},
    }, path)
    assert written == path
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    assert data["profile"] == "slides" and data["audio"]["chunk_minutes"] == 5.0
    assert data["transcribe"] == {"provider": "course2md", "language": "zh"}
    assert data["enrich"]["model"] == 'Kimi "Latest" 名称'
    assert (tmp_path / "mediagist.toml.bak").read_text(encoding="utf-8").startswith("# my notes")
    cfg = Config.load(path)
    assert cfg.transcribe.provider == "course2md" and cfg.downloads.allow_model_downloads is True
    assert cfg.audio.chunk_minutes == 5.0


@pytest.mark.parametrize("changes, message", [
    ({"secrets": {"x": "y"}}, "unknown settings section"),
    ({"enrich": {"api_key": "sk"}}, "cannot be changed here"),
    ({"transcribe": {"provider": "sensevoice"}}, "must be one of"),
    ({"downloads": {"allow_model_downloads": "yes"}}, "true or false"),
    ({"enrich": {"model": "a\nb"}}, "single-line"),
    ({"downloads": {"hf_endpoint": "http://mirror"}}, "https://"),
])
def test_save_rejects_bad_changes(tmp_path: Path, changes, message) -> None:
    with pytest.raises(settings.SettingsError, match=message):
        settings.save(changes, tmp_path / "c.toml")
    assert not (tmp_path / "c.toml").exists()


def test_api_key_is_stored_alone_and_private(monkeypatch) -> None:
    assert settings.load_api_key() is None
    settings.save_api_key("  sk-secret  ")
    path = settings.secrets_path()
    assert settings.load_api_key() == "sk-secret"
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    cfg = Config()
    cfg.enrich.backend = "cloud"
    cfg.enrich.base_url = "https://example.invalid/v1"
    cfg.enrich.model = "m"
    monkeypatch.delenv(cfg.enrich.api_key_env, raising=False)
    assert enrich.resolve_provider(cfg).api_key == "sk-secret"
    report = settings.read(cfg)
    assert report["api_key"]["saved"] is True and "sk-secret" not in str(report)
    settings.save_api_key(None)
    assert not path.exists()
    with pytest.raises(enrich.EnrichmentError, match="settings page"):
        enrich.resolve_provider(cfg)


def test_download_source_never_overrides_hf_endpoint(monkeypatch) -> None:
    cfg = Config()
    cfg.downloads.hf_endpoint = "https://hf-mirror.com"
    monkeypatch.setenv("HF_ENDPOINT", "https://my.mirror")
    settings.apply_download_source(cfg)
    assert os.environ["HF_ENDPOINT"] == "https://my.mirror"
    monkeypatch.delenv("HF_ENDPOINT")
    settings.apply_download_source(cfg)
    assert os.environ["HF_ENDPOINT"] == "https://hf-mirror.com"
    assert downloads.hf_source() == "https://hf-mirror.com"
    # Applied by us, so it is not reported as the user's own variable...
    assert settings.read(cfg)["hf_endpoint_env"] is None
    # ...and switching back to Hugging Face removes it again.
    cfg.downloads.hf_endpoint = ""
    settings.apply_download_source(cfg)
    assert "HF_ENDPOINT" not in os.environ
    assert downloads.hf_source() == "https://huggingface.co"


def test_hf_cache_dir_follows_huggingface_hub(tmp_path: Path, monkeypatch) -> None:
    for name in ("HF_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert downloads.hf_cache_dir() == tmp_path / "xdg" / "huggingface" / "hub"
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert downloads.hf_cache_dir() == tmp_path / "hf" / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    assert downloads.hf_cache_dir() == tmp_path / "hub"


def test_whisper_download_needs_consent(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(downloads, "whisper_cached", REAL_WHISPER_CACHED)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    cfg = Config()
    model = cfg.transcribe.model
    with pytest.raises(downloads.ModelDownloadRequired) as caught:
        downloads.require_whisper(cfg, "mlx-whisper", model)
    assert caught.value.as_dict() == {
        "engine": "mlx-whisper", "model": model, "size": "about 1.6 GB",
        "source": "https://huggingface.co",
    }
    snapshot = tmp_path / "hub" / "models--mlx-community--whisper-large-v3-turbo" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    with pytest.raises(downloads.ModelDownloadRequired):  # an empty snapshot is not a model
        downloads.require_whisper(cfg, "mlx-whisper", model)
    (snapshot / "weights.npz").write_bytes(b"w")
    downloads.require_whisper(cfg, "mlx-whisper", model)
    cfg.downloads.allow_model_downloads = True
    downloads.require_whisper(cfg, "faster-whisper", "large-v3-turbo")  # allowed: no check
    assert REAL_WHISPER_CACHED("faster-whisper", str(tmp_path))  # a local model path
    (tmp_path / "turbo").mkdir()
    monkeypatch.chdir(tmp_path)
    assert not REAL_WHISPER_CACHED("faster-whisper", "turbo")  # bare name ignores cwd


@pytest.fixture()
def workspace(evidence_project: Path, tmp_path: Path):
    config_file = tmp_path / "workspace.toml"
    server = serve.Server(
        ("127.0.0.1", 0), serve.Handler, evidence_project.parent, Config(),
        config_file=config_file,
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}", config_file
    finally:
        server.shutdown()
        server.server_close()


def test_settings_api_saves_reloads_and_hides_the_key(workspace) -> None:
    server, base, config_file = workspace
    status, payload, _ = _call(base, "/api/settings", token=server.token)
    assert status == 200 and payload["values"]["general"]["profile"] == "slides"
    assert payload["cloud_presets"][0]["tested"] is True
    status, payload, _ = _call(base, "/api/settings", token=server.token, method="POST", body={
        "values": {"transcribe": {"provider": "whisper"}, "course2md": {"library_root": str(config_file.parent)}},
        "api_key": "sk-from-browser",
    })
    assert status == 200 and payload["values"]["transcribe"]["provider"] == "whisper"
    assert payload["api_key"]["saved"] is True and "sk-from-browser" not in str(payload)
    assert server.cfg.transcribe.provider == "whisper" and server.jobs.cfg is server.cfg
    assert server.course2md_root == config_file.parent.resolve()
    assert "sk-from-browser" not in config_file.read_text(encoding="utf-8")
    status, payload, _ = _call(base, "/api/settings", token=server.token, method="POST",
                               body={"values": {"enrich": {"backend": "openai"}}})
    assert status == 400 and "must be one of" in payload["error"]
    status, _, _ = _call(base, "/api/settings", method="POST", body={"values": {}})
    assert status in {401, 403}


def test_failed_download_job_can_be_retried_with_consent(workspace, monkeypatch) -> None:
    server, base, _ = workspace
    seen: list[bool] = []
    done = threading.Event()

    def fake_run(job):
        seen.append(job.get("allow_download") is True)
        if not job.get("allow_download"):
            raise downloads.ModelDownloadRequired("mlx-whisper", "mlx-community/whisper-large-v3-turbo", "https://huggingface.co")
        done.set()

    monkeypatch.setattr(server.jobs, "_run", fake_run)
    job = server.jobs.submit({"kind": "rebuild", "name": "p", "project": "p"})
    for _ in range(200):
        if job["status"] == "failed":
            break
        threading.Event().wait(0.02)
    assert job["error_code"] == "model_download_required"
    assert job["download"]["size"] == "about 1.6 GB"
    status, payload, _ = _call(base, "/api/jobs/retry", token=server.token, method="POST",
                               body={"id": job["id"], "allow_download": True})
    assert status == 200 and payload["job"]["retry_of"] == job["id"]
    assert "error_code" not in payload["job"] or payload["job"]["error_code"] is None
    assert done.wait(5) and seen == [False, True]
    status, payload, _ = _call(base, "/api/jobs/retry", token=server.token, method="POST",
                               body={"id": payload["job"]["id"]})
    assert status == 400  # a running/finished-ok job is not retried
