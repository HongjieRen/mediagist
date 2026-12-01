"""Clean-install check for a release (M5): macOS, Linux and Windows.

Installs mediagist into a new venv with an empty home, config folder and
model cache, then runs the user path and records each step:

    doctor -> run --subtitles -> re-run (resumes) -> run --asr none
    -> revisions replace -> export -> verify -> serve (/, /api/doctor)
    [-> OCR asks before its model download, when PaddleOCR is installed]
    [-> run with real ASR and OCR, only with --allow-downloads]

The first runs pass --no-ocr, so only the last one may download models.

Examples (from the repo root; needs Python 3.10+ and ffmpeg on PATH):

    python scripts/clean_install_check.py --wheel dist/mediagist-3.0.0rc1-py3-none-any.whl
    python scripts/clean_install_check.py --spec "mediagist[asr,ocr]" --pre --allow-downloads \\
        --video lecture.mp4

Without --video a 24 s synthetic three-slide video with English subtitles
is made with ffmpeg.  --allow-downloads means you agree to download the
speech and OCR models (about 1.6 GB for Whisper turbo) into the empty
cache; without it nothing is downloaded except the pip packages.

Writes <workdir>/summary.json and summary.md; exit code 1 if a step failed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

SRT = (
    "1\n00:00:00,500 --> 00:00:05,000\nToday we look at gradient descent.\n\n"
    "2\n00:00:08,500 --> 00:00:13,000\nThe step size controls how far we move.\n\n"
    "3\n00:00:16,500 --> 00:00:22,000\nFinally we check convergence.\n"
)


def _bin(venv: Path, name: str) -> Path:
    if os.name == "nt":
        return venv / "Scripts" / (name + ".exe")
    return venv / "bin" / name


class Runner:
    def __init__(self, workdir: Path, env: dict[str, str]) -> None:
        self.workdir = workdir
        self.env = env
        self.steps: list[dict] = []

    def step(self, name: str, cmd: list[str], *, expect: int = 0, contains: str | None = None,
             timeout: int = 3600) -> subprocess.CompletedProcess | None:
        start = time.time()
        try:
            proc = subprocess.run(
                cmd, cwd=self.workdir, env=self.env, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout, stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            self.steps.append({"step": name, "ok": False, "seconds": round(time.time() - start, 1),
                               "detail": str(exc)})
            return None
        output = proc.stdout + proc.stderr
        ok = proc.returncode == expect and (contains is None or contains in output)
        self.steps.append({
            "step": name, "ok": ok, "seconds": round(time.time() - start, 1),
            "exit": proc.returncode, "tail": output.strip().splitlines()[-6:],
        })
        print(f"{'ok  ' if ok else 'FAIL'} {name} ({self.steps[-1]['seconds']} s)", flush=True)
        return proc

    def record(self, name: str, ok: bool, detail: str) -> None:
        self.steps.append({"step": name, "ok": ok, "seconds": 0, "detail": detail})
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}", flush=True)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _check_serve(runner: Runner, mediagist: Path, root: Path) -> None:
    port = _free_port()
    proc = subprocess.Popen(
        [str(mediagist), "serve", "--root", str(root), "--port", str(port), "--no-open"],
        cwd=runner.workdir, env={**runner.env, "PYTHONUNBUFFERED": "1"},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
        errors="replace",
    )
    try:
        token = None
        deadline = time.time() + 60
        while time.time() < deadline and token is None and proc.stdout is not None:
            line = proc.stdout.readline()
            if not line:
                break
            if "token=" in line:
                token = line.strip().split("token=", 1)[1]
        if token is None:
            runner.record("serve", False, "no workspace URL printed within 60 s")
            return
        base = f"http://127.0.0.1:{port}"
        page = urllib.request.urlopen(f"{base}/?token={token}", timeout=30).read().decode("utf-8")
        request = urllib.request.Request(f"{base}/api/doctor", headers={"X-Mediagist-Token": token})
        doctor = json.loads(urllib.request.urlopen(request, timeout=60).read().decode("utf-8"))
        request = urllib.request.Request(f"{base}/api/projects", headers={"X-Mediagist-Token": token})
        projects = json.loads(urllib.request.urlopen(request, timeout=60).read().decode("utf-8"))
        names = sorted(str(item.get("name")) for item in projects.get("projects", []))
        ok = "mediagist" in page and doctor.get("ready") is True and bool(names)
        runner.record("serve", ok, f"page {len(page)} bytes; doctor ready={doctor.get('ready')}; projects {names}")
    except Exception as exc:  # report and continue
        runner.record("serve", False, f"{type(exc).__name__}: {exc}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wheel", type=Path, help="a built wheel (extras via --extras)")
    source.add_argument("--spec", help='a pip requirement, e.g. "mediagist[asr,ocr]"')
    parser.add_argument("--extras", default="", help='with --wheel, e.g. "asr,ocr"')
    parser.add_argument("--pre", action="store_true", help="allow pre-releases (rc) from PyPI")
    parser.add_argument("--video", type=Path, help="a short local lecture (default: synthetic)")
    parser.add_argument("--allow-downloads", action="store_true",
                        help="also run real ASR/OCR; agrees to download models into the empty cache")
    parser.add_argument("--workdir", type=Path, help="default: a new temporary folder")
    args = parser.parse_args(argv)

    workdir = (args.workdir or Path(tempfile.mkdtemp(prefix="mediagist-clean-"))).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    home = workdir / "home"
    home.mkdir(exist_ok=True)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("HF_", "MEDIAGIST_", "XDG_", "PYTHON"))}
    env.update({
        "HOME": str(home), "USERPROFILE": str(home), "APPDATA": str(home / "AppData"),
        "XDG_CONFIG_HOME": str(home / ".config"), "XDG_CACHE_HOME": str(home / ".cache"),
        "HF_HOME": str(home / "hf"), "PYTHONUTF8": "1", "COLUMNS": "200",
    })
    runner = Runner(workdir, env)
    print(f"workdir {workdir}", flush=True)

    venv = workdir / "venv"
    runner.step("create venv", [sys.executable, "-m", "venv", str(venv)])
    python = _bin(venv, "python")
    if args.wheel is not None:
        wheel = str(args.wheel.resolve())
        target = f"mediagist[{args.extras}] @ {Path(wheel).as_uri()}" if args.extras else wheel
    else:
        target = args.spec
    install = [str(python), "-m", "pip", "install", "--disable-pip-version-check", target]
    if args.pre:
        install.insert(4, "--pre")
    runner.step("pip install", install, timeout=7200)
    mediagist = _bin(venv, "mediagist")

    if args.video is not None:
        video = args.video.resolve()
    else:
        video = workdir / "lecture.mp4"
        runner.step("make synthetic video", [
            "ffmpeg", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=white:s=1280x720:d=8",
            "-f", "lavfi", "-i", "color=c=navy:s=1280x720:d=8",
            "-f", "lavfi", "-i", "color=c=darkgreen:s=1280x720:d=8",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=24",
            "-filter_complex", "[0][1][2]concat=n=3:v=1:a=0[v]", "-map", "[v]", "-map", "3:a",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video),
        ])
    subtitles = workdir / "lecture.srt"
    subtitles.write_text(SRT, encoding="utf-8")
    projects = workdir / "projects"
    subs_out, none_out, asr_out = projects / "subs", projects / "none", projects / "asr"

    m = str(mediagist)
    runner.step("doctor", [m, "doctor"])
    subs_run = [m, "run", str(video), "-o", str(subs_out), "--subtitles", str(subtitles), "--no-ocr"]
    runner.step("run --subtitles", subs_run)
    before = time.time()
    runner.step("re-run resumes", subs_run)
    if time.time() - before > 60:
        runner.record("re-run speed", False, "re-run took over 60 s; stages were not reused")
    runner.step("run --asr none", [m, "run", str(video), "-o", str(none_out), "--asr", "none", "--no-ocr"])
    if args.video is None:  # the synthetic subtitles contain this phrase
        runner.step("revisions replace", [m, "revisions", "replace", str(subs_out),
                                          "--find", "step size", "--replace", "learning rate"],
                    contains="notes and exports rebuilt")
    runner.step("export", [m, "export", str(subs_out)])
    runner.step("verify", [m, "verify", str(subs_out)], contains="verification passed")
    reading = subs_out / "knowledge" / "reading.html"
    runner.record("reading.html written", reading.is_file(), str(reading))
    has_paddle = subprocess.run([str(python), "-c", "import paddleocr"], env=env,
                                capture_output=True).returncode == 0
    if has_paddle:  # no --yes and no terminal: must refuse instead of downloading
        runner.step("OCR asks before downloading",
                    [m, "run", str(video), "-o", str(none_out), "--asr", "none", "--ocr"],
                    expect=1, contains="--yes")
    if args.allow_downloads:
        runner.step("run with ASR + OCR (downloads models)",
                    [m, "run", str(video), "-o", str(asr_out), "--ocr", "--yes"], timeout=7200)
        runner.step("verify ASR project", [m, "verify", str(asr_out)], contains="verification passed")
    _check_serve(runner, mediagist, projects)
    if not args.allow_downloads:
        cache = home / "hf"
        runner.record("no model downloads", not cache.exists() or not any(cache.rglob("*")),
                      f"{cache} is empty")
        paddle_cache = home / ".paddlex" / "official_models"
        runner.record("no OCR model downloads",
                      not paddle_cache.exists() or not any(paddle_cache.rglob("*")),
                      f"{paddle_cache} is empty")

    failed = [item["step"] for item in runner.steps if not item["ok"]]
    summary = {
        "platform": platform.platform(), "python": sys.version.split()[0],
        "install": target, "video": str(video), "allow_downloads": args.allow_downloads,
        "steps": runner.steps, "failed": failed,
    }
    (workdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# Clean install check · {summary['platform']} · Python {summary['python']}", "",
             f"Install: `{target}`", "", "| Step | Result | Seconds |", "|---|---|---|"]
    for item in runner.steps:
        lines.append(f"| {item['step']} | {'ok' if item['ok'] else 'FAIL'} | {item['seconds']} |")
    (workdir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{'all steps passed' if not failed else 'FAILED: ' + ', '.join(failed)} · {workdir / 'summary.md'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
