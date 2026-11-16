"""Chrome smoke test. Run with a Python that has Playwright and system Chrome.

    python3 tests/browser_workspace.py

The server uses .venv, synthetic media and a fake model. No network model calls.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SERVER = '''
import json, sys
from pathlib import Path
from mediagist import checkpoint, knowledge, manifest, project, serve
from mediagist.models import Transcript, TranscriptSegment
from tests.test_enrich import FakeProvider, _cfg
root, video, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
root.mkdir()
cfg = _cfg()
if mode == "demo":
    project.process(video, root / "demo", cfg)
    evidence = manifest.load(root / "demo")
    transcript = Transcript(source_hash=evidence.source.content_hash, provider="fixture", model="fixture", segments=[
        TranscriptSegment(id="s1",start_ms=0,end_ms=2800,text="第一段正确文字"),
        TranscriptSegment(id="s2",start_ms=3000,end_ms=5800,text="第二段文字")])
    checkpoint.atomic_write_json(root / "demo/transcript/transcript.json", transcript.model_dump(mode="json"))
    knowledge.build(root / "demo", provider=FakeProvider(quote="第一段正确文字"), cfg=cfg)
serve.resolve_provider = lambda cfg, **kwargs: FakeProvider(quote="第一段正确文字")
server = serve.Server(("127.0.0.1",0),serve.Handler,root,cfg)
print(json.dumps({"url":f"http://127.0.0.1:{server.server_port}/?token={server.token}"}),flush=True)
server.serve_forever()
'''


def launch(root: Path, video: Path, mode: str):
    proc = subprocess.Popen(
        [str(ROOT / ".venv/bin/python"), "-B", "-u", "-c", SERVER, str(root), str(video), mode],
        cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        stdout=subprocess.PIPE, text=True,
    )
    assert proc.stdout is not None
    return proc, json.loads(proc.stdout.readline())["url"]


def loaded(page):
    page.wait_for_function('state.knowledge && state.transcript && document.querySelectorAll("#reader .unit").length > 0')


def rebuild(page, button="#rebuild-btn"):
    with page.expect_response(lambda r: "/api/rebuild" in r.url and r.request.method == "POST") as response:
        page.click(button)
    job = response.value.json()["job"]
    assert response.value.request.post_data_json["enrich"] is True
    page.wait_for_function('id => state.jobs.some(j => j.id === id && ["done","failed"].includes(j.status))', arg=job["id"])
    assert page.evaluate('id => state.jobs.find(j => j.id === id).status', job["id"]) == "done"
    page.reload()
    loaded(page)


def main():
    temp_base = Path(tempfile.gettempdir()) / "opencode"
    temp_base.mkdir(exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix="mediagist-browser-", dir=temp_base))
    video = temp / "sample.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=320x240:r=25:d=6",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=6",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video),
    ], check=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, channel="chrome")
        server, url = launch(temp / "workspace", video, "demo")
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(url)
            loaded(page)
            assert page.input_value("#rebuild-mode") == "enriched"
            assert not page.is_checked("#do-enrich")
            assert "待核对" in page.inner_text("#reader")
            assert "细节A" in page.inner_text("#reader")
            page.fill("#search", "概念1A")
            assert page.locator("#reader .unit:visible").count() == 1
            page.fill("#search", "")
            rebuild(page)
            assert page.evaluate("state.knowledge.mode") == "enriched"

            page.locator('.edit-unit[data-field="title"]').first.click()
            page.fill("#modal-value", "人工修订标题")
            page.click("#modal-save")
            page.wait_for_selector('.tab.active[data-tab="jobs"]')
            rebuild(page, "#rebuild-inline")
            assert "人工修订标题" in page.inner_text("#reader")
            page.click('.tab[data-tab="jobs"]')
            page.locator(".del-rev").first.click()
            page.wait_for_function("state.detail.revisions.length === 0")
            rebuild(page)
            assert "人工修订标题" not in page.inner_text("#reader")

            page.click('.tab[data-tab="transcript"]')
            page.locator(".edit-seg").first.click()
            page.fill("#modal-value", "第一段人工纠正文字")
            page.fill("#modal-note", "纠正术语")
            page.click("#modal-save")
            page.wait_for_selector('.tab.active[data-tab="jobs"]')
            assert "内容已过期" in page.inner_text("#quality")
            rebuild(page)
            page.locator("#reader details").first.locator("summary").click()
            assert "第一段人工纠正文字" in page.inner_text("#reader")
            assert "原始识别：第一段正确文字" in page.inner_text("#reader")
            assert "纠正术语" in page.inner_text("#reader")
            page.on("dialog", lambda dialog: dialog.accept())
            with page.expect_response(lambda r: "/api/export" in r.url) as response:
                page.click("#export-btn")
            assert response.value.ok
            for path in response.value.json()["paths"].values():
                document = Path(path).read_text()
                assert "原始识别：第一段正确文字" in document and "纠正术语" in document
            page.set_viewport_size({"width": 375, "height": 812})
            assert page.evaluate("document.documentElement.scrollWidth") == 375
            page.locator("#reader .unit").first.scroll_into_view_if_needed()
            page.screenshot(path=str(temp / "reader-mobile.png"))
            assert not errors, errors
            page.close()
        finally:
            server.terminate()
            server.wait(timeout=5)

        server, url = launch(temp / "empty", video, "empty")
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.goto(url)
            page.wait_for_function('document.getElementById("projects").textContent.includes("还没有项目")')
            page.fill("#video", str(video))
            page.uncheck("#do-transcribe")
            page.click("#import-btn")
            page.wait_for_function('state.jobs.some(j => j.status === "done")')
            assert page.locator("#job-list .job").count() == 1
            assert "done" in page.inner_text("#jobs")
            page.screenshot(path=str(temp / "first-import.png"))
        finally:
            server.terminate()
            server.wait(timeout=5)
        browser.close()
    print(f"Browser acceptance passed. Screenshots: {temp}")


if __name__ == "__main__":
    main()
