"""Browser smoke test. Run with a Python that has Playwright.

    python3 tests/browser_workspace.py
    python3 tests/browser_workspace.py --browser firefox
    python3 tests/browser_workspace.py --browser webkit
    python3 tests/browser_workspace.py --browser chromium   # Playwright's bundled build (CI)

The server runs under the same Python as this script (or MEDIAGIST_SERVER_PY),
with synthetic media, a fake model and a fake OCR engine. No network model calls.
"""

from __future__ import annotations

import json
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SERVER = '''
import json, shutil, sys
from pathlib import Path
from mediagist import checkpoint, knowledge, manifest, project, serve
from mediagist import export as export_mod
from mediagist.fingerprint import file_hash
from mediagist.models import SlideInfo, SlideOccurrence, Transcript, TranscriptSegment
from tests.test_enrich import FakeProvider, _cfg, _request_blocks
root, video, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
root.mkdir()
cfg = _cfg(block_seconds=2, max_blocks_per_call=1)
cfg.ocr.max_slides = 1
OCR_TEXT = "硬件、软件、基础数据"
class BrowserProvider(FakeProvider):
    def complete(self, system, user):
        payload = json.loads(super().complete(system, user))
        for block in _request_blocks(user):
            for slide in block["slides"]:
                if slide["text"] == OCR_TEXT:
                    payload["units"].append({
                        "type":"claim", "title":"画面独有重点", "summary":OCR_TEXT,
                        "block_ids":[block["block_id"]], "quote_kind":"slide",
                        "quote_ref_id":slide["slide_id"], "quote":OCR_TEXT,
                        "uncertainty":None,
                    })
        return json.dumps(payload, ensure_ascii=False)
if mode == "demo":
    project.process(video, root / "demo", cfg)
    evidence = manifest.load(root / "demo")
    transcript = Transcript(source_hash=evidence.source.content_hash, provider="fixture", model="fixture", segments=[
        TranscriptSegment(id="s1",start_ms=0,end_ms=2800,text="第一段正确文字"),
        TranscriptSegment(id="s2",start_ms=3000,end_ms=5800,text="第二段文字")])
    checkpoint.atomic_write_json(root / "demo/transcript/transcript.json", transcript.model_dump(mode="json"))
    slide = evidence.slides[0]
    relative = f"ocr/{slide.slide_id}.json"
    checkpoint.atomic_write_json(root / "demo" / relative, {
        "source_hash":evidence.source.content_hash, "slide_id":slide.slide_id,
        "file":slide.file, "image_hash":file_hash(root / "demo" / slide.file),
        "text":OCR_TEXT,
    })
    checkpoint.atomic_write_json(root / "demo/ocr/index.json", {
        "source_hash":evidence.source.content_hash, "slides":{slide.slide_id:relative},
    })
    knowledge.build(root / "demo", provider=BrowserProvider(quote="第一段正确文字", uncertain=True), cfg=cfg)
    shutil.copytree(root / "demo", root / "second")
    transcript.segments[0].text = "第二个工程的专属原文"
    checkpoint.atomic_write_json(root / "second/transcript/transcript.json", transcript.model_dump(mode="json"))
if mode == "reading":
    project.process(video, root / "reading", cfg, skip_slides=True)
    evidence = manifest.load(root / "reading")
    from PIL import Image
    (root / "reading/slides").mkdir(exist_ok=True)
    Image.new("RGB", (320, 240), (30, 60, 90)).save(root / "reading/slides/slide_0001.jpg")
    evidence.slides.append(SlideInfo(
        slide_id="slide_0001", file="slides/slide_0001.jpg", ts_ms=350000,
        occurrences=[SlideOccurrence(ts_ms=350000, thumbnail="slides/slide_0001.jpg")],
    ))
    checkpoint.atomic_write_json(root / "reading/manifest.json", evidence.model_dump(mode="json"))
    times = [(t, t + 1000) for t in range(0, 358000, 2000)]
    times.append((358000, 370000))
    times += [(t, t + 1000) for t in range(372000, 401000, 2000)]
    transcript = Transcript(
        source_hash=evidence.source.content_hash, provider="fixture", model="fixture",
        segments=[
            TranscriptSegment(id=f"seg_{index:05d}", start_ms=start, end_ms=end, text=f"第{index}句")
            for index, (start, end) in enumerate(times, start=1)
        ],
    )
    checkpoint.atomic_write_json(root / "reading/transcript/transcript.json", transcript.model_dump(mode="json"))
    export_mod.export_reading(root / "reading")
if mode == "empty":
    note = root.parent / "c2m-library" / "lecture-note"
    note.mkdir(parents=True)
    (note / "manifest.json").write_text(json.dumps({"schema": 2, "task_id": "task-1"}), encoding="utf-8")
    (note / "meta.json").write_text(json.dumps({"title": "示例课程笔记", "duration": 65.5}), encoding="utf-8")
    (note / "timeline.jsonl").write_text(
        json.dumps({"type": "speech", "start": 0.0, "end": 2.0, "text": "第一句"}, ensure_ascii=False) + "\\n",
        encoding="utf-8",
    )
    cfg.course2md.library_root = str(note.parent)
serve.resolve_provider = lambda cfg, **kwargs: BrowserProvider(quote="第一段正确文字", uncertain=True)
class BrowserOcr:  # no real OCR engine: the test runs the same on every OS
    name = "fake-ocr"
    def read(self, path):
        return [{"text": OCR_TEXT, "score": 0.99, "box": [[1, 1], [10, 1], [10, 10], [1, 10]]}]
    def close(self):
        pass
from mediagist import ocr as ocr_mod
ocr_mod.resolve_provider = lambda cfg: BrowserOcr()
server = serve.Server(("127.0.0.1",0),serve.Handler,root,cfg,config_file=root.parent / f"{mode}-settings.toml")
print(json.dumps({"url":f"http://127.0.0.1:{server.server_port}/?token={server.token}"}),flush=True)
server.serve_forever()
'''


def server_python() -> str:
    """The app's Python; MEDIAGIST_SERVER_PY when Playwright lives in another one."""
    value = os.environ.get("MEDIAGIST_SERVER_PY")
    if not value:
        return sys.executable
    path = Path(value)
    return str(path if path.is_absolute() else ROOT / path)


def launch(root: Path, video: Path, mode: str):
    proc = subprocess.Popen(
        [server_python(), "-B", "-u", "-c", SERVER, str(root), str(video), mode],
        cwd=ROOT,
        env={
            **os.environ, "PYTHONDONTWRITEBYTECODE": "1",
            # Works without an editable install: the checkout's src/ comes first.
            "PYTHONPATH": os.pathsep.join(
                [str(ROOT / "src"), str(ROOT), *filter(None, [os.environ.get("PYTHONPATH")])]
            ),
            # A saved API key must land in the test's temp dir, never the user's.
            "XDG_CONFIG_HOME": str(root.parent / "user-config"),
            "APPDATA": str(root.parent / "user-config"),
        },
        stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
    )
    assert proc.stdout is not None
    return proc, json.loads(proc.stdout.readline())["url"]


def loaded(page):
    page.wait_for_function('state.knowledge && state.transcript && document.querySelectorAll("#reader .unit").length > 0')
    page.wait_for_function('document.getElementById("player").readyState >= 1')


def rebuild(page, button="#rebuild-btn", *, enrich=True):
    with page.expect_response(lambda r: "/api/rebuild" in r.url and r.request.method == "POST") as response:
        page.click(button)
    job = response.value.json()["job"]
    assert response.value.request.post_data_json["enrich"] is enrich
    page.wait_for_function('id => state.jobs.some(j => j.id === id && ["done","failed"].includes(j.status))', arg=job["id"])
    assert page.evaluate('id => state.jobs.find(j => j.id === id).status', job["id"]) == "done"
    # The job finishes before pollJobs finishes fetching/rendering its result.
    # Reloading mid-refresh aborts those fetches in WebKit.
    page.wait_for_selector('.tab.active[data-tab="reader"]')
    page.reload()
    loaded(page)


def main(browser_name="chrome"):
    temp_base = Path(tempfile.gettempdir()) / "opencode"
    temp_base.mkdir(exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix="mediagist-browser-", dir=temp_base))
    video = temp / "sample.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=320x240:r=25:d=6",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=6",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video),
    ], check=True)
    long_video = temp / "long.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=320x240:r=5:d=420",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=420",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(long_video),
    ], check=True)
    with sync_playwright() as p:
        engine = p.chromium if browser_name in {"chrome", "chromium"} else getattr(p, browser_name)
        options = {"channel": "chrome"} if browser_name == "chrome" else {}
        browser = engine.launch(headless=True, **options)
        server, url = launch(temp / "workspace", video, "demo")
        try:
            page = browser.new_page(locale="zh-CN", viewport={"width": 1280, "height": 900})
            errors = []
            page.on("pageerror", lambda error: errors.append({"message": str(error), "stack": error.stack}))
            page.on("console", lambda message: errors.append({
                "console": message.text, "url": message.location.get("url", "").split("?")[0],
            }) if message.type == "error" else None)
            page.goto(url)
            loaded(page)
            # A slow project must not pair the previous transcript with its title.
            held = []
            route_pattern = "**/api/transcript?name=second"
            page.route(route_pattern, lambda route: held.append(route))
            page.click('.tab[data-tab="transcript"]')
            with page.expect_event("request", predicate=lambda req: req.url.endswith("/api/transcript?name=second")):
                page.locator('.project[data-name="second"]').click()
            expect(page.locator("#title")).to_have_text("demo")
            expect(page.locator("#transcript")).to_contain_text("第一段正确文字")
            assert held
            held.pop().continue_()
            page.unroute(route_pattern)
            expect(page.locator("#title")).to_have_text("second")
            page.click('.tab[data-tab="transcript"]')
            expect(page.locator("#transcript")).to_contain_text("第二个工程的专属原文")
            page.locator('.project[data-name="demo"]').click()
            expect(page.locator("#title")).to_have_text("demo")
            loaded(page)
            page.locator('#reader .seek[data-ms="3000"]').first.click()
            page.wait_for_function('document.getElementById("player").currentTime >= 3 && document.getElementById("player").currentTime < 5')
            page.locator('#player').evaluate('(video) => video.pause()')
            assert page.input_value("#rebuild-mode") == "enriched"
            assert not page.is_checked("#do-enrich")
            assert "待核对" in page.inner_text("#reader")
            assert "细节A" in page.inner_text("#reader")
            expect(page.locator("#reader .quote").filter(has_text="硬件、软件、基础数据").first).to_be_visible()
            assert "摘要B" not in page.evaluate("state.knowledge.overview.takeaways")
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

            page.locator('.edit-unit[data-field="summary"]').first.click()
            page.fill("#modal-value", "人工确认后的正确摘要")
            page.click("#modal-save")
            page.wait_for_selector('.tab.active[data-tab="jobs"]')
            rebuild(page, "#rebuild-inline")
            expect(page.locator("#reader .chapter").first).to_contain_text("人工确认后的正确摘要")
            page.click('.tab[data-tab="jobs"]')
            page.locator(".del-rev").first.click()
            page.wait_for_function("state.detail.revisions.length === 0")
            rebuild(page)
            assert "人工确认后的正确摘要" not in page.evaluate("state.knowledge.overview.takeaways")

            page.click('.tab[data-tab="transcript"]')
            page.locator(".edit-seg").first.click()
            page.fill("#modal-value", "第一段人工纠正文字")
            page.fill("#modal-note", "纠正术语")
            page.click("#modal-save")
            page.wait_for_selector('.tab.active[data-tab="jobs"]')
            assert "语义整理版已过期" in page.inner_text("#quality")  # enriched: no automatic model call
            rebuild(page)
            evidence = page.locator("#reader details").first
            if evidence.get_attribute("open") is None:
                evidence.locator("summary").click()
            expect(evidence).to_contain_text("第一段人工纠正文字")
            expect(evidence).to_contain_text("原文：第一段正确文字")
            expect(evidence).to_contain_text("纠正术语")
            page.on("dialog", lambda dialog: dialog.accept())
            with page.expect_response(lambda r: "/api/export" in r.url) as response:
                page.click("#export-btn")
            assert response.value.ok
            paths = response.value.json()["paths"]
            for name in ("markdown", "html"):
                document = Path(paths[name]).read_text(encoding="utf-8")
                assert "原文：第一段正确文字" in document and "纠正术语" in document
                assert "【逐字引文】" in document and "硬件、软件、基础数据" in document
            for name in ("reading_markdown", "reading_html"):
                document = Path(paths[name]).read_text(encoding="utf-8")
                assert "第一段人工纠正文字" in document and "纠正术语" in document
                assert "第一段正确文字" in document
            page.set_viewport_size({"width": 375, "height": 812})
            assert page.evaluate("document.documentElement.scrollWidth") == 375
            page.locator("#reader .unit").first.scroll_into_view_if_needed()
            page.screenshot(path=str(temp / "reader-mobile.png"))

            # 证据整理版：画面 → OCR → 折叠 ASR；离线导出同一契约。
            page.set_viewport_size({"width": 1280, "height": 900})
            page.select_option("#rebuild-mode", "skeleton")
            rebuild(page, enrich=False)
            assert page.evaluate("state.knowledge.mode") == "skeleton"
            card = page.locator("#reader .unit", has_text="硬件、软件、基础数据").first
            expect(card).to_be_visible()
            assert card.evaluate("""(c) => {
              const figure = c.querySelector('figure');
              const ocr = [...c.querySelectorAll('.muted')].find((p) => p.textContent.includes('画面文字（OCR）'));
              const details = c.querySelector('details');
              if (!figure || !ocr || !details) return false;
              const following = (a, b) => Boolean(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);
              return following(figure, ocr) && following(ocr, details) && details.open === false;
            }""")
            assert card.evaluate("""(c) => {
              const details = c.querySelector('details');
              const outside = c.textContent.split(details.textContent).join('');
              return !outside.includes('第一段人工纠正文字') && !outside.includes('第一段正确文字');
            }""")
            page.fill("#search", "第一段人工纠正文字")
            expect(card).to_be_visible()
            assert card.evaluate("(c) => c.querySelector('details').open === false")
            page.fill("#search", "")
            card.locator("summary").click()
            expect(card).to_contain_text("第一段人工纠正文字")
            expect(card).to_contain_text("原文：第一段正确文字")
            expect(card).to_contain_text("纠正术语")
            seek = card.locator(".seek")
            target_ms = int(seek.get_attribute("data-ms"))
            seek.click()
            page.wait_for_function("(ms) => Math.abs(document.getElementById('player').currentTime - ms / 1000) < 1", arg=target_ms)
            page.locator("#player").evaluate("(video) => video.pause()")
            page.set_viewport_size({"width": 375, "height": 812})
            assert page.evaluate("document.documentElement.scrollWidth") == 375
            page.screenshot(path=str(temp / "reader-skeleton-mobile.png"))

            with page.expect_response(lambda r: "/api/export" in r.url) as response:
                page.click("#export-btn")
            assert response.value.ok
            export_paths = response.value.json()["paths"]
            expect(page.locator("#export-panel")).to_be_visible()
            assert "reading.md" in page.locator("#export-panel").inner_text()
            assert "reading.html" in page.locator("#export-panel").inner_text()
            page.click("#close-export-panel")
            expect(page.locator("#export-panel")).to_be_hidden()
            html_path = export_paths["html"]
            doc = browser.new_page(locale="zh-CN", viewport={"width": 1280, "height": 900})
            doc.goto(Path(html_path).as_uri())
            doc.wait_for_function('document.getElementById("player").readyState >= 1')
            unit = doc.locator(".unit", has_text="硬件、软件、基础数据").first
            image = unit.locator("figure img").first
            image.scroll_into_view_if_needed()
            doc.wait_for_function("(el) => el.naturalWidth > 0", arg=image.element_handle())
            assert unit.evaluate("""(c) => {
              const ocr = [...c.querySelectorAll('.meta')].find((p) => p.textContent.includes('画面文字（OCR）'));
              const details = c.querySelector('details');
              if (!ocr || !details || details.open) return false;
              return Boolean(ocr.compareDocumentPosition(details) & Node.DOCUMENT_POSITION_FOLLOWING);
            }""")
            expect(unit).to_be_visible()
            doc.fill("#search", "第一段人工纠正文字")
            expect(unit).to_be_visible()
            assert unit.evaluate("(c) => !c.querySelector('details').open")
            doc.fill("#search", "")
            unit.locator("summary").click()
            expect(unit).to_contain_text("第一段人工纠正文字")
            expect(unit).to_contain_text("原文：第一段正确文字")
            expect(unit).to_contain_text("纠正术语")
            seek = unit.locator(".seek")
            target_ms = int(seek.get_attribute("data-ms"))
            seek.click()
            doc.wait_for_function("(ms) => Math.abs(document.getElementById('player').currentTime - ms / 1000) < 1", arg=target_ms)
            doc.locator("#player").evaluate("(video) => video.pause()")
            doc.close()

            assert not errors, errors
            page.close()

            # English interface: follows the browser language, content stays as recorded.
            page = browser.new_page(locale="en-US", viewport={"width": 1280, "height": 900})
            page.on("pageerror", lambda error: errors.append({"message": str(error), "stack": error.stack}))
            page.on("console", lambda message: errors.append({
                "console": message.text, "url": message.location.get("url", "").split("?")[0],
            }) if message.type == "error" else None)
            page.goto(url)
            loaded(page)
            assert page.evaluate("document.documentElement.lang") == "en"
            assert page.inner_text("#settings-btn") == "Settings"
            assert page.inner_text("#lang-btn") == "中文"
            expect(page.locator('.tab[data-tab="reading-view"]')).to_have_text("Reading view")
            assert page.get_attribute("#search", "placeholder").startswith("Search this material")
            expect(page.locator("#reader")).to_contain_text("Edit title")
            expect(page.locator("#reader")).to_contain_text("第一段正确文字")  # content is not translated
            assert page.evaluate("trSource('语音识别稿（course2md qwen3-1.7b）')") == "Speech recognition (course2md qwen3-1.7b)"
            assert page.evaluate("trSource('本地字幕')") == "Local subtitles"
            assert page.evaluate(
                "doctorText({label: 'OCR', detail: 'none', hint: '', label_zh: '画面文字', detail_zh: '无', hint_zh: ''}).label"
            ) == "OCR"
            page.screenshot(path=str(temp / "english.png"))
            page.click('.tab[data-tab="jobs"]')
            expect(page.locator("#jobs")).to_contain_text("Saved revisions")
            page.click("#lang-btn")  # back to Chinese, remembered across reloads
            loaded(page)
            assert page.inner_text("#settings-btn") == "设置"
            page.reload()
            loaded(page)
            assert page.evaluate("document.documentElement.lang") == "zh-CN"
            assert not errors, errors
            page.close()
        except Exception:
            page.screenshot(path=str(temp / f"failure-{browser_name}.png"))
            (temp / f"failure-{browser_name}.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Failure evidence: {temp}")
            raise
        finally:
            server.terminate()
            server.wait(timeout=5)

        # 多节阅读项目：工作台阅读版与离线 HTML 的节目录、锚点与 seek 契约。
        server, url = launch(temp / "reading-ws", long_video, "reading")
        reading_html = temp / "reading-ws" / "reading" / "knowledge" / "reading.html"
        try:
            page = browser.new_page(locale="zh-CN", viewport={"width": 1280, "height": 900})
            errors = []
            page.on("pageerror", lambda error: errors.append({"message": str(error), "stack": error.stack}))
            page.on("console", lambda message: errors.append({
                "console": message.text, "url": message.location.get("url", "").split("?")[0],
            }) if message.type == "error" else None)
            page.goto(url)
            page.wait_for_function("state.current === 'reading' && state.reading && state.reading.reading")
            page.wait_for_function('document.getElementById("player").readyState >= 1')
            page.click('.tab[data-tab="reading-view"]')
            page.wait_for_function('document.querySelectorAll("#reading-view .reading-section").length === 3')
            toc = page.locator("#reading-view details.toc")
            assert toc.evaluate("(d) => d.open") is False
            assert "节目录（3 节）" in toc.inner_text()
            toc.locator("summary").click()
            links = toc.locator("a")
            assert links.count() == 3
            assert links.nth(1).get_attribute("href") == "#reading-section-2"
            assert "00:05:50" in links.nth(1).inner_text()
            links.nth(1).click()
            page.wait_for_function("window.scrollY > 0")
            assert page.evaluate('document.getElementById("player").currentTime') < 1
            assert page.evaluate("""() => {
              const section = document.getElementById('reading-section-2');
              const wrap = document.querySelector('.video-wrap');
              return section.getBoundingClientRect().top >= wrap.getBoundingClientRect().bottom - 1;
            }""")
            page.locator('#reading-section-2 .seek[data-ms="350000"]').first.click()
            page.wait_for_function('Math.abs(document.getElementById("player").currentTime - 350) < 1')
            page.locator('#player').evaluate('(video) => video.pause()')
            fold = page.locator('#reading-section-2 details').first
            fold.locator('summary').click()
            fold.locator('.seek[data-ms="350000"]').click()
            page.wait_for_function('Math.abs(document.getElementById("player").currentTime - 350) < 1')
            page.locator('#player').evaluate('(video) => video.pause()')
            page.locator('#reading-section-3 .seek[data-ms="358000"]').click()
            page.wait_for_function('Math.abs(document.getElementById("player").currentTime - 358) < 1')
            page.locator('#player').evaluate('(video) => video.pause()')
            expect(page.locator('#reading-hd-all')).to_be_visible()
            expect(page.locator('#hd-ocr-scope')).to_be_visible()
            expect(page.locator('#reading-view .section-hd-btn').first).to_be_visible()
            page.locator('.rate-btn[data-rate="1.5"]').click()
            assert page.evaluate('document.getElementById("player").playbackRate') == 1.5
            page.fill('#search', '00:05:50')
            expect(page.locator('#search-meta')).to_contain_text('命中')
            page.fill('#search', '')
            # Inline transcript revision inside reading-view stays on reading-view.
            page.locator('#reading-view .edit-reading-seg').first.click()
            expect(page.locator('#modal')).to_be_visible()
            page.fill('#modal-value', '阅读版内联修订文本')
            page.click('#modal-save')
            page.wait_for_function('document.querySelector(".tab.active")?.dataset?.tab === "reading-view"')
            expect(page.locator('#reading-view')).to_contain_text('阅读版内联修订文本')
            page.locator('#reading-section-2 details').first.locator('summary').click()
            first_hd_btn = page.locator('#reading-view .hd-ocr-btn').first
            expect(first_hd_btn).to_be_visible()
            with page.expect_response(lambda r: "/api/ocr/frame" in r.url and r.request.method == "POST") as hd_resp:
                first_hd_btn.click()
            assert hd_resp.value.ok
            page.wait_for_function('document.querySelector("#reading-view figcaption .badge") !== null')
            expect(page.locator('#reading-view .hd-ocr-btn').first).to_contain_text("重新高清 OCR")
            page.set_viewport_size({"width": 375, "height": 812})
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            assert not errors, errors
            page.close()

            doc = browser.new_page(locale="zh-CN", viewport={"width": 1280, "height": 900})
            doc_errors = []
            doc.on("pageerror", lambda error: doc_errors.append({"message": str(error), "stack": error.stack}))
            doc.goto(reading_html.as_uri())
            doc.wait_for_function('document.getElementById("player").readyState >= 1')
            toc = doc.locator("details.toc")
            assert toc.evaluate("(d) => d.open") is False
            assert "节目录（3 节）" in toc.inner_text()
            toc.locator("summary").click()
            assert toc.locator("a").count() == 3
            toc.locator("a").nth(2).click()
            doc.wait_for_function("window.scrollY > 0")
            assert doc.evaluate('document.getElementById("player").currentTime') < 1
            assert doc.evaluate("""() => {
              const section = document.getElementById('reading-section-3');
              const wrap = document.querySelector('.video-wrap');
              return section.getBoundingClientRect().top >= wrap.getBoundingClientRect().bottom - 1;
            }""")
            doc.locator('#reading-section-3 .seek[data-ms="354000"]').first.click()
            doc.wait_for_function('Math.abs(document.getElementById("player").currentTime - 354) < 1')
            doc.locator('#player').evaluate('(video) => video.pause()')
            fold = doc.locator('#reading-section-2 details.fold')
            fold.locator('summary').click()
            fold.locator('.seek[data-ms="350000"]').click()
            doc.wait_for_function('Math.abs(document.getElementById("player").currentTime - 350) < 1')
            doc.locator('#player').evaluate('(video) => video.pause()')
            doc.locator('#reading-section-3 .seek[data-ms="358000"]').first.click()
            doc.wait_for_function('Math.abs(document.getElementById("player").currentTime - 358) < 1')
            doc.locator('#player').evaluate('(video) => video.pause()')
            doc.locator('.rate-btn[data-rate="1.25"]').click()
            assert doc.evaluate('document.getElementById("player").playbackRate') == 1.25
            doc.fill('#reading-search', '00:05:50')
            expect(doc.locator('#reading-search-count')).to_contain_text('命中')
            doc.fill('#reading-search', '')
            assert not doc_errors, doc_errors
            doc.close()

            # The offline page follows the browser language too; content stays as recorded.
            doc = browser.new_page(locale="en-US", viewport={"width": 1280, "height": 900})
            doc.on("pageerror", lambda error: doc_errors.append(str(error)))
            doc.goto(reading_html.as_uri())
            expect(doc.locator('#reading-section-3 .chapter-head .seek')).to_have_text("Jump to section")
            expect(doc.locator(".hint")).to_contain_text("Offline reading view")
            assert doc.get_attribute("#reading-search", "placeholder").startswith("Search the transcript")
            doc.fill('#reading-search', '00:05:50')
            expect(doc.locator('#reading-search-count')).to_contain_text("sections match")
            doc.click("#lang-btn")
            expect(doc.locator('#reading-section-3 .chapter-head .seek')).to_have_text("跳到本节")
            assert doc.evaluate('document.getElementById("player").playbackRate') == 1
            assert not doc_errors, doc_errors
            doc.close()
        except Exception:
            (temp / f"failure-reading-{browser_name}.json").write_text(
                json.dumps(errors, ensure_ascii=False, indent=2)
            , encoding="utf-8")
            print(f"Failure evidence: {temp}")
            raise
        finally:
            server.terminate()
            server.wait(timeout=5)

        server, url = launch(temp / "empty", video, "empty")
        try:
            page = browser.new_page(locale="zh-CN", viewport={"width": 1280, "height": 900})
            page.goto(url)
            page.wait_for_function('document.getElementById("projects").textContent.includes("还没有项目")')
            assert page.input_value("#profile") == "slides"
            page.fill("#video", str(video))
            page.select_option("#profile", "")
            page.select_option("#text-source", "subtitle")
            page.wait_for_function('!document.getElementById("sub-opts").classList.contains("hidden")')
            page.click("#mode-c2m-tab")
            page.wait_for_function('!document.getElementById("import-c2m-panel").classList.contains("hidden")')
            # The configured course2md library must list its note with a formatted duration.
            page.wait_for_function('document.querySelectorAll("#c2m-select option").length === 2')
            assert "示例课程笔记 (1段 · 00:01:05)" in page.inner_text("#c2m-select")
            page.select_option("#c2m-select", index=1)
            assert page.input_value("#c2m-note-dir").endswith("lecture-note")
            page.click("#mode-video-tab")
            page.select_option("#text-source", "none")
            assert not page.is_checked("#do-ocr")
            with page.expect_response(lambda r: "/api/import" in r.url and r.request.method == "POST") as response:
                page.click("#import-btn")
            assert response.value.request.post_data_json["profile"] is None
            first_job = response.value.json()["job"]
            assert first_job["name"] == "sample"
            page.wait_for_function('id => state.jobs.some(j => j.id === id && j.status === "done")', arg=first_job["id"])
            assert page.locator("#job-list .job").count() == 1
            assert "done" in page.inner_text("#jobs")
            page.locator('.project[data-name="sample"]').click()
            page.wait_for_function('name => state.current === name && state.manifest && state.manifest.config.ocr.max_slides === 1', arg="sample")
            assert page.evaluate("state.manifest.config.ocr.max_slides") == 1
            assert page.evaluate("state.knowledge.mode") == "skeleton"
            page.screenshot(path=str(temp / "first-import.png"))

            # 显式选 talk：预设把配置文件上限 1 改为 120。
            page.fill("#video", str(video))
            page.select_option("#profile", "talk")
            with page.expect_response(lambda r: "/api/import" in r.url and r.request.method == "POST") as response:
                page.click("#import-btn")
            assert response.value.request.post_data_json["profile"] == "talk"
            second_job = response.value.json()["job"]
            assert second_job["name"] == "sample_2"
            page.wait_for_function('id => state.jobs.some(j => j.id === id && j.status === "done")', arg=second_job["id"])
            page.locator('.project[data-name="sample_2"]').click()
            page.wait_for_function('name => state.current === name && state.manifest && state.manifest.config.ocr.max_slides === 120', arg="sample_2")
            assert page.evaluate("state.manifest.config.ocr.max_slides") == 120

            # Settings page: saved to the server's own config file, key never echoed back.
            page.click("#settings-btn")
            page.wait_for_function('document.getElementById("settings-modal").classList.contains("open")')
            assert page.input_value("#set-profile") == "slides"
            page.select_option("#set-hf-endpoint", "https://hf-mirror.com")
            page.select_option("#set-enrich-preset", "kimi")
            assert page.input_value("#set-enrich-backend") == "cloud"
            page.fill("#set-api-key", "sk-browser-test")
            page.click("#settings-save")
            page.wait_for_function('document.getElementById("toasts").textContent.includes("设置已保存")')
            saved = page.evaluate("api('/api/settings')")
            assert saved["values"]["downloads"]["hf_endpoint"] == "https://hf-mirror.com"
            assert saved["values"]["enrich"]["model"] == "Kimi Latest"
            assert saved["api_key"]["saved"] is True and "sk-browser-test" not in json.dumps(saved)
            settings_file = temp / "empty-settings.toml"
            assert "hf-mirror.com" in settings_file.read_text(encoding="utf-8")
            assert "sk-browser-test" not in settings_file.read_text(encoding="utf-8")
        finally:
            server.terminate()
            server.wait(timeout=5)
        browser.close()
    print(f"Browser acceptance passed ({browser_name}). Screenshots: {temp}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--browser", choices=["chrome", "chromium", "firefox", "webkit"], default="chrome")
    main(parser.parse_args().browser)
