from __future__ import annotations

import json
import shutil
import threading
import urllib.request
from pathlib import Path

import pytest

from mediagist import enrich as enrich_mod, export, knowledge, library, math_render, revisions, serve
from mediagist.config import Config
from mediagist.manifest import load as load_manifest


class _MathEnrichProvider:
    name = "fake-math"
    model = "fake-math-1"
    capabilities = enrich_mod.Capabilities()

    def complete(self, system: str, user: str) -> str:
        return json.dumps(
            {
                "units": [
                    {
                        "type": "mechanism",
                        "title": "二次方程求根公式",
                        "summary": "公式为 $x = \\frac{-b}{2a}$，其中 $a \\neq 0$。",
                        "detail": "$$E = mc^2$$",
                        "block_ids": ["b0001"],
                        "quote_kind": "transcript",
                        "quote": "原始转写",
                    }
                ]
            },
            ensure_ascii=False,
        )


def test_library_meta_sorting_and_search(evidence_project: Path, tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    proj_a = root / "alpha"
    proj_b = root / "beta"
    shutil.copytree(evidence_project, proj_a, ignore=shutil.ignore_patterns("workspace", "ws"))
    shutil.copytree(evidence_project, proj_b, ignore=shutil.ignore_patterns("workspace", "ws"))

    # Give proj_b distinct transcript and bookmark content.
    tr_b = proj_b / "transcript" / "transcript.json"
    tr_data = json.loads(tr_b.read_text(encoding="utf-8"))
    tr_data["segments"][0]["text"] = "向量检索与注意力机制讲解"
    tr_b.write_text(json.dumps(tr_data, ensure_ascii=False), encoding="utf-8")
    knowledge.build(proj_a, cfg=Config())
    ev_b = load_manifest(proj_b)
    revisions.add_edit(
        proj_b,
        kind="bookmark",
        key=revisions.transcript_key(ev_b.source.content_hash, 0, 6000),
        field="note",
        value="重要书签笔记",
    )
    knowledge.build(proj_b, cfg=Config())

    meta = library.update_project_meta(root, "alpha", pinned=True, tags=["AI", " 课程 ", "AI", ""])
    assert meta["alpha"]["pinned"] is True
    assert meta["alpha"]["tags"] == ["AI", "课程"]

    with pytest.raises(ValueError):
        library.update_project_meta(root, "alpha", tags=["x" * 40])

    rows = [
        {"name": "beta", "updated_at": "2026-12-01T12:00:00"},
        {"name": "alpha", "updated_at": "2026-11-01T12:00:00"},
    ]
    sorted_rows = library.sort_projects(rows, library.load_meta(root))
    assert [r["name"] for r in sorted_rows] == ["alpha", "beta"]

    hits = library.search_library(root, "注意力机制")
    assert hits
    assert all(h["project"] == "beta" for h in hits)
    assert hits[0]["ms"] == 0

    bm_hits = library.search_library(root, "重要书签")
    assert any(h["project"] == "beta" and h["kind"] == "bookmark" for h in bm_hits)

    tagged_hits = library.search_library(root, "原始转写", tag="AI")
    assert tagged_hits and all(h["project"] == "alpha" for h in tagged_hits)


def test_unified_reading_overlay_and_offline_math(evidence_project: Path) -> None:
    root = evidence_project
    # Skeleton project exports cleanly without semantic overview.
    knowledge.build(root, cfg=Config())
    skel_paths = export.export_all(root)
    skel_md = Path(skel_paths["reading_markdown"]).read_text(encoding="utf-8")
    assert "## 语义总览" not in skel_md

    # Enriched project overlays semantic overview and per-section insights into reading.md/html.
    knowledge.build(root, force=True, provider=_MathEnrichProvider(), cfg=Config())
    paths = export.export_all(root)
    reading_md = Path(paths["reading_markdown"]).read_text(encoding="utf-8")
    reading_html = Path(paths["reading_html"]).read_text(encoding="utf-8")
    index_html = Path(paths["html"]).read_text(encoding="utf-8")

    assert "## 语义总览" in reading_md
    assert "### 本节要点" in reading_md
    assert "二次方程求根公式" in reading_md
    assert "id='semantic-overview'" in reading_html
    assert "section-insights" in reading_html
    assert "renderMath" in reading_html
    assert "renderMath" in index_html

    # Zero external network URLs in offline math helper.
    assert "http://" not in math_render.MATH_JS and "https://" not in math_render.MATH_JS
    assert "http://" not in math_render.MATH_CSS and "https://" not in math_render.MATH_CSS


def test_serve_library_meta_and_search_endpoints(evidence_project: Path, tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    shutil.copytree(evidence_project, ws / "proj1", ignore=shutil.ignore_patterns("workspace", "ws"))
    shutil.copytree(evidence_project, ws / "proj2", ignore=shutil.ignore_patterns("workspace", "ws"))
    knowledge.build(ws / "proj1", cfg=Config())
    knowledge.build(ws / "proj2", cfg=Config())

    server = serve.Server(("127.0.0.1", 0), serve.Handler, ws, Config())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    headers = {"Content-Type": "application/json", "X-Mediagist-Token": server.token}
    try:
        req = urllib.request.Request(
            f"{base}/api/project/meta",
            data=json.dumps({"name": "proj2", "pinned": True, "tags": ["AI", "课程"]}).encode(),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            updated = json.loads(resp.read().decode())
        assert updated["meta"]["pinned"] is True
        assert updated["meta"]["tags"] == ["AI", "课程"]

        req_list = urllib.request.Request(f"{base}/api/projects", headers=headers)
        with urllib.request.urlopen(req_list, timeout=5) as resp:
            listing = json.loads(resp.read().decode())
        assert listing["projects"][0]["name"] == "proj2"
        assert listing["projects"][0]["pinned"] is True
        assert set(listing["all_tags"]) == {"AI", "课程"}

        req_search = urllib.request.Request(
            f"{base}/api/library/search?q=%E5%8E%9F%E5%A7%8B&tag=AI", headers=headers
        )
        with urllib.request.urlopen(req_search, timeout=5) as resp:
            search_res = json.loads(resp.read().decode())
        assert search_res["hits"]
        assert all(hit["project"] == "proj2" for hit in search_res["hits"])
    finally:
        server.shutdown()
        server.server_close()
