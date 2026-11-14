"""Conservative blank-frame filtering.

Only nearly uniform frames are moved aside.  Removed images are kept in
``slides/removed`` for review; nothing is permanently deleted.  A low-text title
slide is more valuable than a falsely removed chart.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np

from . import checkpoint
from .config import FilterConfig


def score(path: Path) -> dict:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return {"std": 0.0, "edge": 0.0, "laplacian": 0.0, "mean": 0.0, "readable": False}
    height, width = image.shape
    if width > 640:
        image = cv2.resize(image, (640, int(height * 640 / width)))
    edges = cv2.Canny(image, 50, 150)
    return {
        "std": round(float(np.std(image)), 3),
        "edge": round(float(np.count_nonzero(edges) / edges.size), 5),
        "laplacian": round(float(cv2.Laplacian(image, cv2.CV_64F).var()), 2),
        "mean": round(float(np.mean(image)), 2),
        "readable": True,
    }


def is_blank(metrics: dict, cfg: FilterConfig) -> bool:
    return (
        metrics["std"] < cfg.min_std
        and metrics["edge"] < cfg.edge_remove
        and metrics["laplacian"] < cfg.laplacian_remove
    )


def process(
    project_root: Path,
    slides: list[dict],
    cfg: FilterConfig,
) -> tuple[list[dict], list[str]]:
    warnings: list[str] = []
    removed_dir = project_root / "slides" / "removed"
    if removed_dir.exists():
        shutil.rmtree(removed_dir)
    removed_dir.mkdir(parents=True, exist_ok=True)

    kept: list[dict] = []
    removed: list[dict] = []
    report: dict[str, dict] = {}

    for slide in slides:
        path = project_root / slide["thumbnail"]
        metrics = score(path)
        report[slide["slide_id"]] = metrics
        if metrics["readable"] and is_blank(metrics, cfg):
            destination = removed_dir / path.name
            shutil.copy2(path, destination)
            slide["status"] = "filtered"
            removed.append(slide)
        else:
            slide["status"] = "ok"
            kept.append(slide)

    if slides and not kept:
        warnings.append("all slides looked blank; keeping them instead of publishing none")
        for slide in removed:
            slide["status"] = "ok"
        kept, removed = slides, []
        shutil.rmtree(removed_dir, ignore_errors=True)
        removed_dir.mkdir(parents=True, exist_ok=True)

    if len(removed) > max(3, len(slides) // 2):
        warnings.append(
            f"unusually many blank slides ({len(removed)}/{len(slides)}); review slides/removed"
        )

    checkpoint.atomic_write_json(
        project_root / "slides" / "filter_report.json",
        {
            "schema_version": 2,
            "input": len(slides),
            "kept": len(kept),
            "removed": len(removed),
            "config": cfg.model_dump(),
            "metrics": report,
        },
    )
    checkpoint.atomic_write_json(project_root / "slides" / "filtered.json", kept)
    return kept, warnings
