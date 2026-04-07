"""Slide image filtering: remove portrait photos and blank frames.

Uses OpenCV heuristics (edge density + Laplacian + connected components).
No ML model required. Cross-platform. Parallelized for speed.
"""

from __future__ import annotations
import json
import shutil
from multiprocessing import Pool, cpu_count
from pathlib import Path

import cv2
import numpy as np

from .config import FilterConfig


def _score_image(filepath: str) -> tuple[str, float, float, int]:
    """
    Compute (edge_density, laplacian_var, contour_count) for an image.
    Returns (filepath, edge, lap, contours).
    """
    img = cv2.imread(filepath)
    if img is None:
        return filepath, 1.0, 1000.0, 999  # keep on error

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Resize to 640px wide for speed
    h, w = gray.shape
    if w > 640:
        gray = cv2.resize(gray, (640, int(h * 640 / w)))

    # Edge density (Canny)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.count_nonzero(edges) / edges.size)

    # Laplacian variance (sharpness)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Connected components (structural content)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_count = len(contours)

    return filepath, edge_density, lap_var, contour_count


def _decide(edge: float, lap: float, contours: int, cfg: FilterConfig) -> str:
    """Return 'keep' or 'remove' based on heuristic thresholds."""
    # Definite keep: high edge density OR many connected components
    if edge > cfg.edge_keep or contours > cfg.contour_threshold:
        return "keep"
    # Definite remove: very low edge AND very low sharpness
    if edge < cfg.edge_remove and lap < cfg.laplacian_remove:
        return "remove"
    # Ambiguous: keep (宁多勿少)
    return "keep"


def process(
    input_dir: Path,
    output_dir: Path,
    config: FilterConfig,
    console=None,
) -> dict:
    """
    Filter slide images using parallel OpenCV heuristics.
    Removed images go to removed/ subdirectory for review.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    removed_dir = output_dir.parent / "removed"
    removed_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(str(f) for f in input_dir.iterdir() if f.suffix == ".jpg")

    if console:
        console.print(f"Filtering {len(files)} images using {min(8, cpu_count())} workers...")

    # Parallel scoring
    with Pool(processes=min(8, cpu_count())) as pool:
        results = pool.map(_score_image, files)

    kept, removed = [], []
    report: dict[str, dict] = {}

    for filepath, edge, lap, contours in results:
        name = Path(filepath).name
        decision = _decide(edge, lap, contours, config)
        report[name] = {
            "edge": round(edge, 4),
            "lap": round(lap, 1),
            "contours": contours,
            "decision": decision,
        }
        if decision == "keep":
            shutil.copy2(filepath, output_dir / name)
            kept.append(filepath)
        else:
            shutil.copy2(filepath, removed_dir / name)
            removed.append(filepath)

    report_path = output_dir.parent / "filter_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    return {
        "input_count": len(files),
        "kept": len(kept),
        "removed": len(removed),
        "report": str(report_path),
    }
