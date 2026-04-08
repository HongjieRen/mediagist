"""Perceptual hash deduplication for slide images."""

from __future__ import annotations
import json
import shutil
from pathlib import Path

from rich.console import Console
from rich.progress import track

from .config import DedupConfig


def process(
    input_dir: Path,
    output_dir: Path,
    config: DedupConfig,
    console: Console | None = None,
) -> dict:
    """
    Deduplicate images using pHash. Keeps earliest frame in each duplicate group.
    Returns stats dict.
    """
    from imagededup.methods import PHash

    output_dir.mkdir(parents=True, exist_ok=True)

    if console:
        console.print(f"Computing perceptual hashes (distance ≤ {config.phash_distance})...")

    phasher = PHash()
    encodings = phasher.encode_images(image_dir=str(input_dir))
    duplicates = phasher.find_duplicates(
        encoding_map=encodings,
        max_distance_threshold=config.phash_distance,
    )

    # Save report for review
    report_path = output_dir.parent / "duplicate_report.json"
    with open(report_path, "w") as f:
        json.dump(duplicates, f, indent=2)

    # Union-Find: keep the lexicographically smallest filename (earliest frame) per group
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        root = x
        while parent.get(root, root) != root:
            root = parent[root]
        # Path compression
        while parent.get(x, x) != root:
            parent[x], x = root, parent[x]
        return root

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for name, dups in duplicates.items():
        parent.setdefault(name, name)
        for dup in dups:
            parent.setdefault(dup, dup)
            union(name, dup)

    to_keep: set[str] = {find(name) for name in parent}
    to_remove: set[str] = set(parent.keys()) - to_keep

    all_files = sorted(f for f in input_dir.iterdir() if f.suffix == ".jpg")
    kept = 0
    for f in all_files:
        if f.name not in to_remove:
            shutil.copy2(f, output_dir / f.name)
            kept += 1

    return {
        "input_count": len(all_files),
        "removed": len(to_remove),
        "kept": kept,
        "report": str(report_path),
        "distance": config.phash_distance,
    }
