"""Perceptual-hash deduplication that keeps every appearance as evidence.

Images are clustered against a representative, not against every member of a
cluster.  That avoids the classic transitive-chain over-merge where A looks like
B, B looks like C, and A ends up merged with C even though they are different
slides.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np

from . import checkpoint
from .config import DedupConfig

HASH_SIZE = 8
HIGHRF = 4


def phash64(path: Path) -> int | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    size = HASH_SIZE * HIGHRF
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.asarray(resized, dtype=np.float32))  # type: ignore[call-overload]
    low = dct[:HASH_SIZE, :HASH_SIZE]
    median = float(np.median(low[1:, :]))
    bits = (low > median).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def color_mean(path: Path) -> tuple[float, float, float] | None:
    """Mean BGR colour, used to disambiguate nearly uniform frames.

    A grayscale perceptual hash collapses solid-colour slides to the same code.
    Colour is a cheap secondary signature that keeps red/blue title cards apart.
    """
    image = cv2.imread(str(path))
    if image is None:
        return None
    mean = image.mean(axis=(0, 1))
    return (float(mean[0]), float(mean[1]), float(mean[2]))


def pixel_signature(path: Path) -> np.ndarray | None:
    """Grayscale thumbnail for local-change comparison.

    pHash alone is too coarse for the common lecture case: same template, one
    changed line of text.  A 160x90 thumbnail makes a changed text block visible
    while compression noise at the same location stays below the pixel threshold.
    """
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    return np.asarray(
        cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA), dtype=np.uint8
    )


def changed_pixel_ratio(
    left: np.ndarray, right: np.ndarray, threshold: int = 32
) -> float:
    difference = np.abs(left.astype(np.int16) - right.astype(np.int16))
    return float((difference > threshold).mean())


def color_distance(
    left: tuple[float, float, float], right: tuple[float, float, float]
) -> float:
    return max(abs(left[index] - right[index]) for index in range(3))


def hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def cluster(
    candidates: list[dict],
    project_root: Path,
    cfg: DedupConfig,
) -> tuple[list[dict], list[str]]:
    """Cluster candidates and persist representative thumbnails plus occurrences."""
    warnings: list[str] = []
    ordered = sorted(candidates, key=lambda item: (item["ts_ms"], item["thumbnail"]))
    representatives: list[dict] = []

    for candidate in ordered:
        path = project_root / candidate["thumbnail"]
        digest = phash64(path)
        colour = color_mean(path)
        pixels = pixel_signature(path)
        if digest is None or colour is None or pixels is None:
            warnings.append(f"cannot hash {candidate['thumbnail']}; kept as its own slide")
            representatives.append(
                {
                    "hash": None,
                    "color": None,
                    "pixels": None,
                    "ts_ms": candidate["ts_ms"],
                    "thumbnail": candidate["thumbnail"],
                    "occurrences": [],
                }
            )
            continue

        best = None
        best_distance = cfg.phash_distance + 1
        for representative in representatives:
            if (
                representative["hash"] is None
                or representative["color"] is None
                or representative["pixels"] is None
            ):
                continue
            distance = hamming(digest, representative["hash"])
            if distance > cfg.phash_distance:
                continue
            if color_distance(colour, representative["color"]) > cfg.color_tolerance:
                continue
            if (
                changed_pixel_ratio(pixels, representative["pixels"])
                > cfg.changed_pixel_ratio
            ):
                continue
            if distance < best_distance:
                best = representative
                best_distance = distance
        if best is not None:
            best["occurrences"].append(
                {"ts_ms": candidate["ts_ms"], "thumbnail": candidate["thumbnail"]}
            )
        else:
            representatives.append(
                {
                    "hash": digest,
                    "color": colour,
                    "pixels": pixels,
                    "ts_ms": candidate["ts_ms"],
                    "thumbnail": candidate["thumbnail"],
                    "occurrences": [],
                }
            )

    deduped_dir = project_root / "slides" / "deduped"
    if deduped_dir.exists():
        shutil.rmtree(deduped_dir)
    deduped_dir.mkdir(parents=True, exist_ok=True)

    output: list[dict] = []
    for index, representative in enumerate(representatives, start=1):
        slide_id = f"slide_{index:04d}"
        destination = deduped_dir / f"{slide_id}.jpg"
        shutil.copy2(project_root / representative["thumbnail"], destination)
        occurrences = [
            {
                "ts_ms": representative["ts_ms"],
                "thumbnail": representative["thumbnail"],
            },
            *representative["occurrences"],
        ]
        occurrences.sort(key=lambda item: item["ts_ms"])
        output.append(
            {
                "slide_id": slide_id,
                "ts_ms": representative["ts_ms"],
                "thumbnail": destination.relative_to(project_root).as_posix(),
                "occurrences": occurrences,
            }
        )

    report = {
        "schema_version": 2,
        "input_candidates": len(ordered),
        "slides": len(output),
        "removed_duplicates": len(ordered) - len(output),
        "phash_distance": cfg.phash_distance,
        "slides_detail": [
            {
                "slide_id": item["slide_id"],
                "ts_ms": item["ts_ms"],
                "occurrences": [occurrence["ts_ms"] for occurrence in item["occurrences"]],
            }
            for item in output
        ],
    }
    checkpoint.atomic_write_json(project_root / "slides" / "deduped.json", report)
    checkpoint.atomic_write_json(
        project_root / "slides" / "deduped_occurrences.json", output
    )
    return output, warnings
